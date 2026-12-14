#!/usr/bin/env python3
"""Local laser-spot / through-thickness mesh convergence for LaserHeatingSimulation.

The study varies ONLY the physical mesh controls used by the active
ThermalMesh.create_mesh() -> create_graded_box_mesh() path:
  cells_across_beam, fine_zone_radius_factor, far_growth_ratio,
  z_first_layer_microns, z_growth_ratio.

Primary convergence quantities:
  1. maximum surface temperature from sim.get_max_temperature_in_laser_spot()
  2. average surface temperature from sim.get_average_surface_temperature_in_laser_spot()
  3. beam-centre through-thickness temperature profile at fixed physical depths
  4. through-thickness gradient profile at those same depths

No far-field or six-volume-region averages are used as acceptance criteria.
Radial surface profile is intentionally omitted. Surface observables are sampled
only at OUTPUT_INTERVAL_S; depth profiles are evaluated only at PROFILE_TIMES_S.

Run from the project's FEniCS environment:
  python mesh_convergence_fem.py

Set POWER_FILE and T_END_S to the actual experiment/fitting case before using
this to select a production mesh. POWER_FILE must be a headerless two-column
CSV: time [s], power [% of PEAK_POWER_W].
"""
from pathlib import Path
import contextlib
import hashlib
import json
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================== USER SETTINGS ==============================
REPO = Path("/home/kmuly/Thermal-sim-github/thermal-simulation-gui")
OUT = REPO / "mesh_convergence_local_results"

# Use the exact fitting power history for final verification.
POWER_FILE = None  # Path("/home/kmuly/.../1mmTi_600_30-30_e0.35_processed.csv")
T_END_S = 10.0
CONSTANT_POWER_W = 150.0       # used only when POWER_FILE is None
PEAK_POWER_W = 300.0
ALPHA = 0.40                   # constant alpha isolates spatial discretization

# Match the fitting FEM case.
LENGTH_M, WIDTH_M, THICKNESS_M = 50.8e-3, 50.8e-3, 1.0e-3
RHO, CP, K = 4506.0, 523.0, 21.9
AMBIENT_K = 298.0
BEAM_RADIUS_M = 1.0e-3
HOTSPOT_DEPTH_M = 0.10e-3
EMISSIVITY = 0.35
TEMP_DEP_PROPERTIES = True
PROPERTY_EQUATIONS = {
    "k_equation": "k_base - 0.001*(T-298) + (1.8 + 0.0065*(T-1160))/(1+exp(-(T-1160)/12))",
    "rho_equation": "rho_base * (1 - 1.2e-5 * (T - 298))",
    "cp_equation": "cp_base + 0.15*(T-298)",
}
TOP_RADIATION = True
BOTTOM_RADIATION = True
CONVECTION_W_M2K = 0.0
LASER_PROFILE = "uniform"
USE_TEMP_DEP_EMISSIVITY = False
EMISSIVITY_EQUATION = "emissivity_base"

# Identical temporal discretization for all spatial levels.
DT_S = 0.05
OUTPUT_INTERVAL_S = 0.50       # surface max/average sampled at this interval
SOLVER_PROFILE = "balanced"

# IMPORTANT: these are the keys actually consumed by the pasted
# create_graded_box_mesh() implementation, not the physics-based legacy keys.
# N means cells across the BEAM DIAMETER. z_first_layer_microns controls the
# first layer at the irradiated face. Keep the grading strategy fixed while
# refining both the in-plane spot resolution and near-surface depth resolution.
MESH_LEVELS = [
    dict(name="M0_screen", cells_across_beam=6,  fine_zone_radius_factor=2.0,
         far_growth_ratio=1.4, z_first_layer_microns=40.0, z_growth_ratio=1.30,
         max_cells=1_500_000),
    dict(name="M1", cells_across_beam=8,  fine_zone_radius_factor=2.0,
         far_growth_ratio=1.4, z_first_layer_microns=25.0, z_growth_ratio=1.30,
         max_cells=1_500_000),
    dict(name="M2", cells_across_beam=12, fine_zone_radius_factor=2.0,
         far_growth_ratio=1.4, z_first_layer_microns=15.0, z_growth_ratio=1.30,
         max_cells=1_500_000),
    # dict(name="M3", cells_across_beam=16, fine_zone_radius_factor=2.0,
    #      far_growth_ratio=1.4, z_first_layer_microns=10.0, z_growth_ratio=1.30,
    #      max_cells=1_500_000),
]
COMMON_MESH = dict(use_graded_mesh=True, use_adaptive_mesh=False)

# Successive-level tolerances. Temperature criteria use max(abs tolerance,
# relative tolerance * max temperature rise above ambient), avoiding a
# misleading percentage based on absolute Kelvin temperature.
SURFACE_ABS_TOL_K = 2.0
SURFACE_REL_TOL = 0.01           # 1% of peak rise above ambient
DEPTH_PROFILE_ABS_TOL_K = 3.0
DEPTH_PROFILE_REL_TOL = 0.02     # 2% of maximum local temperature rise
GRADIENT_REL_TOL = 0.03          # 3% relative L2 difference in dT/dz
GRADIENT_ABS_TOL_K_PER_MM = 5.0  # absolute guard for weak-gradient regions

# Through-thickness profile is sampled on the beam centreline at fixed depths.
# The points are physical coordinates, identical for every mesh.
DEPTH_SAMPLES_M = np.array([
    0.0, 5e-6, 10e-6, 15e-6, 20e-6, 30e-6, 40e-6, 50e-6,
    75e-6, 100e-6, 150e-6, 200e-6, 300e-6, 400e-6, 500e-6,
    650e-6, 800e-6, 900e-6, 975e-6, 1.0e-3,
])
PROFILE_TIMES_S = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0]

REUSE_CACHE = True
SILENCE_FEM = True
PROGRESS_CALLBACK = None
CANCEL_CHECK = None
ACTIVE_SIMULATION_CALLBACK = None

# ================================ HELPERS =================================
def write_constant_power_file(folder):
    path = folder / "constant_power_percent.csv"
    pct = 100.0 * CONSTANT_POWER_W / PEAK_POWER_W
    pd.DataFrame([[0.0, pct], [T_END_S + max(DT_S, 1.0), pct]]).to_csv(
        path, index=False, header=False)
    return path


def _power_hash():
    if POWER_FILE is None:
        return None
    p = Path(POWER_FILE).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"POWER_FILE does not exist: {p}")
    return hashlib.sha256(p.read_bytes()).hexdigest()


def signature(level):
    payload = dict(level=level, common_mesh=COMMON_MESH, t_end=T_END_S,
        power_file=str(POWER_FILE), power_hash=_power_hash(),
        constant_power=CONSTANT_POWER_W, peak_power=PEAK_POWER_W, alpha=ALPHA,
        dt=DT_S, output_interval=OUTPUT_INTERVAL_S,
        geometry=[LENGTH_M, WIDTH_M, THICKNESS_M], material=[RHO, CP, K, TEMP_DEP_PROPERTIES],
        thermal=[AMBIENT_K, EMISSIVITY, TOP_RADIATION, BOTTOM_RADIATION, CONVECTION_W_M2K,
                 USE_TEMP_DEP_EMISSIVITY, EMISSIVITY_EQUATION, PROPERTY_EQUATIONS],
        beam=BEAM_RADIUS_M, laser_profile=LASER_PROFILE,
        depth_samples=DEPTH_SAMPLES_M.tolist(), profile_times=PROFILE_TIMES_S)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def local_mesh_resolution(mesh, parameters):
    """Report actual tetrahedron coordinate extents in the spot/subsurface ROI."""
    xyz = np.asarray(mesh.coordinates(), dtype=float)
    cells = np.asarray(mesh.cells(), dtype=int)
    verts = xyz[cells]
    ctr = verts.mean(axis=1)
    x0 = float(parameters.get("laser_x_position", 0.5 * LENGTH_M))
    y0 = float(parameters.get("laser_y_position", 0.5 * WIDTH_M))
    rr = np.hypot(ctr[:, 0] - x0, ctr[:, 1] - y0)
    depth = float(parameters["height"]) - ctr[:, 2]
    roi = (rr <= BEAM_RADIUS_M) & (depth <= min(THICKNESS_M, 0.5e-3))
    if not np.any(roi):
        raise RuntimeError("No cells found in the laser-spot/subsurface ROI.")
    ext = np.ptp(verts[roi], axis=1)
    out = {"spot_subsurface_cells": int(roi.sum())}
    for j, axis in enumerate("xyz"):
        out[f"h{axis}_p50_m"] = float(np.percentile(ext[:, j], 50))
        out[f"h{axis}_p95_m"] = float(np.percentile(ext[:, j], 95))
        out[f"h{axis}_max_m"] = float(np.max(ext[:, j]))
    return out


class LocalObserver:
    """Sparse surface traces plus fixed-coordinate beam-centre depth profiles."""
    def __init__(self):
        self.surface_t, self.surface_max, self.surface_avg = [], [], []
        self.profile_data = {}
        self.next_surface_t = OUTPUT_INTERVAL_S
        self.profile_targets = sorted(t for t in PROFILE_TIMES_S if 0 < t <= T_END_S)
        self.next_profile = 0
        self.last_recorded_t = -np.inf
        self.accepted_dts = []

    def _depth_profile(self, sim):
        import dolfin as df
        x0 = float(sim.parameters.get("laser_x_position", 0.5 * LENGTH_M))
        y0 = float(sim.parameters.get("laser_y_position", 0.5 * WIDTH_M))
        H = float(sim.parameters["height"])
        depths = DEPTH_SAMPLES_M[DEPTH_SAMPLES_M <= H + 1e-12]
        # Avoid exact-boundary point-location ambiguity while preserving the
        # requested physical sampling coordinate to negligible precision.
        eps = max(1e-10, 1e-8 * H)
        temps = np.empty(len(depths), dtype=float)
        for i, d in enumerate(depths):
            z = min(H - eps, max(eps, H - float(d)))
            temps[i] = float(sim.u(df.Point(x0, y0, z)))
        return depths.copy(), temps

    def record(self, sim, t, dt):
        t = float(t)
        # Avoid duplicate callbacks at the same accepted time.
        if t <= self.last_recorded_t + 1e-10:
            return
        self.last_recorded_t = t
        self.accepted_dts.append(float(dt))

        # Surface observables are much more expensive than just retaining a
        # scalar trace, so evaluate only at the requested output cadence.
        if t >= self.next_surface_t - 0.5 * DT_S - 1e-10 or t >= T_END_S - 1e-10:
            mx = sim.get_max_temperature_in_laser_spot()
            av = sim.get_average_surface_temperature_in_laser_spot()
            self.surface_t.append(t)
            self.surface_max.append(float(mx["max_temp"]))
            self.surface_avg.append(float(av["avg_temp"]))
            while self.next_surface_t <= t + 1e-10:
                self.next_surface_t += OUTPUT_INTERVAL_S

        # Only evaluate a spatial profile when a requested snapshot is reached.
        while self.next_profile < len(self.profile_targets):
            target = self.profile_targets[self.next_profile]
            if t < target - 0.5 * DT_S - 1e-10:
                break
            depths, temps = self._depth_profile(sim)
            self.profile_data[f"t_{target:g}"] = {
                "actual_time_s": t, "depth_m": depths.tolist(), "temperature_K": temps.tolist()
            }
            self.next_profile += 1


def _load_cache(cache, sig):
    z = np.load(cache, allow_pickle=True)
    if "signature" not in z.files or str(z["signature"].item()) != sig:
        return None
    return {
        "t": z["t"], "surface_max": z["surface_max"], "surface_avg": z["surface_avg"],
        "cells": int(z["cells"].item()), "dofs": int(z["dofs"].item()),
        "runtime_s": float(z["runtime_s"].item()), "dts": z["dts"],
        "profiles": json.loads(str(z["profiles_json"].item())),
        "mesh_stats": json.loads(str(z["mesh_stats_json"].item())),
        "cap_hit": bool(z["cap_hit"].item()), "signature": sig,
    }


def run_level(level):
    if CANCEL_CHECK and CANCEL_CHECK():
        raise InterruptedError("Mesh convergence stopped by user.")
    level_index = next((i for i, item in enumerate(MESH_LEVELS) if item["name"] == level["name"]), 0)
    def report(percent, phase="solver"):
        if PROGRESS_CALLBACK:
            PROGRESS_CALLBACK({"level": level["name"], "index": level_index + 1,
                               "total": len(MESH_LEVELS), "percent": float(percent), "phase": phase})
    folder = OUT / level["name"]
    folder.mkdir(parents=True, exist_ok=True)
    cache = folder / "result.npz"
    sig = signature(level)
    if REUSE_CACHE and cache.exists():
        cached = _load_cache(cache, sig)
        if cached is not None:
            print(f"[{level['name']}] using cached result", flush=True)
            report(100, "cached")
            return cached

    if str(REPO.resolve()) not in sys.path:
        sys.path.insert(0, str(REPO.resolve()))
    from thermal_simulation.simulation.laser_heating import LaserHeatingSimulation, FENICS_AVAILABLE
    if not FENICS_AVAILABLE:
        raise RuntimeError("FEniCS/dolfin is unavailable in this Python environment.")

    sim = LaserHeatingSimulation()
    if ACTIVE_SIMULATION_CALLBACK:
        ACTIVE_SIMULATION_CALLBACK(sim)
    power_path = Path(POWER_FILE).expanduser() if POWER_FILE else write_constant_power_file(folder)
    power_df = pd.read_csv(power_path, header=None)
    if power_df.shape[1] < 2 or len(power_df) < 2:
        raise ValueError(f"Power file must have at least two rows and two columns: {power_path}")
    pt = pd.to_numeric(power_df.iloc[:, 0], errors="raise").to_numpy(float)
    if np.any(np.diff(pt) <= 0) or pt[-1] < T_END_S:
        raise ValueError("Power file times must increase strictly and extend through T_END_S.")

    p = sim.parameters
    p.update({
        "total_time": float(T_END_S), "dt": DT_S, "dt_min": DT_S, "dt_max": DT_S,
        "output_time_interval": OUTPUT_INTERVAL_S, "solver_profile": SOLVER_PROFILE,
        "length": LENGTH_M, "width": WIDTH_M, "height": THICKNESS_M,
        "rho": RHO, "cp": CP, "k": K, "rho_base": RHO, "cp_base": CP, "k_base": K,
        "T_ambient": AMBIENT_K, "T_initial": AMBIENT_K,
        "peak_laser_power": PEAK_POWER_W, "power_profile": "from_file",
        "power_file": str(power_path), "laser_profile": LASER_PROFILE,
        "beam_radius": BEAM_RADIUS_M, "absorptivity": ALPHA,
        "use_oxidation_absorptivity_model": False,
        "use_fitted_absorptivity_model": False,
        "use_absorptivity_dose_model": False,
        "use_absorptivity_state_model": False,
        "use_absorptivity_phenomenological_model": False,
        "use_temperature_dependent_properties": TEMP_DEP_PROPERTIES,
        "emissivity": EMISSIVITY, "emissivity_base": EMISSIVITY,
        "emissivity_equation": EMISSIVITY_EQUATION,
        "use_temperature_dependent_emissivity": USE_TEMP_DEP_EMISSIVITY,
        "convection_coeff": CONVECTION_W_M2K,
        "use_top_radiation": TOP_RADIATION, "use_bottom_radiation": BOTTOM_RADIATION,
        "use_adaptive_mesh": False,
    })
    p.update(PROPERTY_EQUATIONS)
    p.update(COMMON_MESH)
    p.update({k: v for k, v in level.items() if k != "name"})

    observer = LocalObserver()
    dt_seen = {"dt": None}
    original_init = sim._initialize_solver
    def init_wrapper(*args, **kwargs):
        result = original_init(*args, **kwargs)
        original_update = sim.time_solver.update_dt
        def update_wrapper(dt, *a, **kw):
            dt_seen["dt"] = float(dt)
            return original_update(dt, *a, **kw)
        sim.time_solver.update_dt = update_wrapper
        return result
    sim._initialize_solver = init_wrapper

    # Capture successful standard solves and successful recovery solves once.
    original_solve = sim._solve_timestep_adaptive
    def solve_wrapper(step, t_real, *args, **kwargs):
        ok, err = original_solve(step, t_real, *args, **kwargs)
        if ok:
            if dt_seen["dt"] is None:
                raise RuntimeError("Could not capture accepted timestep.")
            observer.record(sim, float(t_real) + dt_seen["dt"], dt_seen["dt"])
        return ok, err
    sim._solve_timestep_adaptive = solve_wrapper

    if hasattr(sim, "_recover_from_solver_failure"):
        original_recover = sim._recover_from_solver_failure
        def recover_wrapper(step, t_real, *args, **kwargs):
            ok = original_recover(step, t_real, *args, **kwargs)
            if ok:
                if dt_seen["dt"] is None:
                    raise RuntimeError("Could not capture timestep during recovery.")
                observer.record(sim, float(t_real) + dt_seen["dt"], dt_seen["dt"])
            return ok
        sim._recover_from_solver_failure = recover_wrapper

    print(f"\n[{level['name']}] Nbeam={level['cells_across_beam']}, "
          f"h_top={level['z_first_layer_microns']:g} um, "
          f"gxy={level['far_growth_ratio']:g}, gz={level['z_growth_ratio']:g}; running", flush=True)
    start = time.time()
    report(0, "starting FEM")
    progress = lambda value: report(value, "FEM solver")
    if CANCEL_CHECK:
        original_progress = progress
        def progress(value):
            if CANCEL_CHECK():
                sim.stop_requested = True
            original_progress(value)
    if SILENCE_FEM:
        with open(folder / "fem_stdout.log", "w") as log, contextlib.redirect_stdout(log):
            sim.run(progress_callback=progress)
    else:
        sim.run(progress_callback=progress)
    if CANCEL_CHECK and CANCEL_CHECK():
        raise InterruptedError("Mesh convergence stopped by user.")
    runtime = time.time() - start

    if not observer.surface_t:
        raise RuntimeError(f"[{level['name']}] no surface samples recorded; inspect fem_stdout.log")
    cells = int(sim.mesh.num_cells())
    dofs = int(sim.u.function_space().dim())
    cap_hit = cells >= 0.98 * int(level["max_cells"])
    mesh_stats = local_mesh_resolution(sim.mesh, sim.parameters)
    dts = np.asarray(observer.accepted_dts, dtype=float)
    if len(dts) == 0:
        raise RuntimeError(f"[{level['name']}] no accepted timesteps were captured.")
    # The final step may be shortened to land exactly on T_END_S; all other
    # accepted steps must match the requested fixed spatial-study timestep.
    interior_dts = dts[:-1] if len(dts) > 1 else dts
    if not np.allclose(interior_dts, DT_S, rtol=1e-7, atol=1e-10):
        raise RuntimeError(f"[{level['name']}] timestep was not fixed: "
            f"observed {dts.min():.6g}–{dts.max():.6g} s, target {DT_S:g} s. "
            "Do not interpret this run as a pure spatial-convergence comparison.")
    result = dict(t=np.asarray(observer.surface_t),
        surface_max=np.asarray(observer.surface_max), surface_avg=np.asarray(observer.surface_avg),
        cells=cells, dofs=dofs, runtime_s=runtime, dts=dts,
        profiles=observer.profile_data, mesh_stats=mesh_stats,
        cap_hit=cap_hit, signature=sig)
    np.savez_compressed(cache, signature=np.asarray(sig), t=result["t"],
        surface_max=result["surface_max"], surface_avg=result["surface_avg"],
        cells=cells, dofs=dofs, runtime_s=runtime, dts=dts,
        profiles_json=np.asarray(json.dumps(observer.profile_data)),
        mesh_stats_json=np.asarray(json.dumps(mesh_stats)), cap_hit=cap_hit)
    print(f"[{level['name']}] cells={cells:,}; DOFs={dofs:,}; runtime={runtime/60:.1f} min; "
          f"spot ROI h95 xyz={mesh_stats['hx_p95_m']*1e6:.1f}/"
          f"{mesh_stats['hy_p95_m']*1e6:.1f}/{mesh_stats['hz_p95_m']*1e6:.1f} um; "
          f"spot/subsurface cells={mesh_stats['spot_subsurface_cells']:,}; cap_hit={cap_hit}", flush=True)
    report(100, "level complete")
    return result


def _interp(res, key, grid):
    return np.interp(grid, res["t"], res[key])


def _profile_metrics(coarse, fine):
    """Compare common beam-centre profiles and dT/dz at identical depths."""
    out = {}
    common = sorted(set(coarse["profiles"]) & set(fine["profiles"]))
    for tag in common:
        a, b = coarse["profiles"][tag], fine["profiles"][tag]
        z = np.asarray(a["depth_m"], float)
        Ta = np.asarray(a["temperature_K"], float)
        Tb = np.interp(z, np.asarray(b["depth_m"], float), np.asarray(b["temperature_K"], float))
        ga, gb = np.gradient(Ta, z), np.gradient(Tb, z)
        dT = Ta - Tb
        rise = max(float(np.max(Tb) - AMBIENT_K), 1.0)
        active = np.abs(gb) >= 0.10 * max(float(np.max(np.abs(gb))), 1.0)
        grad_abs = float(np.max(np.abs(ga - gb))) / 1e3  # K/mm
        grad_rel_l2 = float(np.linalg.norm((ga - gb)[active]) /
                            max(np.linalg.norm(gb[active]), 1e-12)) if np.any(active) else 0.0
        out[f"{tag}_depth_max_delta_K"] = float(np.max(np.abs(dT)))
        out[f"{tag}_depth_rel_to_rise"] = float(np.max(np.abs(dT)) / rise)
        out[f"{tag}_gradient_max_delta_K_per_mm"] = grad_abs
        out[f"{tag}_gradient_rel_l2"] = grad_rel_l2
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = [run_level(level) for level in MESH_LEVELS]
    counts = [r["cells"] for r in results]
    if any(b <= a for a, b in zip(counts[:-1], counts[1:])):
        raise RuntimeError(f"Mesh cell counts are not strictly increasing: {counts}. "
            "Check the actual mesh report and whether the selected mesh keys are active.")

    t0 = max(max(r["t"][0] for r in results), OUTPUT_INTERVAL_S)
    tf = min(r["t"][-1] for r in results)
    grid = np.arange(t0, tf + 1e-9, OUTPUT_INTERVAL_S)
    if len(grid) < 2:
        raise RuntimeError("Not enough overlapping surface samples to compare meshes.")
    traces = [{"max": _interp(r, "surface_max", grid),
               "avg": _interp(r, "surface_avg", grid)} for r in results]

    rows = []
    for i, (lv, r) in enumerate(zip(MESH_LEVELS, results)):
        row = dict(level=lv["name"], cells=r["cells"], dofs=r["dofs"],
            runtime_min=r["runtime_s"] / 60.0, cap_hit=r["cap_hit"],
            hx95_spot_um=r["mesh_stats"]["hx_p95_m"] * 1e6,
            hy95_spot_um=r["mesh_stats"]["hy_p95_m"] * 1e6,
            hz95_subsurface_um=r["mesh_stats"]["hz_p95_m"] * 1e6,
            spot_subsurface_cells=r["mesh_stats"]["spot_subsurface_cells"])
        if i < len(results) - 1:
            for key in ("max", "avg"):
                diff = traces[i][key] - traces[i+1][key]
                row[f"surface_{key}_max_delta_K"] = float(np.max(np.abs(diff)))
                row[f"surface_{key}_rms_delta_K"] = float(np.sqrt(np.mean(diff**2)))
                rise = max(float(np.max(traces[i+1][key]) - AMBIENT_K), 1.0)
                row[f"surface_{key}_relative_to_rise"] = float(np.max(np.abs(diff)) / rise)
            row.update(_profile_metrics(r, results[i+1]))
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "local_mesh_convergence_summary.csv", index=False)
    with open(OUT / "local_mesh_convergence_summary.json", "w") as f:
        json.dump({"settings": {"T_END_S": T_END_S, "DT_S": DT_S,
            "OUTPUT_INTERVAL_S": OUTPUT_INTERVAL_S, "POWER_FILE": str(POWER_FILE),
            "mesh_levels": MESH_LEVELS, "depth_samples_m": DEPTH_SAMPLES_M.tolist(),
            "material": {"k": K, "rho": RHO, "cp": CP, "temp_dependent_properties": TEMP_DEP_PROPERTIES,
                "property_equations": PROPERTY_EQUATIONS},
            "emissivity": {"base": EMISSIVITY, "temperature_dependent": USE_TEMP_DEP_EMISSIVITY,
                "equation": EMISSIVITY_EQUATION}},
            "rows": rows}, f, indent=2, default=float)

    # Select the coarsest level agreeing with its next finer neighbour.
    candidate = None
    for i, row in enumerate(rows[:-1]):
        surface_ok = all(row[f"surface_{q}_max_delta_K"] <= max(
            SURFACE_ABS_TOL_K, SURFACE_REL_TOL * max(
                float(np.max(traces[i+1][q]) - AMBIENT_K), 1.0)) for q in ("max", "avg"))
        depth_keys = [k for k in row if k.endswith("_depth_max_delta_K")]
        grad_rel_keys = [k for k in row if k.endswith("_gradient_rel_l2")]
        grad_abs_keys = [k for k in row if k.endswith("_gradient_max_delta_K_per_mm")]
        depth_ok = bool(depth_keys) and all(
            row[k] <= max(DEPTH_PROFILE_ABS_TOL_K,
                DEPTH_PROFILE_REL_TOL * max(float(np.max(results[i+1]["profiles"][
                    k.split("_depth_")[0]]["temperature_K"]) - AMBIENT_K), 1.0))
            for k in depth_keys)
        grad_ok = bool(grad_rel_keys) and all(row[k] <= GRADIENT_REL_TOL for k in grad_rel_keys)
        # Absolute gradient check prevents weak/near-zero-gradient regions from
        # dominating the relative metric; only apply where a measurable gradient exists.
        grad_abs_ok = bool(grad_abs_keys) and all(
            row[k] <= GRADIENT_ABS_TOL_K_PER_MM or
            row[k.replace("max_delta_K_per_mm", "rel_l2")] <= GRADIENT_REL_TOL
            for k in grad_abs_keys)
        if surface_ok and depth_ok and grad_ok and grad_abs_ok and not results[i]["cap_hit"] and not results[i+1]["cap_hit"]:
            candidate = i
            break

    print("\n" + "=" * 105)
    print("LOCAL LASER-SPOT / THROUGH-THICKNESS MESH CONVERGENCE")
    print(f"Surface comparison window: {grid[0]:.3f}–{grid[-1]:.3f} s")
    print("level       cells       DOFs   runtime[min]  max ΔT[K]  avg ΔT[K]  h95-z[um]  cap")
    for i, (lv, r, row) in enumerate(zip(MESH_LEVELS, results, rows)):
        if i < len(results)-1:
            print(f"{lv['name']:<9} {r['cells']:>10,} {r['dofs']:>10,} {r['runtime_s']/60:>12.1f} "
                  f"{row.get('surface_max_max_delta_K', np.nan):>10.3f} "
                  f"{row.get('surface_avg_max_delta_K', np.nan):>10.3f} "
                  f"{row['hz95_subsurface_um']:>10.2f} {str(r['cap_hit']):>5}")
        else:
            print(f"{lv['name']:<9} {r['cells']:>10,} {r['dofs']:>10,} {r['runtime_s']/60:>12.1f} "
                  f"{'finest ref':>10} {'finest ref':>10} {row['hz95_subsurface_um']:>10.2f} {str(r['cap_hit']):>5}")
    if candidate is None:
        print("\nNO MESH PASSED ALL LOCAL CONVERGENCE CRITERIA.")
        print("Inspect the failing depth snapshots/gradient metrics and add one finer local mesh level.")
    else:
        print(f"\nCandidate production mesh: {MESH_LEVELS[candidate]['name']} "
              f"({results[candidate]['cells']:,} cells). It agrees with the next finer level.")
        if candidate == len(results)-2:
            print("Only the finest pair passes: add another finer level before declaring convergence.")

    # Surface traces and local through-thickness profiles.
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for lv, q, r in zip(MESH_LEVELS, traces, results):
        ax[0].plot(grid, q["max"] - 273.15, label=f"{lv['name']} ({r['cells']:,} cells)")
        ax[1].plot(grid, q["avg"] - 273.15, label=lv["name"])
    ax[0].set_ylabel("Spot maximum [°C]"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=8)
    ax[1].set_ylabel("Spot average [°C]"); ax[1].set_xlabel("Time [s]"); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(OUT / "local_surface_convergence.png", dpi=180); plt.close(fig)

    common_tags = sorted(set.intersection(*(set(r["profiles"]) for r in results)))
    for tag in common_tags:
        fig, ax = plt.subplots(figsize=(8, 5))
        for lv, r in zip(MESH_LEVELS, results):
            pr = r["profiles"][tag]
            ax.plot(np.asarray(pr["temperature_K"]) - 273.15,
                    np.asarray(pr["depth_m"]) * 1e3, marker="o", ms=3, label=lv["name"])
        ax.set_xlabel("Temperature [°C]"); ax.set_ylabel("Depth below irradiated surface [mm]")
        ax.set_title(f"Beam-centre through-thickness profile ({tag})")
        ax.invert_yaxis(); ax.grid(alpha=.3); ax.legend()
        fig.tight_layout(); fig.savefig(OUT / f"depth_profile_{tag}.png", dpi=180); plt.close(fig)

    print(f"\nResults: {OUT}")
    print("Primary outputs: local_mesh_convergence_summary.csv, local_surface_convergence.png, depth_profile_*.png")

if __name__ == "__main__":
    main()
