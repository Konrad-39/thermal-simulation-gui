#!/usr/bin/env python3
"""Compare full-domain and quarter-symmetry 3D laser heating runs.

Configure the paths and mesh controls below, then run this file in the same
FEniCS environment used by ``quarter_sim_laser_heating.py``. Both simulations
use the same input power history and the alpha law in a multi_fit final JSON.

The comparison assumes the geometry, beam, and boundary conditions are
symmetrical about x=L/2 and y=W/2. Start with a short run and modest mesh before
using production convergence settings.
"""
from __future__ import annotations

import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# ------------------------------ USER SETTINGS ------------------------------
ROOT = Path(__file__).resolve().parent.parent
POWER_FILE = ROOT / "thermal_simulation" / "example_in" / "1mmTi_600_30-30_e0.35_processed.csv"
FIT_JSON = ROOT / "cal" / "runs" / "abs_fit_cv" / "final_parameters_T_LINEAR_OXIDE.json"
OUTPUT_DIR = ROOT / "cal" / "runs" / "full_vs_quarter_600C_legacy"

LENGTH_M = 40.0e-3
WIDTH_M = 40.0e-3
HEIGHT_M = 1.0e-3
BEAM_RADIUS_M = 1.0e-3
PEAK_POWER_W = 300.0
TOTAL_TIME_S = 60.952535
OUTPUT_INTERVAL_S = 0.1
MESH_RESOLUTION = 25
CELLS_ACROSS_BEAM = 8
FINE_ZONE_RADIUS_FACTOR = 1.25
FAR_GROWTH_RATIO = 2.0
Z_FIRST_LAYER_UM = 25.0
Z_GROWTH_RATIO = 1.5
MAX_CELLS = 500_000

K_W_MK = 21.9
RHO_KG_M3 = 4506.0
CP_J_KGK = 523.0
AMBIENT_K = 298.0
EMISSIVITY = 0.35
CONVECTION_W_M2K = 0.0
USE_TOP_RADIATION = True
USE_BOTTOM_RADIATION = True
LASER_PROFILE = "gaussian"
USE_TEMPERATURE_DEPENDENT_PROPERTIES = True
K_EQUATION = "k_base - 0.001*(T-298) + (1.8 + 0.0065*(T-1160))/(1+exp(-(T-1160)/12))"
RHO_EQUATION = "rho_base * (1 - 2.6e-5 * (T - 298))"
CP_EQUATION = ("cp_base + 0.21*(T-298) - 0.21*(T-1160)/(1+exp(-(T-1160)/10))"
               " + 8.8e4/(20*2.5066)*exp(-0.5*((T-1160)/20)**2)")
USE_TEMPERATURE_DEPENDENT_EMISSIVITY = False
EMISSIVITY_BASE = EMISSIVITY
EMISSIVITY_EQUATION = "min(0.81, emissivity_base + 0.59*max(0,1-exp(-(T-838)/72)))"
QUARTER_FAR_GROWTH_RATIO = FAR_GROWTH_RATIO
QUARTER_Z_FIRST_LAYER_UM = Z_FIRST_LAYER_UM
QUARTER_Z_GROWTH_RATIO = Z_GROWTH_RATIO

# ---------------------------- FITTED ALPHA LAW -----------------------------
def load_alpha_law(fit_path: Path):
    if not fit_path.is_file():
        raise FileNotFoundError(
            f"Fitted-parameter JSON not found: {fit_path}\n"
            "Set FIT_JSON to multi_fit's final_parameters_<model>.json."
        )
    cfg = json.loads(fit_path.read_text(encoding="utf-8"))
    settings = cfg.get("settings_for_stage_D", {})
    required = ("HISTORY_MODEL", "ABSORPTIVITY_MODEL", "TEMP_LAW",
                "TEMP_RESPONSE_ORDER", "ALPHA_SATURATION", "ALPHA_MIN",
                "ALPHA_MAX", "HISTORY_EXPONENT_FIXED", "T_REF_K")
    absent = [key for key in required if key not in settings]
    if absent:
        raise ValueError(f"Fit JSON lacks Stage D settings: {', '.join(absent)}")

    spec = importlib.util.spec_from_file_location(
        "_comparison_bimodal_fit", ROOT / "bimodal_fit.py")
    if spec is None or spec.loader is None:
        raise ImportError("Could not load bimodal_fit.py")
    base = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = base
    spec.loader.exec_module(base)

    # Stage D's law depends on these globals; copy the values stored with fit.
    for key in required:
        setattr(base, key, settings[key])
    base.AMBIENT_K = AMBIENT_K
    params = base.x_to_params(cfg["x13"])

    def alpha_at(T, state):
        p = params
        return base.absorptivity(
            T, state, p["am0"], p["am1"], p["dA"], p["am2"],
            dA_T=p["dA_T"], history_p=p["history_p"],
            phase_delta_alpha=p["phase_delta_alpha"],
            phase_delta_slope=p["phase_delta_slope"],
            phase_transition_K=p["phase_transition_K"],
            phase_width_K=p["phase_width_K"])

    def make_step_hook(sim):
        old_update = sim.update_laser_source
        sim._comparison_alpha_committed_state = 0.0
        sim._comparison_alpha_pending_state = 0.0
        sim._comparison_alpha_pending_time = None

        def hooked_update(t_real, dt):
            # Match Stage D's explicit lumped-history integration at each FEM
            # timestep, using the representative laser-spot surface temperature.
            if params["history_model"] != "NONE":
                T = float(sim.get_average_surface_temperature_in_laser_spot()["avg_temp"])
                dtime = max(float(dt), 0.0)
                kT = (params["k_ref_s_inv"] * base.surface_rate(
                    T, params["Ea_J_mol"], params["kinetic_temp_slope"]))
                # Repeated calls at the same physical time can occur on solver
                # retries. Recompute the pending state from the last committed
                # state so retrying does not count the same interval twice.
                prev_t = sim._comparison_alpha_pending_time
                if prev_t is not None and float(t_real) > prev_t + 1e-12:
                    sim._comparison_alpha_committed_state = sim._comparison_alpha_pending_state
                sim._comparison_alpha_pending_time = float(t_real)
                sim._comparison_alpha_pending_state = base.advance_history_state(
                    sim._comparison_alpha_committed_state, kT, dtime)
            sim.get_fitted_absorptivity = lambda T, t: alpha_at(
                T, sim._comparison_alpha_pending_state)
            return old_update(t_real, dt)

        sim.update_laser_source = hooked_update

    return cfg, params, alpha_at, make_step_hook


def common_parameters(length, width, laser_x, laser_y):
    p = {
        "length": length, "width": width, "height": HEIGHT_M,
        "laser_x_position": laser_x, "laser_y_position": laser_y,
        "beam_radius": BEAM_RADIUS_M,
        "k": K_W_MK, "rho": RHO_KG_M3, "cp": CP_J_KGK,
        "k_base": K_W_MK, "rho_base": RHO_KG_M3, "cp_base": CP_J_KGK,
        "T_ambient": AMBIENT_K, "ambient_temp": AMBIENT_K,
        "emissivity": EMISSIVITY, "convection_coeff": CONVECTION_W_M2K,
        "use_top_radiation": USE_TOP_RADIATION,
        "use_bottom_radiation": USE_BOTTOM_RADIATION,
        "total_time": TOTAL_TIME_S,
        "output_time_interval": OUTPUT_INTERVAL_S,
        "mesh_resolution": MESH_RESOLUTION,
        "use_adaptive_mesh": False, "use_graded_mesh": True,
        "cells_across_beam": CELLS_ACROSS_BEAM, "max_cells": MAX_CELLS,
        "fine_zone_radius_factor": FINE_ZONE_RADIUS_FACTOR,
        "far_growth_ratio": FAR_GROWTH_RATIO,
        "z_first_layer_microns": Z_FIRST_LAYER_UM,
        "z_growth_ratio": Z_GROWTH_RATIO,
        "solver_profile": "balanced", "laser_profile": LASER_PROFILE,
        "peak_laser_power": PEAK_POWER_W,
        "use_fitted_absorptivity_model": True,
        "use_oxidation_absorptivity_model": False,
        "use_temperature_dependent_properties": USE_TEMPERATURE_DEPENDENT_PROPERTIES,
        "k_equation": K_EQUATION, "rho_equation": RHO_EQUATION,
        "cp_equation": CP_EQUATION,
        "use_temperature_dependent_emissivity": USE_TEMPERATURE_DEPENDENT_EMISSIVITY,
        "emissivity_base": EMISSIVITY_BASE,
        "emissivity_equation": EMISSIVITY_EQUATION,
    }
    if POWER_FILE is None:
        p.update(power_profile="constant", absorptivity=0.4)
    else:
        p.update(power_profile="from_file", power_file=str(POWER_FILE))
    return p


def spot_average_trace(results, label):
    """Return the solver's spot-average history as a numeric 1D array.

    LaserHeatingSimulation stores one diagnostic dictionary per output time,
    with the temperature under ``avg_temp``. Accept numeric histories too so
    this remains compatible with solver versions that return a plain array.
    """
    raw = results.get("laser_spot_avg_temperatures")
    if raw is None:
        raise KeyError(f"{label} run has no laser_spot_avg_temperatures result")
    if isinstance(raw, dict) and "avg_temp" in raw:
        raw = raw["avg_temp"]
    elif isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], dict):
        missing = [i for i, item in enumerate(raw) if "avg_temp" not in item]
        if missing:
            raise ValueError(f"{label} spot-temperature records lack avg_temp at indices {missing[:5]}")
        raw = [item["avg_temp"] for item in raw]
    trace = np.asarray(raw, dtype=float).reshape(-1)
    if not np.all(np.isfinite(trace)):
        raise ValueError(f"{label} spot-average history contains non-finite values")
    return trace


def run_full(alpha_hook):
    from thermal_simulation.simulation.laser_heating import LaserHeatingSimulation
    sim = LaserHeatingSimulation()
    sim.parameters.update(common_parameters(
        LENGTH_M, WIDTH_M, LENGTH_M / 2.0, WIDTH_M / 2.0))
    alpha_hook(sim)
    return sim.run()


def run_quarter(alpha_hook):
    # Import only after the full simulation, because this module installs its
    # quarter-domain mesh implementation into the shared solver module.
    spec = importlib.util.spec_from_file_location(
        "_comparison_quarter_solver", ROOT / "quarter_sim_laser_heating.py")
    if spec is None or spec.loader is None:
        raise ImportError("Could not load quarter_sim_laser_heating.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.CELLS_ACROSS_BEAM = CELLS_ACROSS_BEAM
    module.MAX_CELLS = MAX_CELLS
    module.FAR_GROWTH_RATIO = QUARTER_FAR_GROWTH_RATIO
    module.Z_FIRST_LAYER_MICRONS = QUARTER_Z_FIRST_LAYER_UM
    module.Z_GROWTH_RATIO = QUARTER_Z_GROWTH_RATIO
    from thermal_simulation.simulation.laser_heating import LaserHeatingSimulation
    sim = LaserHeatingSimulation()
    sim.parameters.update(common_parameters(LENGTH_M / 2.0, WIDTH_M / 2.0,
                                            0.0, 0.0))
    sim.diagnose_heat_balance = types.MethodType(module.quarter_heat_balance, sim)
    alpha_hook(sim)
    return sim.run()


def main():
    if POWER_FILE is not None and not Path(POWER_FILE).is_file():
        raise FileNotFoundError(f"Power history not found: {POWER_FILE}")
    from thermal_simulation.simulation.laser_heating import FENICS_AVAILABLE
    if not FENICS_AVAILABLE:
        raise RuntimeError(
            "FEniCS is unavailable. Run this comparison in the project's "
            "FEniCS environment; the full/quarter comparison requires the 3D solver.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fit_cfg, alpha_params, alpha_at, alpha_hook = load_alpha_law(Path(FIT_JSON))
    print(f"Fit model: {fit_cfg.get('model', 'unknown')}")
    print("Running full 3D model first, then quarter symmetry model...")

    full = run_full(alpha_hook)
    quarter = run_quarter(alpha_hook)

    # These spot averages are computed by the same solver routines in both runs.
    # Interpolate one onto the other's stored output times for the comparison.
    t_full = np.asarray(full["times"], float)
    t_q = np.asarray(quarter["times"], float)
    y_full = spot_average_trace(full, "Full")
    y_q = spot_average_trace(quarter, "Quarter")
    if min(len(t_full), len(t_q)) < 2:
        raise RuntimeError("One solver returned fewer than two output samples.")
    if len(y_full) != len(t_full) or len(y_q) != len(t_q):
        raise RuntimeError("Spot-average trace lengths do not match their solver time arrays.")
    common_t = t_full[(t_full >= t_q[0]) & (t_full <= t_q[-1])]
    if len(common_t) < 2:
        raise RuntimeError("The two solvers have no overlapping output interval.")
    full_common = np.interp(common_t, t_full, y_full)
    quarter_common = np.interp(common_t, t_q, y_q)
    delta = quarter_common - full_common
    rmse = float(np.sqrt(np.mean(delta ** 2)))
    mae = float(np.mean(np.abs(delta)))
    max_abs = float(np.max(np.abs(delta)))
    denom = max(float(np.max(full_common) - AMBIENT_K), 1e-12)
    relative_peak = float(max_abs / denom)

    table = np.column_stack((common_t, full_common, quarter_common, delta))
    np.savetxt(OUTPUT_DIR / "temperature_comparison.csv", table, delimiter=",",
               header="time_s,full_spot_avg_K,quarter_spot_avg_K,quarter_minus_full_K",
               comments="")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t_full, y_full - 273.15, label="Full 3D", lw=2)
    ax.plot(t_q, y_q - 273.15, "--", label="Quarter symmetry", lw=2)
    ax.set(xlabel="Time (s)", ylabel="Laser spot average temperature (°C)",
           title="Full domain vs quarter symmetry")
    ax.grid(alpha=.3); ax.legend(); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "temperature_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(common_t, delta, color="tab:red")
    ax.axhline(0, color="black", lw=.8)
    ax.set(xlabel="Time (s)", ylabel="Quarter − full (K)",
           title=f"Difference; RMSE={rmse:.2f} K, maximum={max_abs:.2f} K")
    ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "temperature_difference.png", dpi=160)
    plt.close(fig)

    summary = {
        "fit_model": fit_cfg.get("model"), "fit_json": str(Path(FIT_JSON).resolve()),
        "power_file": str(Path(POWER_FILE).resolve()) if POWER_FILE else None,
        "power_profile": "from_file" if POWER_FILE else "constant",
        "geometry_m": {"length": LENGTH_M, "width": WIDTH_M, "height": HEIGHT_M},
        "simulation": {"total_time_s": TOTAL_TIME_S,
                       "output_interval_s": OUTPUT_INTERVAL_S,
                       "mesh_resolution": MESH_RESOLUTION,
                       "cells_across_beam": CELLS_ACROSS_BEAM},
        "alpha_parameters": alpha_params,
        "comparison": {"samples": len(common_t), "rmse_K": rmse,
                       "mae_K": mae, "max_abs_difference_K": max_abs,
                       "max_difference_over_full_temperature_rise": relative_peak},
        "interpretation": "A symmetry check between two discretizations; interpret differences together with mesh/time-step refinement.",
    }
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2),
                                             encoding="utf-8")
    print(json.dumps(summary["comparison"], indent=2))
    print(f"Outputs written to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
