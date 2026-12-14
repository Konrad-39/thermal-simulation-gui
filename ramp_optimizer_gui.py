"""GUI-facing configuration adapter for the shared ramp optimizer model."""
from __future__ import annotations

from dataclasses import replace
import importlib.util
import numpy as np
from pathlib import Path

from ramp_optimizer_gui_model import MATERIALS, ProblemConfig, optimize_profile

_PARSER_PATH = Path(__file__).resolve().parent / "thermal_simulation" / "simulation" / "equation_parser.py"
_PARSER_SPEC = importlib.util.spec_from_file_location("_gui_equation_parser", _PARSER_PATH)
_PARSER_MODULE = importlib.util.module_from_spec(_PARSER_SPEC)
_PARSER_SPEC.loader.exec_module(_PARSER_MODULE)
EquationParser = _PARSER_MODULE.EquationParser


def _property_function(expression, variables):
    parser = EquationParser(expression, variables)

    def evaluate(temperature):
        values = np.asarray(temperature, dtype=float)
        try:
            result = parser.evaluate_array(values)
        except Exception:
            result = np.vectorize(lambda t: parser.evaluate(T=float(t)), otypes=[float])(values)
        return float(result) if values.ndim == 0 else np.asarray(result, dtype=float)

    return evaluate


def run(config: dict):
    material = MATERIALS[config.get("material_name", "Ti (CP grade 2)")]
    cfg = ProblemConfig(material=material, target_temp=float(config.get("target_temp_k", 900.0)))
    names = {
        "ambient_k": "T_ambient", "length_m": "length", "width_m": "width", "height_m": "height",
        "beam_radius_m": "beam_radius", "analysis_radius_m": "analysis_radius", "emissivity": "emissivity",
        "convection_w_m2k": "h_conv", "max_laser_power_w": "laser_max_power",
        "power_margin": "power_margin",
        "absorptivity": "absorptivity", "max_hold_time_s": "max_hold_time", "dt_s": "dt",
        "dwell_in_spec_s": "dwell_in_spec", "check_stress": "check_stress",
        "enforce_ramp_limits": "enforce_ramp_limits",
        "snapshot_dt_s": "snapshot_dt", "nr": "nr", "nz": "nz",
        "vertical_max_k_per_mm": "vertical_max_K_per_mm",
        "lateral_max_k_per_mm": "lateral_max_K_per_mm",
        "cancel_check": "cancel_check",
        "objective": "objective",
    }
    changes = {names[k]: v for k, v in config.items() if k in names}
    if config.get("alpha_history_model") is not None:
        changes["absorptivity_history_model"] = config["alpha_history_model"]
    props_enabled = bool(config.get("use_temperature_dependent_properties", False))
    k = float(config.get("k", material.k))
    rho = float(config.get("rho", material.rho))
    cp = float(config.get("cp", material.cp))
    if props_enabled:
        material = replace(material,
            k=_property_function(config.get("k_equation", "k_base"), {"k_base": k}),
            rho=_property_function(config.get("rho_equation", "rho_base"), {"rho_base": rho}),
            cp=_property_function(config.get("cp_equation", "cp_base"), {"cp_base": cp}))
    else:
        material = replace(material, k=k, rho=rho, cp=cp)
    changes["material"] = material
    eps = float(config.get("emissivity", 0.35))
    if config.get("use_temperature_dependent_emissivity", False):
        changes["emissivity"] = _property_function(
            config.get("emissivity_equation", "emissivity_base"), {"emissivity_base": eps})
    else:
        changes["emissivity"] = eps
    if "ramp_bounds_k_s" in config:
        changes["ramp_bounds"] = tuple(config["ramp_bounds_k_s"])
    if "through_limit_k" in config:
        from ramp_optimizer_gui_model import Limit
        changes["through_limit"] = Limit(float(config["through_limit_k"]), "abs_K")
    if "lateral_limit_k" in config:
        from ramp_optimizer_gui_model import Limit
        changes["lateral_limit"] = Limit(float(config["lateral_limit_k"]), "abs_K")
    cfg = replace(cfg, **changes)
    result = optimize_profile(cfg, n_scan=int(config.get("n_scan", 10)),
                              refine=bool(config.get("refine", True)))
    if config.get("replay_3d", False):
        return {"optimization": result,
                "replay_3d": replay_optimum_in_3d(result, config)}
    return result


def _spot_average(results):
    raw = results.get("laser_spot_avg_temperatures")
    if raw is None:
        raise KeyError("Power-driven 3D run did not return spot-average temperatures")
    if isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], dict):
        raw = [item["avg_temp"] for item in raw]
    elif isinstance(raw, dict) and "avg_temp" in raw:
        raw = raw["avg_temp"]
    return np.asarray(raw, dtype=float).reshape(-1)


def _temp_bc_gradient_traces(results, cfg):
    """Sample 3D temp-BC fields over the optimizer ROI and calculate gradients."""
    from scipy.spatial import cKDTree

    coords = np.asarray(results["V"].tabulate_dof_coordinates(), dtype=float).reshape(-1, 3)
    radius = float(cfg.analysis_radius)
    radii = np.linspace(0.0, radius, 6)
    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    z = np.linspace(0.02 * cfg.height, 0.98 * cfg.height, 9)
    cx, cy = cfg.length / 2.0, cfg.width / 2.0
    xy = np.asarray([[(cx + r * np.cos(a), cy + r * np.sin(a))
                      for r in radii] for a in angles])
    points = np.empty((len(angles), len(radii), len(z), 3), dtype=float)
    points[..., 0] = xy[:, :, None, 0]
    points[..., 1] = xy[:, :, None, 1]
    points[..., 2] = z[None, None, :]
    _, ids = cKDTree(coords).query(points.reshape(-1, 3), k=1)
    ids = ids.reshape(points.shape[:-1])

    times = np.asarray(results["times"], dtype=float)
    fields = results["temperature_fields"]
    if len(times) != len(fields):
        raise RuntimeError("3D temp-BC times and temperature fields have different lengths")
    through, lateral, grad_z, grad_r = [], [], [], []
    for field in fields:
        sampled = np.asarray(field, dtype=float).reshape(-1)[ids]
        zgrad = np.abs(np.diff(sampled, axis=2) / np.diff(z)[None, None, :]) / 1e3
        rgrad = np.abs(np.diff(sampled, axis=1) / np.diff(radii)[None, :, None]) / 1e3
        through.append(float(np.max(np.abs(sampled[:, :, -1] - sampled[:, :, 0]))))
        spread = sampled.max(axis=(0, 1)) - sampled.min(axis=(0, 1))
        lateral.append(float(np.max(spread)))
        grad_z.append(float(np.max(zgrad)))
        grad_r.append(float(np.max(rgrad)))
    return {"times": times, "through": np.asarray(through),
            "lateral": np.asarray(lateral), "grad_z_K_per_mm": np.asarray(grad_z),
            "grad_r_K_per_mm": np.asarray(grad_r)}


def replay_optimum_in_3d(result, config: dict):
    """Replay the optimum as a 3D temperature BC and with its estimated power."""
    from pathlib import Path
    import csv
    from thermal_simulation.simulation.laser_heating import LaserHeatingSimulation, FENICS_AVAILABLE

    if not FENICS_AVAILABLE:
        raise RuntimeError("FEniCS is required for the requested 3D ramp replays")

    best, hist, cfg = result.best, result.best.hist, result.cfg
    output = Path(config.get("replay_output_dir", "ramp_optimizer_3d_replay")).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    mesh = config.get("mesh_parameters", {})

    # First replay: 3D circular temperature boundary, using the selected full
    # plate mesh controls where available. This established solver uses constant
    # k/rho/Cp, so its settings use the GUI's base values.
    from thermal_simulation.simulation.beam_temp_bc import BeamTempBCSimulation
    temp_sim = BeamTempBCSimulation()
    cancel_event = config.get("cancel_event")
    active_callback = config.get("active_simulation_callback")
    progress_callback = config.get("progress_callback")
    if active_callback:
        active_callback(temp_sim)
    temp_params = {
        "length": cfg.length, "width": cfg.width, "height": cfg.height,
        "beam_radius": cfg.beam_radius, "beam_x_position": cfg.length / 2.0,
        "beam_y_position": cfg.width / 2.0, "laser_x_position": cfg.length / 2.0,
        "laser_y_position": cfg.width / 2.0, "T_ambient": cfg.T_ambient,
        "initial_temperature": cfg.T_ambient, "k": float(config.get("k", cfg.material.k)),
        "rho": float(config.get("rho", cfg.material.rho)),
        "cp": float(config.get("cp", cfg.material.cp)),
        "emissivity": float(config.get("emissivity", cfg.emissivity)),
        "convection_coeff": float(config.get("convection_w_m2k", cfg.h_conv)),
        "temp_profile_type": "programmable",
        "profile_segments": [{"target_temp": cfg.target_temp,
                              "ramp_rate": best.ramp_rate,
                              "hold_time": best.hold_time}],
        "total_time": best.total_time, "dt": cfg.dt,
        "output_time_interval": max(cfg.snapshot_dt, cfg.dt),
        "use_adaptive_timestep": False, "use_graded_mesh": True,
        "cells_across_beam": int(mesh.get("cells_across_beam", 8)),
        "fine_zone_radius_factor": float(mesh.get("fine_zone_radius_factor", 1.25)),
        "far_growth_ratio": float(mesh.get("far_growth_ratio", 1.4)),
        "z_first_layer_microns": float(mesh.get("z_first_layer_microns", 25.0)),
        "z_growth_ratio": float(mesh.get("z_growth_ratio", 1.3)),
        "max_cells": int(mesh.get("max_cells", 500_000)),
    }
    temp_sim.parameters.update(temp_params)
    # BeamTempBC's default practical mesh ignores the graded-mesh controls; use
    # the same graded mesh generator as the power-driven solver instead.
    from thermal_simulation.simulation.Mesh import ThermalMesh
    temp_sim.create_practical_mesh = lambda: ThermalMesh(temp_sim.parameters).create_graded_box_mesh()
    def temp_progress(value):
        if cancel_event is not None and cancel_event.is_set():
            temp_sim.stop_requested = True
        if progress_callback:
            progress_callback(value)
    temp_results = temp_sim.run(progress_callback=temp_progress)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Ramp 3D temperature-BC replay stopped by user.")
    temp_gradients = _temp_bc_gradient_traces(temp_results, cfg)
    temp_replay = {"times": np.asarray(temp_results["times"], dtype=float),
                   "spot_temperature": np.asarray(temp_results["beam_temperatures"], dtype=float),
                   "gradients": temp_gradients}

    # Convert the optimizer's incident-power estimate to the percentage profile
    # consumed by LaserHeatingSimulation. Keep the absolute watts unchanged even
    # for an infeasible candidate whose estimate exceeds the configured limit.
    power_times = np.asarray(hist.metric_t, dtype=float)
    power_w = np.asarray(hist.step_P_inc, dtype=float)
    if len(power_times) != len(power_w) or len(power_times) < 2:
        raise RuntimeError("Optimizer did not retain a complete estimated-power trace")
    peak_w = max(float(cfg.laser_max_power), float(np.max(power_w)))
    power_percent = 100.0 * power_w / peak_w
    power_path = output / "optimizer_estimated_power.csv"
    with power_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(zip(power_times, power_percent))

    # Second replay: full 3D Gaussian laser with the estimated incident power
    # and the same fitted, history-dependent alpha law used by the optimizer.
    laser = LaserHeatingSimulation()
    if active_callback:
        active_callback(laser)
    power_params = {
        "length": cfg.length, "width": cfg.width, "height": cfg.height,
        "beam_radius": cfg.beam_radius, "laser_x_position": cfg.length / 2.0,
        "laser_y_position": cfg.width / 2.0, "T_ambient": cfg.T_ambient,
        "T_initial": cfg.T_ambient, "k": float(config.get("k", cfg.material.k)),
        "rho": float(config.get("rho", cfg.material.rho)),
        "cp": float(config.get("cp", cfg.material.cp)),
        "k_base": float(config.get("k", cfg.material.k)),
        "rho_base": float(config.get("rho", cfg.material.rho)),
        "cp_base": float(config.get("cp", cfg.material.cp)),
        "emissivity": float(config.get("emissivity", cfg.emissivity)),
        "emissivity_base": float(config.get("emissivity", cfg.emissivity)),
        "convection_coeff": float(config.get("convection_w_m2k", cfg.h_conv)),
        "use_top_radiation": True, "use_bottom_radiation": True,
        "total_time": best.total_time, "dt": cfg.dt,
        "output_time_interval": max(cfg.snapshot_dt, cfg.dt),
        "peak_laser_power": peak_w, "power_profile": "from_file",
        "power_file": str(power_path), "laser_profile": "gaussian",
        "absorptivity": float(config.get("absorptivity", 0.4)),
        "use_oxidation_absorptivity_model": False,
        "use_fitted_absorptivity_model": config.get("alpha_history_model") is not None,
        "use_temperature_dependent_properties": bool(
            config.get("use_temperature_dependent_properties", False)),
        "use_temperature_dependent_emissivity": bool(
            config.get("use_temperature_dependent_emissivity", False)),
        "cells_across_beam": int(mesh.get("cells_across_beam", 8)),
        "fine_zone_radius_factor": float(mesh.get("fine_zone_radius_factor", 1.25)),
        "far_growth_ratio": float(mesh.get("far_growth_ratio", 1.4)),
        "z_first_layer_microns": float(mesh.get("z_first_layer_microns", 25.0)),
        "z_growth_ratio": float(mesh.get("z_growth_ratio", 1.3)),
        "max_cells": int(mesh.get("max_cells", 500_000)),
        "use_graded_mesh": True, "use_adaptive_mesh": False,
    }
    for key in ("k_equation", "rho_equation", "cp_equation", "emissivity_equation"):
        if key in config:
            power_params[key] = config[key]
    laser.parameters.update(power_params)
    alpha_model = config.get("alpha_history_model")
    if alpha_model is not None:
        from multi_fit_gui import attach_alpha_history
        attach_alpha_history(laser, alpha_model)
    def power_progress(value):
        if cancel_event is not None and cancel_event.is_set():
            laser.stop_requested = True
        if progress_callback:
            progress_callback(value)
    power_results = laser.run(progress_callback=power_progress)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Ramp 3D power replay stopped by user.")
    power_replay = {"times": np.asarray(power_results["times"], dtype=float),
                    "spot_temperature": _spot_average(power_results),
                    "estimated_power_times": power_times,
                    "estimated_power_w": power_w,
                    "peak_power_w": peak_w}
    return {"temperature_bc": temp_replay, "power_driven": power_replay,
            "power_file": str(power_path), "output_dir": str(output),
            "temp_bc_property_model": "constant base k, rho, Cp"}
