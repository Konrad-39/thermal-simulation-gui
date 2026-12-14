"""Run the full and quarter-domain laser solvers with matching GUI inputs."""
from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path
import sys
import types

import numpy as np

HERE = Path(__file__).resolve().parent


def _spot_trace(results, label):
    raw = results.get("laser_spot_avg_temperatures")
    if raw is None:
        raise KeyError(f"{label} simulation did not return laser spot averages")
    if isinstance(raw, dict) and "avg_temp" in raw:
        raw = raw["avg_temp"]
    elif isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], dict):
        raw = [row["avg_temp"] for row in raw]
    return np.asarray(raw, dtype=float).reshape(-1)


def _load_quarter_module():
    import matplotlib

    old_use = matplotlib.use
    old_mkdir = Path.mkdir
    matplotlib.use = lambda *args, **kwargs: None
    def guarded_mkdir(path, *args, **kwargs):
        # The legacy module creates its default output folder during import.
        if path == HERE / "quarter_symmetry_results":
            return None
        return old_mkdir(path, *args, **kwargs)
    Path.mkdir = guarded_mkdir
    spec = importlib.util.spec_from_file_location(
        "_gui_compare_quarter_solver", HERE / "quarter_sim_laser_heating.py")
    if spec is None or spec.loader is None:
        matplotlib.use = old_use
        Path.mkdir = old_mkdir
        raise ImportError("Could not load quarter_sim_laser_heating.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        matplotlib.use = old_use
        Path.mkdir = old_mkdir
    return module


def run(config: dict) -> dict:
    """Compare full and quarter FEM runs using one GUI parameter set."""
    from thermal_simulation.simulation import laser_heating as laser_module
    if not laser_module.FENICS_AVAILABLE:
        raise RuntimeError("FEniCS/dolfin is required for the full/quarter FEM comparison")

    params = dict(config.get("parameters", {}))
    power_file = config.get("power_file")
    if power_file:
        params.update(power_profile="from_file",
                      power_file=str(Path(power_file).expanduser().resolve()))
    params["use_oxidation_absorptivity_model"] = False
    alpha_model = config.get("alpha_history_model")
    alpha_function = config.get("alpha_function")
    output = Path(config.get("output_dir", HERE / "power_comparison_gui_results"))
    output = output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)

    # Finish the full-domain run before importing the quarter script, since it
    # replaces the mesh class on the shared LaserHeatingSimulation module.
    full_sim = laser_module.LaserHeatingSimulation()
    active_callback = config.get("active_simulation_callback")
    cancel_event = config.get("cancel_event")
    if active_callback:
        active_callback(full_sim)
    full_sim.set_parameters(params)
    if alpha_model is not None:
        from multi_fit_gui import attach_alpha_history
        attach_alpha_history(full_sim, alpha_model)
    elif alpha_function is not None:
        full_sim.get_fitted_absorptivity = lambda temp, _time: float(alpha_function(temp))
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        full_results = full_sim.run(progress_callback=config.get("progress_callback"))
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Full/quarter comparison stopped by user.")

    original_mesh_class = laser_module.ThermalMesh
    quarter_module = None
    try:
        quarter_module = _load_quarter_module()
        geometry = params
        quarter_module.FULL_LENGTH_M = float(geometry["length"])
        quarter_module.FULL_WIDTH_M = float(geometry["width"])
        quarter_module.PLATE_HEIGHT_M = float(geometry["height"])
        quarter_module.BEAM_RADIUS_M = float(geometry["beam_radius"])
        quarter_module.TOTAL_TIME_S = float(geometry["total_time"])
        quarter_module.OUTPUT_INTERVAL_S = float(geometry.get("output_time_interval", 0.5))
        quarter_module.CELLS_ACROSS_BEAM = int(geometry.get("cells_across_beam", 8))
        quarter_module.FINE_ZONE_RADIUS_FACTOR = float(geometry.get("fine_zone_radius_factor", 1.25))
        quarter_module.FAR_GROWTH_RATIO = float(geometry.get("far_growth_ratio", 1.4))
        quarter_module.Z_FIRST_LAYER_MICRONS = float(geometry.get("z_first_layer_microns", 25.0))
        quarter_module.Z_GROWTH_RATIO = float(geometry.get("z_growth_ratio", 1.3))
        quarter_module.MAX_CELLS = int(geometry.get("max_cells", 500_000))
        quarter_module.OUTPUT_DIR = output / "quarter"
        quarter_module.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        quarter_module.PARAM_OVERRIDES = dict(params)
        quarter_module.PARAM_OVERRIDES.update({
            "length": float(geometry["length"]) / 2.0,
            "width": float(geometry["width"]) / 2.0,
            "laser_x_position": 0.0,
            "laser_y_position": 0.0,
        })

        quarter_sim = laser_module.LaserHeatingSimulation()
        if active_callback:
            active_callback(quarter_sim)
        quarter_sim.set_parameters(quarter_module.PARAM_OVERRIDES)
        quarter_sim.diagnose_heat_balance = types.MethodType(
            quarter_module.quarter_heat_balance, quarter_sim)
        if alpha_model is not None:
            from multi_fit_gui import attach_alpha_history
            attach_alpha_history(quarter_sim, alpha_model)
        elif alpha_function is not None:
            quarter_sim.get_fitted_absorptivity = lambda temp, _time: float(alpha_function(temp))
        with contextlib.redirect_stdout(stream):
            quarter_results = quarter_sim.run(progress_callback=config.get("progress_callback"))
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Full/quarter comparison stopped by user.")
    finally:
        # Do not leave the reduced mesh implementation installed for later GUI runs.
        laser_module.ThermalMesh = original_mesh_class

    t_full = np.asarray(full_results["times"], dtype=float)
    t_quarter = np.asarray(quarter_results["times"], dtype=float)
    y_full = _spot_trace(full_results, "Full")
    y_quarter = _spot_trace(quarter_results, "Quarter")
    if len(t_full) != len(y_full) or len(t_quarter) != len(y_quarter):
        raise RuntimeError("Spot temperature samples do not align with solver output times")
    common_t = t_full[(t_full >= t_quarter[0]) & (t_full <= t_quarter[-1])]
    if len(common_t) < 2:
        raise RuntimeError("Full and quarter simulations have no overlapping output interval")
    full_common = np.interp(common_t, t_full, y_full)
    quarter_common = np.interp(common_t, t_quarter, y_quarter)
    difference = quarter_common - full_common
    metrics = {
        "samples": int(len(common_t)),
        "spot_rmse_K": float(np.sqrt(np.mean(difference ** 2))),
        "spot_mae_K": float(np.mean(np.abs(difference))),
        "spot_max_abs_difference_K": float(np.max(np.abs(difference))),
        "full_cells": int(full_sim.mesh.num_cells()),
        "quarter_cells": int(quarter_sim.mesh.num_cells()),
    }
    np.savetxt(output / "temperature_comparison.csv",
               np.column_stack((common_t, full_common, quarter_common, difference)),
               delimiter=",", header="time_s,full_spot_avg_K,quarter_spot_avg_K,quarter_minus_full_K",
               comments="")
    return {
        "comparison": True,
        "full": {"simulation": full_sim, "results": full_results},
        "quarter": {"simulation": quarter_sim, "results": quarter_results},
        "metrics": metrics,
        "comparison_trace": {"times": common_t, "full": full_common,
                             "quarter": quarter_common, "difference": difference},
        "output_dir": str(output),
        "log": stream.getvalue(),
    }
