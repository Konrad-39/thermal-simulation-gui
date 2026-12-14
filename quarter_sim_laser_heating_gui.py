"""GUI-facing adapter for the established quarter-symmetry solver script."""
from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load():
    import matplotlib
    from pathlib import Path as PathClass
    use_backend = matplotlib.use
    mkdir = PathClass.mkdir
    matplotlib.use = lambda *args, **kwargs: None
    def guarded_mkdir(path, *args, **kwargs):
        # The original script creates this default directory while importing.
        if path == HERE / "quarter_symmetry_results":
            return None
        return mkdir(path, *args, **kwargs)
    PathClass.mkdir = guarded_mkdir
    spec = importlib.util.spec_from_file_location("_quarter_laser_cli", HERE / "quarter_sim_laser_heating.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        matplotlib.use = use_backend
        PathClass.mkdir = mkdir
    return module


def run(config: dict) -> dict:
    m = _load()
    overrides = {
        "length_m": "FULL_LENGTH_M", "width_m": "FULL_WIDTH_M", "height_m": "PLATE_HEIGHT_M",
        "beam_radius_m": "BEAM_RADIUS_M", "cells_across_beam": "CELLS_ACROSS_BEAM",
        "fine_zone_radius_factor": "FINE_ZONE_RADIUS_FACTOR", "far_growth_ratio": "FAR_GROWTH_RATIO",
        "z_first_layer_microns": "Z_FIRST_LAYER_MICRONS", "z_growth_ratio": "Z_GROWTH_RATIO",
        "max_cells": "MAX_CELLS", "total_time_s": "TOTAL_TIME_S", "output_interval_s": "OUTPUT_INTERVAL_S",
        "power_file": "POWER_FILE",
    }
    for key, attr in overrides.items():
        if key in config:
            setattr(m, attr, config[key])
    if "output_dir" in config:
        m.OUTPUT_DIR = Path(config["output_dir"]).expanduser().resolve()
        m.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if "parameters" in config:
        params = dict(config["parameters"])
        # The GUI passes full-plate dimensions; the solver uses a quarter plate.
        if "length" in params:
            m.FULL_LENGTH_M = float(params.pop("length"))
            m.PARAM_OVERRIDES["length"] = m.FULL_LENGTH_M / 2.0
        if "width" in params:
            m.FULL_WIDTH_M = float(params.pop("width"))
            m.PARAM_OVERRIDES["width"] = m.FULL_WIDTH_M / 2.0
        if "height" in params:
            m.PLATE_HEIGHT_M = float(params["height"])
        if "cells_across_beam" in params:
            m.CELLS_ACROSS_BEAM = int(params["cells_across_beam"])
        if "fine_zone_radius_factor" in params:
            m.FINE_ZONE_RADIUS_FACTOR = float(params["fine_zone_radius_factor"])
        if "far_growth_ratio" in params:
            m.FAR_GROWTH_RATIO = float(params["far_growth_ratio"])
        if "z_first_layer_microns" in params:
            m.Z_FIRST_LAYER_MICRONS = float(params["z_first_layer_microns"])
        if "z_growth_ratio" in params:
            m.Z_GROWTH_RATIO = float(params["z_growth_ratio"])
        if "max_cells" in params:
            m.MAX_CELLS = int(params["max_cells"])
        m.PARAM_OVERRIDES.update(params)
    m.PARAM_OVERRIDES["use_oxidation_absorptivity_model"] = False
    alpha_function = config.get("alpha_function")
    alpha_history_model = config.get("alpha_history_model")
    original_absorptivity_method = None
    original_update_method = None
    original_run_method = m.LaserHeatingSimulation.run
    cancel_event = config.get("cancel_event")
    active_callback = config.get("active_simulation_callback")
    progress_callback = config.get("progress_callback")
    run_output = {}

    def cancellable_run(self, progress_callback=None):
        if active_callback:
            active_callback(self)
        def report(value):
            if cancel_event is not None and cancel_event.is_set():
                self.stop_requested = True
            if progress_callback:
                progress_callback(value)
        result = original_run_method(self, progress_callback=report)
        run_output.update(simulation=self, results=result)
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Quarter-symmetry power simulation stopped by user.")
        return result

    m.LaserHeatingSimulation.run = cancellable_run
    if alpha_function is not None:
        # quarter_sim_laser_heating.py creates its solver inside main(); patch
        # the solver class only for the duration of this adapter call.
        original_absorptivity_method = m.LaserHeatingSimulation.get_fitted_absorptivity
        m.LaserHeatingSimulation.get_fitted_absorptivity = lambda self, temp_K, time_s: float(alpha_function(temp_K))
        m.PARAM_OVERRIDES["use_oxidation_absorptivity_model"] = False
    if alpha_history_model is not None:
        from multi_fit_gui import advance_alpha_history
        original_update_method = m.LaserHeatingSimulation.update_laser_source

        def update_with_history(self, time_s, dt_s):
            advance_alpha_history(self, time_s, dt_s, alpha_history_model)
            return original_update_method(self, time_s, dt_s)

        m.LaserHeatingSimulation.update_laser_source = update_with_history
    stream = io.StringIO()
    try:
        with contextlib.redirect_stdout(stream):
            m.main()
    finally:
        m.LaserHeatingSimulation.run = original_run_method
        if original_absorptivity_method is not None:
            m.LaserHeatingSimulation.get_fitted_absorptivity = original_absorptivity_method
        if original_update_method is not None:
            m.LaserHeatingSimulation.update_laser_source = original_update_method
    out = Path(m.OUTPUT_DIR)
    return {"output_dir": str(out), "log": stream.getvalue(),
            "figures": sorted(str(p) for p in out.glob("*.png")),
            "metadata": str(out / "run_metadata.json"),
            "simulation": run_output.get("simulation"),
            "results": run_output.get("results"),
            "parameters": (run_output["simulation"].get_parameters()
                           if run_output.get("simulation") else None)}
