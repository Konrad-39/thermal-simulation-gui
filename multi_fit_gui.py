"""GUI-facing entry point for multi_fit.py; the existing CLI remains untouched."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import threading
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def _load():
    import matplotlib
    use_backend = matplotlib.use
    matplotlib.use = lambda *args, **kwargs: None
    spec = importlib.util.spec_from_file_location("_multi_fit_cli", HERE / "multi_fit.py")
    module = importlib.util.module_from_spec(spec)
    # ProcessPoolExecutor pickles worker functions by their module name. Register
    # the dynamically loaded CLI module before execution so forked workers can
    # resolve functions such as _ladder_task from sys.modules.
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        matplotlib.use = use_backend
    return module


def _build_alpha_models(fit_payload: dict, module, base=None):
    """Build callable alpha(T, state) callbacks from a saved Stage D fit."""
    model = fit_payload.get("model") or fit_payload.get("source", {}).get("model")
    vector = fit_payload.get("x13", fit_payload.get("fit_parameters_vector_x13"))
    tref_value = fit_payload.get("T_ref_K", fit_payload.get("reference_temperature_K"))
    if not model or vector is None or tref_value is None:
        raise ValueError("Fit JSON must contain model, x13 parameters, and reference temperature")
    settings = fit_payload.get("settings_for_stage_D")
    if not isinstance(settings, dict) or not settings:
        raise ValueError("Fit JSON is missing settings_for_stage_D required by the alpha history law")
    if base is None:
        base = module.base
    if base is None:
        import matplotlib
        use_backend = matplotlib.use
        matplotlib.use = lambda *args, **kwargs: None
        try:
            base = module.load_base(module.BASE_SCRIPT)
        finally:
            matplotlib.use = use_backend
        module.base = base
    tref = float(tref_value)
    x = module.np.asarray(vector, dtype=float)

    def configure_law(_base=base, _settings=settings, _tref=tref):
        for key, value in _settings.items():
            setattr(_base, key, value)
        _base.T_REF_K = float(_settings.get("T_REF_K", _tref))

    configure_law()
    params = base.x_to_params(x)

    def alpha_with_state(temp_K, state, _base=base, _params=params, _configure=configure_law):
        _configure()
        p = _params
        return _base.absorptivity(
            float(temp_K), float(state), p["am0"], p["am1"], p["dA"], p["am2"],
            dA_T=p["dA_T"], history_p=p["history_p"],
            phase_delta_alpha=p["phase_delta_alpha"],
            phase_delta_slope=p["phase_delta_slope"],
            phase_transition_K=p["phase_transition_K"],
            phase_width_K=p["phase_width_K"])

    def advance_state(state, temp_K, dt, _base=base, _params=params,
                      _configure=configure_law):
        _configure()
        p = _params
        rate = p["k_ref_s_inv"] * _base.surface_rate(
            float(temp_K), p["Ea_J_mol"], p["kinetic_temp_slope"])
        return _base.advance_history_state(float(state), float(rate), float(dt))

    history_model = {"alpha": alpha_with_state, "advance": advance_state,
                     "history_model": settings.get("HISTORY_MODEL", "NONE"),
                     "model": model, "parameters": params}
    def alpha_function(temp_K):
        values = module.np.asarray(temp_K, dtype=float)
        if values.ndim == 0:
            return float(alpha_with_state(float(values), 0.0))
        return module.np.asarray([alpha_with_state(float(v), 0.0)
                                  for v in values.flat]).reshape(values.shape)
    return alpha_function, history_model, model


def load_alpha_history_model(fit_path: str | Path) -> dict:
    """Load an existing fit JSON without running the fitting pipeline."""
    path = Path(fit_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Fitted alpha JSON not found: {path}")
    m = _load()
    payload = json.loads(path.read_text(encoding="utf-8"))
    alpha_function, history_model, model = _build_alpha_models(payload, m)
    return {"alpha_function": alpha_function, "alpha_history_model": history_model,
            "selected_model": model, "fit_payload": payload, "fit_path": str(path)}


def run(config: dict) -> dict:
    """Run the configured multi-profile fit and report its output artifacts.

    Supported overrides use the original multi_fit.py setting names. Paths and
    model choices can therefore be passed from the GUI without editing that file.
    """
    m = _load()
    cancel_event = config.get("cancel_event")
    if cancel_event is not None:
        original_executor = m.ProcessPoolExecutor

        class CancellableProcessPoolExecutor(original_executor):
            """Terminate active fitting workers when the GUI Stop button is pressed."""
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self._gui_watch_stop = threading.Event()
                self._gui_watcher = threading.Thread(target=self._watch_cancel, daemon=True)
                self._gui_watcher.start()

            def _watch_cancel(self):
                while not self._gui_watch_stop.wait(.2):
                    if cancel_event.is_set():
                        for process in tuple((self._processes or {}).values()):
                            if process.is_alive():
                                process.terminate()
                        return

            def shutdown(self, *args, **kwargs):
                self._gui_watch_stop.set()
                return super().shutdown(*args, **kwargs)

        m.ProcessPoolExecutor = CancellableProcessPoolExecutor
    thermal = config.get("thermal_properties")
    geometry = config.get("geometry", {})
    mesh_override = config.get("mesh_override")
    if config.get("settings_json"):
        settings = json.loads(Path(config["settings_json"]).expanduser().read_text())
        config = {**settings, **config}
    for key, value in config.items():
        if key in ("settings_json", "output_dir", "base_script"):
            continue
        if hasattr(m, key.upper()):
            setattr(m, key.upper(), value)
    if "output_dir" in config:
        m.OUTPUT_DIR = Path(config["output_dir"]).expanduser().resolve()
    if "base_script" in config:
        m.BASE_SCRIPT = Path(config["base_script"]).expanduser().resolve()
    if thermal or geometry or mesh_override:
        original_load_base = m.load_base

        def load_configured_base(path):
            base = original_load_base(path)
            supplied_presets = config.get("FEM_MESH_PRESETS", config.get("fem_mesh_presets"))
            if supplied_presets:
                base.FEM_MESH_PRESETS.update(supplied_presets)
            configured_cal_mesh = config.get("FEM_MESH_CAL", config.get("fem_mesh_cal"))
            configured_validation_mesh = config.get(
                "FEM_MESH_VALIDATION", config.get("fem_mesh_validation"))
            if configured_cal_mesh:
                base.FEM_MESH_CAL = configured_cal_mesh
            if configured_validation_mesh:
                base.FEM_MESH_VALIDATION = configured_validation_mesh
            if thermal:
                base.K_THERMAL = float(thermal.get("k", base.K_THERMAL))
                base.RHO = float(thermal.get("rho", base.RHO))
                base.CP = float(thermal.get("cp", base.CP))
                base.EMISSIVITY = float(thermal.get("emissivity", base.EMISSIVITY))
                base.USE_TEMP_DEP_PROPERTIES = bool(thermal.get("use_temperature_dependent_properties", False))
                base.FEM_EXTRA_PARAMETERS.update({
                    "k_base": base.K_THERMAL, "rho_base": base.RHO, "cp_base": base.CP,
                    "k_equation": thermal.get("k_equation", "k_base"),
                    "rho_equation": thermal.get("rho_equation", "rho_base"),
                    "cp_equation": thermal.get("cp_equation", "cp_base"),
                    "use_temperature_dependent_properties": base.USE_TEMP_DEP_PROPERTIES,
                    "use_temperature_dependent_emissivity": bool(thermal.get("use_temperature_dependent_emissivity", False)),
                    "emissivity_base": base.EMISSIVITY,
                    "emissivity_equation": thermal.get("emissivity_equation", "emissivity_base"),
                })
            for key, attr in (("length", "PLATE_L"), ("width", "PLATE_W"),
                              ("height", "PLATE_H"), ("beam_radius", "BEAM_RADIUS")):
                if key in geometry:
                    setattr(base, attr, float(geometry[key]))
            if mesh_override:
                preset_name = "gui_converged"
                reference = getattr(base, "FEM_MESH_CAL", "default")
                preset = dict(base.FEM_MESH_PRESETS.get(reference,
                                                       base.FEM_MESH_PRESETS["default"]))
                keys = ("cells_across_beam", "fine_zone_radius_factor", "far_growth_ratio",
                        "z_first_layer_microns", "z_growth_ratio", "max_cells",
                        "use_graded_mesh", "use_adaptive_mesh")
                preset.update({key: mesh_override[key] for key in keys if key in mesh_override})
                base.FEM_MESH_PRESETS[preset_name] = preset
                base.FEM_MESH_CAL = preset_name
                base.FEM_MESH_VALIDATION = preset_name
                print("Using mesh-convergence selection for fit FEM runs:",
                      json.dumps(preset, sort_keys=True), flush=True)
            original_signature = base.mesh_signature
            signature_payload = {"geometry": {k: getattr(base, a) for k, a in
                (("length", "PLATE_L"), ("width", "PLATE_W"), ("height", "PLATE_H"), ("beam_radius", "BEAM_RADIUS"))},
                "material": {"k": base.K_THERMAL, "rho": base.RHO, "cp": base.CP,
                    "emissivity": base.EMISSIVITY, "temp_dependent": base.USE_TEMP_DEP_PROPERTIES}}
            base.mesh_signature = lambda preset: original_signature(preset) + json.dumps(signature_payload, sort_keys=True)
            return base

        m.load_base = load_configured_base
        if thermal:
            m.EPS_CAL = float(thermal.get("emissivity", m.EPS_CAL))
    stream = io.StringIO()
    try:
        with contextlib.redirect_stdout(stream):
            m.main()
    except Exception:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Absorptivity fitting stopped by user.")
        raise
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Absorptivity fitting stopped by user.")
    output = Path(m.OUTPUT_DIR)
    figures = sorted(str(p) for p in output.rglob("*.png"))
    tables = sorted(str(p) for p in output.rglob("*.csv"))
    settings = output / "run_settings.json"
    fit_candidates = sorted(output.glob("final_parameters_*.json"))
    fit_path = (output / "final" / "final_fit.json") if (output / "final" / "final_fit.json").is_file() else None
    if fit_path is None and fit_candidates:
        fit_path = fit_candidates[0]
    model = None
    alpha_function = None
    alpha_history_model = None
    fit_payload = None
    if fit_path:
        fit_payload = json.loads(fit_path.read_text())
        base = m.base
        alpha_function, alpha_history_model, model = _build_alpha_models(fit_payload, m, base)

    return {"output_dir": str(output), "log": stream.getvalue(), "figures": figures,
            "tables": tables, "settings": str(settings) if settings.exists() else None,
            "mesh_override": mesh_override,
            "selected_model": model,
            "functional_form": ("alpha(T, xi) = saturation(am0 + am1*theta + am2*theta^2 "
                "+ history_response(xi)*(dA + dA_T*theta) + smooth_phase_transition(T)"),
            "fit_payload": fit_payload,
            "alpha_function": alpha_function,
            "alpha_history_model": alpha_history_model}


def advance_alpha_history(sim, time_s: float, dt_s: float, model: dict):
    """Advance the fitted multi_fit history once per physical FEM step."""
    if not hasattr(sim, "_gui_alpha_committed_state"):
        sim._gui_alpha_committed_state = 0.0
        sim._gui_alpha_pending_state = 0.0
        sim._gui_alpha_pending_time = None
    T = float(sim.get_average_surface_temperature_in_laser_spot()["avg_temp"])
    previous_time = sim._gui_alpha_pending_time
    if previous_time is not None and float(time_s) > previous_time + 1e-12:
        sim._gui_alpha_committed_state = sim._gui_alpha_pending_state
    pending = model["advance"](sim._gui_alpha_committed_state, T, max(float(dt_s), 0.0))
    sim._gui_alpha_pending_state = float(pending)
    sim._gui_alpha_pending_time = float(time_s)
    sim.get_fitted_absorptivity = lambda temp_K, _t: float(
        model["alpha"](temp_K, sim._gui_alpha_pending_state))


def attach_alpha_history(sim, model: dict):
    """Attach the fitted T/history law to a full-domain laser solver instance."""
    original = sim.update_laser_source

    def update_with_history(time_s, dt_s):
        advance_alpha_history(sim, time_s, dt_s, model)
        return original(time_s, dt_s)

    sim.update_laser_source = update_with_history
