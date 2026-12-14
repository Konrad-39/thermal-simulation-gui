"""GUI-facing full-domain FEM laser simulation API."""
from __future__ import annotations

from pathlib import Path


def run(config: dict, progress_callback=None) -> dict:
    # Import lazily so non-FEniCS workflow tabs can still open.
    from thermal_simulation.simulation.laser_heating import LaserHeatingSimulation, FENICS_AVAILABLE
    if not FENICS_AVAILABLE:
        raise RuntimeError("FEniCS/dolfin is required for the full-domain laser solver.")
    sim = LaserHeatingSimulation()
    active_callback = config.get("active_simulation_callback")
    if active_callback:
        active_callback(sim)
    params = dict(config.get("parameters", {}))
    alpha_function = config.get("alpha_function")
    alpha_history_model = config.get("alpha_history_model")
    # The GUI's manual value is the explicit fallback unless a fit callable is
    # supplied. The legacy solver defaults to its oxidation law, so disable it.
    params["use_oxidation_absorptivity_model"] = False
    if alpha_function is not None:
        # The solver already routes each time step through this method. Use the
        # fitted GUI model there so its temperature dependence is evaluated live.
        sim.get_fitted_absorptivity = lambda temp_K, time_s: float(alpha_function(temp_K))
        params["use_oxidation_absorptivity_model"] = False
    if alpha_history_model is not None:
        from multi_fit_gui import attach_alpha_history
        attach_alpha_history(sim, alpha_history_model)
        params["use_oxidation_absorptivity_model"] = False
    power_file = config.get("power_file")
    if power_file:
        params.update(power_profile="from_file", power_file=str(Path(power_file).expanduser().resolve()))
    sim.set_parameters(params)
    cancel_event = config.get("cancel_event")
    def progress(value):
        if cancel_event is not None and cancel_event.is_set():
            sim.stop_requested = True
        if progress_callback:
            progress_callback(value)
    result = sim.run(progress_callback=progress)
    if cancel_event is not None and cancel_event.is_set():
        raise InterruptedError("Power simulation stopped by user.")
    return {"simulation": sim, "results": result, "parameters": sim.get_parameters()}
