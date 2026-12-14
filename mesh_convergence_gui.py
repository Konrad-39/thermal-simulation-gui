"""GUI-facing entry point for the established mesh convergence workflow.

The research/CLI implementation remains in mesh_convergence.py.  This adapter
loads it as a module, applies an explicit run configuration, and returns the
artifacts needed by the GUI.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load():
    import matplotlib
    use_backend = matplotlib.use
    matplotlib.use = lambda *args, **kwargs: None
    spec = importlib.util.spec_from_file_location("_mesh_convergence_gui_model", HERE / "mesh_convergence_gui_model.py")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    finally:
        matplotlib.use = use_backend
    return module


def run(config: dict, progress_callback=None) -> dict:
    """Run convergence with overrides; return summary, selected mesh, logs, plots."""
    m = _load()
    m.PROGRESS_CALLBACK = progress_callback
    m.CANCEL_CHECK = config.get("cancel_check")
    m.ACTIVE_SIMULATION_CALLBACK = config.get("active_simulation_callback")
    out = Path(config.get("output_dir", HERE / "mesh_convergence_gui_results")).expanduser().resolve()
    m.OUT = out
    scalar_map = {
        "power_file": "POWER_FILE", "total_time_s": "T_END_S", "constant_power_w": "CONSTANT_POWER_W",
        "peak_power_w": "PEAK_POWER_W", "absorptivity": "ALPHA", "length_m": "LENGTH_M",
        "width_m": "WIDTH_M", "thickness_m": "THICKNESS_M", "rho": "RHO", "cp": "CP",
        "k": "K", "ambient_k": "AMBIENT_K", "beam_radius_m": "BEAM_RADIUS_M",
        "emissivity": "EMISSIVITY", "dt_s": "DT_S", "output_interval_s": "OUTPUT_INTERVAL_S",
    }
    for key, attr in scalar_map.items():
        if key in config:
            setattr(m, attr, config[key])
    for key, value in config.get("property_equations", {}).items():
        m.PROPERTY_EQUATIONS[key] = value
    if "use_temp_dependent_emissivity" in config:
        m.USE_TEMP_DEP_EMISSIVITY = bool(config["use_temp_dependent_emissivity"])
    if "emissivity_equation" in config:
        m.EMISSIVITY_EQUATION = config["emissivity_equation"]
    if "mesh_levels" in config:
        m.MESH_LEVELS = config["mesh_levels"]
    if "temp_dependent_properties" in config:
        m.TEMP_DEP_PROPERTIES = config["temp_dependent_properties"]

    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        m.main()
    import json
    summary = json.loads((out / "local_mesh_convergence_summary.json").read_text())
    log = stream.getvalue()
    # Recover the selected level from the CLI's explicit production-mesh line.
    selected = None
    import re
    match = re.search(r"Candidate production mesh: ([^\s(]+) \(([\d,]+) cells\)", log)
    if match:
        level = match.group(1)
        selected = next((x for x in m.MESH_LEVELS if x["name"] == level), None)
        if selected:
            selected = {**selected, "cells": int(match.group(2).replace(",", ""))}
    material_properties = {"k": config.get("k", m.K), "k_base": config.get("k", m.K),
                "rho": config.get("rho", m.RHO), "rho_base": config.get("rho", m.RHO),
                "cp": config.get("cp", m.CP), "cp_base": config.get("cp", m.CP),
                "emissivity": config.get("emissivity", m.EMISSIVITY),
                "emissivity_base": config.get("emissivity", m.EMISSIVITY),
                "property_variation_type": "custom_equation",
                "use_temperature_dependent_properties": config.get("temp_dependent_properties", m.TEMP_DEP_PROPERTIES),
                "k_equation": m.PROPERTY_EQUATIONS["k_equation"],
                "rho_equation": m.PROPERTY_EQUATIONS["rho_equation"],
                "cp_equation": m.PROPERTY_EQUATIONS["cp_equation"],
                "property_equations": dict(m.PROPERTY_EQUATIONS),
                "use_temperature_dependent_emissivity": config.get("use_temp_dependent_emissivity", m.USE_TEMP_DEP_EMISSIVITY),
                "emissivity_equation": config.get("emissivity_equation", m.EMISSIVITY_EQUATION),
                "convection_coeff": config.get("convection_w_m2k", m.CONVECTION_W_M2K),
                "T_ambient": config.get("ambient_k", m.AMBIENT_K)}
    geometry = {"length": config.get("length_m", m.LENGTH_M),
                "width": config.get("width_m", m.WIDTH_M),
                "height": config.get("thickness_m", m.THICKNESS_M),
                "beam_radius": config.get("beam_radius_m", m.BEAM_RADIUS_M)}
    manifest_path = None
    if selected:
        manifest_path = out / "mesh_calibration.json"
        manifest_path.write_text(json.dumps({
            "format": "thermal-simulation-mesh-calibration-v1",
            "selected_mesh": selected,
            "geometry": geometry,
            "material_properties": material_properties,
            "source_summary": str(out / "local_mesh_convergence_summary.json"),
        }, indent=2, default=str), encoding="utf-8")
    return {"summary": summary, "selected_mesh": selected, "log": log,
            "material_properties": material_properties, "geometry": geometry,
            "calibration_file": str(manifest_path) if manifest_path else None,
            "output_dir": str(out), "figures": sorted(str(p) for p in out.glob("*.png"))}
