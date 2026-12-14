"""Load saved alpha-fit and mesh-convergence calibration artifacts."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np


def load_mesh_calibration(path) -> dict:
    """Return selected mesh, geometry, and properties from a saved JSON file.

    Accepts the explicit ``mesh_calibration.json`` manifest written by the GUI
    and legacy local_mesh_convergence_summary.json files with their per-level
    result.npz and fem_stdout.log files alongside them.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Mesh calibration JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("selected_mesh"):
        return _normalize_manifest(data, path)
    if isinstance(data, dict) and data.get("mesh"):
        return _normalize_manifest(data, path)
    if isinstance(data, dict) and "settings" in data and "rows" in data:
        return _load_legacy_convergence(path, data)
    raise ValueError(
        "Unsupported mesh JSON. Choose a mesh_calibration.json manifest or "
        "a local_mesh_convergence_summary.json with its level result folders.")


def _normalize_manifest(data, path):
    mesh = data.get("selected_mesh", data.get("mesh"))
    geometry = data.get("geometry", {})
    properties = data.get("material_properties", data.get("properties", {}))
    if not isinstance(mesh, dict) or not isinstance(geometry, dict) or not isinstance(properties, dict):
        raise ValueError("Mesh calibration must contain object fields for selected_mesh, geometry, and material_properties")
    return {"selected_mesh": mesh, "geometry": _normalize_geometry(geometry),
            "material_properties": _normalize_properties(properties),
            "source": str(path)}


def _normalize_geometry(values):
    mapping = {"length": ("length", "length_m"), "width": ("width", "width_m"),
               "height": ("height", "thickness_m", "height_m"),
               "beam_radius": ("beam_radius", "beam_radius_m")}
    result = {}
    for target, keys in mapping.items():
        value = next((values[k] for k in keys if k in values), None)
        if value is not None:
            result[target] = float(value)
    return result


def _normalize_properties(values):
    keys = ("k", "k_base", "rho", "rho_base", "cp", "cp_base", "emissivity",
            "emissivity_base", "use_temperature_dependent_properties",
            "use_temperature_dependent_emissivity", "property_variation_type",
            "k_equation", "rho_equation", "cp_equation", "emissivity_equation",
            "property_equations", "convection_coeff", "T_ambient", "ambient_k")
    result = {key: values[key] for key in keys if key in values}
    if "T_ambient" in result:
        result.setdefault("ambient_k", result["T_ambient"])
    if "convection_coeff" in result:
        result.setdefault("convection_w_m2k", result["convection_coeff"])
    if "property_equations" in result:
        for key in ("k_equation", "rho_equation", "cp_equation"):
            result.setdefault(key, result["property_equations"].get(key))
    return result


def _read_legacy_parameters(level_dir):
    log_path = level_dir / "fem_stdout.log"
    if not log_path.is_file():
        return {}
    prefix = "DEBUG: Validating parameters: "
    for line in log_path.read_text(errors="replace").splitlines():
        if line.startswith(prefix):
            try:
                value = ast.literal_eval(line[len(prefix):])
                return value if isinstance(value, dict) else {}
            except (ValueError, SyntaxError):
                return {}
    return {}


def _read_level(level_dir):
    result_path = level_dir / "result.npz"
    if not result_path.is_file():
        return None
    with np.load(result_path, allow_pickle=True) as saved:
        def scalar(name, default=None):
            return saved[name].item() if name in saved else default
        return {
            "surface_max": np.asarray(saved["surface_max"], dtype=float),
            "surface_avg": np.asarray(saved["surface_avg"], dtype=float),
            "profiles": json.loads(str(scalar("profiles_json", "{}"))),
            "cells": int(scalar("cells", 0)),
            "cap_hit": bool(scalar("cap_hit", False)),
        }


def _legacy_selected_mesh(summary, folder, ambient):
    settings = summary["settings"]
    levels = settings.get("mesh_levels", [])
    rows = summary.get("rows", [])
    surface_abs_tol, surface_rel_tol = 2.0, 0.01
    depth_abs_tol, depth_rel_tol = 3.0, 0.02
    grad_rel_tol, grad_abs_tol = 0.03, 5.0
    for index, row in enumerate(rows):
        if index + 1 >= len(levels):
            break
        current = _read_level(folder / levels[index]["name"])
        finer = _read_level(folder / levels[index + 1]["name"])
        if current is None or finer is None or current["cap_hit"] or finer["cap_hit"]:
            continue
        surface_ok = True
        for key, profile_key in (("surface_max_max_delta_K", "surface_max"),
                                  ("surface_avg_max_delta_K", "surface_avg")):
            if key not in row:
                surface_ok = False
                break
            rise = max(float(np.max(finer[profile_key]) - ambient), 1.0)
            surface_ok &= float(row[key]) <= max(surface_abs_tol, surface_rel_tol * rise)
        depth_keys = [key for key in row if key.endswith("_depth_max_delta_K")]
        depth_ok = bool(depth_keys)
        for key in depth_keys:
            tag = key.split("_depth_")[0]
            profile = finer["profiles"].get(tag)
            if not profile or "temperature_K" not in profile:
                depth_ok = False
                break
            rise = max(float(np.max(profile["temperature_K"]) - ambient), 1.0)
            depth_ok &= float(row[key]) <= max(depth_abs_tol, depth_rel_tol * rise)
        grad_rel_keys = [key for key in row if key.endswith("_gradient_rel_l2")]
        grad_abs_keys = [key for key in row if key.endswith("_gradient_max_delta_K_per_mm")]
        grad_ok = bool(grad_rel_keys) and all(float(row[key]) <= grad_rel_tol for key in grad_rel_keys)
        grad_abs_ok = bool(grad_abs_keys) and all(
            float(row[key]) <= grad_abs_tol or
            float(row.get(key.replace("max_delta_K_per_mm", "rel_l2"), np.inf)) <= grad_rel_tol
            for key in grad_abs_keys)
        if surface_ok and depth_ok and grad_ok and grad_abs_ok:
            return {**levels[index], "cells": current["cells"]}
    return None


def _load_legacy_convergence(path, data):
    folder = path.parent
    settings = data["settings"]
    levels = settings.get("mesh_levels", [])
    if not levels:
        raise ValueError("Legacy mesh summary has no mesh-level settings")
    first_params = {}
    for level in levels:
        first_params = _read_legacy_parameters(folder / level["name"])
        if first_params:
            break
    if not first_params:
        raise ValueError("Could not recover geometry and material settings from the legacy level logs")
    ambient = float(first_params.get("T_ambient", 298.0))
    selected = _legacy_selected_mesh(data, folder, ambient)
    if selected is None:
        raise ValueError("The saved mesh report does not identify a level that passed convergence criteria")
    equations = settings.get("material", {}).get("property_equations", {})
    emissivity = settings.get("emissivity", {})
    properties = {
        "k": first_params.get("k", settings.get("material", {}).get("k", 21.9)),
        "k_base": first_params.get("k_base", first_params.get("k", 21.9)),
        "rho": first_params.get("rho", settings.get("material", {}).get("rho", 4506.0)),
        "rho_base": first_params.get("rho_base", first_params.get("rho", 4506.0)),
        "cp": first_params.get("cp", settings.get("material", {}).get("cp", 523.0)),
        "cp_base": first_params.get("cp_base", first_params.get("cp", 523.0)),
        "emissivity": emissivity.get("base", first_params.get("emissivity", 0.35)),
        "emissivity_base": emissivity.get("base", first_params.get("emissivity", 0.35)),
        "use_temperature_dependent_properties": settings.get("material", {}).get("temp_dependent_properties", False),
        "use_temperature_dependent_emissivity": emissivity.get("temperature_dependent", False),
        "property_variation_type": "custom_equation",
        "k_equation": equations.get("k_equation", first_params.get("k_equation", "k_base")),
        "rho_equation": equations.get("rho_equation", first_params.get("rho_equation", "rho_base")),
        "cp_equation": equations.get("cp_equation", first_params.get("cp_equation", "cp_base")),
        "emissivity_equation": emissivity.get("equation", first_params.get("emissivity_equation", "emissivity_base")),
        "convection_coeff": first_params.get("convection_coeff", 0.0),
        "convection_w_m2k": first_params.get("convection_coeff", 0.0),
        "T_ambient": ambient,
        "ambient_k": ambient,
    }
    geometry = {"length": first_params.get("length"), "width": first_params.get("width"),
                "height": first_params.get("height"), "beam_radius": first_params.get("beam_radius")}
    return {"selected_mesh": selected, "geometry": _normalize_geometry(geometry),
            "material_properties": _normalize_properties(properties), "source": str(path)}
