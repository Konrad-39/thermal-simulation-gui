"""Portable exports of GUI workflow results for downstream scripts."""
from __future__ import annotations

import csv
import dataclasses
import json
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np


def _jsonable(value):
    if dataclasses.is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name))
                for field in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if callable(value):
        return repr(value)
    return repr(value)


def _numeric_arrays(results):
    arrays = {}
    for key, value in results.items():
        if key in ("final_temperature_function", "mesh", "V", "parameters", "solver_stats"):
            continue
        try:
            arr = np.asarray(value)
        except (TypeError, ValueError):
            continue
        if arr.dtype.kind in "biufc" and arr.size:
            arrays[str(key)] = arr
    return arrays


def _write_simulation(name, bundle, output):
    sim = bundle.get("simulation")
    results = bundle.get("results", {})
    arrays = _numeric_arrays(results)
    if sim is not None:
        space = getattr(sim, "V", None)
        if space is not None:
            try:
                arrays["dof_coordinates_m"] = np.asarray(
                    space.tabulate_dof_coordinates(), dtype=float).reshape(-1, 3)
            except Exception:
                pass
    np.savez_compressed(output / f"{name}_arrays.npz", **arrays)
    times = arrays.get("times")
    if times is not None and times.ndim == 1:
        columns = {"time_s": times}
        for key, arr in arrays.items():
            if key == "times" or arr.ndim != 1 or len(arr) != len(times):
                continue
            columns[key] = arr
        if len(columns) > 1:
            with (output / f"{name}_timeseries.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(columns)
                writer.writerows(zip(*(columns[k] for k in columns)))
    (output / f"{name}_metadata.json").write_text(json.dumps({
        "parameters": _jsonable(results.get("parameters", getattr(sim, "parameters", {}))),
        "array_shapes": {k: list(v.shape) for k, v in arrays.items()},
        "array_file": f"{name}_arrays.npz",
    }, indent=2), encoding="utf-8")


def _write_ramp(payload, output):
    opt = (payload.get("optimization", payload)
           if isinstance(payload, dict) else payload)
    best = opt.best
    hist = best.hist
    columns = {"time_s": np.asarray(hist.t), "target_temperature_K": np.asarray(hist.T_bc),
               "incident_power_W": np.asarray(hist.P_inc),
               "hotspot_surface_temperature_K": np.asarray(hist.T[:, 0, -1])}
    for key, values in best.traces.items():
        vals = np.asarray(values)
        if vals.ndim == 1 and len(vals) == len(hist.t):
            columns[key] = vals
    with (output / "ramp_optimal_profile.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f); writer.writerow(columns)
        writer.writerows(zip(*(columns[k] for k in columns)))
    scan = opt.scan
    fields = ("ramp_rate", "hold_time", "total_time", "through_at_hold_end",
              "lateral_at_hold_end", "through_max_ramp", "lateral_max_ramp",
              "vertical_gradient_max_ramp", "radial_gradient_max_ramp",
              "peak_P_inc", "feasible", "violations")
    with (output / "ramp_optimizer_scan.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader()
        writer.writerows({key: ("; ".join(item.violations) if key == "violations"
                                else getattr(item, key)) for key in fields} for item in scan)
    replay = payload.get("replay_3d") if isinstance(payload, dict) else None
    if replay:
        for case, data in replay.items():
            if not isinstance(data, dict) or "times" not in data:
                continue
            cols = {"time_s": np.asarray(data["times"])}
            for key, value in data.items():
                if key == "times" or isinstance(value, dict):
                    continue
                arr = np.asarray(value)
                if arr.ndim == 1 and len(arr) == len(cols["time_s"]):
                    cols[key] = arr
            if len(cols) > 1:
                with (output / f"ramp_replay_{case}.csv").open("w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f); writer.writerow(cols)
                    writer.writerows(zip(*(cols[k] for k in cols)))
    (output / "ramp_optimizer_summary.json").write_text(json.dumps({
        "status": opt.status, "best": {key: _jsonable(getattr(best, key)) for key in fields},
        "violations": _jsonable(best.violations),
        "geometry": _jsonable(vars(opt.cfg)),
    }, indent=2), encoding="utf-8")


def export_workflow_data(kind: str, payload: dict, selected_directory: str | Path) -> Path:
    """Export a completed tab payload into a timestamped, self-describing folder."""
    root = Path(selected_directory).expanduser().resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = root / f"{kind}_data_{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    manifest = {"format": "thermal-simulation-gui-export-v1", "workflow": kind,
                "created_local": datetime.now().astimezone().isoformat()}

    if kind == "mesh":
        source = Path(payload.get("output_dir", ""))
        if source.is_dir():
            shutil.copytree(source, output / "mesh_run", dirs_exist_ok=True)
        manifest.update({"selected_mesh": _jsonable(payload.get("selected_mesh")),
                         "material_properties": _jsonable(payload.get("material_properties")),
                         "geometry": _jsonable(payload.get("geometry"))})
    elif kind == "fit":
        source = Path(payload.get("output_dir", ""))
        if source.is_dir():
            shutil.copytree(source, output / "fit_run", dirs_exist_ok=True)
        if payload.get("fit_payload"):
            (output / "selected_fit.json").write_text(
                json.dumps(_jsonable(payload["fit_payload"]), indent=2), encoding="utf-8")
        manifest.update({"selected_model": payload.get("selected_model"),
                         "functional_form": payload.get("functional_form")})
    elif kind == "validation":
        _write_simulation("validation", payload, output)
    elif kind == "power":
        if payload.get("comparison"):
            for name in ("full", "quarter"):
                _write_simulation(name, payload[name], output)
            trace = payload["comparison_trace"]
            np.savetxt(output / "full_quarter_comparison.csv", np.column_stack(
                (trace["times"], trace["full"], trace["quarter"], trace["difference"])),
                delimiter=",", header="time_s,full_spot_K,quarter_spot_K,quarter_minus_full_K", comments="")
            manifest["metrics"] = _jsonable(payload.get("metrics"))
        elif payload.get("simulation"):
            _write_simulation("power", payload, output)
        else:
            artifacts = payload.get("artifacts", payload)
            source = Path(artifacts.get("output_dir", ""))
            if source.is_dir():
                shutil.copytree(source, output / "power_run", dirs_exist_ok=True)
            manifest["solver_artifacts"] = _jsonable(artifacts)
    elif kind == "ramp":
        if payload.get("ramp_sweep"):
            manifest["targets_C"] = [float(run["target_temp_c"]) for run in payload["runs"]]
            manifest["full_3d_replays_enabled"] = bool(payload.get("replay_enabled"))
            for run in payload["runs"]:
                run_dir = output / f"target_{float(run['target_temp_c']):g}C"
                run_dir.mkdir()
                result = run["payload"]
                _write_ramp(result, run_dir)
                replay_dir = ((result.get("replay_3d") or {}).get("output_dir")
                              if isinstance(result, dict) else None)
                if replay_dir and Path(replay_dir).is_dir():
                    shutil.copytree(replay_dir, run_dir / "ramp_3d_replay", dirs_exist_ok=True)
        else:
            _write_ramp(payload, output)
            replay_dir = (payload.get("replay_3d") or {}).get("output_dir")
            if replay_dir and Path(replay_dir).is_dir():
                shutil.copytree(replay_dir, output / "ramp_3d_replay", dirs_exist_ok=True)
    else:
        raise ValueError(f"Unknown workflow stage: {kind}")

    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output
