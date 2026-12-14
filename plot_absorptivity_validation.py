#!/usr/bin/env python3
"""Rerun a fitted absorptivity model in 3D and plot spot gradients and temperature.

Run this script in the project's FEniCS environment. The selected files are
independent inputs, so it can be used with any compatible power and temperature
history, saved fit JSON, and FEM-parameter JSON.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd


def _column(frame: pd.DataFrame, name: str):
    try:
        index = int(name)
    except ValueError:
        if name not in frame.columns:
            raise ValueError(f"Column {name!r} not found. Available columns: {list(frame.columns)}")
        return frame[name]
    if index < 0 or index >= len(frame.columns):
        raise ValueError(f"Column index {index} is outside a {len(frame.columns)}-column file.")
    return frame.iloc[:, index]


def _read_history(path: Path, time_column: str, value_column: str,
                  has_header: bool) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path, header=0 if has_header else None)
    time = pd.to_numeric(_column(frame, time_column), errors="coerce").to_numpy(float)
    value = pd.to_numeric(_column(frame, value_column), errors="coerce").to_numpy(float)
    good = np.isfinite(time) & np.isfinite(value)
    time, value = time[good], value[good]
    order = np.argsort(time, kind="stable")
    time, value = time[order], value[order]
    if len(time) < 2 or np.any(np.diff(time) <= 0):
        raise ValueError(f"{path}: expected at least two rows with strictly increasing times.")
    return time, value


def _apparent_temperature(true_temperature: np.ndarray, settings: dict,
                          parameter_file: Path) -> np.ndarray:
    config = settings.get("pyrometer_forward_model", {})
    if config and not config.get("enabled", True):
        return true_temperature
    wavelength_um = float(config.get("wavelength_um", 2.0))
    assumed = float(config.get(
        "assumed_emissivity_setting",
        settings.get("assumed_emissivity_setting",
                     settings.get("actual_emissivity_constant", 0.35))))
    model = str(config.get("actual_emissivity_model", "CONSTANT")).upper()
    if model == "CONSTANT":
        actual = np.full_like(
            true_temperature,
            float(config.get("actual_emissivity_constant", assumed)))
    elif model == "FUNCTION":
        temp = true_temperature
        z = np.clip(-(temp - 1155.0) / 5.0, -700.0, 700.0)
        actual = (0.365 + 4.5e-5 * (temp - 300.0)
                  - 3.0e-5 * (temp - 1155.0) / (1.0 + np.exp(z)))
    elif model == "TABLE":
        table_name = config.get("emissivity_table")
        if not table_name:
            raise ValueError("Pyrometer emissivity model is TABLE but no table path is recorded.")
        table_path = Path(table_name).expanduser()
        if not table_path.is_absolute():
            table_path = parameter_file.parent / table_path
        table = pd.read_csv(table_path)
        if not {"T_K", "epsilon_lambda"}.issubset(table.columns):
            raise ValueError(f"{table_path}: expected T_K and epsilon_lambda columns.")
        actual = np.interp(
            true_temperature,
            table["T_K"].to_numpy(float),
            table["epsilon_lambda"].to_numpy(float))
    else:
        raise ValueError(f"Unsupported pyrometer emissivity model {model!r}.")

    if not (wavelength_um > 0 and 0 < assumed <= 1
            and np.all(np.isfinite(actual)) and np.all((actual > 0) & (actual <= 1))):
        raise ValueError("Invalid wavelength or emissivity in pyrometer settings.")
    c2 = 1.438776877e-2
    lam = wavelength_um * 1e-6
    exponent = c2 / (lam * true_temperature)
    ratio = actual / assumed
    apparent_exponent = np.log1p(
        np.expm1(np.clip(exponent, 1e-12, 700.0)) / ratio)
    return c2 / (lam * apparent_exponent)


class SpotGradientRecorder:
    """Record cellwise gradient statistics and mean spot-surface temperature."""

    def __init__(self, dolfin, sim, radius: float):
        self.df = dolfin
        self.sim = sim
        self.radius = radius
        self.times = []
        self.grad_max = []
        self.grad_mean = []
        self.grad_z_max = []
        self.grad_z_mean = []
        self.surface_true = []
        self._space = None
        self._mask = None

    def record(self, time_s: float):
        df = self.df
        sim = self.sim
        if self._space is None:
            self._space = df.FunctionSpace(sim.mesh, "DG", 0)
            points = self._space.tabulate_dof_coordinates().reshape(
                (-1, sim.mesh.geometry().dim()))
            x0 = float(sim.parameters.get("laser_x_position", sim.parameters["length"] / 2))
            y0 = float(sim.parameters.get("laser_y_position", sim.parameters["width"] / 2))
            self._mask = np.hypot(points[:, 0] - x0, points[:, 1] - y0) <= self.radius
            if not np.any(self._mask):
                raise RuntimeError(
                    "No DG0 cell centres fall inside the requested laser-spot ROI; "
                    "increase --gradient-radius or refine the mesh.")

        magnitude = df.project(
            df.sqrt(df.dot(df.grad(sim.u), df.grad(sim.u))), self._space)
        vertical = df.project(df.abs(df.grad(sim.u)[2]), self._space)
        mag_values = magnitude.vector().get_local()[self._mask] / 1000.0
        z_values = vertical.vector().get_local()[self._mask] / 1000.0
        if not np.all(np.isfinite(mag_values)) or not np.all(np.isfinite(z_values)):
            raise RuntimeError(f"Non-finite temperature gradient at t={time_s:g} s.")

        surface = sim.get_average_surface_temperature_in_laser_spot()
        self.times.append(float(time_s))
        self.grad_max.append(float(np.max(mag_values)))
        self.grad_mean.append(float(np.mean(mag_values)))
        self.grad_z_max.append(float(np.max(z_values)))
        self.grad_z_mean.append(float(np.mean(z_values)))
        self.surface_true.append(float(surface["avg_temp"]))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "time_s": self.times,
            "spot_max_gradient_magnitude_K_per_mm": self.grad_max,
            "spot_mean_gradient_magnitude_K_per_mm": self.grad_mean,
            "spot_max_vertical_gradient_K_per_mm": self.grad_z_max,
            "spot_mean_vertical_gradient_K_per_mm": self.grad_z_mean,
            "spot_surface_mean_true_K": self.surface_true,
        })


def _run_simulation(args, params: dict, power_file: Path, output_dir: Path):
    repo_dir = Path(__file__).resolve().parent
    if str(repo_dir) not in sys.path:
        sys.path.insert(0, str(repo_dir))
    from multi_fit_gui import attach_alpha_history, load_alpha_history_model
    from thermal_simulation.simulation.laser_heating import (
        FENICS_AVAILABLE, LaserHeatingSimulation)

    if not FENICS_AVAILABLE:
        raise RuntimeError("Legacy FEniCS (dolfin) is required to calculate 3D gradients.")
    fitted = load_alpha_history_model(args.fit_json)
    sim = LaserHeatingSimulation()
    sim.parameters.update(params)
    sim.parameters.update({
        "power_profile": "from_file",
        "power_file": str(power_file),
        "total_time": float(args.total_time or params.get("total_time", 0.0)),
        "use_adaptive_mesh": False,
        "use_absorptivity_dose_model": False,
        "use_fitted_absorptivity_model": False,
        "use_absorptivity_state_model": False,
        "use_absorptivity_phenomenological_model": False,
        "use_logistic_kinetic_absorptivity_model": False,
        "use_oxidation_absorptivity_model": False,
    })
    if sim.parameters["total_time"] <= 0:
        raise ValueError("Set --total-time or provide a positive total_time in the FEM parameters.")
    attach_alpha_history(sim, fitted["alpha_history_model"])

    import dolfin as df
    recorder = SpotGradientRecorder(df, sim, args.gradient_radius or
                                    float(sim.parameters["beam_radius"]))
    accepted_dt = {"value": None}
    original_initialize = sim._initialize_solver

    def initialize_and_capture(*a, **kw):
        result = original_initialize(*a, **kw)
        if sim.time_solver is None:
            raise RuntimeError("The simulation did not initialize its timestep solver.")
        original_update_dt = sim.time_solver.update_dt

        def capture_dt(dt, *ua, **uk):
            accepted_dt["value"] = float(dt)
            return original_update_dt(dt, *ua, **uk)

        sim.time_solver.update_dt = capture_dt
        return result

    sim._initialize_solver = initialize_and_capture
    original_solve = sim._solve_timestep_adaptive

    def solve_and_record(step, start_time, *a, **kw):
        success, error = original_solve(step, start_time, *a, **kw)
        if success:
            dt = accepted_dt["value"]
            if dt is None or not np.isfinite(dt) or dt <= 0:
                raise RuntimeError(f"Invalid accepted timestep at step {step}: {dt!r}")
            recorder.record(float(start_time) + dt)
        return success, error

    sim._solve_timestep_adaptive = solve_and_record
    results = sim.run()
    if not recorder.times:
        raise RuntimeError("No accepted FEM timesteps were recorded.")
    return results, recorder.to_frame(), fitted


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Rerun a selected fitted-absorptivity profile and export plots/CSV.")
    parser.add_argument("--power-file", type=Path, required=True,
                        help="Two-column time/power CSV; power is percent unless --power-unit watts.")
    parser.add_argument("--temperature-file", type=Path, required=True,
                        help="Experimental temperature CSV.")
    parser.add_argument("--fit-json", type=Path, required=True,
                        help="Saved fit JSON, normally final_fit.json.")
    parser.add_argument("--fem-parameters", type=Path, required=True,
                        help="Saved fem_parameters_used.json for the selected 3D setup.")
    parser.add_argument("--output-dir", type=Path, default=Path("absorptivity_validation_plot"))
    parser.add_argument("--power-time-column", default="0")
    parser.add_argument("--power-column", default="1")
    parser.add_argument("--power-has-header", action="store_true")
    parser.add_argument("--power-unit", choices=("percent", "watts"), default="percent")
    parser.add_argument("--temperature-time-column", default="time_s")
    parser.add_argument("--temperature-column", default="experiment_pyrometer_K")
    parser.add_argument("--temperature-has-no-header", action="store_true")
    parser.add_argument("--temperature-unit", choices=("K", "C"), default="K")
    parser.add_argument("--power-time-offset", type=float, default=0.0)
    parser.add_argument("--temperature-time-offset", type=float, default=0.0)
    parser.add_argument("--gradient-radius", type=float, default=None,
                        help="Laser-spot ROI radius in metres; defaults to beam_radius.")
    parser.add_argument("--total-time", type=float, default=None,
                        help="Simulation duration in seconds; defaults to FEM parameters.")
    parser.add_argument("--pyrometer-summary", type=Path, default=None,
                        help="Optional fem_validation_summary.json for the fitted pyrometer model.")
    return parser.parse_args()


def main():
    args = _parse_args()
    for path in (args.power_file, args.temperature_file, args.fit_json, args.fem_parameters):
        if not path.is_file():
            raise FileNotFoundError(path)
    params = json.loads(args.fem_parameters.read_text(encoding="utf-8"))
    power_t, power = _read_history(
        args.power_file, args.power_time_column, args.power_column,
        args.power_has_header)
    power_t = power_t + args.power_time_offset
    if np.any(power < 0):
        raise ValueError("Laser power history cannot contain negative values.")
    peak_power = float(params.get("peak_laser_power", 0.0))
    if args.power_unit == "watts":
        if peak_power <= 0:
            raise ValueError("FEM parameters must define positive peak_laser_power for watt input.")
        power = 100.0 * power / peak_power
    if np.max(power) > 100.0 + 1e-6:
        raise ValueError(
            "Power values exceed 100%; use --power-unit watts if the CSV contains watts.")

    temp_t, measured = _read_history(
        args.temperature_file, args.temperature_time_column,
        args.temperature_column, not args.temperature_has_no_header)
    temp_t = temp_t + args.temperature_time_offset
    if args.temperature_unit == "C":
        measured = measured + 273.15
    if np.any(measured <= 0):
        raise ValueError("Experimental temperatures must be positive after unit conversion.")

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    normalized_power = output_dir / "power_profile_percent.csv"
    pd.DataFrame({"time_s": power_t, "power_percent": power}).to_csv(
        normalized_power, index=False, header=False)
    args.fit_json = args.fit_json.expanduser().resolve()
    args.fem_parameters = args.fem_parameters.expanduser().resolve()
    args.power_file = normalized_power
    if args.total_time is None and not float(params.get("total_time", 0.0)) > 0:
        args.total_time = float(max(power_t[-1], temp_t[-1]))

    results, gradient, fitted = _run_simulation(
        args, params, normalized_power, output_dir)
    gradient_path = output_dir / "laser_spot_gradients.csv"
    gradient.to_csv(gradient_path, index=False)

    summary_path = args.pyrometer_summary
    if summary_path is None:
        candidate = args.fem_parameters.with_name("fem_validation_summary.json")
        summary_path = candidate if candidate.is_file() else None
    pyrometer_settings = {}
    if summary_path is not None:
        pyrometer_settings = json.loads(summary_path.read_text(encoding="utf-8"))
    predicted_true = gradient["spot_surface_mean_true_K"].to_numpy(float)
    predicted = _apparent_temperature(
        predicted_true, pyrometer_settings, args.fem_parameters)
    prediction = pd.DataFrame({
        "time_s": gradient["time_s"],
        "spot_surface_mean_true_K": predicted_true,
        "predicted_pyrometer_K": predicted,
    })
    prediction_path = output_dir / "temperature_comparison.csv"
    prediction.to_csv(prediction_path, index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(gradient["time_s"],
                 gradient["spot_max_gradient_magnitude_K_per_mm"],
                 label="Maximum $|\\nabla T|$ in spot")
    axes[0].plot(gradient["time_s"],
                 gradient["spot_mean_gradient_magnitude_K_per_mm"],
                 label="Mean $|\\nabla T|$ in spot")
    axes[0].plot(gradient["time_s"],
                 gradient["spot_max_vertical_gradient_K_per_mm"],
                 linestyle="--", label="Maximum $|\\partial T/\\partial z|$")
    axes[0].set_ylabel("Temperature gradient (K/mm)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.25)

    axes[1].plot(gradient["time_s"], predicted - 273.15,
                 label="3D prediction (pyrometer-equivalent)")
    axes[1].plot(temp_t, measured - 273.15, ".", ms=3, label="Experiment")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("Temperature ($^\\circ$C)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.25)
    fig.suptitle(f"Fitted absorptivity validation: {fitted['selected_model']}")
    fig.tight_layout()
    plot_path = output_dir / "laser_spot_gradient_and_temperature.png"
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)

    metadata = {
        "power_file": str(args.power_file),
        "temperature_file": str(args.temperature_file),
        "fit_json": str(args.fit_json),
        "fem_parameters": str(args.fem_parameters),
        "selected_model": fitted["selected_model"],
        "gradient_roi_radius_m": float(args.gradient_radius or params["beam_radius"]),
        "gradient_definition": "DG0 projected gradient over cell centres inside circular laser-spot ROI",
        "plot": str(plot_path),
        "gradient_csv": str(gradient_path),
        "temperature_csv": str(prediction_path),
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Plot: {plot_path}")
    print(f"Gradients: {gradient_path}")
    print(f"Temperature comparison: {prediction_path}")


if __name__ == "__main__":
    main()
