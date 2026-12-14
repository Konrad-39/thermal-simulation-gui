"""New staged workflow GUI. The former GUI is kept in legacy_gui/.

Launch with:  python thermal_simulation/gui_app_new.py
The main.py launcher can be changed to import ThermalWorkflowGUI from this file.
"""
from __future__ import annotations

import json
import threading
import time
import traceback
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import mesh_convergence_gui
import multi_fit_gui
import laser_heating_gui
import quarter_sim_laser_heating_gui
import ramp_optimizer_gui
from calibration_io import load_mesh_calibration
from workflow_data_export import export_workflow_data


class ThermalWorkflowGUI:
    """Five-step workflow with carried mesh and fitted-absorptivity state."""

    def __init__(self, root):
        self.root = root
        root.title("Thermal Simulation Workflow")
        root.geometry("1500x980")
        self.state = {"mesh": None, "alpha_function": None, "alpha_model": None,
                      "alpha_history_model": None}
        self.state_labels = []
        self.running = False
        self.current_kind = None
        self.current_payload = None
        self.payloads = {}
        self.active_simulation = None
        self.cancel_event = threading.Event()
        self.stop_buttons = {}
        self.run_started_at = None
        self.vars = {}
        self.notebook = ttk.Notebook(root)
        self.notebook.pack(fill="both", expand=True, padx=8, pady=8)
        self._build_validation()
        self._build_mesh()
        self._build_fit()
        self._build_power()
        self._build_ramp()
        for tab in (self.validation, self.mesh, self.fit, self.power, self.ramp):
            ttk.Button(tab["controls"], text="Clear plots", command=lambda target=tab: self._clear_tab(target)).grid(
                row=0, column=5, padx=5, pady=3, sticky="ew")
        for kind, tab in (("validation", self.validation), ("mesh", self.mesh), ("fit", self.fit),
                          ("power", self.power), ("ramp", self.ramp)):
            button = ttk.Button(tab["controls"], text="Stop", command=self._request_stop, state="disabled")
            button.grid(row=0, column=6, padx=5, pady=3, sticky="ew")
            self.stop_buttons[kind] = button
            export_button = ttk.Button(tab["controls"], text="Export data…",
                                       command=lambda stage=kind: self._export_data(stage), state="disabled")
            export_button.grid(row=0, column=7, padx=5, pady=3, sticky="ew")
            tab["export_button"] = export_button
        self._build_status(root)

    def _new_tab(self, title):
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text=title)
        controls = ttk.LabelFrame(frame, text="Inputs")
        controls.pack(fill="x", padx=6, pady=6)
        plot_frame = ttk.Frame(frame)
        plot_frame.pack(fill="both", expand=True, padx=6, pady=4)
        summary = ttk.Label(frame, text="Ready", anchor="w", justify="left")
        summary.pack(fill="x", padx=10, pady=(0, 5))
        fig = plt.Figure(figsize=(13, 7.3), dpi=90)
        canvas = FigureCanvasTkAgg(fig, master=plot_frame)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        tab = {"frame": frame, "controls": controls, "figure": fig, "canvas": canvas,
               "summary": summary, "axes": []}
        self._clear_tab(tab)
        return tab

    @staticmethod
    def _clear_tab(tab):
        # Rebuilding the figure removes colorbar axes as well as plot axes.
        fig = tab["figure"]
        fig.clear()
        tab["axes"] = [fig.add_subplot(2, 3, i + 1) for i in range(6)]
        for ax in tab["axes"]:
            ax.set_title("Run this step to display results")
            ax.grid(alpha=.2)
        if "summary" in tab:
            tab["summary"].config(text="Ready")
        tab["canvas"].draw_idle()

    def _entry(self, tab, key, label, value, row, width=16, column=0):
        ttk.Label(tab["controls"], text=label).grid(row=row, column=column, sticky="w", padx=4, pady=3)
        var = tk.StringVar(value=str(value))
        ttk.Entry(tab["controls"], textvariable=var, width=width).grid(row=row, column=column + 1, sticky="w", padx=4, pady=3)
        self.vars[key] = var
        return var

    def _check(self, tab, key, label, value, row, column=2):
        var = tk.BooleanVar(value=value)
        ttk.Checkbutton(tab["controls"], text=label, variable=var).grid(row=row, column=column, sticky="w", padx=6)
        self.vars[key] = var
        return var

    def _button(self, tab, label, callback, row=0, column=4):
        ttk.Button(tab["controls"], text=label, command=callback).grid(row=row, column=column, padx=5, pady=3, sticky="ew")

    def _build_validation(self):
        self.validation = self._new_tab("1. Solver validation")
        t = self.validation
        self.validation_cases = {
            "Steady linear (1D)": "steady_linear",
            "Transient slab cooling (1D)": "transient_slab",
            "Step change surface temperature (1D)": "step_change",
            "Periodic surface temperature (1D)": "periodic_bc",
            "Steady rectangular plate (2D)": "steady_2d_rect",
            "Transient point source (2D)": "point_source_2d",
        }
        self.validation_case_var = tk.StringVar(value="Steady linear (1D)")
        self.vars["val_case"] = self.validation_case_var
        ttk.Label(t["controls"], text="Analytical case").grid(row=0, column=0, sticky="w", padx=4, pady=3)
        ttk.Combobox(t["controls"], textvariable=self.validation_case_var,
                     values=tuple(self.validation_cases), state="readonly", width=30).grid(
                         row=0, column=1, sticky="w", padx=4, pady=3)
        self._entry(t, "val_k", "k [W/m K]", 45.0, 1)
        self._entry(t, "val_rho", "rho [kg/m³]", 7850.0, 2)
        self._entry(t, "val_cp", "cp [J/kg K]", 460.0, 3)
        self._entry(t, "val_mesh", "Mesh resolution", 200, 4)
        self._entry(t, "val_time", "Total time [s]", 10.0, 5)
        self._button(t, "Run validation", lambda: self._run("validation", self._run_validation), row=0)

    def _build_mesh(self):
        self.mesh = self._new_tab("2. Mesh convergence")
        t = self.mesh
        defaults = [("length_m", "Length [m]", .0508), ("width_m", "Width [m]", .0508),
                    ("thickness_m", "Thickness [m]", .001),
                    ("beam_radius_m", "Beam radius [m]", .001), ("total_time_s", "Duration [s]", 10.0),
                    ("constant_power_w", "Constant power [W]", 150.0), ("dt_s", "Time step [s]", .05)]
        for row, (key, label, value) in enumerate(defaults):
            self._entry(t, "mesh_" + key, label, value, row // 2, 14, column=(row % 2) * 2)
        self._entry(t, "mesh_power_file", "Optional power CSV", "", 4, 34)
        self._button(t, "Browse…", lambda: self._browse("mesh_power_file"), row=4, column=3)
        self._entry(t, "mesh_levels_file", "Optional mesh-levels JSON", "", 5, 48)
        self._button(t, "Browse…", lambda: self._browse("mesh_levels_file", "JSON files", "*.json"), row=5, column=3)
        self._button(t, "Run convergence", lambda: self._run("mesh", self._run_mesh), row=4, column=4)
        self._add_property_controls(t, "mesh", row=6, temp_props_default=True)
        ttk.Label(t["controls"], text="Mesh levels JSON (optional; inline definitions override the JSON file; blank uses built-in levels)").grid(
            row=12, column=0, columnspan=6, sticky="w", padx=4, pady=(8, 2))
        self.mesh_levels_json = tk.Text(t["controls"], height=4, width=110, wrap="none")
        self.mesh_levels_json.grid(row=13, column=0, columnspan=6, sticky="ew", padx=4, pady=(0, 5))

    def _build_fit(self):
        self.fit = self._new_tab("3. Fit absorptivity")
        t = self.fit
        self._entry(t, "fit_settings", "Fit settings JSON (experiments / paths)", "", 0, 64)
        self._button(t, "Browse…", lambda: self._browse("fit_settings", "JSON files", "*.json"), row=0, column=3)
        self._entry(t, "fit_output", "Output directory", str(PROJECT_ROOT / "gui_fit_results"), 1, 56)
        self._button(t, "Run fit", lambda: self._run("fit", self._run_fit), row=0, column=4)
        self._check(t, "fit_use_converged_mesh", "Use converged mesh (overrides mesh settings in fit JSON)", True, 2,
                    column=0)
        ttk.Label(t["controls"], text="The fit settings JSON still supplies experiments, paths, MODE, and fit options.").grid(
            row=3, column=0, columnspan=5, sticky="w", padx=4, pady=3)

    def _build_power(self):
        self.power = self._new_tab("4. Power simulation")
        t = self.power
        mode = tk.StringVar(value="quarter")
        self.vars["power_mode"] = mode
        ttk.Label(t["controls"], text="Solver").grid(row=0, column=0, sticky="w", padx=4)
        ttk.Combobox(t["controls"], textvariable=mode,
                     values=("full", "quarter", "compare full/quarter"),
                     state="readonly", width=22).grid(row=0, column=1, sticky="w")
        self._entry(t, "power_file", "Power profile CSV", "", 1, 48)
        self._button(t, "Browse…", lambda: self._browse("power_file"), row=1, column=3)
        self._entry(t, "power_time", "Total time [s]", 60.0, 2)
        self._entry(t, "power_abs", "Manual absorptivity", .4, 3)
        self._check(t, "power_use_mesh", "Use mesh from this session (when no JSON is selected)", True, 2)
        self._check(t, "power_use_alpha", "Use fitted absorptivity", True, 3)
        self._entry(t, "power_cells", "Manual cells across beam", 16, 4)
        self._entry(t, "power_zfirst", "Manual first z layer [µm]", 10.0, 5)
        self._entry(t, "power_max_cells", "Manual max cells", 200000, 6)
        self._entry(t, "power_fine_factor", "Manual fine-zone factor", 2.0, 7)
        self._entry(t, "power_far_growth", "Manual far growth ratio", 1.3, 8)
        self._entry(t, "power_z_growth", "Manual z growth ratio", 1.25, 9)
        self._check(t, "power_use_mesh_properties", "Use mesh-run properties", True, 4)
        self._button(t, "Run power simulation", lambda: self._run("power", self._run_power), row=0)
        self._add_property_controls(t, "power", row=10, temp_props_default=True)
        self._entry(t, "power_alpha_json", "Saved alpha fit JSON", "", 16, 48)
        self._button(t, "Browse…", lambda: self._browse("power_alpha_json", "JSON files", "*.json"), row=16, column=3)
        self._entry(t, "power_mesh_json", "Saved mesh calibration JSON", "", 17, 48)
        self._button(t, "Browse…", lambda: self._browse("power_mesh_json", "JSON files", "*.json"), row=17, column=3)
        self._state_label(t, 19)

    def _build_ramp(self):
        self.ramp = self._new_tab("5. Ramp optimizer")
        t = self.ramp
        fields = [("ramp_target", "Target temperature(s) [°C]", "627"), ("ramp_material", "Material", "Ti (CP grade 2)"),
                  ("ramp_abs", "Manual absorptivity", .4), ("ramp_max_power", "Max laser power [W]", 300),
                  ("ramp_dt", "Time step [s]", .05), ("ramp_nr", "Beam-radius cells (0 auto)", 0),
                  ("ramp_nz", "Depth cells", 20), ("ramp_through_limit", "Through ΔT limit [K]", 18),
                  ("ramp_lateral_limit", "Lateral ΔT limit [K]", 18),
                  ("ramp_vertical_grad", "Vertical gradient limit [K/mm] (optional)", ""),
                  ("ramp_radial_grad", "Radial gradient limit [K/mm] (optional)", ""),
                  ("ramp_dwell", "Required dwell [s]", 5),
                  ("ramp_max_hold", "Maximum hold [s]", 120),
                  ("ramp_use_alpha", "Use fitted alpha", None),
                  ("ramp_enforce_limits", "Enforce limits during ramp", None)]
        for row, (key, label, value) in enumerate(fields):
            if key in ("ramp_use_alpha", "ramp_enforce_limits"):
                self._check(t, key, label, True, row)
            else:
                self._entry(t, key, label, value, row, 24 if key == "ramp_material" else 14)
        self._entry(t, "ramp_scan", "Rate scan points", 16, row=0, width=6, column=2)
        self._entry(t, "ramp_roi_diameter_mm", "Gradient ROI dia [mm]", 1.5,
                    row=1, width=8, column=2)
        self._entry(t, "ramp_power_pct", "Power cap [% of max]", 25, row=2, width=8, column=2)
        self._entry(t, "ramp_length_mm", "Length override [mm]", "",
                    row=4, width=8, column=2)
        self._entry(t, "ramp_width_mm", "Width override [mm]", "",
                    row=5, width=8, column=2)
        self._entry(t, "ramp_thickness_mm", "Thickness override [mm]", 0.5,
                    row=6, width=8, column=2)
        ttk.Label(t["controls"], text="Blank length/width use mesh geometry or optimizer defaults.").grid(
            row=7, column=2, columnspan=2, sticky="w", padx=4, pady=2)
        ttk.Label(t["controls"], text="Thickness always overrides carried/saved mesh geometry.").grid(
            row=8, column=2, columnspan=2, sticky="w", padx=4, pady=2)
        objective_var = tk.StringVar(value="Minimum total time")
        self.vars["ramp_objective"] = objective_var
        ttk.Label(t["controls"], text="Search objective").grid(row=3, column=2, sticky="w", padx=4, pady=3)
        ttk.Combobox(t["controls"], textvariable=objective_var,
                     values=("Minimum total time", "Maximum feasible ramp rate"),
                     state="readonly", width=27).grid(row=3, column=3, sticky="w", padx=4, pady=3)
        self._button(t, "Optimize ramp", lambda: self._run("ramp", self._run_ramp), row=0)
        ttk.Label(t["controls"], text="Enter one temperature or a comma-separated list, e.g. 500, 600, 700.").grid(
            row=15, column=0, columnspan=5, sticky="w", padx=4, pady=2)
        self._check(t, "ramp_replay_3d", "Run two full 3D replays per target (slow)", False, 16)
        self._check(t, "ramp_use_mesh_properties", "Use mesh-run properties", True, 17)
        self._check(t, "ramp_check_stress", "Include optional stress constraint", False, 18)
        self._add_property_controls(t, "ramp", row=19, temp_props_default=True)
        self._check(t, "ramp_use_mesh", "Use mesh from this session (when no JSON is selected)", True, 25)
        self._entry(t, "ramp_mesh_json", "Saved mesh calibration JSON", "", 26, 48)
        self._button(t, "Browse…", lambda: self._browse("ramp_mesh_json", "JSON files", "*.json"), row=26, column=3)
        self._entry(t, "ramp_alpha_json", "Saved alpha fit JSON", "", 27, 48)
        self._button(t, "Browse…", lambda: self._browse("ramp_alpha_json", "JSON files", "*.json"), row=27, column=3)
        self._state_label(t, 29)

    def _add_property_controls(self, tab, prefix, row, temp_props_default):
        """Expose the same T-dependent equations as the original material GUI."""
        ttk.Label(tab["controls"], text="Material properties").grid(row=row, column=0, sticky="w", padx=4, pady=(8, 2))
        self._check(tab, prefix + "_use_temp_props", "Enable k(T), ρ(T), Cp(T)", temp_props_default, row, column=2)
        self._check(tab, prefix + "_use_temp_eps", "Enable ε(T)", False, row, column=4)
        base_fields = [("k", "k base [W/m K]", 21.9), ("rho", "rho base [kg/m³]", 4506.0),
                       ("cp", "cp base [J/kg K]", 523.0), ("emissivity", "Emissivity base", .35)]
        for offset, (key, label, default) in enumerate(base_fields, 1):
            self._entry(tab, prefix + "_" + key, label, default, row + offset, 15)
        equations = [("k_equation", "k(T)",
                      "k_base - 0.001*(T-298) + (1.8 + 0.0065*(T-1160))/(1+exp(-(T-1160)/12))"),
                     ("rho_equation", "ρ(T)", "rho_base * (1 - 1.2e-5 * (T - 298))"),
                     ("cp_equation", "Cp(T)", "cp_base + 0.15*(T-298)"),
                     ("emissivity_equation", "ε(T)", "min(0.85, emissivity_base + 0.35 * (1 - exp(-(T - 500)/400)))")]
        for offset, (key, label, default) in enumerate(equations, 1):
            self._entry(tab, prefix + "_" + key, label, default, row + offset, 72, column=2)

    def _collect_properties(self, prefix):
        k = self._read(prefix + "_k")
        rho = self._read(prefix + "_rho")
        cp = self._read(prefix + "_cp")
        return {
            "k": k, "k_base": k, "rho": rho, "rho_base": rho,
            "cp": cp, "cp_base": cp, "emissivity": self._read(prefix + "_emissivity"),
            "emissivity_base": self._read(prefix + "_emissivity"),
            "use_temperature_dependent_properties": bool(self._value(prefix + "_use_temp_props")),
            "property_variation_type": "custom_equation",
            "k_equation": self._value(prefix + "_k_equation").strip(),
            "rho_equation": self._value(prefix + "_rho_equation").strip(),
            "cp_equation": self._value(prefix + "_cp_equation").strip(),
            "use_temperature_dependent_emissivity": bool(self._value(prefix + "_use_temp_eps")),
            "emissivity_equation": self._value(prefix + "_emissivity_equation").strip(),
        }

    def _state_label(self, tab, row):
        label = ttk.Label(tab["controls"], text="Carried state: mesh manual; absorptivity manual")
        label.grid(row=row, column=0, columnspan=5, sticky="w", padx=4, pady=4)
        self.state_labels.append(label)

    def _refresh_state(self):
        mesh = self.state.get("mesh")
        alpha = self.state.get("alpha_model")
        state_text = f"Carried state: mesh {mesh.get('name')} ({mesh.get('cells'):,} cells)" if mesh else "Carried state: mesh manual"
        state_text += f"; absorptivity {alpha}" if alpha else "; absorptivity manual"
        for label in getattr(self, "state_labels", []):
            label.config(text=state_text)

    def _browse(self, key, label="CSV files", pattern="*.csv"):
        chosen = filedialog.askopenfilename(filetypes=[(label, pattern), ("All files", "*.*")])
        if chosen:
            self.vars[key].set(chosen)

    def _read(self, key, cast=float, default=None):
        raw = str(self.run_values[key]).strip()
        if raw == "" and default is not None:
            return default
        return cast(raw)

    def _value(self, key):
        return self.run_values[key]

    def _run(self, kind, function):
        if self.running:
            return
        self.run_values = {key: var.get() for key, var in self.vars.items()}
        if kind == "mesh":
            self.run_values["mesh_levels_json"] = self.mesh_levels_json.get("1.0", "end-1c").strip()
        if kind == "mesh":
            self.state.update(mesh=None, properties=None, geometry=None)
            self._refresh_state()
        elif kind == "fit":
            self.state.update(alpha_function=None, alpha_model=None, alpha_history_model=None)
            self._refresh_state()
        self.running = True
        self.current_kind = kind
        self.cancel_event = threading.Event()
        self.active_simulation = None
        self.run_started_at = time.monotonic()
        for button in self.stop_buttons.values():
            button.configure(state="disabled")
        self.stop_buttons[kind].configure(state="normal")
        self.elapsed_text.set("Elapsed: 00:00:00")
        self.root.after(250, self._update_elapsed)
        self.status.set(f"Running {kind}…")
        if kind == "mesh":
            self.progress.stop()
            self.progress.configure(mode="determinate", maximum=100, value=0)
        else:
            self.progress.configure(mode="indeterminate")
            self.progress.start(12)
        threading.Thread(target=self._worker, args=(kind, function), daemon=True).start()

    def _worker(self, kind, function):
        try:
            payload = function()
            if self.cancel_event.is_set():
                self.root.after(0, lambda: self._cancelled(kind))
            else:
                self.root.after(0, lambda: self._success(kind, payload))
        except (InterruptedError,):
            self.root.after(0, lambda: self._cancelled(kind))
        except Exception as exc:
            details = traceback.format_exc()
            message = f"{exc}\n\n{details}"
            self.root.after(0, lambda d=message: self._failure(kind, d))

    def _success(self, kind, payload):
        self.elapsed_text.set(f"Elapsed: {self._elapsed_string()}")
        self.running = False
        self.active_simulation = None
        self._disable_stop_buttons()
        self.progress.stop()
        self.progress.configure(mode="indeterminate", value=0)
        self.status.set(f"{kind.title()} complete")
        self.current_payload = payload
        self.payloads[kind] = payload
        {"validation": self.validation, "mesh": self.mesh, "fit": self.fit,
         "power": self.power, "ramp": self.ramp}[kind]["export_button"].configure(state="normal")
        if kind == "mesh":
            if payload.get("selected_mesh"):
                self.state["mesh"] = payload["selected_mesh"]
            self.state["properties"] = payload.get("material_properties")
            self.state["geometry"] = payload.get("geometry")
        elif kind == "fit" and payload.get("alpha_function"):
            self.state["alpha_function"] = payload["alpha_function"]
            self.state["alpha_model"] = payload.get("selected_model")
            self.state["alpha_history_model"] = payload.get("alpha_history_model")
        self._refresh_state()
        tab = {"validation": self.validation, "mesh": self.mesh, "fit": self.fit,
               "power": self.power, "ramp": self.ramp}[kind]
        if kind == "mesh":
            selected = payload.get("selected_mesh")
            tab["summary"].config(text=(f"Selected converged mesh: {selected['name']} — {selected['cells']:,} cells; "
                f"{json.dumps({k: v for k, v in selected.items() if k not in ('name', 'cells')}, sort_keys=True)}; "
                f"saved calibration: {payload.get('calibration_file')}")
                if selected else "No mesh level met all convergence criteria; inspect the convergence plots and log.")
        elif kind == "fit":
            fit = payload.get("fit_payload") or {}
            mesh = payload.get("mesh_override")
            mesh_text = (f" Converged mesh override: {mesh.get('name', 'selected')} "
                         f"({mesh.get('cells', 'unknown')} cells, "
                         f"{mesh.get('cells_across_beam', '?')} cells across beam)."
                         if mesh else " Fit JSON/default FEM mesh settings used.")
            tab["summary"].config(text=f"Selected model: {payload.get('selected_model') or 'not found'}. "
                f"Functional form: {payload.get('functional_form', 'not available')}; downstream can carry the fitted exposure history. "
                f"x13 parameters: {fit.get('x13', 'not exported')}.{mesh_text}")
        elif kind == "ramp":
            if payload.get("ramp_sweep"):
                lines = []
                for run in payload["runs"]:
                    run_payload = run["payload"]
                    result = (run_payload.get("optimization", run_payload)
                              if isinstance(run_payload, dict) else run_payload)
                    best = result.best
                    failure_reasons = ("; failed: " + "; ".join(best.violations)
                                       if not best.feasible and best.violations else "")
                    lines.append(f"{run['target_temp_c']:g}°C: {'PASS' if best.feasible else 'NOT MET'}; "
                        f"ramp {best.ramp_rate:.2f} K/s, hold {best.hold_time:.1f} s, "
                        f"through ΔT {best.through_at_hold_end:.1f} K, "
                        f"lateral ΔT {best.lateral_at_hold_end:.1f} K, peak power {best.peak_P_inc:.1f} W; "
                        f"{len(result.scan)} candidates evaluated; "
                        f"thickness {result.cfg.height * 1e3:.3f} mm, "
                        f"beam dia {2 * result.cfg.beam_radius * 1e3:.2f} mm, "
                        f"gradient ROI dia {2 * result.cfg.analysis_radius * 1e3:.2f} mm"
                        f"{failure_reasons}")
                replay_text = "Full 3D replays enabled." if payload.get("replay_enabled") else "Full 3D replays disabled."
                objective_label = ("maximum feasible ramp rate" if payload.get("objective") == "max_ramp"
                                   else "minimum total time")
                tab["summary"].config(text=(f"Ramp sweep complete — objective: {objective_label}; "
                    f"power cap {payload.get('power_cap_pct', 85):g}% of maximum; {replay_text}\n"
                    + "\n".join(lines)))
            else:
                result = payload.get("optimization", payload) if isinstance(payload, dict) else payload
                best = result.best
                verdict = "acceptable" if best.feasible else "no acceptable profile found"
                replay = payload.get("replay_3d") if isinstance(payload, dict) else None
                replay_text = (f" 3D replays complete; files in {replay['output_dir']}."
                               if replay else " 3D replay disabled.")
                tab["summary"].config(text=f"{result.status}: {verdict}; ramp {best.ramp_rate:.2f} K/s; "
                    f"hold {best.hold_time:.1f} s; through ΔT {best.through_at_hold_end:.1f} K; "
                    f"lateral ΔT {best.lateral_at_hold_end:.1f} K; peak power {best.peak_P_inc:.1f} W.{replay_text}")
        elif kind == "power":
            if payload.get("comparison"):
                metrics = payload["metrics"]
                tab["summary"].config(text=(
                    f"Full/quarter comparison complete: spot RMSE {metrics['spot_rmse_K']:.2f} K; "
                    f"max |difference| {metrics['spot_max_abs_difference_K']:.2f} K; "
                    f"mesh cells full {metrics['full_cells']:,}, quarter {metrics['quarter_cells']:,}. "
                    f"CSV and run outputs: {payload['output_dir']}"))
            else:
                tab["summary"].config(text=f"Power simulation complete. Parameters: {payload.get('parameters', {})}")
        self._display(kind, payload)

    def _export_data(self, kind):
        payload = self.payloads.get(kind)
        if payload is None:
            return
        folder = filedialog.askdirectory(title=f"Choose a folder for {kind} data export")
        if not folder:
            return
        try:
            target = export_workflow_data(kind, payload, folder)
        except Exception as exc:
            messagebox.showerror("Data export failed", str(exc))
            return
        messagebox.showinfo("Data exported", f"{kind.title()} data saved to:\n{target}")

    def _failure(self, kind, details):
        self.elapsed_text.set(f"Elapsed: {self._elapsed_string()}")
        self.running = False
        self.active_simulation = None
        self._disable_stop_buttons()
        self.progress.stop()
        self.progress.configure(mode="indeterminate", value=0)
        self.status.set(f"{kind.title()} failed")
        messagebox.showerror(f"{kind.title()} failed", details[-5000:])

    def _disable_stop_buttons(self):
        for button in self.stop_buttons.values():
            button.configure(state="disabled")

    def _request_stop(self):
        if not self.running:
            return
        self.cancel_event.set()
        sim = self.active_simulation
        if sim is not None:
            sim.stop_requested = True
        self.status.set(f"Stop requested for {self.current_kind}; waiting for the current solver step to finish…")
        self._disable_stop_buttons()

    def _cancelled(self, kind):
        self.elapsed_text.set(f"Elapsed: {self._elapsed_string()}")
        self.running = False
        self.active_simulation = None
        self._disable_stop_buttons()
        self.progress.stop()
        self.progress.configure(mode="indeterminate", value=0)
        elapsed = self._elapsed_string()
        self.status.set(f"{kind.title()} stopped after {elapsed}")

    def _elapsed_string(self):
        seconds = int(max(0, time.monotonic() - self.run_started_at)) if self.run_started_at else 0
        hours, rem = divmod(seconds, 3600)
        minutes, seconds = divmod(rem, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def _update_elapsed(self):
        if self.running:
            self.elapsed_text.set(f"Elapsed: {self._elapsed_string()}")
            self.root.after(250, self._update_elapsed)

    def _run_validation(self):
        from thermal_simulation.simulation.analytical_validation import AnalyticalValidationSimulation
        sim = AnalyticalValidationSimulation()
        selected_case = self._value("val_case").strip()
        case_id = self.validation_cases.get(selected_case, selected_case)
        p = {"validation_case": case_id, "k": self._read("val_k"),
             "rho": self._read("val_rho"), "cp": self._read("val_cp"),
             "mesh_resolution": self._read("val_mesh", int), "total_time": self._read("val_time")}
        sim.set_parameters(p)
        self._set_active_simulation(sim)
        result = sim.run(progress_callback=lambda p: self._solver_progress("validation", p))
        return {"simulation": sim, "results": result}

    def _run_mesh(self):
        fields = ["length_m", "width_m", "thickness_m", "beam_radius_m", "total_time_s", "constant_power_w", "dt_s"]
        config = {key: self._read("mesh_" + key) for key in fields}
        config.update(output_dir=str(PROJECT_ROOT / "mesh_convergence_gui_results"))
        props = self._collect_properties("mesh")
        config.update({"k": props["k"], "rho": props["rho"], "cp": props["cp"],
            "emissivity": props["emissivity"],
            "temp_dependent_properties": props["use_temperature_dependent_properties"],
            "property_equations": {k: props[k] for k in ("k_equation", "rho_equation", "cp_equation")},
            "use_temp_dependent_emissivity": props["use_temperature_dependent_emissivity"],
            "emissivity_equation": props["emissivity_equation"]})
        power = self._value("mesh_power_file").strip()
        if power:
            config["power_file"] = power
        levels_file = self._value("mesh_levels_file").strip()
        levels_json = self._value("mesh_levels_json").strip()
        if levels_json:
            try:
                levels = json.loads(levels_json)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Mesh levels must be a JSON array: {exc}") from exc
            if not isinstance(levels, list) or not levels or not all(isinstance(level, dict) for level in levels):
                raise ValueError("Mesh levels JSON must be a non-empty array of level objects.")
            config["mesh_levels"] = levels
        elif levels_file:
            config["mesh_levels"] = json.loads(Path(levels_file).expanduser().read_text())
        def report_mesh_progress(event):
            if self.cancel_event.is_set():
                sim = self.active_simulation
                if sim is not None:
                    sim.stop_requested = True
            def update():
                pct = max(0.0, min(100.0, float(event.get("percent", 0))))
                self.progress.configure(mode="determinate", maximum=100, value=pct)
                self.status.set(f"Mesh {event['index']}/{event['total']}: {event['level']} — "
                                f"{event['phase']} {pct:.0f}% (current level)")
            self.root.after(0, update)
        config.update(cancel_check=self.cancel_event.is_set,
                      active_simulation_callback=self._set_active_simulation)
        return mesh_convergence_gui.run(config, progress_callback=report_mesh_progress)

    def _run_fit(self):
        settings = self._value("fit_settings").strip()
        if not settings:
            raise ValueError("Choose a JSON settings file containing the experiment list and file paths.")
        thermal = self.state.get("properties") or self._collect_properties("mesh")
        geometry = self.state.get("geometry") or {
            "length": self._read("mesh_length_m"), "width": self._read("mesh_width_m"),
            "height": self._read("mesh_thickness_m"), "beam_radius": self._read("mesh_beam_radius_m")}
        config = {"settings_json": settings, "output_dir": self._value("fit_output").strip(),
                  "thermal_properties": thermal, "geometry": geometry}
        if self._value("fit_use_converged_mesh"):
            mesh = self.state.get("mesh")
            if not mesh:
                raise ValueError("Run mesh convergence first, or turn off 'Use converged mesh'.")
            config["mesh_override"] = mesh
        config["cancel_event"] = self.cancel_event
        return multi_fit_gui.run(config)

    def _run_power(self):
        use_fit = bool(self._value("power_use_alpha"))
        alpha_function = self.state.get("alpha_function") if use_fit else None
        alpha_history_model = self.state.get("alpha_history_model") if use_fit else None
        alpha_path = str(self._value("power_alpha_json")).strip()
        if use_fit and alpha_path:
            loaded = multi_fit_gui.load_alpha_history_model(alpha_path)
            alpha_function = loaded["alpha_function"]
            alpha_history_model = loaded["alpha_history_model"]

        mesh_bundle = None
        mesh_path = str(self._value("power_mesh_json")).strip()
        if mesh_path:
            mesh_bundle = load_mesh_calibration(mesh_path)
        elif self._value("power_use_mesh") and self.state.get("mesh"):
            mesh_bundle = {"selected_mesh": self.state["mesh"],
                           "geometry": self.state.get("geometry") or {},
                           "material_properties": self.state.get("properties") or {}}
        params = {"total_time": self._read("power_time"), "absorptivity": self._read("power_abs"),
                  "cells_across_beam": self._read("power_cells", int),
                  "z_first_layer_microns": self._read("power_zfirst"),
                  "max_cells": self._read("power_max_cells", int),
                  "fine_zone_radius_factor": self._read("power_fine_factor"),
                  "far_growth_ratio": self._read("power_far_growth"),
                  "z_growth_ratio": self._read("power_z_growth")}
        if (self._value("power_use_mesh_properties") and mesh_bundle
                and mesh_bundle.get("material_properties")):
            params.update(mesh_bundle["material_properties"])
        elif self._value("power_use_mesh_properties") and self.state.get("properties"):
            params.update(self.state["properties"])
        else:
            params.update(self._collect_properties("power"))
        if mesh_bundle and mesh_bundle.get("geometry"):
            params.update(mesh_bundle["geometry"])
        elif self.state.get("geometry"):
            params.update(self.state["geometry"])
        if mesh_bundle and mesh_bundle.get("selected_mesh"):
            selected = mesh_bundle["selected_mesh"]
            params.update({k: selected[k] for k in (
                "cells_across_beam", "fine_zone_radius_factor", "far_growth_ratio",
                "z_first_layer_microns", "z_growth_ratio", "max_cells") if k in selected})
        config = {"parameters": params, "power_file": self._value("power_file").strip() or None,
                  "alpha_function": alpha_function,
                  "alpha_history_model": alpha_history_model,
                  "cancel_event": self.cancel_event,
                  "active_simulation_callback": self._set_active_simulation,
                  "progress_callback": lambda p: self._solver_progress("power", p)}
        if self._value("power_mode") == "quarter":
            config["parameters"].update(params)
            artifacts = quarter_sim_laser_heating_gui.run({
                "total_time_s": params["total_time"], "power_file": config["power_file"],
                "parameters": params, "alpha_function": config["alpha_function"],
                "alpha_history_model": config["alpha_history_model"],
                "cancel_event": self.cancel_event,
                "active_simulation_callback": self._set_active_simulation,
                "progress_callback": config["progress_callback"],
                "output_dir": str(PROJECT_ROOT / "quarter_sim_gui_results")})
            return {"artifacts": artifacts, "simulation": artifacts.get("simulation"),
                    "results": artifacts.get("results"), "parameters": artifacts.get("parameters")}
        if self._value("power_mode") == "compare full/quarter":
            import compare_full_quarter_laser_gui
            return compare_full_quarter_laser_gui.run({
                **config,
                "output_dir": str(PROJECT_ROOT / "power_comparison_gui_results")})
        return laser_heating_gui.run(config)

    def _run_ramp(self):
        raw_targets = str(self._value("ramp_target")).replace(";", ",")
        try:
            target_temps_c = [float(token.strip()) for token in raw_targets.split(",")
                              if token.strip()]
        except ValueError as exc:
            raise ValueError("Enter one or more target temperatures in °C, separated by commas.") from exc
        if not target_temps_c or any(not np.isfinite(temp) or temp <= -273.15 for temp in target_temps_c):
            raise ValueError("Enter valid Celsius target temperatures above absolute zero.")
        power_cap_pct = self._read("ramp_power_pct")
        if not 0 < power_cap_pct <= 100:
            raise ValueError("Power cap must be greater than 0 and no more than 100 percent.")
        roi_diameter_mm = self._read("ramp_roi_diameter_mm")
        if roi_diameter_mm <= 0:
            raise ValueError("Gradient ROI diameter must be greater than zero.")
        thickness_mm = self._read("ramp_thickness_mm")
        if not np.isfinite(thickness_mm) or thickness_mm <= 0:
            raise ValueError("Sample thickness must be greater than zero.")
        use_fit = bool(self._value("ramp_use_alpha"))
        alpha_history_model = self.state.get("alpha_history_model") if use_fit else None
        alpha_path = str(self._value("ramp_alpha_json")).strip()
        if use_fit and alpha_path:
            alpha_history_model = multi_fit_gui.load_alpha_history_model(alpha_path)["alpha_history_model"]

        mesh_bundle = None
        mesh_path = str(self._value("ramp_mesh_json")).strip()
        if mesh_path:
            mesh_bundle = load_mesh_calibration(mesh_path)
        elif self._value("ramp_use_mesh") and self.state.get("mesh"):
            mesh_bundle = {"selected_mesh": self.state["mesh"],
                           "geometry": self.state.get("geometry") or {},
                           "material_properties": self.state.get("properties") or {}}
        config = {"material_name": self._value("ramp_material").strip(),
                  "absorptivity": self._read("ramp_abs"), "max_laser_power_w": self._read("ramp_max_power"),
                  "dt_s": self._read("ramp_dt"), "nr": self._read("ramp_nr", int), "nz": self._read("ramp_nz", int),
                  "through_limit_k": self._read("ramp_through_limit"),
                  "lateral_limit_k": self._read("ramp_lateral_limit"),
                  "dwell_in_spec_s": self._read("ramp_dwell"),
                  "max_hold_time_s": self._read("ramp_max_hold"),
                  "check_stress": bool(self._value("ramp_check_stress")),
                  "power_margin": power_cap_pct / 100.0,
                  "objective": ("max_ramp" if self._value("ramp_objective") == "Maximum feasible ramp rate"
                                else "min_total_time"),
                  "enforce_ramp_limits": bool(self._value("ramp_enforce_limits")),
                  "n_scan": self._read("ramp_scan", int),
                  "replay_3d": bool(self._value("ramp_replay_3d"))}
        for key, config_key in (("ramp_vertical_grad", "vertical_max_k_per_mm"),
                                ("ramp_radial_grad", "lateral_max_k_per_mm")):
            raw = str(self._value(key)).strip()
            if raw:
                config[config_key] = float(raw)
        if mesh_bundle and mesh_bundle.get("geometry"):
            geom = mesh_bundle["geometry"]
            config.update(length_m=geom["length"], width_m=geom["width"], height_m=geom["height"],
                          beam_radius_m=geom["beam_radius"])
        elif self._value("ramp_use_mesh") and self.state.get("geometry"):
            geom = self.state["geometry"]
            config.update(length_m=geom["length"], width_m=geom["width"], height_m=geom["height"],
                          beam_radius_m=geom["beam_radius"])
        # This explicit GUI value wins over carried/saved mesh thickness.
        config["height_m"] = thickness_mm * 1e-3
        config["analysis_radius_m"] = roi_diameter_mm * 0.5e-3
        for key, config_key, label in (
                ("ramp_length_mm", "length_m", "Length"),
                ("ramp_width_mm", "width_m", "Width")):
            raw = str(self._value(key)).strip()
            if raw:
                try:
                    dimension_mm = float(raw)
                except ValueError as exc:
                    raise ValueError(f"{label} override must be a positive number in millimeters.") from exc
                if not np.isfinite(dimension_mm) or dimension_mm <= 0:
                    raise ValueError(f"{label} override must be a positive number in millimeters.")
                config[config_key] = dimension_mm * 1e-3
        if (self._value("ramp_use_mesh_properties") and mesh_bundle
                and mesh_bundle.get("material_properties")):
            config.update(mesh_bundle["material_properties"])
        elif (self._value("ramp_use_mesh") and self._value("ramp_use_mesh_properties")
                and self.state.get("properties")):
            config.update(self.state["properties"])
        else:
            config.update(self._collect_properties("ramp"))
        if alpha_history_model is not None:
            config["alpha_history_model"] = alpha_history_model
        if mesh_bundle and mesh_bundle.get("selected_mesh"):
            mesh = mesh_bundle["selected_mesh"]
            config["mesh_parameters"] = {k: mesh[k] for k in (
                "cells_across_beam", "fine_zone_radius_factor", "far_growth_ratio",
                "z_first_layer_microns", "z_growth_ratio", "max_cells") if k in mesh}
        elif self._value("ramp_use_mesh") and self.state.get("mesh"):
            mesh = self.state["mesh"]
            config["mesh_parameters"] = {k: mesh[k] for k in (
                "cells_across_beam", "fine_zone_radius_factor", "far_growth_ratio",
                "z_first_layer_microns", "z_growth_ratio", "max_cells") if k in mesh}
        config["replay_output_dir"] = str(PROJECT_ROOT / "ramp_optimizer_3d_replay")
        config.update(cancel_event=self.cancel_event, cancel_check=self.cancel_event.is_set,
                      active_simulation_callback=self._set_active_simulation,
                      progress_callback=lambda p: self._solver_progress("ramp", p))
        runs = []
        for target_c in target_temps_c:
            if self.cancel_event.is_set():
                raise InterruptedError("Ramp temperature sweep stopped by user.")
            run_config = dict(config)
            run_config["target_temp_k"] = target_c + 273.15
            run_config["replay_output_dir"] = str(
                PROJECT_ROOT / "ramp_optimizer_3d_replay" / f"target_{target_c:g}C")
            runs.append({"target_temp_c": target_c, "payload": ramp_optimizer_gui.run(run_config)})
        return {"ramp_sweep": True, "runs": runs,
                "replay_enabled": bool(self._value("ramp_replay_3d")),
                "power_cap_pct": power_cap_pct, "objective": config["objective"]}

    def _set_active_simulation(self, simulation):
        self.active_simulation = simulation
        if self.cancel_event.is_set():
            simulation.stop_requested = True

    def _solver_progress(self, kind, value):
        if self.cancel_event.is_set():
            sim = self.active_simulation
            if sim is not None:
                sim.stop_requested = True
        def update():
            try:
                fraction = float(value)
            except (TypeError, ValueError):
                return
            pct = fraction * 100 if fraction <= 1 else fraction
            self.progress.stop()
            self.progress.configure(mode="determinate", maximum=100, value=max(0, min(100, pct)))
            self.status.set(f"{kind.title()} running: {pct:.0f}% · elapsed {self._elapsed_string()}")
        self.root.after(0, update)

    def _display(self, kind, payload):
        tab = {"validation": self.validation, "mesh": self.mesh, "fit": self.fit,
               "power": self.power, "ramp": self.ramp}[kind]
        summary_text = tab["summary"].cget("text")
        self._clear_tab(tab)
        tab["summary"].config(text=summary_text)
        if kind == "validation":
            payload["simulation"].plot_results(payload["results"], tab["axes"])
        elif kind == "ramp":
            if payload.get("ramp_sweep"):
                self._plot_ramp_sweep(tab, payload)
            else:
                self._plot_ramp(tab, payload)
        elif kind == "power" and payload.get("comparison"):
            self._plot_power_comparison(tab, payload)
        elif kind == "power" and payload.get("simulation"):
            payload["simulation"].plot_results(payload["results"], tab["axes"])
            self._overlay_power_experiment(
                tab["axes"][4], payload["results"],
                getattr(payload["simulation"], "experimental_temperature_profile", None))
        else:
            data = payload.get("artifacts", payload)
            images = data.get("figures", [])
            if kind == "mesh":
                images.sort(key=lambda p: (0 if Path(p).name == "local_surface_convergence.png" else 1, p))
            elif kind == "fit":
                def fit_rank(path):
                    name = Path(path).name
                    if name.startswith("heldout_") or "fem_temperature_fit" in name:
                        return (0, name)
                    if name.startswith("absorptivity_diagnostics"):
                        return (1, name)
                    if name.startswith("alpha_models_"):
                        return (2, name)
                    return (3, name)
                images.sort(key=fit_rank)
            images = images[:6]
            if not images:
                log = data.get("log", "No figure files were returned.")
                tab["axes"][0].text(.02, .98, log[-3500:], va="top", wrap=True, transform=tab["axes"][0].transAxes, fontsize=8)
                tab["axes"][0].set_title("Run output")
            else:
                for ax, image_path in zip(tab["axes"], images):
                    try:
                        ax.imshow(plt.imread(image_path))
                        ax.set_title(Path(image_path).stem, fontsize=9)
                        ax.set_axis_off()
                    except Exception as exc:
                        ax.text(.05, .95, f"Could not load {image_path}: {exc}", va="top", wrap=True, transform=ax.transAxes)
        tab["figure"].tight_layout()
        tab["canvas"].draw_idle()

    @staticmethod
    def _overlay_power_experiment(axis, results, profile):
        if not profile:
            return
        times = np.asarray(profile["times"], dtype=float)
        temperatures_c = np.asarray(profile["temperatures_c"], dtype=float)
        if not len(times):
            return

        for line in axis.lines:
            line.set_ydata(np.asarray(line.get_ydata(), dtype=float) - 273.15)

        spot = results.get("laser_spot_avg_temperatures")
        if isinstance(spot, dict) and "avg_temp" in spot:
            spot = spot["avg_temp"]
        elif isinstance(spot, (list, tuple)) and spot and isinstance(spot[0], dict):
            spot = [item["avg_temp"] for item in spot]
        if spot is not None:
            simulation_times = np.asarray(results.get("times", []), dtype=float)
            spot_temperatures = np.asarray(spot, dtype=float).reshape(-1)
            count = min(len(simulation_times), len(spot_temperatures))
            if count:
                axis.plot(simulation_times[:count], spot_temperatures[:count] - 273.15,
                          color="tab:blue", linewidth=2, label="Simulation (laser spot average)")
        axis.plot(times, temperatures_c, color="tab:orange", marker=".", linestyle="none",
                  markersize=4, label="Experiment (T_used_C)")
        axis.set(xlabel="Time (s)", ylabel="Temperature (°C)",
                 title="Simulation vs experiment temperature")
        axis.legend(loc="best", fontsize=8)

    @staticmethod
    def _plot_power_comparison(tab, payload):
        """Plot matching thermal diagnostics from full and quarter FEM runs."""
        full, quarter = payload["full"]["results"], payload["quarter"]["results"]
        t_full = np.asarray(full.get("times", []), dtype=float)
        t_quarter = np.asarray(quarter.get("times", []), dtype=float)
        labels = (("laser_spot_avg_temperatures", "Spot average", "Spot-average temperature (°C)"),
                  ("max_temperatures", "Maximum", "Maximum temperature (°C)"),
                  ("laser_spot_pyrometer_temperatures", "Pyrometer", "Pyrometer temperature (°C)"),
                  ("avg_surface_temperatures", "Surface average", "Average surface temperature (°C)"))
        for ax, (key, title, ylabel) in zip(tab["axes"][:4], labels):
            for result, times, label in ((full, t_full, "Full 3D"),
                                         (quarter, t_quarter, "Quarter symmetry")):
                raw = result.get(key)
                if raw is None:
                    continue
                if key == "laser_spot_avg_temperatures":
                    if isinstance(raw, dict) and "avg_temp" in raw:
                        raw = raw["avg_temp"]
                    elif isinstance(raw, (list, tuple)) and raw and isinstance(raw[0], dict):
                        raw = [item["avg_temp"] for item in raw]
                values = np.asarray(raw, dtype=float).reshape(-1)
                count = min(len(times), len(values))
                if count:
                    ax.plot(times[:count], values[:count] - 273.15, label=label)
            ax.set(xlabel="Time (s)", ylabel=ylabel, title=f"{title}: full vs quarter")
            ax.legend(fontsize=8)
            ax.grid(alpha=.25)

        profile = getattr(payload["full"]["simulation"], "experimental_temperature_profile", None)
        if profile and len(profile["times"]):
            tab["axes"][0].plot(profile["times"], profile["temperatures_c"],
                                    color="tab:orange", marker=".", linestyle="none",
                                    markersize=4, label="Experiment (T_used_C)")
            tab["axes"][0].legend(fontsize=8)

        trace = payload["comparison_trace"]
        tab["axes"][4].plot(trace["times"], trace["difference"], color="tab:red")
        tab["axes"][4].axhline(0.0, color="black", linewidth=.8)
        tab["axes"][4].set(xlabel="Time (s)", ylabel="Quarter − full (K)",
                           title="Spot-temperature difference")
        tab["axes"][4].grid(alpha=.25)
        metrics = payload["metrics"]
        tab["axes"][5].axis("off")
        tab["axes"][5].text(.04, .96,
            "Matched full/quarter FEM comparison\n\n"
            f"Samples compared: {metrics['samples']}\n"
            f"Spot RMSE: {metrics['spot_rmse_K']:.3f} K\n"
            f"Spot MAE: {metrics['spot_mae_K']:.3f} K\n"
            f"Maximum absolute spot difference: {metrics['spot_max_abs_difference_K']:.3f} K\n\n"
            f"Full-domain cells: {metrics['full_cells']:,}\n"
            f"Quarter-domain cells: {metrics['quarter_cells']:,}\n\n"
            f"Artifacts: {payload['output_dir']}",
            va="top", transform=tab["axes"][5].transAxes, fontsize=10, wrap=True,
            bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none"})

    @staticmethod
    def _plot_ramp_sweep(tab, payload):
        """Compare optimal profiles across the requested Celsius targets."""
        axes = tab["axes"]
        ax_power = axes[0].twinx()
        ax_gradient = axes[2].twinx()
        highest = None
        for index, run in enumerate(payload["runs"]):
            target_c = float(run["target_temp_c"])
            item = run["payload"]
            optimization = (item.get("optimization", item)
                            if isinstance(item, dict) else item)
            best, hist = optimization.best, optimization.best.hist
            color = f"C{index % 10}"
            label = f"{target_c:g}°C"
            if highest is None or target_c > highest[0]:
                highest = (target_c, optimization)

            axes[0].plot(hist.t, hist.T_bc - 273.15, color=color, label=f"{label} setpoint")
            axes[0].plot(hist.t, hist.T[:, 0, -1] - 273.15, color=color, ls="--",
                         alpha=.75, label=f"{label} surface")
            ax_power.plot(hist.t, 100 * hist.P_inc / optimization.cfg.laser_max_power,
                          color=color, ls=":", label=f"{label} optimizer power")
            replay = item.get("replay_3d") if isinstance(item, dict) else None
            if replay:
                temp_bc = replay["temperature_bc"]
                power_run = replay["power_driven"]
                axes[0].plot(temp_bc["times"], temp_bc["spot_temperature"] - 273.15,
                             color=color, ls="-.", alpha=.7, label=f"{label} 3D temp BC")
                axes[0].plot(power_run["times"], power_run["spot_temperature"] - 273.15,
                             color=color, ls=(0, (1, 1)), alpha=.8,
                             label=f"{label} 3D power")
                ax_power.plot(power_run["estimated_power_times"],
                              100 * power_run["estimated_power_w"] / power_run["peak_power_w"],
                              color=color, ls="-", alpha=.45, label=f"{label} 3D power estimate")
                grad = temp_bc["gradients"]
                ax_gradient.plot(grad["times"], grad["grad_z_K_per_mm"], color=color,
                                 ls="--", alpha=.7, label=f"{label} 3D temp-BC vertical")
                ax_gradient.plot(grad["times"], grad["grad_r_K_per_mm"], color=color,
                                 ls=":", alpha=.7, label=f"{label} 3D temp-BC radial")

            traces = best.traces
            axes[2].plot(hist.t, traces["through"], color=color, ls="-",
                         label=f"{label} through ΔT")
            axes[2].plot(hist.t, traces["lateral"], color=color, ls="--",
                         label=f"{label} lateral ΔT")
            ax_gradient.plot(hist.t, traces["grad_z_K_per_mm"], color=color, alpha=.55,
                             label=f"{label} vertical gradient")
            ax_gradient.plot(hist.t, traces["grad_r_K_per_mm"], color=color, ls=":", alpha=.6,
                             label=f"{label} radial gradient")

            grid = hist.grid
            roi = np.where(grid.rc <= optimization.cfg.analysis_radius)[0]
            if not len(roi):
                roi = np.asarray([int(np.argmin(np.abs(grid.rc)))])
            active_ids = np.where(hist.t <= hist.t_hold_end + 1e-9)[0]
            active_fields = hist.T[active_ids]
            z_grad = np.abs(np.diff(active_fields[:, roi, :], axis=2)
                            / np.diff(grid.zc)[None, None, :]) / 1e3
            worst_z = np.unravel_index(np.argmax(z_grad), z_grad.shape)
            it, ir, _ = worst_z
            axes[3].plot(grid.zc * 1e3, hist.T[active_ids[it], roi[ir], :] - 273.15,
                         color=color, label=f"{label} worst vertical profile")
            if len(roi) > 1:
                r_grad = np.abs(np.diff(active_fields[:, roi, :], axis=1)
                                / np.diff(grid.rc[roi])[None, :, None]) / 1e3
                worst_r = np.unravel_index(np.argmax(r_grad), r_grad.shape)
                it_r, ir_r, iz_r = worst_r
                axes[4].plot(grid.rc[roi] * 1e3,
                             hist.T[active_ids[it_r], roi, iz_r] - 273.15,
                             color=color, label=f"{label} worst horizontal profile")

        axes[0].set(xlabel="Time (s)", ylabel="Temperature (°C)", title="Optimal temperature profiles")
        ax_power.set_ylabel("Estimated laser power (%)")
        lines = axes[0].lines + ax_power.lines
        axes[0].legend(lines, [line.get_label() for line in lines], fontsize=6, ncol=2)

        if highest is not None:
            target_c, optimization = highest
            hist = optimization.best.hist
            grid = hist.grid
            k = int(np.argmin(np.abs(hist.t - hist.t_hold_end)))
            cf = axes[1].contourf(grid.rc * 1e3, grid.zc * 1e3,
                                  hist.T[k].T - 273.15, 24, cmap="inferno")
            tab["figure"].colorbar(cf, ax=axes[1], label="Temperature (°C)")
            axes[1].set(xlabel="Radius from spot (mm)", ylabel="Depth (mm)",
                        title=f"Final cross-section at highest target ({target_c:g}°C)")

        axes[2].set(xlabel="Time (s)", ylabel="Temperature difference (K)",
                    title="Thermal-gradient metrics across targets")
        ax_gradient.set_ylabel("Peak gradient (K/mm)")
        lines = axes[2].lines + ax_gradient.lines
        axes[2].legend(lines, [line.get_label() for line in lines], fontsize=5, ncol=2)
        axes[3].set(xlabel="Depth (mm)", ylabel="Temperature (°C)",
                    title="Worst through-thickness profiles")
        axes[3].legend(fontsize=7)
        axes[4].set(xlabel="Radius from spot (mm)", ylabel="Temperature (°C)",
                    title="Worst horizontal profiles")
        if axes[4].lines:
            axes[4].legend(fontsize=7)
        for index, run in enumerate(payload["runs"]):
            target_c = float(run["target_temp_c"])
            item = run["payload"]
            optimization = (item.get("optimization", item)
                            if isinstance(item, dict) else item)
            rates = np.asarray([ev.ramp_rate for ev in optimization.scan], dtype=float)
            durations = np.asarray([ev.total_time for ev in optimization.scan], dtype=float)
            feasible = np.asarray([ev.feasible for ev in optimization.scan], dtype=bool)
            color = f"C{index % 10}"
            if np.any(feasible):
                axes[5].scatter(rates[feasible], durations[feasible], color=color, marker="o",
                                label=f"{target_c:g}°C feasible")
            if np.any(~feasible):
                axes[5].scatter(rates[~feasible], durations[~feasible], color=color, marker="x",
                                alpha=.7, label=f"{target_c:g}°C infeasible")
            best = optimization.best
            axes[5].scatter([best.ramp_rate], [best.total_time], marker="*", s=100,
                            edgecolor="black", color=color)
        axes[5].set_xscale("log")
        axes[5].set(xlabel="Candidate ramp rate (K/s)", ylabel="Total ramp + hold time (s)",
                    title="Rate scan and local refinement")
        axes[5].grid(alpha=.25)
        axes[5].legend(fontsize=6)
        axes[5].text(.02, .98,
                     f"3D replays: {'on' if payload.get('replay_enabled') else 'off'}",
                     va="top", transform=axes[5].transAxes, fontsize=7,
                     bbox={"facecolor": "white", "alpha": .75, "edgecolor": "none"})

    @staticmethod
    def _plot_ramp(tab, result):
        replay = result.get("replay_3d") if isinstance(result, dict) else None
        optimization = result.get("optimization", result) if isinstance(result, dict) else result
        b, hist = optimization.best, optimization.best.hist
        axes = tab["axes"]
        # 1: target temperature profile and incident power percentage.
        axes[0].plot(hist.t, hist.T_bc - 273.15, label="Target/set temperature")
        axes[0].plot(hist.t, hist.T[:, 0, -1] - 273.15, label="Hotspot surface")
        axp = axes[0].twinx()
        axp.plot(hist.t, 100 * hist.P_inc / optimization.cfg.laser_max_power, "g--", label="Optimizer estimated power (%)")
        if replay:
            temp_bc = replay["temperature_bc"]
            power_run = replay["power_driven"]
            axes[0].plot(temp_bc["times"], temp_bc["spot_temperature"] - 273.15,
                         color="C4", ls="-.", label="3D temperature-BC spot mean")
            axes[0].plot(power_run["times"], power_run["spot_temperature"] - 273.15,
                         color="C5", ls=":", label="3D estimated-power spot mean")
            axp.plot(power_run["estimated_power_times"],
                     100 * power_run["estimated_power_w"] / power_run["peak_power_w"],
                     color="C6", ls="--", alpha=.8, label="Estimated incident power (%)")
        axes[0].set(xlabel="Time (s)", ylabel="Temperature (°C)", title=f"Optimal ramp: {b.ramp_rate:.2f} K/s; hold {b.hold_time:.1f} s")
        axp.set_ylabel("Laser power (%)")
        lines = axes[0].lines + axp.lines
        axes[0].legend(lines, [line.get_label() for line in lines], fontsize=7)
        # 2: end-of-hold temperature cross-section.
        g = hist.grid
        k = int(np.argmin(np.abs(hist.t - hist.t_hold_end)))
        cf = axes[1].contourf(g.rc * 1e3, g.zc * 1e3, hist.T[k].T - 273.15, 24, cmap="inferno")
        tab["figure"].colorbar(cf, ax=axes[1], label="Temperature (°C)")
        axes[1].set(xlabel="Radius from spot (mm)", ylabel="Depth (mm)", title="Final temperature cross-section")
        axes[1].set_xlim(0, min(g.R_plate * 1e3, max(optimization.cfg.analysis_radius, optimization.cfg.beam_radius) * 3e3))
        # 3: gradient measures and constraints over time.
        traces = b.traces
        axes[2].plot(hist.t, traces["through"], label="Through-thickness ΔT")
        axes[2].plot(hist.t, traces["lateral"], label="Lateral ΔT")
        axes[2].axhline(optimization.cfg.through_limit.kelvin(optimization.cfg.target_temp),
                        color="C0", ls="--", alpha=.7, label="Through limit")
        axes[2].axhline(optimization.cfg.lateral_limit.kelvin(optimization.cfg.target_temp),
                        color="C1", ls="--", alpha=.7, label="Lateral limit")
        axes[2].axvline(hist.t_ramp_end, color="k", ls=":", label="Ramp end")
        axes[2].axvspan(hist.t_ramp_end, hist.t_hold_end, color="k", alpha=.05)
        axes[2].set(xlabel="Time (s)", ylabel="Temperature difference (K)", title="Gradient limits")
        axg = axes[2].twinx()
        axg.plot(hist.t, traces["grad_z_K_per_mm"], color="C2", alpha=.7, label="Vertical K/mm")
        axg.plot(hist.t, traces["grad_r_K_per_mm"], color="C3", alpha=.7, label="Radial K/mm")
        if optimization.cfg.vertical_max_K_per_mm is not None:
            axg.axhline(optimization.cfg.vertical_max_K_per_mm, color="C2", ls="--", alpha=.7,
                        label="Vertical gradient limit")
        if optimization.cfg.lateral_max_K_per_mm is not None:
            axg.axhline(optimization.cfg.lateral_max_K_per_mm, color="C3", ls="--", alpha=.7,
                        label="Radial gradient limit")
        axg.set_ylabel("Peak local gradient (K/mm)")
        lines = axes[2].lines + axg.lines
        axes[2].legend(lines, [line.get_label() for line in lines], fontsize=6, loc="upper right")
        # 4/5: best and worst through-thickness and radial profiles.
        roi = np.where(g.rc <= optimization.cfg.analysis_radius)[0]
        active_ids = np.where(hist.t <= hist.t_hold_end + 1e-9)[0]
        active_fields = hist.T[active_ids]
        z_grad = np.abs(np.diff(active_fields[:, roi, :], axis=2) / np.diff(g.zc)[None, None, :]) / 1e3
        z_peak_by_time = z_grad.max(axis=(1, 2))
        iz_bad_i = int(np.argmax(z_peak_by_time)); iz_good_i = int(np.argmin(z_peak_by_time))
        iz_bad = active_ids[iz_bad_i]; iz_good = active_ids[iz_good_i]
        z_bad_loc = np.unravel_index(np.argmax(z_grad[iz_bad_i]), z_grad[iz_bad_i].shape)[0]
        z_bad_r = roi[z_bad_loc]
        z_good_r = roi[int(np.argmin(np.max(z_grad[iz_good_i], axis=1)))]
        axes[3].plot(g.zc * 1e3, hist.T[iz_bad, z_bad_r, :] - 273.15,
                     label=f"Worst {z_peak_by_time[iz_bad_i]:.1f} K/mm, r={g.rc[z_bad_r]*1e3:.2f} mm, t={hist.t[iz_bad]:.1f}s")
        axes[3].plot(g.zc * 1e3, hist.T[iz_good, z_good_r, :] - 273.15,
                     label=f"Best {z_peak_by_time[iz_good_i]:.1f} K/mm, t={hist.t[iz_good]:.1f}s")
        axes[3].set(xlabel="Depth (mm)", ylabel="Temperature (°C)", title="Vertical profile at spot centre")
        axes[3].legend(fontsize=7)
        if len(roi) > 1:
            r_grad = np.abs(np.diff(active_fields[:, roi, :], axis=1) / np.diff(g.rc[roi])[None, :, None]) / 1e3
            r_peak_by_time = r_grad.max(axis=(1, 2))
            ir_bad_i = int(np.argmax(r_peak_by_time)); ir_good_i = int(np.argmin(r_peak_by_time))
            ir_bad = active_ids[ir_bad_i]; ir_good = active_ids[ir_good_i]
            z_bad = int(np.unravel_index(np.argmax(r_grad[ir_bad_i]), r_grad[ir_bad_i].shape)[1])
            z_good = int(np.argmin(np.max(r_grad[ir_good_i], axis=0)))
            axes[4].plot(g.rc[roi] * 1e3, hist.T[ir_bad, roi, z_bad] - 273.15,
                         label=f"Worst {r_peak_by_time[ir_bad_i]:.1f} K/mm, z={g.zc[z_bad]*1e3:.2f} mm, t={hist.t[ir_bad]:.1f}s")
            axes[4].plot(g.rc[roi] * 1e3, hist.T[ir_good, roi, z_good] - 273.15,
                         label=f"Best {r_peak_by_time[ir_good_i]:.1f} K/mm, t={hist.t[ir_good]:.1f}s")
            axes[4].legend(fontsize=7)
        else:
            axes[4].text(.5, .5, "At least two radial cells are needed\nto plot lateral gradients",
                         ha="center", va="center", transform=axes[4].transAxes)
        axes[4].set(xlabel="Radius from spot (mm)", ylabel="Temperature (°C)", title="Horizontal radial profile")
        # 6: acceptance summary and peak gradients while heating.
        heat = hist.t <= hist.t_hold_end + 1e-9
        if replay:
            replay_grad = replay["temperature_bc"]["gradients"]
            axes[2].plot(replay_grad["times"], replay_grad["through"], color="C4", ls="-.",
                         label="3D temp-BC through ΔT")
            axes[2].plot(replay_grad["times"], replay_grad["lateral"], color="C5", ls="-.",
                         label="3D temp-BC lateral ΔT")
            axg.plot(replay_grad["times"], replay_grad["grad_z_K_per_mm"], color="C6", ls=":",
                     label="3D temp-BC vertical gradient")
            axg.plot(replay_grad["times"], replay_grad["grad_r_K_per_mm"], color="C7", ls=":",
                     label="3D temp-BC radial gradient")
            lines = axes[2].lines + axg.lines
            axes[2].legend(lines, [line.get_label() for line in lines], fontsize=5, loc="upper right")
        axes[5].axis("off")
        axes[5].text(.03, .97,
            f"Profile acceptance: {'PASS' if b.feasible else 'NOT MET'}\n\n"
            f"Status: {optimization.status}\n"
            f"Ramp: {b.ramp_rate:.2f} K/s ({b.ramp_time:.1f} s)\n"
            f"Hold: {b.hold_time:.1f} s; total heating: {b.total_time:.1f} s\n\n"
            f"Through ΔT at hold end: {b.through_at_hold_end:.1f} / "
            f"{optimization.cfg.through_limit.kelvin(optimization.cfg.target_temp):.1f} K\n"
            f"Lateral ΔT at hold end: {b.lateral_at_hold_end:.1f} / "
            f"{optimization.cfg.lateral_limit.kelvin(optimization.cfg.target_temp):.1f} K\n"
            f"Peak incident power: {b.peak_P_inc:.1f} W\n"
            f"Worst vertical gradient: {traces['grad_z_K_per_mm'][heat].max():.1f} K/mm\n"
            f"Worst radial gradient: {traces['grad_r_K_per_mm'][heat].max():.1f} K/mm\n"
            + (f"Vertical limit: {optimization.cfg.vertical_max_K_per_mm:.1f} K/mm\n"
               if optimization.cfg.vertical_max_K_per_mm is not None else "")
            + (f"Radial limit: {optimization.cfg.lateral_max_K_per_mm:.1f} K/mm\n"
               if optimization.cfg.lateral_max_K_per_mm is not None else "")
            + f"Stress check: {'enabled' if b.stress is not None else 'off'}\n\n"
            + ("\n".join(b.violations) if b.violations else "All configured limits were met."),
            va="top", transform=axes[5].transAxes, fontsize=9, wrap=True,
            bbox={"facecolor": "white", "alpha": .8, "edgecolor": "none"})

    def _build_status(self, root):
        bar = ttk.Frame(root)
        bar.pack(fill="x", padx=8, pady=(0, 8))
        self.status = tk.StringVar(value="Ready")
        ttk.Label(bar, textvariable=self.status).pack(side="left", padx=4)
        self.elapsed_text = tk.StringVar(value="Elapsed: 00:00:00")
        ttk.Label(bar, textvariable=self.elapsed_text).pack(side="right", padx=8)
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=250)
        self.progress.pack(side="right", padx=4)


def main():
    root = tk.Tk()
    ThermalWorkflowGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
