# Thermal Simulation Workflow

This repository provides a staged Tkinter workflow for thermal-model validation, mesh convergence, absorptivity fitting, power-driven 3D simulation, and ramp optimization. The current GUI is `thermal_simulation/gui_app_new.py`; the former GUI is retained under `thermal_simulation/legacy_gui/`.

The 3D laser solver uses legacy FEniCS (`dolfin`, not FEniCSx). Its core implementation is in `thermal_simulation/simulation/laser_heating.py`, with mesh and timestep support in `Mesh.py` and `timestep.py`.

## Launch

From the repository directory, run:

```bash
python thermal_simulation/main.py
```

`main.py` launches the staged GUI by default. You can also launch the interface directly:

```bash
python thermal_simulation/gui_app_new.py
```

The FEniCS and Python dependencies are listed in `thermal_simulation/environmental.yml` and `thermal_simulation/requirements.txt`. Use an environment with `dolfin` available; Tkinter must also be installed for the GUI.

## Workflow

The GUI has five tabs:

1. **Solver validation** — compares simplified 1D and 2D thermal cases with analytical reference solutions.
2. **Mesh convergence** — runs a graded-mesh resolution ladder with the same physical and temporal settings at each level, then selects the coarsest level meeting the surface-temperature, depth-profile, and gradient criteria.
3. **Fit absorptivity** — runs the fitting pipeline using a JSON settings file that specifies experiment paths, time columns, ramp ends, emissivity settings, and fit/holdout selections.
4. **Power simulation** — runs the full-domain, quarter-symmetry, or paired full/quarter 3D laser simulation using a power-history CSV. A fitted absorptivity model and mesh calibration can be loaded or carried forward from earlier tabs.
5. **Ramp optimizer** — searches ramp-rate and hold-time schedules using an axisymmetric reduced thermal model. Optional 3D temperature-boundary and power-driven replays are available.

Mesh, material-property, and fitted absorptivity settings can be carried between tabs during a GUI session. For later sessions, save and load calibration files: the mesh stage writes `mesh_calibration.json`; fit runs produce model or parameter JSON files. Example inputs are `cal/inputs/gui_fit_settings.json.example` and `cal/inputs/mesh_levels.json.example`.

See [GUI_WORKFLOW_NEW.md](./GUI_WORKFLOW_NEW.md) for detailed setup, stage handoff, input formats, saved-calibration reuse, and data-export instructions.

## Code layout

```text
thermal_simulation/
  gui_app_new.py                  # Current five-stage GUI
  main.py                         # GUI and legacy batch entry point
  legacy_gui/                     # Retained previous GUI
  simulation/
    analytical_validation.py      # Analytical benchmark cases
    laser_heating.py              # Full 3D FEniCS laser solver
    beam_temp_bc.py               # 3D prescribed-temperature solver
    Mesh.py                       # Mesh generation and refinement
    timestep.py                   # Solver and timestep helpers

mesh_convergence_gui.py           # GUI adapter for mesh convergence
multi_fit_gui.py                  # GUI adapter for absorptivity fitting
laser_heating_gui.py              # GUI adapter for power simulations
quarter_sim_laser_heating_gui.py  # GUI adapter for quarter-domain runs
ramp_optimizer_gui.py             # GUI adapter for ramp optimization

mesh_convergence_gui_model.py     # GUI-specific mesh-convergence runner
ramp_optimizer_gui_model.py       # GUI-specific ramp-optimizer model
manual/                           # Standalone comparison and tuning utilities
cal/                              # Example inputs and archived calibration runs
```

The GUI is an orchestration layer: adapters apply per-run settings and call the shared solver or fitting engines. The mesh-convergence and ramp-optimizer GUI models are separate GUI-specific implementations; the fit and quarter-domain adapters use their corresponding shared engines. The legacy GUI and its batch options are retained, but the staged workflow described above is the current graphical interface.

## Outputs and exports

Each workflow tab has an **Export data…** action. It creates a timestamped export folder with a manifest and available stage outputs, such as convergence summaries, calibration JSON, fit parameters, FEM arrays, comparison CSVs, or ramp scans. Saved mesh and absorptivity calibrations can be reused without rerunning those stages.

For standalone utilities and archived calibration runs, see [manual/README.md](./manual/README.md) and [cal/README.md](./cal/README.md).
