# New staged workflow GUI

The experimental GUI is `thermal_simulation/gui_app_new.py`. Its workflow adapters are:

- `mesh_convergence_gui.py`
- `multi_fit_gui.py`
- `laser_heating_gui.py`
- `quarter_sim_laser_heating_gui.py`
- `ramp_optimizer_gui.py`
- `mesh_convergence_gui_model.py` (a GUI-specific copy of the convergence runner)
- `ramp_optimizer_gui_model.py` (a GUI-specific copy with callable k(T), rho(T), cp(T), and emissivity)

The legacy GUI is retained under `thermal_simulation/legacy_gui/`. Standalone utilities are grouped under `manual/`; files that serve both as GUI backends and command-line programs remain at the project root so the adapters can load them. The mesh convergence and ramp optimizer GUI models are separate copies; their GUI adapters take per-run configuration. The fit and quarter-domain adapters load the shared engines with per-run settings. The full-domain solver is called through its Python API.

## Launching it

From `thermal-simulation-gui`, run `python thermal_simulation/gui_app_new.py`. To make it the GUI launched from `main.py`, change its import to:

```python
from gui_app_new import ThermalWorkflowGUI
```

Then keep the existing `root = tk.Tk()`, app construction, and `root.mainloop()` calls, using `ThermalWorkflowGUI(root)`.

## Fitting input

The fit tab accepts a JSON settings file. Start with `cal/inputs/gui_fit_settings.json.example`, replace the experiment file paths, and set the time columns, ramp ends, pyrometer emissivities, and fit/holdout flags for your data. The current settings are in `cal/inputs/gui_fit_settings_current.json`. Fit outputs are placed in the directory shown on the tab.

The mesh tab accepts an optional mesh-level JSON file. Start with `cal/inputs/mesh_levels.json.example` to edit the resolution ladder (`cells_across_beam`, surface-layer size, grading ratios, and cell cap). Leaving it blank uses the default ladder. Each level runs at the same time step, successive levels are compared, and the coarsest level meeting the existing surface, depth-profile, and gradient criteria is selected. A successful run writes `mesh_calibration.json` beside the convergence summary; Stage 4 and Stage 5 can load that file later. They can also load a legacy `local_mesh_convergence_summary.json` when its per-level `result.npz` files and `fem_stdout.log` files are still beside it.

Stage 4 and Stage 5 accept saved calibration paths directly. Choose **Use fitted absorptivity** / **Use fitted alpha**, then browse to a `final_fit.json`, `final_parameters_<model>.json`, or the saved `multi_fit_current_parameters.json` snapshot. Choose **Use converged mesh** / **Use mesh calibration**, then browse to `mesh_calibration.json` or a legacy convergence summary. These files load the fitted history law and selected mesh/material settings without running the fit or convergence stages again. Leaving a path blank uses the calibration from the current GUI session, if one exists.

When the fit completes, the GUI retains its fitted temperature and exposure-history law for downstream steps. The command-line fit outputs are archived under `cal/runs/`; `cal/models/multi_fit_current_parameters.json` records the selected prior fit.

Mesh convergence results, geometry, material equations, emissivity settings, and absorptivity functions are held in GUI workflow state for the lifetime of that GUI session. The power, fit, and ramp tabs use the carried thermal-property settings by default and expose controls for independent manual settings. The power tab can also apply the selected graded mesh parameters or use manual settings. The ramp optimizer can use the carried absorptivity function or the manual value. Each tab's clear action rebuilds its figure, which removes all plot and colorbar axes.

## Current scope

The ramp optimizer is axisymmetric, so its horizontal profile is radial. The mesh setting is carried to the full and quarter 3D laser solvers; the ramp optimizer has its own `nr`/`nz` resolution controls. Its GUI-specific model accepts temperature-dependent k, rho, Cp, and emissivity. The multi-fit reduced network still uses a constant emissivity in its lumped calibration; the FEM validation stage receives the selected temperature-dependent emissivity. Fitting still requires the files and dependencies required by the existing fitting pipeline.

The ramp tab accepts one or more target temperatures in Celsius, separated by commas (for example, `500, 600, 700`). It optimizes each target and compares their profiles, gradients, and evaluated rate candidates in one view. The rate-scan count is adjustable (default 16); more candidates improve the coarse search coverage but add runtime. The search objective can minimize total ramp-plus-hold time or maximize the feasible ramp rate. A power cap is entered as a percentage of the configured maximum laser power (default 25%). The gradient ROI diameter is independently settable (default 1.5 mm) and may be smaller than the beam diameter. The ramp tab also has a sample-thickness override (default 0.5 mm) that takes precedence over thickness from carried/saved mesh geometry. The two full 3D replays per target are optional and off by default; enabling them can add substantial runtime.

The default thermal-conductivity equation is the Ti phase-transition form `k_base - 0.001*(T-298) + (1.8 + 0.0065*(T-1160))/(1+exp(-(T-1160)/12))`. Temperature-dependent k, rho, and Cp are enabled by default in the mesh, power, and ramp tabs; disable the checkbox or edit the equation if using a different material model.

During mesh convergence, the status bar reports the active mesh level and the solver-reported percentage within that level. It resets for each mesh level; it is not an ETA or a percentage of total wall-clock runtime because finer levels can take much longer.

## Exporting data for other codes

After a workflow completes, use **Export data…** on that tab and choose a parent folder. The GUI creates a timestamped subfolder containing a `manifest.json` and stage-specific files. Mesh exports include the convergence run folder, level caches, summary tables, and mesh calibration. Fit exports include the fit run artifacts and selected fit JSON. Validation and FEM power exports include compressed numeric arrays (`*_arrays.npz`) and time-series CSV files when those arrays align with the solver time vector; FEM exports also include degree-of-freedom coordinates when available. Full/quarter comparisons export each solver's arrays plus a comparison CSV. Ramp exports include the optimizer scan, selected profile, summary JSON, replay time-series, and replay artifacts when enabled. NumPy arrays can be opened from Python with `numpy.load(path, allow_pickle=False)`.
