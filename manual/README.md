# Manual command-line utilities

These scripts are standalone utilities and are not required to launch the staged GUI:

- `mesh_convergence.py` runs the independent command-line mesh convergence study.
- `compare_full_quarter_laser.py` compares full and quarter-domain FEM runs using the configured power and fit files.
- `optimizer_wrapper.py` is a small ramp-optimizer example.
- `thermal_prop_tuning.py` is the separate thermal-property fitting utility.

Several other command-line programs remain at the project root because the GUI imports them as shared engines. In particular, `multi_fit.py`, `bimodal_fit.py`, `quarter_sim_laser_heating.py`, and `ramp_optimizer.py` are also used by GUI adapters.

Run these scripts from the project's FEniCS environment. The fit and comparison scripts still use the configured data paths, so check those paths before starting a run.
