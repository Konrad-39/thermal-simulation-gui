# Calibration files and runs

- `inputs/` contains the current multi-fit settings and example fit and mesh-level settings.
- `models/` contains the selected fitted alpha-parameter snapshot.
- `runs/abs_fit_cv/` and `runs/abs_fit_cv_quad_oxide/` contain prior command-line `multi_fit.py` calibration outputs.
- `runs/full_vs_quarter_600C_legacy/` contains the prior solver-comparison outputs.

The settings JSON references experiment files by path. Keep those files reachable or update the paths in the JSON before fitting. `abs_fit_cv` and `abs_fit_cv_quad_oxide` at the project root are compatibility links to the archived run folders.
