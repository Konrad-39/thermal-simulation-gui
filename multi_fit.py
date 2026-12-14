#!/usr/bin/env python3
"""
Effective-absorptivity fit + 3D FEM validation, one script.

  MODE = "FINAL" (default): the "just get it done" pipeline
      1. Stage A/B calibration (cached).
      2. Fit a small ladder of alpha(T) models on the TRAINING files (six-node
         surrogate), pick the simplest within FINAL_PICK_TOL_K of the best.
      3. Auto-detect files whose power/temperature records are trimmed so the plate
         is already hot at t=0, and fit a per-file "pre-roll" time (missing early
         heating) so FEM and surrogate can start from ambient.
      4. Run the 3D FEM with the fitted law on the training files, then refine the
         law with output space mapping (target = data - (FEM - surrogate)) for
         SPACE_MAP_ITERS iterations, so the FEM itself, not just the surrogate,
         is pulled onto the data.
      5. Run the FEM on the HELD-OUT files with the final law (pure prediction).
      Outputs: final_summary.csv, final_fit.json, final_overview.png, per-file
      FEM plots (fem_temperature_fit.png under final/<tag>/<file>/).

  MODE = "ALIGN": surrogate-only (minutes, no FEM). Scans a time offset between the
      power and temperature records for each file and reports the RMSE vs offset.
      Large ramp error with small hold error usually means a timing offset.

  MODE = "FREEALPHA": surrogate-only, parallel. Fits a model-free alpha(t) to each file:
      the best ANY absorptivity law could do with the frozen thermal model.

  MODE = "INSPECT": no FEM, seconds to run. Raw power/temperature records, pyrometer
      floor, and the laser energy each file needs to reach 200/300/400/600 C.

  MODE = "SCALE": surrogate-only (~10-15 min). Scales k(T) and rho*cp(T) by constants and fits
      one shared alpha(T) to all files: tests whether a thermal-scale error is what alpha is
      absorbing.

  Other modes: "DIAGNOSE", "FEM", "CV" (details below).

  MODE = "DIAGNOSE" (default): frozen-network checks, model-free alpha(t),
      and single-file T_LINEAR fits under {ambient start, file initial temp}
      x {convection values}, with residual plots. If these cannot reach a few K
      per file, NO alpha law will extrapolate and the thermal model / inputs
      are the problem.
  MODE = "FEM": runs the 3D FEM on your files and compares it with the data:
      (a) Stage A constant-alpha FEM vs measurement (is the FEM itself close?),
      (b) a six-node fit of FEM_FIT_MODEL injected into the FEM (your Stage D),
          reporting six-node RMSE vs FEM RMSE per file.
  MODE = "CV": the leave-one-out / hold-out cross-validation.

Built ON TOP of your existing script (BASE_SCRIPT below). It re-uses that
file's FEM Stage A, six-node network + surface-closure calibration (Stage B),
six-node solver, absorptivity law and Stage-D FEM validation, so the law
fitted here is parameter-for-parameter compatible with your existing Stage D.

What is different from the existing workflow
  1. Many profiles are fitted jointly (e.g. 400/600/900/1000 C) and one is HELD
     OUT. In "LOO" mode every profile takes a turn as the held-out one, which
     tells you how well alpha extrapolates both to a hotter file (hold out
     1000 C) and a colder one (hold out 400 C) -- the thing you actually care
     about.
  2. Several nested models are compared BY HELD-OUT ERROR, not training error:
         T_LINEAR              alpha(T) = a_mid + slope*(T-T_mid)             2 params
         T_QUAD                + curvature                                    3
         T_LINEAR_PHASE        + logistic step at the alpha->beta transition  3
         T_LINEAR_OXIDE        + Arrhenius dose, response dA*(1-exp(-u^p))    5
         T_LINEAR_OXIDE_PHASE  both                                           6
         T_LINEAR_OXIDE_CONST  dose rate independent of T (negative control)  4
     All are restrictions of the law already in your script, with p fixed at
     0.5 (parabolic growth) and Ea FITTED (identifiable once several hold
     temperatures are fitted together).
  3. Per-file settings: pyrometer emissivity SETTING (instrument setting used
     for that file; the forward model converts true->apparent temperature) and
     thermal total emissivity `eps_total`. These are different things: only
     change `eps_total` if the physical surface differs between files.
  4. Every run starts from ambient at t=0 with the whole power file. The
     `fit_initial_temp_C` shortcut is NOT used; the fit window alone excludes
     the sub-pyrometer-range part of the data.
  5. Calibration caches live in a folder keyed by the calibration emissivity
     and convection coefficient, so stale Stage A/B results cannot be reused
     after those change.

Outputs (OUTPUT_DIR)
  cv_summary.csv / cv_table.csv     per-(model, fold, experiment) metrics
  cv_parameters.csv                 fitted parameters + alpha(T) per fold
  cv_heldout_rmse.png               held-out RMSE by model and file
  alpha_models_<model>.png          alpha(T) per fold (spread = extrapolation
                                    uncertainty) + alpha along each trajectory
  heldout_<model>_<fold>.png        held-out prediction vs data
  free_alpha_diagnostic.png         model-free alpha(t) per file (see below)
  final_parameters_<model>.json     all-data fit in the 13-vector layout used
                                    by your Stage D (x13) plus T_ref

Run:  python multi_fit.py
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import importlib.util
import json
import math
import multiprocessing as mp
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import qmc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================ USER SETTINGS ============================

# Your existing script (the long one with Stage A/B/C/D). EDIT THIS PATH.
BASE_SCRIPT = Path("/home/kmuly/Thermal-sim-github/thermal-simulation-gui/"
                   "bimodal_fit.py")
OUTPUT_DIR = Path("/home/kmuly/Thermal-sim-github/thermal-simulation-gui/"
                  "cal/runs/abs_fit_cv_quad_oxide")

POWER_ROOT = Path("/home/kmuly/Thermal-sim-github/thermal-simulation-gui/"
                  "thermal_simulation/example_in")
DATA_ROOT = Path("/mnt/c/Users/kmuly/OneDrive - Johns Hopkins/HELP/"
                 "High Temp Paper stuff/HL_data_Model_cal")

# One entry per file. Add duplicates at the same temperature as separate
# entries with unique names. Required: name, ramp_end_s, pyro_eps_setting,
# power_file, temp_file. Optional per-file overrides: eps_total, and any key
# of EXPERIMENT_DEFAULTS (e.g. temp_time_col, fit_min_temp_C, fit_start_s).
#   pyro_eps_setting : emissivity dialled into the pyrometer for THAT file
#   eps_total        : physical total emissivity for the thermal losses
#                      (default EPS_TOTAL_DEFAULT; change only if the surface
#                      itself is different, not because the instrument setting is)
EXPERIMENTS = [
    # fit_min_temp_C: from the free-alpha overlay table. Readings within ~150-200 K of the
    # pyrometer floor are contaminated (alpha pinned at 0.9-0.98 there); the files agree above these.
    {"name": "profile_1000C", "ramp_end_s": 62.0, "pyro_eps_setting": 0.35, "fit_min_temp_C": 450,
     "power_file": POWER_ROOT / "1mmTi_1000_60-30_e0.35_processed.csv",
     "temp_file": DATA_ROOT / "1mmTi_1000_60-30_e0.35.csv"},

    # 30 s ramp + 30 s hold (file name 30-30), same as the 600/400 files
    {"name": "profile_900C", "ramp_end_s": 32.0, "pyro_eps_setting": 0.35, "fit_min_temp_C": 350,
     "power_file": POWER_ROOT / "1mmTi_900_30-30_e0.35_processed.csv",
     "temp_file": DATA_ROOT / "1mmTi_900_30-30_e0.35.csv"},

    {"name": "profile_600C", "ramp_end_s": 32.0, "pyro_eps_setting": 0.35, "fit_min_temp_C": 350,
     "power_file": POWER_ROOT / "1mmTi_600_30-30_e0.35_processed.csv",
     "temp_file": DATA_ROOT / "1mmTi_600_30-30_e0.35.csv"},

    # pyrometer was set to 0.2 for this file; eps_total (physical) stays at the default
    {"name": "profile_400C", "ramp_end_s": 62.0, "pyro_eps_setting": 0.2, "fit_min_temp_C": 370,
     "power_file": POWER_ROOT / "1mmTi_400_60-30_e0.2_processed.csv",
     "temp_file": DATA_ROOT / "1mmTi_400_60-30_e0.2.csv"},
]

EXPERIMENT_DEFAULTS = {
    "power_has_header": False, "power_time_col": 0, "power_value_col": 1,
    "power_is_watts": False,
    "temp_has_header": True, "temp_time_col": "t_rel_s",
    "temp_value_col": "T_used_C", "temp_unit": "C",
    "power_time_offset_s": 0.0, "temp_time_offset_s": 0.0,
    "fit_start_s": 3.0, "fit_end_s": None,
    "use_in_fit": True,
    "fit_min_temp_C": 200,
    "fit_initial_temp_C": None,      # None -> ambient start
}
PEAK_POWER_W = 300.0

# ---- Pyrometer floor ----
# The pyrometer outputs a constant "floor" (172-247 C here) while the plate is still
# cold. Samples near the floor are NOT plate temperature. The fit window starts only
# once the reading is at least FLOOR_MARGIN_C above the file's floor.
AUTO_FIT_MIN_FROM_FLOOR = True
FLOOR_MARGIN_C = 170.0   # only for files without an explicit fit_min_temp_C

# ---- Mode ----
MODE = "FINAL"                   # fit the consistent pair (600/900 C), predict 1000/400 C in the FEM. Also "NUISANCE", "POWERSCALE", "FREEALPHA", ...
ALIGN_TAUS = list(np.arange(-6.0, 6.01, 1.0))   # s; shift APPLIED to the temperature times (same meaning as temp_time_offset_s)
# Start each simulation at the file's fit_initial_temp_C (as your old script did)
# instead of ambient at t=0. Compared head-to-head in DIAGNOSE; used by CV if True.
USE_FILE_INITIAL_TEMP = False
DIAG_H_VALUES = [0.0, 12.0]      # convection values tried in DIAGNOSE (lumped model only)
DIAG_N_STARTS = 3

# ---- FINAL mode ----
# NUISANCE/POWERSCALE showed 600 C and 900 C are mutually consistent (power scale 0.99/1.00, 7-9 K)
# while 1000 C and 400 C each need +17 % / +24 % absorbed power that neither a power trend nor a
# pyrometer-setting change explains. So: calibrate on the consistent pair, PREDICT the other two.
HOLDOUT_NAMES = ["profile_1000C" ]   # predicted, never fitted. [] = fit everything "profile_400C"
FINAL_MODELS = ["T_LINEAR_OXIDE", "T_QUAD_OXIDE"]   # two training files: keep the ladder small, "T_QUAD", "T_LINEAR", 
FINAL_N_STARTS = 40
FINAL_PICK_TOL_K = 1.0           # choose the simplest model within this of the best train RMSE
FINAL_FIT_DT_S = 0.05            # polish/refit dt (matches Stage D's six-node dt)
SPACE_MAP_ITERS = 2              # FEM-informed refits (each costs one FEM pass over training files)
FEM_RUN_HELDOUT = True
# Pre-roll: some files are trimmed so the plate is already hot when the record starts.
# "AUTO" = detect (see start check), [] = never, or a list of file names to force.
PREROLL_FILES = []     # "AUTO" gave false positives (pyrometer floor readings at 0 W); leave empty
PREROLL_MAX_S = 60.0

# ---- FEM mode ----
FEM_FIT_MODEL = "T_QUAD_OXIDE"       # law fitted on the six-node model then run live in the FEM
FEM_FIT_SCOPE = "PER_FILE"       # "PER_FILE": fit each file alone, FEM on that file
                                 # "HOLDOUT" : fit on all but HOLDOUT_NAMES, FEM on the held-out files
                                 # "ALL"     : fit on all files, FEM on every file
FEM_RUN_NAMES = None             # None = all eligible files; or a list of names (limits FEM cost)
FEM_N_STARTS = 4

# ---- Cross-validation ----
# "LOO"   : every file is held out once (plus a final all-data fit).
# "FIXED" : only the files in HOLDOUT_NAMES are held out (one fold).
CV_MODE = "LOO"
FIT_ALL_FINAL = True

MODELS_TO_RUN = ["T_LINEAR", "T_QUAD", "T_LINEAR_OXIDE", "T_QUAD_OXIDE"]
MODEL_LIBRARY = {
    #                       history  kinetics     phase  curvature fit_ea fit_p
    "T_LINEAR":             dict(history=False, kinetics="ARRHENIUS", phase=False, curvature=False, fit_ea=False, fit_p=False),
    "T_QUAD":               dict(history=False, kinetics="ARRHENIUS", phase=False, curvature=True,  fit_ea=False, fit_p=False),
    "T_LINEAR_PHASE":       dict(history=False, kinetics="ARRHENIUS", phase=True,  curvature=False, fit_ea=False, fit_p=False),
    "T_LINEAR_OXIDE":       dict(history=True,  kinetics="ARRHENIUS", phase=False, curvature=False, fit_ea=True,  fit_p=False),
    # Quadratic equilibrium baseline + activated cumulative surface-history state
    # (lumped state, not an oxide-depth calculation). Ea fixed to limit Ea/k_ref correlation.
    "T_QUAD_OXIDE":         dict(history=True,  kinetics="ARRHENIUS", phase=False, curvature=True,  fit_ea=False, fit_p=False),
    "T_LINEAR_OXIDE_PHASE": dict(history=True,  kinetics="ARRHENIUS", phase=True,  curvature=False, fit_ea=True,  fit_p=False),
    "T_QUAD_OXIDE_PHASE":   dict(history=True,  kinetics="ARRHENIUS", phase=True,  curvature=True,  fit_ea=True,  fit_p=False),
    "T_LINEAR_OXIDE_CONST": dict(history=True,  kinetics="CONSTANT",  phase=False, curvature=False, fit_ea=False, fit_p=False),
}
EA_FIXED_KJ_MOL = 205.0          # used only when fit_ea=False
HISTORY_P_FIXED = 0.5            # parabolic growth; set fit_p=True in a model to fit it
T_MID_K = 800.0                  # alpha is parameterised as a_mid at this T
PHASE_T_K = 1160.0               # same transition location as your cp/k equations
PHASE_WIDTH_K = 10.0

# ---- Alpha bounds ----
ALPHA_MIN, ALPHA_MAX = 0.02, 0.98
ALPHA_SATURATION = "SMOOTH"      # keeps gradients alive outside the bounds (CLIP can stall at a bound)

# ---- Thermal / emissivity settings ----
EPS_TOTAL_DEFAULT = 0.35         # thermal total emissivity used in the fit
EPS_CAL = 0.35                   # emissivity used for the FEM Stage A / Stage B calibration
H_CONV = 0.0                     # W/m^2/K, natural convection. Try 10-15 and compare CV error.
PYRO_FORWARD = True
PYRO_LAMBDA_UM = 2.0
PYRO_ACTUAL_MODEL = "CONSTANT"   # "CONSTANT" or "FUNCTION" (base.eps_ti_2um)
PYRO_ACTUAL_CONSTANT = 0.35      # true spectral emissivity at 2 um (physical, same for all files)

# ---- Optimiser ----
N_STARTS = 8                     # start 1 = defaults, rest = Latin hypercube over bounds
MAX_NFEV = 60
LOSS = "linear"                  # "linear" recommended; robust losses ignore systematic misfit
ROBUST_F_SCALE = 0.1
TEMP_TOL_K = 1.0
# RAMP_HOLD_WEIGHTS = (0.5, 0.5)   # within each file; files are weighted equally
PRIOR_WEIGHT = 0.05              # tiny ridge toward defaults (normalised by bound range)
SEED = 17
FIT_DT_S = 0.1                   # six-node dt during fitting (final metrics use base dt)
N_WORKERS = 4                    # processes (folds/models run in parallel; needs fork, i.e. Linux/WSL)
# Relative weights between experimental profiles.
# The 400 C file gets less influence because of its measurement noise.
PROFILE_WEIGHTS = {
    "profile_1000C": 1.0,
    "profile_900C":  1.0,
    "profile_600C":  1.0,
    "profile_400C":  1.0,
}

# Relative weighting of ramp versus hold within each profile.
RAMP_HOLD_WEIGHTS = (0.5, 0.5)
# ---- Diagnostics / validation ----
RUN_FREE_ALPHA_DIAGNOSTIC = False  # model-free alpha(t) per file (slow; useful in DIAGNOSE mode)
FREE_ALPHA_KNOTS = 16
RUN_FEM_CHECK = False              # run your Stage D FEM for held-out files
FEM_CHECK_MODEL = "T_LINEAR_OXIDE_PHASE"

# ============================ END USER SETTINGS ============================


base = None     # the existing script, loaded at run time
CTX = {}        # shared read-only state; inherited by forked workers
BASE_DT = 0.05

_C2 = 1.438776877e-2   # h*c/k_B [m K]


# ============================ BASE-MODULE PLUMBING ============================

def load_base(path):
    """Load your existing script. One runtime patch (your file on disk is untouched):
    run_fem sets the FEM's placeholder absorptivity to the raw ambient coefficient
    am0, which can exceed 1 and fails the FEM's 0-1 validation. The placeholder is
    overwritten before every solve, so we just clip it."""
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"BASE_SCRIPT not found: {path}")
    src = path.read_text(encoding="utf-8")
    target = 'p["absorptivity"] = float(m1_pr["am0"])'
    if target in src:
        src = src.replace(
            target, 'p["absorptivity"] = float(min(max(m1_pr["am0"], 0.01), 0.99))')
    else:
        print("NOTE: placeholder-absorptivity line not found in BASE_SCRIPT; "
              "if the FEM complains 'Absorptivity must be between 0 and 1', clip that line yourself.")
    import types
    mod = types.ModuleType("absfit_base")
    mod.__file__ = str(path)
    sys.modules["absfit_base"] = mod
    exec(compile(src, str(path), "exec"), mod.__dict__)
    return mod


def configure_base_once():
    base.PEAK_POWER_W = float(PEAK_POWER_W)
    base.EXPERIMENT_DEFAULTS.update(EXPERIMENT_DEFAULTS)
    base.EMISSIVITY = float(EPS_CAL)
    base.CONVECTION = float(H_CONV)
    base.ALPHA_MIN, base.ALPHA_MAX = float(ALPHA_MIN), float(ALPHA_MAX)
    base.ALPHA_SATURATION = ALPHA_SATURATION
    base.TEMP_LAW = "ANCHORED_MONOTONE"      # theta = (T - 298 K)/1000
    base.TEMP_RESPONSE_ORDER = 2
    base.HISTORY_EXPONENT_FIXED = float(HISTORY_P_FIXED)
    base.PYROMETER_FORWARD_MODEL = bool(PYRO_FORWARD)
    base.PYROMETER_WAVELENGTH_UM = float(PYRO_LAMBDA_UM)
    base.PYROMETER_ACTUAL_EMISSIVITY_MODEL = PYRO_ACTUAL_MODEL
    base.PYROMETER_ACTUAL_EMISSIVITY_CONSTANT = float(PYRO_ACTUAL_CONSTANT)
    base.ALLOW_LEGACY_STAGE_A_CACHE = False
    base.REUSE_STAGE_A = True
    base.USE_SURFACE_CLOSURE = True


def configure_base_for_model(cfg, tref):
    if not cfg["history"]:
        base.HISTORY_MODEL = "NONE"
    elif cfg["kinetics"] == "CONSTANT":
        base.HISTORY_MODEL = "CONSTANT_DOSE"
    else:
        base.HISTORY_MODEL = "ARRHENIUS_DOSE"
    base.ABSORPTIVITY_MODEL = "PHASE_BIMODAL" if cfg["phase"] else "LEGACY"
    base.T_REF_K = float(tref)


def load_experiments():
    exps = []
    for cfg in EXPERIMENTS:
        for key in ("ramp_end_s", "pyro_eps_setting"):
            if cfg.get(key) is None:
                raise ValueError(f"[{cfg['name']}] set '{key}' in EXPERIMENTS.")
        passthrough = {k: v for k, v in cfg.items()
                       if k not in ("eps_total", "pyro_eps_setting")}
        if AUTO_FIT_MIN_FROM_FLOOR and "fit_min_temp_C" not in cfg:
            c = dict(EXPERIMENT_DEFAULTS); c.update(cfg)
            _, y_raw = base.read_columns(c["temp_file"], c["temp_has_header"],
                                         c["temp_time_col"], c["temp_value_col"])
            floor_C = float(np.median(y_raw[:20])) - (273.15 if str(c["temp_unit"]).upper() == "K" else 0.0)
            thr = max(float(EXPERIMENT_DEFAULTS["fit_min_temp_C"]), floor_C + FLOOR_MARGIN_C)
            passthrough["fit_min_temp_C"] = thr
            print(f"[{cfg['name']}] pyrometer floor ~{floor_C:.0f} C -> fit starts once T >= {thr:.0f} C")
        e = base.load_experiment(passthrough)
        e["eps_total"] = float(cfg.get("eps_total", EPS_TOTAL_DEFAULT))
        e["pyro_eps_setting"] = float(cfg["pyro_eps_setting"])
        e["use_in_fit"] = True
        exps.append(e)
        n_r = int(np.sum(e["tfit"] <= e["ramp_end_s"]))
        print(f"{e['name']}: start T {e['fit_initial_temp_K'] - 273.15:.1f} C "
              f"({'used' if USE_FILE_INITIAL_TEMP else 'ignored: ambient start'}), fit window {e['fit_lo']:.1f}-{e['fit_hi']:.1f} s "
              f"({n_r} ramp / {len(e['tfit']) - n_r} hold pts), "
              f"pyro setting {e['pyro_eps_setting']:.2f}, "
              f"eps_total {e['eps_total']:.2f}, "
              f"T range {e['yfit'].min() - 273.15:.0f}-{e['yfit'].max() - 273.15:.0f} C")
        _start_check(e)
        if len(e["tfit"]) - n_r < 10:
            print(f"   WARNING [{e['name']}]: only {len(e['tfit']) - n_r} fit points after "
                  f"ramp_end_s={e['ramp_end_s']}. The hold is effectively NOT fitted; "
                  "check ramp_end_s (it is in the temperature file's time axis).")
    names = [e["name"] for e in exps]
    if len(set(names)) != len(names):
        raise ValueError("Experiment names must be unique.")
    return exps


def _start_check(e):
    """Is the plate plausibly at ambient when the power file begins?"""
    p0, t_p0 = float(e["power"][0]), float(e["tp"][0])
    t_t0, T_t0 = float(e["tt"][0]), float(e["temp"][0])
    print(f"   start check: power file starts t={t_p0:.2f} s at {p0:.1f} W "
          f"({100 * p0 / PEAK_POWER_W:.0f}% of peak); first temperature sample "
          f"t={t_t0:.2f} s reads {T_t0 - 273.15:.0f} C")
    flags = []
    if p0 > 0.05 * PEAK_POWER_W:
        flags.append("power is already on at the first power sample")
    if abs(t_p0 - t_t0) > 1.0:
        flags.append(f"power and temperature files start {abs(t_p0 - t_t0):.1f} s apart")
    e["start_flag"] = bool(flags)
    if flags:
        print("   WARNING: " + "; ".join(flags) + ". If these files are trimmed to the "
              "pyrometer-valid window, the plate is NOT at ambient at t=0 and an ambient start "
              "will under-predict temperature (that is what fit_initial_temp_C was patching). "
              "Check how the *_processed.csv power file was aligned.")


def calibrate(exps):
    """Stage A (FEM, constant alpha) + Stage B (network + kappa), cached in a
    folder keyed by the calibration emissivity / convection."""
    cal_dir = OUTPUT_DIR / f"calibration_eps{EPS_CAL:g}_h{H_CONV:g}"
    cal_dir.mkdir(parents=True, exist_ok=True)
    base.OUTPUT_DIR = cal_dir
    base.CALIBRATION_CACHE_DIR = cal_dir
    base.FEM_VALIDATION_DIR = OUTPUT_DIR / "fem_validation"
    base.EMISSIVITY = float(EPS_CAL)
    base.CONVECTION = float(H_CONV)

    names = [e["name"] for e in exps]
    cj = cal_dir / "stage_B_network" / "network_corrections.json"
    kj = cal_dir / "stage_B_network" / "surface_closure.json"
    table_path = cal_dir / "property_table.npz"
    network_raw = base.build_network()

    cached_ok = False
    if cj.exists() and kj.exists():
        try:
            c = json.loads(cj.read_text(encoding="utf-8"))
            k = json.loads(kj.read_text(encoding="utf-8"))
            cached_ok = (c.get("profile_names") == names
                         and k.get("profile_names") == names
                         and abs(float(c["fem_cal_alpha"]) - base.FEM_CAL_ALPHA) < 1e-12
                         and c.get("mesh_sig") == base.mesh_signature(base.FEM_MESH_CAL)
                         and (table_path.exists() or not base.USE_TEMP_DEP_PROPERTIES))
        except Exception as exc:
            print(f"Stage B cache unreadable ({exc}); recalibrating.")
    if cached_ok:
        if base.USE_TEMP_DEP_PROPERTIES:
            tab = np.load(table_path)
            base.set_property_table({kk: tab[kk] for kk in tab.files})
        corr = np.array([float(c["corrections"][n]) for n in base.CORR_NAMES])
        network = base.apply_corrections(network_raw, corr)
        kappa = float(k["kappa"])
        print("Reusing Stage A/B calibration from", cal_dir)
    else:
        A = [base.stage_a(e) for e in exps]
        corr, _ = base.fit_network_corrections(network_raw, exps, A)
        network = base.apply_corrections(network_raw, corr)
        kappa = base.fit_surface_closure(network, exps, A)
        if kappa is None:
            raise RuntimeError("Surface closure unavailable (FEM top-surface data missing).")
    if base.USE_TEMP_DEP_PROPERTIES and base.PROPERTY_TABLE is None:
        raise RuntimeError("Property table not loaded.")
    lo_k, hi_k = base.KAPPA_BOUNDS
    print(f"Stage B: kappa = {kappa:.3f}")
    if kappa <= lo_k * 1.05 or kappa >= hi_k * 0.95:
        print("  WARNING: kappa is at a bound -> the six-node surface closure is a poor "
              "match to the FEM; fix calibration before trusting any alpha fit.")
    return network, kappa


# ============================ FORWARD MODEL HELPERS ============================

def apparent_T(T_true, e):
    """Fixed-emissivity 2-um pyrometer reading of true temperature T_true,
    using THIS file's emissivity setting."""
    T = np.asarray(T_true, float)
    if not PYRO_FORWARD:
        return T.copy()
    if PYRO_ACTUAL_MODEL == "FUNCTION":
        eps_act = np.asarray(base.eps_ti_2um(T), float)
    else:
        eps_act = np.full_like(T, float(PYRO_ACTUAL_CONSTANT))
    lam = float(PYRO_LAMBDA_UM) * 1e-6
    ratio = eps_act / float(e["pyro_eps_setting"])
    x = _C2 / (lam * np.maximum(T, 1.0))
    x_app = np.log1p(np.expm1(np.clip(x, 1e-12, 700.0)) / ratio)
    return _C2 / (lam * x_app)


def predict(x, e, network, kappa, tout, dt, alpha_func=None):
    """Six-node solve for experiment e with THIS file's thermal emissivity."""
    old_dt, old_eps = base.LUMPED_DT_S, base.EMISSIVITY
    base.LUMPED_DT_S, base.EMISSIVITY = float(dt), float(e["eps_total"])
    T0 = e["fit_initial_temp_K"] if USE_FILE_INITIAL_TEMP else None
    try:
        return base.simulate(x, e["tp"], e["power"], tout, network,
                             surface_kappa=kappa, alpha_func=alpha_func,
                             initial_temp_K=T0)
    finally:
        base.LUMPED_DT_S, base.EMISSIVITY = old_dt, old_eps


def harmonic_tref(train):
    T = np.concatenate([e["yfit"] for e in train])
    return float(1.0 / np.mean(1.0 / np.maximum(T, 1.0)))


# ============================ PARAMETERISATION ============================
# Optimiser variables (z) are mapped to the 13-element vector x13 used by the
# base script:  [am0, am1, dA, am2, log_k_ref, Ea_kJ, dA_T, p,
#                phase_dAlpha, phase_dSlope, phase_T, phase_w, kinetic_slope]
# alpha_raw(T) = a_mid + slope*(th-th_m) + curv*(th-th_m)^2,  th=(T-298)/1000
# so a_mid is the value at T_MID_K (well constrained), not at ambient.

ZNAMES = ["a_mid", "slope", "curv", "dA", "log_k", "Ea", "p", "d_beta"]
Z0 = dict(a_mid=0.45, slope=0.20, curv=0.0, dA=0.05, log_k=math.log(0.02),
          Ea=205.0, p=0.5, d_beta=0.0)
ZLO = dict(a_mid=0.05, slope=-1.5, curv=-2.0, dA=-0.5, log_k=math.log(1e-5),
           Ea=80.0, p=0.3, d_beta=-0.4)
ZHI = dict(a_mid=0.95, slope=1.5, curv=1.75, dA=0.25, log_k=math.log(1.0),
           Ea=350.0, p=1.0, d_beta=0.4)


def free_names(cfg):
    names = ["a_mid", "slope"]
    if cfg["curvature"]:
        names.append("curv")
    if cfg["history"]:
        names += ["dA", "log_k"]
        if cfg["kinetics"] == "ARRHENIUS" and cfg["fit_ea"]:
            names.append("Ea")
        if cfg["fit_p"]:
            names.append("p")
    if cfg["phase"]:
        names.append("d_beta")
    return names


def build_x13(zd, cfg):
    th_m = (T_MID_K - base.AMBIENT_K) / 1000.0
    s, c = zd["slope"], (zd["curv"] if cfg["curvature"] else 0.0)
    x = np.zeros(13)
    x[0] = zd["a_mid"] - s * th_m + c * th_m ** 2          # am0
    x[1] = s - 2.0 * c * th_m                               # am1
    x[2] = zd["dA"] if cfg["history"] else 0.0              # dA
    x[3] = c                                                # am2
    x[4] = zd["log_k"]
    x[5] = zd["Ea"] if (cfg["history"] and cfg["fit_ea"]) else EA_FIXED_KJ_MOL
    x[6] = 0.0
    x[7] = zd["p"] if cfg["fit_p"] else HISTORY_P_FIXED
    x[8] = zd["d_beta"] if cfg["phase"] else 0.0
    x[9] = 0.0
    x[10], x[11] = PHASE_T_K, PHASE_WIDTH_K
    x[12] = 0.0
    return x


def alpha_dose_free(T_K, x):
    return base.absorptivity(float(T_K), 0.0, x[0], x[1], x[2], x[3], x[6],
                             x[7], x[8], x[9], x[10], x[11])


# ============================ FIT PROBLEM ============================

def shifted(e, pre):
    """Copy of experiment e with `pre` seconds of linear power ramp (0 -> first
    power sample) prepended and all times shifted, so the run can start at ambient."""
    if pre <= 1e-6:
        return e
    d = dict(e)
    d["tp"] = np.r_[0.0, e["tp"] + pre]
    d["power"] = np.r_[0.0, e["power"]]
    for k in ("tt", "tfit"):
        d[k] = e[k] + pre
    for k in ("fit_lo", "fit_hi", "t_end", "ramp_end_s", "metrics_start"):
        d[k] = e[k] + pre
    d["overlap"] = (e["overlap"][0] + pre, e["overlap"][1] + pre)
    return d


def preroll_init(e):
    tp, pw = e["tp"], e["power"]
    k = int(np.clip(np.searchsorted(tp, tp[0] + 5.0), 1, len(tp) - 1))
    slope = (pw[k] - pw[0]) / max(tp[k] - tp[0], 1e-9)
    if slope <= 1e-6:
        return 10.0
    return float(np.clip(pw[0] / slope, 1.0, PREROLL_MAX_S))


class Problem:
    def __init__(self, cfg, train, network, kappa, preroll_names=(), targets=None,
                 z_start=None, pscale_names=(), pyro_names=(), power_scales=None, emissivity_scales=None):
        self.cfg, self.train = cfg, train
        self.network, self.kappa = network, kappa
        self.targets = targets or {}
        self.tref = harmonic_tref(train)
        self.power_scales = power_scales or {}
        self.emissivity_scales = emissivity_scales or {}
        
        names = free_names(cfg)
        zd = [Z0[n] for n in names]
        lo = [ZLO[n] for n in names]
        hi = [ZHI[n] for n in names]
        self.pre_names = [e["name"] for e in train if e["name"] in set(preroll_names)]
        for e in train:
            if e["name"] in self.pre_names:
                p0 = preroll_init(e)
                names.append("pre:" + e["name"])
                zd.append(p0); lo.append(0.0); hi.append(max(PREROLL_MAX_S, 3.0 * p0))
        self.pscale_names = [e["name"] for e in train if e["name"] in set(pscale_names)]
        for n in self.pscale_names:
            names.append("ps:" + n)
            zd.append(1.0); lo.append(POWERSCALE_BOUNDS[0]); hi.append(POWERSCALE_BOUNDS[1])
        self.pyro_names = [e["name"] for e in train if e["name"] in set(pyro_names)]
        for e in train:
            if e["name"] in self.pyro_names:
                names.append("pe:" + e["name"])
                zd.append(float(e["pyro_eps_setting"])); lo.append(PYRO_EFF_BOUNDS[0]); hi.append(PYRO_EFF_BOUNDS[1])
        self.free = names
        self.z_default = np.array(zd, float)
        self.z0 = self.z_default.copy() if z_start is None else np.asarray(z_start, float)
        self.lo, self.hi = np.array(lo, float), np.array(hi, float)
        self.span = self.hi - self.lo
        configure_base_for_model(cfg, self.tref)

    def zdict(self, z):
        d = dict(Z0)
        d.update({n: float(v) for n, v in zip(self.free, z)
                  if not (n.startswith("pre:") or n.startswith("ps:") or n.startswith("pe:"))})
        return d

    def pyro_map(self, z):
        return {n[3:]: float(v) for n, v in zip(self.free, z) if n.startswith("pe:")}

    def scale_map(self, z):
        return {n[3:]: float(v) for n, v in zip(self.free, z) if n.startswith("ps:")}

    def pre_map(self, z):
        return {n[4:]: float(v) for n, v in zip(self.free, z) if n.startswith("pre:")}

    def x_from_z(self, z):
        return build_x13(self.zdict(z), self.cfg)

    def residuals(self, z):
        x = self.x_from_z(z)
        pm = self.pre_map(z)
        sm = self.power_scales
        em = self.emissivity_scales
        parts = []

        total_weight = sum(
            PROFILE_WEIGHTS.get(e["name"], 1.0)
            for e in self.train
        )

        for e in self.train:
            w_exp = PROFILE_WEIGHTS.get(e["name"], 1.0) / total_weight
            es = shifted(e, pm.get(e["name"], 0.0))

            if e["name"] in sm:
                es = dict(es)
                es["power"] = es["power"] * sm[e["name"]]

            if e["name"] in em:
                es = dict(es)
            # Preserve your existing emissivity correction here.
                es["pyro_eps_setting"] = em[e["name"]]
            out = predict(x, es, self.network, self.kappa, es["tfit"], FIT_DT_S)
            y = self.targets.get(e["name"], e["yfit"])
            err = apparent_T(out[1], es) - y
            err = np.nan_to_num(err, nan=1e3, posinf=1e3, neginf=-1e3)
            ramp = es["tfit"] <= es["ramp_end_s"]
            for mask, wr in ((ramp, RAMP_HOLD_WEIGHTS[0]),
                             (~ramp, RAMP_HOLD_WEIGHTS[1])):
                n = int(mask.sum())
                if n:
                    parts.append(err[mask] / TEMP_TOL_K * np.sqrt(w_exp * wr / n))
        parts.append(PRIOR_WEIGHT * (z - self.z_default) / self.span)
        return np.concatenate(parts)


def fit_problem(prob, n_starts, seed):
    lo, hi = prob.lo, prob.hi
    starts = [prob.z0.copy()]
    if n_starts > 1:
        lhs = qmc.LatinHypercube(d=len(lo), seed=seed).random(n_starts - 1)
        starts += [lo + u * (hi - lo) for u in lhs]
    best, rows = None, []
    eps = 1e-6 * (hi - lo)
    for i, z0 in enumerate(starts):
        z0 = np.clip(z0, lo + eps, hi - eps)
        try:
            res = least_squares(prob.residuals, z0, bounds=(lo, hi),
                                x_scale="jac", loss=LOSS, f_scale=ROBUST_F_SCALE,
                                max_nfev=MAX_NFEV, diff_step=1e-4)
        except Exception as exc:
            rows.append({"start": i, "error": str(exc)})
            continue
        J = float(np.sum(prob.residuals(res.x) ** 2))
        rows.append({"start": i, "objective": J, "nfev": int(res.nfev),
                     **{n: float(v) for n, v in zip(prob.free, res.x)}})
        if best is None or J < best[1]:
            best = (res.x.copy(), J)
    if best is None:
        details = "\n".join(
            f"  Start {r['start']}: {r.get('error', 'unknown error')}"
            for r in rows
        )
        raise RuntimeError(
            "All starts failed. Underlying errors:\n" + details
        )
    return best[0], best[1], rows


def evaluate(x, e, network, kappa):
    """Metrics (fit window) and a DataFrame over the full overlap, at base dt."""
    tt = e["tt"]
    sel = (tt >= e["overlap"][0]) & (tt <= e["overlap"][1])
    tout, meas = tt[sel], e["temp"][sel]
    out = predict(x, e, network, kappa, tout, BASE_DT)
    pred = apparent_T(out[1], e)
    in_fit = (tout >= e["fit_lo"]) & (tout <= e["fit_hi"])
    err = (pred - meas)[in_fit]
    ramp = (tout <= e["ramp_end_s"])[in_fit]

    def rmse(m):
        return float(np.sqrt(np.mean(err[m] ** 2))) if np.any(m) else float("nan")
    metrics = {"n": int(in_fit.sum()), "rmse_K": rmse(np.ones_like(ramp)),
               "bias_K": float(np.mean(err)), "max_abs_K": float(np.max(np.abs(err))),
               "ramp_rmse_K": rmse(ramp), "hold_rmse_K": rmse(~ramp)}
    df = pd.DataFrame({
        "time_s": tout, "measured_K": meas, "predicted_pyrometer_K": pred,
        "predicted_true_surface_K": out[1], "residual_K": pred - meas,
        "dose": out[2], "alpha": out[3], "in_fit": in_fit})
    return metrics, df


def fold_label(holdout):
    return "ALL" if not holdout else "holdout_" + "+".join(holdout)


def _run_task(model, holdout):
    cfg = MODEL_LIBRARY[model]
    exps, network, kappa = CTX["exps"], CTX["network"], CTX["kappa"]
    train = [e for e in exps if e["name"] not in holdout]
    prob = Problem(cfg, train, network, kappa)
    t0 = time.time()
    prob.residuals(prob.z0)
    t_eval = time.time() - t0
    print(f"[{model} | {fold_label(holdout)}] {len(prob.free)} free params, "
          f"{len(train)} train files, one residual eval = {t_eval:.2f} s", flush=True)
    z, J, rows = fit_problem(prob, N_STARTS, SEED)
    x = prob.x_from_z(z)
    configure_base_for_model(cfg, prob.tref)       # re-assert before evaluating

    run_dir = OUTPUT_DIR / "runs" / model / fold_label(holdout)
    run_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(run_dir / "multistart.csv", index=False)
    metrics = {}
    for e in exps:
        m, df = evaluate(x, e, network, kappa)
        m["role"] = "held_out" if e["name"] in holdout else "train"
        metrics[e["name"]] = m
        df.to_csv(run_dir / f"{e['name']}.csv", index=False)
    at_bound = [n for n, v, lo_, hi_ in zip(prob.free, z, prob.lo, prob.hi)
                if v <= lo_ + 0.01 * (hi_ - lo_) or v >= hi_ - 0.01 * (hi_ - lo_)]
    zd = prob.zdict(z)
    alphas = {f"alpha_{T}C": alpha_dose_free(T + 273.15, x) for T in (400, 600, 800, 1000)}
    return {"model": model, "holdout": list(holdout), "fold": fold_label(holdout),
            "objective": J, "free": prob.free, "z": zd, "x13": x.tolist(),
            "tref": prob.tref, "at_bound": at_bound, "metrics": metrics,
            "elapsed_s": time.time() - t0, "alphas": alphas}


def run_task(args):
    model, holdout = args
    try:
        r = _run_task(model, tuple(holdout))
        held = [f"{n}={m['rmse_K']:.1f}K" for n, m in r["metrics"].items()
                if m["role"] == "held_out"]
        print(f"DONE [{model} | {r['fold']}] J={r['objective']:.4g} "
              f"{'held-out: ' + ', '.join(held) if held else ''}"
              f"{'  AT BOUND: ' + ','.join(r['at_bound']) if r['at_bound'] else ''} "
              f"({r['elapsed_s'] / 60:.1f} min)", flush=True)
        return r
    except Exception as exc:
        traceback.print_exc()
        return {"model": model, "holdout": list(holdout),
                "fold": fold_label(holdout), "error": str(exc)}


def run_all_tasks(tasks):
    if N_WORKERS <= 1 or len(tasks) == 1:
        return [run_task(t) for t in tasks]
    ctx = mp.get_context("fork")
    results = []
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=ctx) as pool:
        futs = [pool.submit(run_task, t) for t in tasks]
        for f in as_completed(futs):
            results.append(f.result())
    return results


# ============================ FREE-FORM ALPHA DIAGNOSTIC ============================

def _free_alpha_one(name):
    e = next(x for x in CTX["exps"] if x["name"] == name)
    network, kappa = CTX["network"], CTX["kappa"]
    t_k = np.linspace(0.0, e["fit_hi"], FREE_ALPHA_KNOTS)

    def afun(z):
        return lambda t: float(np.interp(t, t_k, z))

    def pred(z, tout):
        return predict(None, e, network, kappa, tout, FIT_DT_S, alpha_func=afun(z))

    def res(z):
        out = pred(z, e["tfit"])
        r = (apparent_T(out[1], e) - e["yfit"]) / TEMP_TOL_K / np.sqrt(len(e["tfit"]))
        return np.r_[r, 3.0 * np.diff(z, 2) / np.sqrt(len(z))]

    sol = least_squares(res, np.full(FREE_ALPHA_KNOTS, 0.4), bounds=(0.02, 0.98),
                        max_nfev=60, diff_step=1e-3)
    err = apparent_T(pred(sol.x, e["tfit"])[1], e) - e["yfit"]
    ramp = e["tfit"] <= e["ramp_end_s"]
    tg = np.linspace(e["fit_lo"], e["fit_hi"], 300)
    out = pred(sol.x, tg)
    rm = lambda m: float(np.sqrt(np.mean(err[m] ** 2))) if np.any(m) else float("nan")
    print(f"[free alpha] {name}: RMSE {rm(np.ones_like(ramp)):.2f} K "
          f"(ramp {rm(ramp):.1f}/hold {rm(~ramp):.1f}), alpha {out[3].min():.3f}-{out[3].max():.3f}",
          flush=True)
    return {"name": name, "rmse_K": rm(np.ones_like(ramp)), "ramp_rmse_K": rm(ramp),
            "hold_rmse_K": rm(~ramp), "tg": tg, "T": out[1], "alpha": out[3],
            "alpha_at_knots": sol.x.tolist(), "knots_s": t_k.tolist()}


def free_alpha_diagnostic(exps, network, kappa):
    """Piecewise-linear alpha(t) fitted to each file alone (frozen network,
    per-file emissivity/pyrometer): the lowest error ANY absorptivity law could
    reach. If this is still large, no alpha law will fix it."""
    CTX.update(exps=exps, network=network, kappa=kappa)
    names = [e["name"] for e in exps]
    if N_WORKERS > 1 and len(names) > 1:
        with ProcessPoolExecutor(max_workers=min(N_WORKERS, len(names)),
                                 mp_context=mp.get_context("fork")) as pool:
            rs = list(pool.map(_free_alpha_one, names))
    else:
        rs = [_free_alpha_one(n) for n in names]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    summary = {}
    for r in rs:
        summary[r["name"]] = {k: r[k] for k in ("rmse_K", "ramp_rmse_K", "hold_rmse_K",
                                                "alpha_at_knots", "knots_s")}
        a1.plot(r["T"] - 273.15, r["alpha"], label=r["name"])
        a2.plot(r["tg"], r["alpha"], label=r["name"])
    a1.set_xlabel("True surface T (C)"); a1.set_ylabel("effective alpha")
    a2.set_xlabel("Time (s)"); a2.set_ylabel("effective alpha")
    for a in (a1, a2):
        a.grid(alpha=0.25); a.legend()
    fig.suptitle("Model-free alpha: overlay in T => a T-only law is adequate")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "free_alpha_diagnostic.png", dpi=150)
    plt.close(fig)
    (OUTPUT_DIR / "free_alpha_diagnostic.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    # ---- numeric overlay table: free alpha at the moment each file first reaches T ----
    rows = []
    peak = {e["name"]: float(e["power"].max()) for e in exps}
    for r in rs:
        for Tc in range(250, 1051, 50):
            idx = np.flatnonzero(r["T"] >= Tc + 273.15)
            if len(idx):
                i = int(idx[0])
                rows.append({"file": r["name"], "T_C": Tc, "alpha_free": float(r["alpha"][i]),
                             "t_s": float(r["tg"][i])})
    if rows:
        dd = pd.DataFrame(rows)
        dd.to_csv(OUTPUT_DIR / "alpha_free_at_T.csv", index=False)
        pa = dd.pivot_table(index="T_C", columns="file", values="alpha_free")
        pt = dd.pivot_table(index="T_C", columns="file", values="t_s")
        print("\n" + "=" * 78 + "\nFREE alpha at first crossing of each temperature (compare ACROSS a row)\n" + "=" * 78)
        with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
            print(pa)
            print("\ntime (s) of that crossing:")
            print(pt)
        print("\npeak commanded power (W): " + ", ".join(f"{n}={v:.0f}" for n, v in peak.items()))
        print("If a row's values differ strongly between files, alpha is NOT a single function of T. "
              "Check whether the difference tracks peak power (power calibration at low settings), "
              "time/ramp rate (history), or neither (file-specific surface/data).")
    print("""
How to read:
  * free-alpha RMSE a few K, alpha ranges look physical (0.3-0.8) and the curves
    overlay vs T  -> a T-only law should work; the earlier misfit was the law's
    shape/bounds. Use the alpha(T) curve shown here to choose the form.
  * free-alpha RMSE a few K but curves do NOT overlay vs T -> history / per-file
    differences (power calibration, surface state).
  * free-alpha RMSE still large (esp. the hold) or alpha pinned at 0.02/0.98
    -> the thermal model or data is wrong; no absorptivity law can fix it
    (pyrometer setting/column meaning, power calibration, k(T)/cp(T), losses).""")


# ============================ DIAGNOSE MODE ============================

def diagnose(exps, network, kappa):
    """Single-file T_LINEAR fits under {ambient, file-initial-T} x {h values}.
    Tells you whether the thermal model + inputs can reach a few K at all."""
    global USE_FILE_INITIAL_TEMP
    cfg = MODEL_LIBRARY["T_LINEAR"]
    out_dir = OUTPUT_DIR / "diagnose"
    out_dir.mkdir(parents=True, exist_ok=True)
    init_old, h_old = USE_FILE_INITIAL_TEMP, base.CONVECTION
    rows = []
    try:
        for init in (False, True):
            for h in DIAG_H_VALUES:
                USE_FILE_INITIAL_TEMP, base.CONVECTION = init, float(h)
                tag = f"{'fileT0' if init else 'ambientT0'}_h{h:g}"
                for e in exps:
                    if init and abs(e["fit_initial_temp_K"] - base.AMBIENT_K) < 1e-6:
                        continue            # identical to the ambient start
                    prob = Problem(cfg, [e], network, kappa)
                    z, J, _ = fit_problem(prob, DIAG_N_STARTS, SEED)
                    x = prob.x_from_z(z)
                    m, df = evaluate(x, e, network, kappa)
                    at_b = [n for n, v, lo_, hi_ in zip(prob.free, z, prob.lo, prob.hi)
                            if v <= lo_ + 0.01 * (hi_ - lo_) or v >= hi_ - 0.01 * (hi_ - lo_)]
                    rows.append({"variant": tag, "file": e["name"],
                                 "rmse_K": m["rmse_K"], "bias_K": m["bias_K"],
                                 "ramp_rmse_K": m["ramp_rmse_K"],
                                 "hold_rmse_K": m["hold_rmse_K"],
                                 "a_mid": prob.zdict(z)["a_mid"],
                                 "slope": prob.zdict(z)["slope"],
                                 "at_bound": ",".join(at_b)})
                    print(f"[diag {tag}] {e['name']}: RMSE {m['rmse_K']:.1f} K "
                          f"(ramp {m['ramp_rmse_K']:.1f}/hold {m['hold_rmse_K']:.1f}, "
                          f"bias {m['bias_K']:+.1f}) a_mid={prob.zdict(z)['a_mid']:.3f} "
                          f"slope={prob.zdict(z)['slope']:.3f} "
                          f"{'AT BOUND: ' + ','.join(at_b) if at_b else ''}", flush=True)
                    fig, (ax, ar) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                                 gridspec_kw={"height_ratios": [3, 1]})
                    ax.plot(df.time_s, df.measured_K - 273.15, "k.", ms=3, label="measured")
                    ax.plot(df.time_s, df.predicted_pyrometer_K - 273.15, "r-", label="model")
                    ax.axvline(e["ramp_end_s"], color="b", ls=":")
                    ax.set_ylabel("T (C)"); ax.grid(alpha=0.25); ax.legend()
                    ax.set_title(f"{e['name']} [{tag}] T_LINEAR single-file fit: "
                                 f"RMSE {m['rmse_K']:.1f} K")
                    inw = df.in_fit.to_numpy()
                    ar.plot(df.time_s[inw], df.residual_K[inw], "b-")
                    ar.axhline(0, color="k", lw=0.8); ar.grid(alpha=0.25)
                    ar.set_xlabel("Time (s)"); ar.set_ylabel("model - data (K)")
                    fig.tight_layout()
                    fig.savefig(out_dir / f"resid_{e['name']}_{tag}.png", dpi=130)
                    plt.close(fig)
    finally:
        USE_FILE_INITIAL_TEMP, base.CONVECTION = init_old, h_old
    d = pd.DataFrame(rows)
    d.to_csv(out_dir / "diagnose_table.csv", index=False)
    piv = d.pivot_table(index="file", columns="variant", values="rmse_K")
    print("\n" + "=" * 78 + "\nDIAGNOSE: single-file T_LINEAR RMSE (K)\n" + "=" * 78)
    with pd.option_context("display.width", 200, "display.float_format", "{:.1f}".format):
        print(piv)
    print("""
How to read this:
  * every variant >> 5 K even for a single file  -> thermal model / calibration /
    inputs are wrong (check kappa, node RMSEs, pyro_eps_setting, time offsets,
    ramp_end_s). Do not run CV yet.
  * fileT0 variant much better for the 1000C file -> early-ramp energy or timing
    is mismatched; the ambient start is exposing it.
  * h>0 variant clearly better                    -> losses were missing.
  * residual plots: large-then-shrinking = initial condition; constant offset =
    pyrometer/emissivity setting; growing in ramp = loss term or k(T), cp(T);
    oscillating = time offset between power and temperature files.
  * Also compare with free_alpha_diagnostic.json (best any alpha(t) can do).""")
    return d


# ============================ FEM MODE ============================

def fem_mode(exps, network, kappa):
    """Run the 3D FEM on the data. (a) Stage A constant-alpha FEM vs measurement;
    (b) a fitted law injected into the FEM via your Stage D."""
    global USE_FILE_INITIAL_TEMP
    if USE_FILE_INITIAL_TEMP:
        print("NOTE: FEM mode forces USE_FILE_INITIAL_TEMP=False (the FEM starts at ambient).")
        USE_FILE_INITIAL_TEMP = False
    out = OUTPUT_DIR / "fem_mode"
    out.mkdir(parents=True, exist_ok=True)

    # ---- (a) Stage A (constant alpha) vs data ----
    rowsA = []
    for e in exps:
        pth = (base.OUTPUT_DIR / "stage_A_constant_alpha" / e["name"] / "fem_node_histories.npz")
        if not pth.exists():
            print(f"[Stage A vs data] {e['name']}: no cached FEM run at {pth}")
            continue
        z = np.load(pth)
        pred = apparent_T(np.interp(e["tfit"], z["t"], z["T_surf"]), e)
        err = pred - e["yfit"]
        ramp = e["tfit"] <= e["ramp_end_s"]
        rowsA.append({"file": e["name"], "alpha_const": float(z["alpha"]),
                      "rmse_K": float(np.sqrt(np.mean(err ** 2))),
                      "bias_K_model_minus_data": float(np.mean(err)),
                      "ramp_bias_K": float(np.mean(err[ramp])) if ramp.any() else float("nan"),
                      "hold_bias_K": float(np.mean(err[~ramp])) if (~ramp).any() else float("nan")})
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(e["tt"], e["temp"] - 273.15, "k.", ms=2, label="measured")
        ax.plot(e["tfit"], pred - 273.15, "r-", label=f"FEM, constant alpha={float(z['alpha']):.2f}")
        ax.axvline(e["ramp_end_s"], color="b", ls=":")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("T (C)"); ax.grid(alpha=0.25); ax.legend()
        ax.set_title(f"{e['name']}: Stage A FEM vs data (bias {rowsA[-1]['bias_K_model_minus_data']:+.0f} K)")
        fig.tight_layout(); fig.savefig(out / f"stageA_vs_data_{e['name']}.png", dpi=130); plt.close(fig)
    if rowsA:
        dA = pd.DataFrame(rowsA)
        dA.to_csv(out / "stageA_vs_data.csv", index=False)
        print("\n" + "=" * 78 + "\n(a) FEM with CONSTANT alpha vs measurement\n" + "=" * 78)
        with pd.option_context("display.width", 200, "display.float_format", "{:.1f}".format):
            print(dA)
        print("Bias > 0: alpha=%.2f is too high for that file; bias < 0: too low. "
              "Very different bias between files = alpha really varies, or inputs differ." % rowsA[0]["alpha_const"])

    # ---- (b) fitted law run live in the FEM ----
    cfg = MODEL_LIBRARY[FEM_FIT_MODEL]
    names = [e["name"] for e in exps]
    sel = (lambda e: True) if FEM_RUN_NAMES is None else (lambda e: e["name"] in FEM_RUN_NAMES)
    if FEM_FIT_SCOPE == "PER_FILE":
        cases = [([e], [e], e["name"]) for e in exps if sel(e)]
    elif FEM_FIT_SCOPE == "HOLDOUT":
        cases = [([e for e in exps if e["name"] not in HOLDOUT_NAMES],
                  [e for e in exps if e["name"] in HOLDOUT_NAMES and sel(e)], "holdout")]
    elif FEM_FIT_SCOPE == "ALL":
        cases = [(list(exps), [e for e in exps if sel(e)], "all")]
    else:
        raise ValueError("FEM_FIT_SCOPE must be PER_FILE, HOLDOUT or ALL")
    rows = []
    for train, run, label in cases:
        prob = Problem(cfg, train, network, kappa)
        z, J, _ = fit_problem(prob, FEM_N_STARTS, SEED)
        x = prob.x_from_z(z)
        zd = prob.zdict(z)
        configure_base_for_model(cfg, prob.tref)
        print(f"\n[FEM {FEM_FIT_SCOPE}:{label}] fitted on {[e['name'] for e in train]}: "
              f"a_mid={zd['a_mid']:.3f} slope={zd['slope']:.3f} J={J:.3g}", flush=True)
        for e in run:
            base.EMISSIVITY = float(e["eps_total"])
            base.PYROMETER_ASSUMED_EMISSIVITY = float(e["pyro_eps_setting"])
            base.LUMPED_DT_S = BASE_DT
            base.FEM_VALIDATION_DIR = out / f"{FEM_FIT_SCOPE}_{label}"
            try:
                m = base.stage_d(e, x, network, kappa)
                rows.append({"fit_scope": FEM_FIT_SCOPE, "fit_on": label, "file": e["name"],
                             "a_mid": zd["a_mid"], "slope": zd["slope"],
                             "six_node_rmse_K": m["six_node_vs_experiment"]["rmse_K"],
                             "fem_disk_rmse_K": m["fem_surface_disk_avg_vs_experiment"]["rmse_K"],
                             "fem_disk_bias_K": m["fem_surface_disk_avg_vs_experiment"]["bias_K_model_minus_data"],
                             "fem_vs_six_node_rmse_K": m["fem_disk_vs_six_node"]["rmse_K"]})
            except Exception as exc:
                traceback.print_exc()
                rows.append({"fit_scope": FEM_FIT_SCOPE, "fit_on": label, "file": e["name"],
                             "error": str(exc)})
    d = pd.DataFrame(rows)
    d.to_csv(out / "fem_summary.csv", index=False)
    print("\n" + "=" * 78 + "\n(b) Fitted law injected into the 3D FEM\n" + "=" * 78)
    with pd.option_context("display.width", 220, "display.float_format", "{:.2f}".format):
        print(d)
    print("""
How to read (b):
  * six-node ~ FEM ~ small            -> surrogate and FEM agree and the law works.
  * six-node small, FEM large         -> the SURROGATE is the problem (network / kappa /
    properties); fix Stage B before trusting any six-node fit.
  * both large, similar               -> thermal inputs (properties, losses, start state,
    emissivity setting, alignment) or the alpha law cannot match the data.
  * fem_vs_six_node large             -> the surrogate does not reproduce the FEM.""")
    return d


# ============================ FINAL MODE ============================

def plot_live_law_diagnostics(exp, fem_file_dir, x):
    """
    Four-panel diagnostic of the actual live absorptivity law applied
    during Stage D.

    Reads native_alpha_history.csv generated by the FEM solver.

    Panels:
      1. Incident laser power
      2. Temperature-only baseline absorptivity (zero history state)
      3. Effective history contribution and history state
      4. Total applied absorptivity
    """
    import inspect

    history_file = fem_file_dir / "native_alpha_history.csv"

    if not history_file.exists():
        print(f"WARNING: no native alpha history for {exp['name']}: "
              f"{history_file}")
        return

    h = pd.read_csv(history_file)

    required = [
        "time_s",
        "surface_temperature_K",
        "xi",
        "absorptivity",
        "incident_power_W",
    ]

    missing = [c for c in required if c not in h.columns]
    if missing:
        print(f"WARNING: {exp['name']} alpha history missing columns: "
              f"{missing}")
        return

    # Extract actual FEM history.
    t = h["time_s"].to_numpy(dtype=float)
    T = h["surface_temperature_K"].to_numpy(dtype=float)
    xi = h["xi"].to_numpy(dtype=float)
    alpha_total = h["absorptivity"].to_numpy(dtype=float)
    power = h["incident_power_W"].to_numpy(dtype=float)

    # Recover fitted optical parameters.
    pr = base.x_to_params(x)

    # Evaluate the same temperature law with zero history state.
    # This isolates the temperature-only baseline.
    alpha_base = np.empty_like(T)

    alpha_signature = inspect.signature(base.absorptivity)
    has_history_p = "history_p" in alpha_signature.parameters

    for i, Ti in enumerate(T):
        args = (
            float(Ti), 0.0,
            pr["am0"],
            pr["am1"],
            pr["dA"],
            pr["am2"],
            pr.get("dA_T", 0.0),
        )

        if has_history_p:
            alpha_base[i] = base.absorptivity(
                *args,
                history_p=pr.get("history_p", HISTORY_P_FIXED)
            )
        else:
            alpha_base[i] = base.absorptivity(*args)

    # This is the effective history contribution after the alpha
    # saturation transformation, not the unsaturated raw polynomial term.
    alpha_history = alpha_total - alpha_base

    # Validate data before plotting.
    arrays = (t, T, xi, alpha_total, alpha_base, alpha_history, power)
    if not all(np.all(np.isfinite(a)) for a in arrays):
        raise RuntimeError(
            f"Non-finite values in absorptivity diagnostic for {exp['name']}"
        )

    # Four-panel figure.
    fig, axes = plt.subplots(
        4, 1,
        figsize=(11, 10),
        sharex=True
    )

    # 1. Incident laser power.
    axes[0].plot(t, power, color="tab:blue", lw=1.5)
    axes[0].set_ylabel("Power (W)")
    axes[0].set_title(f"{exp['name']}: live absorptivity diagnostics")
    axes[0].grid(alpha=0.25)

    # 2. Temperature-only absorptivity.
    axes[1].plot(
        t, alpha_base,
        color="tab:green",
        lw=1.6,
        label=r"$\alpha_{base}(T)$"
    )
    axes[1].set_ylabel("Base alpha")
    axes[1].set_ylim(0, 1)
    axes[1].legend(loc="best")
    axes[1].grid(alpha=0.25)

    # 3. History contribution, with state on a secondary axis.
    axes[2].plot(
        t, alpha_history,
        color="tab:orange",
        lw=1.6,
        label="Effective history contribution"
    )
    axes[2].set_ylabel("History alpha")
    axes[2].grid(alpha=0.25)

    ax_xi = axes[2].twinx()
    ax_xi.plot(
        t, xi,
        color="tab:purple",
        ls="--",
        lw=1.3,
        label=r"Cumulative Arrhenius dose $\xi$"
    )
    ax_xi.set_ylabel(r"Cumulative Arrhenius dose $\xi$")

    lines1, labels1 = axes[2].get_legend_handles_labels()
    lines2, labels2 = ax_xi.get_legend_handles_labels()
    axes[2].legend(lines1 + lines2, labels1 + labels2, loc="best")

    # 4. Actual total absorptivity applied to laser flux.
    axes[3].plot(
        t, alpha_total,
        color="red",
        lw=1.7,
        label=r"Applied $\alpha(T,\xi)$"
    )
    axes[3].set_ylabel("Total alpha")
    axes[3].set_xlabel("Time (s)")
    axes[3].set_ylim(0, 1)
    axes[3].legend(loc="best")
    axes[3].grid(alpha=0.25)

    # Mark the ramp-to-hold transition on every panel.
    ramp_end = float(exp["ramp_end_s"])
    for ax in axes:
        ax.axvline(
            ramp_end,
            color="black",
            ls=":",
            lw=1.0,
            alpha=0.7
        )

    fig.tight_layout()

    out_file = fem_file_dir / "absorptivity_diagnostics.png"
    fig.savefig(out_file, dpi=160)
    plt.close(fig)

    print(
        f"  Absorptivity diagnostic saved: {out_file}\n"
        f"    Base alpha: {alpha_base.min():.3f} to {alpha_base.max():.3f}\n"
        f"    History contribution: {alpha_history.min():+.3f} "
        f"to {alpha_history.max():+.3f}\n"
        f"    Total alpha: {alpha_total.min():.3f} "
        f"to {alpha_total.max():.3f}\n"
        f"    History state: {xi.min():.4f} to {xi.max():.4f}",
        flush=True
    )


def _ladder_task(model):
    cfg = MODEL_LIBRARY[model]
    train, network, kappa = CTX["train"], CTX["network"], CTX["kappa"]
    prob = Problem(cfg, train, network, kappa, preroll_names=CTX["pre_names"])
    z, J, rows = fit_problem(prob, FINAL_N_STARTS, SEED)
    x = prob.x_from_z(z)
    pm = prob.pre_map(z)
    configure_base_for_model(cfg, prob.tref)
    per = {}
    for e in train:
        m, _ = evaluate(x, shifted(e, pm.get(e["name"], 0.0)), network, kappa)
        per[e["name"]] = m["rmse_K"]
    at_b = [n for n, v, lo_, hi_ in zip(prob.free, z, prob.lo, prob.hi)
            if v <= lo_ + 0.01 * (hi_ - lo_) or v >= hi_ - 0.01 * (hi_ - lo_)]
    print(f"[ladder {model}] mean train RMSE {np.mean(list(per.values())):.2f} K "
          f"{ {k: round(v, 1) for k, v in per.items()} } "
          f"{'AT BOUND: ' + ','.join(at_b) if at_b else ''}", flush=True)
    return {"model": model, "z": z.tolist(), "free": prob.free, "J": J,
            "score": float(np.mean(list(per.values()))), "per_file": per,
            "n_law": len(free_names(cfg)), "tref": prob.tref, "at_bound": at_b}


def _run_fem_pass(files, x, cfg, tref, pm, tag, network, kappa):
    """Your Stage D (3D FEM with the live law) on each file; returns metrics + the
    FEM/six-node comparison traces."""
    configure_base_for_model(cfg, tref)
    out = {}
    for e in files:
        es = shifted(e, pm.get(e["name"], 0.0))
        base.EMISSIVITY = float(e["eps_total"])
        base.PYROMETER_ASSUMED_EMISSIVITY = float(e["pyro_eps_setting"])
        base.LUMPED_DT_S = BASE_DT
        base.FEM_VALIDATION_DIR = OUTPUT_DIR / "final" / tag
        print(f"\n>>> FEM [{tag}] {e['name']} (pre-roll {pm.get(e['name'], 0.0):.1f} s)", flush=True)
        base.stage_d(es, x, network, kappa)
        cmp = pd.read_csv(base.FEM_VALIDATION_DIR / e["name"] / "fem_validation_comparison.csv")
        # Generate live absorptivity diagnostic from actual FEM history.
        plot_live_law_diagnostics(
            es,
            base.FEM_VALIDATION_DIR / es["name"],
            x
        )
        err = (cmp.fem_surface_disk_pyrometer_apparent_K - cmp.experiment_pyrometer_K).to_numpy()
        ramp = (cmp.time_s <= es["ramp_end_s"]).to_numpy()
        six = (cmp.six_node_pyrometer_apparent_K - cmp.experiment_pyrometer_K).to_numpy()
        out[e["name"]] = {
            "cmp": cmp, "pre_s": pm.get(e["name"], 0.0),
            "fem_rmse_K": float(np.sqrt(np.mean(err ** 2))),
            "fem_bias_K": float(np.mean(err)),
            "fem_ramp_rmse_K": float(np.sqrt(np.mean(err[ramp] ** 2))) if ramp.any() else float("nan"),
            "fem_hold_rmse_K": float(np.sqrt(np.mean(err[~ramp] ** 2))) if (~ramp).any() else float("nan"),
            "six_node_rmse_K": float(np.sqrt(np.mean(six ** 2)))}
        print(f"    FEM RMSE {out[e['name']]['fem_rmse_K']:.1f} K (six-node {out[e['name']]['six_node_rmse_K']:.1f}), "
              f"bias {out[e['name']]['fem_bias_K']:+.1f}", flush=True)
    return out


def final_pipeline(exps, network, kappa):
    global USE_FILE_INITIAL_TEMP, FIT_DT_S
    USE_FILE_INITIAL_TEMP = False
    out = OUTPUT_DIR / "final"
    out.mkdir(parents=True, exist_ok=True)
    held = [e for e in exps if e["name"] in HOLDOUT_NAMES]
    train = [e for e in exps if e["name"] not in HOLDOUT_NAMES]
    if not train:
        raise ValueError("No training files.")
    if PREROLL_FILES == "AUTO":
        pre_names = [e["name"] for e in exps if e.get("start_flag")]
    else:
        pre_names = list(PREROLL_FILES)
    print(f"\nTraining: {[e['name'] for e in train]}\nHeld out: {[e['name'] for e in held]}\n"
          f"Pre-roll fitted for: {pre_names or 'none'}")
    CTX.update(train=train, pre_names=pre_names)

    # ---- 1. ladder on the surrogate ----
    print("\nSTEP 1: model ladder on the six-node surrogate")
    models = list(FINAL_MODELS)
    if N_WORKERS > 1 and len(models) > 1:
        with ProcessPoolExecutor(max_workers=min(N_WORKERS, len(models)),
                                 mp_context=mp.get_context("fork")) as pool:
            lad = list(pool.map(_ladder_task, models))
    else:
        lad = [_ladder_task(m) for m in models]
    best = min(r["score"] for r in lad)
    ok = [r for r in lad if r["score"] <= best + FINAL_PICK_TOL_K]
    pick = min(ok, key=lambda r: (r["n_law"], r["score"]))
    print(f"-> chosen model: {pick['model']} (train RMSE {pick['score']:.2f} K; best {best:.2f} K)")
    cfg = MODEL_LIBRARY[pick["model"]]

    # ---- 2. polish at the reporting dt (warm start) ----
    fit_dt_old = FIT_DT_S
    FIT_DT_S = FINAL_FIT_DT_S
    prob = Problem(cfg, train, network, kappa, preroll_names=pre_names,
                   z_start=np.array(pick["z"]))
    z, J, _ = fit_problem(prob, 1, SEED)
    x, pm = prob.x_from_z(z), prob.pre_map(z)
    hist, best_it = [], None

    # ---- 3. FEM passes + output space mapping ----
    for k in range(SPACE_MAP_ITERS + 1):
        res = _run_fem_pass(train, x, cfg, prob.tref, pm, f"iter{k}", network, kappa)
        score = float(np.mean([r["fem_rmse_K"] for r in res.values()]))
        hist.append({"iter": k, "mean_train_fem_rmse_K": score,
                     **{f"fem_rmse_{n}": r["fem_rmse_K"] for n, r in res.items()}})
        print(f"=== iteration {k}: mean training FEM RMSE {score:.2f} K ===", flush=True)
        if best_it is None or score < best_it["score"]:
            best_it = {"score": score, "k": k, "x": x.copy(), "z": z.copy(),
                       "pm": dict(pm), "res": res}
        if k == SPACE_MAP_ITERS:
            break
        targets = {}
        for e in train:
            c = res[e["name"]]["cmp"]
            d = (c.fem_surface_disk_pyrometer_apparent_K
                 - c.six_node_pyrometer_apparent_K).to_numpy()
            targets[e["name"]] = e["yfit"] - np.interp(
                e["tfit"] + pm.get(e["name"], 0.0), c.time_s.to_numpy(), d)
        prob = Problem(cfg, train, network, kappa, preroll_names=pre_names,
                       targets=targets, z_start=z)
        z, J, _ = fit_problem(prob, 1, SEED)
        x, pm = prob.x_from_z(z), prob.pre_map(z)
    FIT_DT_S = fit_dt_old
    pd.DataFrame(hist).to_csv(out / "space_mapping_history.csv", index=False)
    x, z, pm, res_train = best_it["x"], best_it["z"], best_it["pm"], best_it["res"]
    print(f"\nUsing iteration {best_it['k']} (lowest mean training FEM RMSE).")

    # ---- 4. held-out files: pure FEM prediction ----
    res_held = {}
    if held and FEM_RUN_HELDOUT:
        res_held = _run_fem_pass(held, x, cfg, prob.tref, {}, "heldout", network, kappa)

    # ---- 5. summary ----
    rows = []
    for role, rr in (("train", res_train), ("held_out", res_held)):
        for n, r in rr.items():
            rows.append({"file": n, "role": role, "pre_roll_s": r["pre_s"],
                         "fem_rmse_K": r["fem_rmse_K"], "fem_bias_K": r["fem_bias_K"],
                         "fem_ramp_rmse_K": r["fem_ramp_rmse_K"],
                         "fem_hold_rmse_K": r["fem_hold_rmse_K"],
                         "six_node_rmse_K": r["six_node_rmse_K"]})
    tab = pd.DataFrame(rows)
    tab.to_csv(out / "final_summary.csv", index=False)
    zd = prob.zdict(z)
    mcfg = MODEL_LIBRARY[pick["model"]]
    (out / "final_fit.json").write_text(json.dumps({
        "model": pick["model"], "x13": x.tolist(), "x13_names": list(base.OPT_NAMES),
        "z": zd, "k_ref_s_inv": math.exp(zd["log_k"]), "T_ref_K": prob.tref,
        "pre_roll_s": pm, "space_mapping_iteration_used": best_it["k"],
        "ladder": lad,
        "model_definition": {
            "temperature_baseline": "quadratic" if mcfg["curvature"] else "linear",
            "surface_history": bool(mcfg["history"]),
            "history_kinetics": mcfg["kinetics"] if mcfg["history"] else "NONE",
            "activation_energy_fitted": bool(mcfg["fit_ea"]),
            "activation_energy_kJ_mol": (float(zd["Ea"]) if mcfg["history"] and mcfg["fit_ea"]
                                          else (float(EA_FIXED_KJ_MOL) if mcfg["history"] else None)),
            "history_exponent_fitted": bool(mcfg["fit_p"]),
            "history_exponent": (float(zd["p"]) if mcfg["fit_p"]
                                 else (float(HISTORY_P_FIXED) if mcfg["history"] else None)),
            "phase_term": bool(mcfg["phase"]),
            "history_state_interpretation": "lumped cumulative surface-history state; no oxide-depth calculation"},
        "settings_for_stage_D": {
            "HISTORY_MODEL": ("NONE" if not mcfg["history"] else
                              "CONSTANT_DOSE" if mcfg["kinetics"] == "CONSTANT" else "ARRHENIUS_DOSE"),
            "ABSORPTIVITY_MODEL": "PHASE_BIMODAL" if mcfg["phase"] else "LEGACY",
            "TEMP_LAW": "ANCHORED_MONOTONE", "TEMP_RESPONSE_ORDER": 2,
            "ALPHA_SATURATION": ALPHA_SATURATION, "ALPHA_MIN": ALPHA_MIN,
            "ALPHA_MAX": ALPHA_MAX, "HISTORY_EXPONENT_FIXED": HISTORY_P_FIXED,
            "T_REF_K": prob.tref}, "summary": rows}, indent=2, default=str), encoding="utf-8")

    allres = {**res_train, **res_held}
    fig, axes = plt.subplots(len(allres), 1, figsize=(10, 3.4 * len(allres)), squeeze=False)
    for ax, (n, r) in zip(axes[:, 0], allres.items()):
        c = r["cmp"]
        role = "HELD OUT" if n in res_held else "train"
        ax.plot(c.time_s, c.experiment_pyrometer_K - 273.15, "k.", ms=2, label="measured")
        ax.plot(c.time_s, c.fem_surface_disk_pyrometer_apparent_K - 273.15, "r-", label="3D FEM")
        ax.set_title(f"{n} [{role}] FEM RMSE {r['fem_rmse_K']:.1f} K (bias {r['fem_bias_K']:+.1f})")
        ax.set_ylabel("T (C)"); ax.grid(alpha=0.25); ax.legend(fontsize=8)
    axes[-1, 0].set_xlabel("Time (s) [includes fitted pre-roll if any]")
    fig.tight_layout(); fig.savefig(out / "final_overview.png", dpi=140); plt.close(fig)

    print("\n" + "=" * 78 + "\nFINAL RESULT (3D FEM vs measurement)\n" + "=" * 78)
    with pd.option_context("display.width", 200, "display.float_format", "{:.1f}".format):
        print(tab)
    print(f"\nModel: {pick['model']}  a_mid={zd['a_mid']:.3f}  slope={zd['slope']:.3f}"
          + (f"  curv={zd['curv']:.4g}" if mcfg["curvature"] else "")
          + (f"  dA={zd['dA']:.3f}  k_ref={math.exp(zd['log_k']):.4g} s^-1"
             if mcfg["history"] else ""))
    if mcfg["history"] and not mcfg["fit_ea"]:
        print(f"  Ea fixed at {EA_FIXED_KJ_MOL:.1f} kJ/mol; p fixed at {HISTORY_P_FIXED:.2f}")
    print(f"Parameters for your Stage D: {out / 'final_fit.json'}")
    return tab


# ============================ ALIGN MODE ============================

def time_shifted(e, tau):
    """Copy of e with the TEMPERATURE record moved by +tau seconds relative to power."""
    if abs(tau) < 1e-12:
        return e
    d = dict(e)
    for k in ("tt", "tfit"):
        d[k] = e[k] + tau
    for k in ("fit_lo", "fit_hi", "ramp_end_s", "metrics_start"):
        d[k] = e[k] + tau
    d["overlap"] = (e["overlap"][0] + tau, e["overlap"][1] + tau)
    return d


def _align_task(args):
    name, tau = args
    e = next(x for x in CTX["exps"] if x["name"] == name)
    es = time_shifted(e, tau)
    cfg = MODEL_LIBRARY["T_LINEAR"]
    prob = Problem(cfg, [es], CTX["network"], CTX["kappa"])
    z, J, _ = fit_problem(prob, 1, SEED)
    x = prob.x_from_z(z)
    m, _ = evaluate(x, es, CTX["network"], CTX["kappa"])
    zd = prob.zdict(z)
    return {"file": name, "tau_s": float(tau), "rmse_K": m["rmse_K"],
            "ramp_rmse_K": m["ramp_rmse_K"], "hold_rmse_K": m["hold_rmse_K"],
            "bias_K": m["bias_K"], "a_mid": zd["a_mid"], "slope": zd["slope"]}


def align_mode(exps, network, kappa):
    global USE_FILE_INITIAL_TEMP, FIT_DT_S
    USE_FILE_INITIAL_TEMP = False
    out = OUTPUT_DIR / "align"
    out.mkdir(parents=True, exist_ok=True)
    CTX.update(exps=exps, network=network, kappa=kappa)
    tasks = [(e["name"], t) for e in exps for t in ALIGN_TAUS]
    print(f"\nALIGN: {len(tasks)} single-file T_LINEAR fits (no FEM), {N_WORKERS} worker(s)")
    if N_WORKERS > 1:
        with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=mp.get_context("fork")) as pool:
            rows = list(pool.map(_align_task, tasks))
    else:
        rows = [_align_task(t) for t in tasks]
    d = pd.DataFrame(rows)
    d.to_csv(out / "align_table.csv", index=False)
    piv = d.pivot_table(index="tau_s", columns="file", values="rmse_K")
    print("\n" + "=" * 78 + "\nRMSE (K) vs temperature-record time offset tau (s)\n" + "=" * 78)
    with pd.option_context("display.width", 200, "display.float_format", "{:.1f}".format):
        print(piv)
    print("\nBest offset per file:")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n in piv.columns:
        i = piv[n].idxmin()
        r = d[(d.file == n) & (d.tau_s == i)].iloc[0]
        print(f"  {n}: tau={i:+.1f} s -> RMSE {r.rmse_K:.1f} K (ramp {r.ramp_rmse_K:.1f}/hold {r.hold_rmse_K:.1f}), "
              f"a_mid={r.a_mid:.2f}, slope={r.slope:.2f}; at tau=0: {piv[n].loc[0.0] if 0.0 in piv.index else float('nan'):.1f} K")
        ax.plot(piv.index, piv[n], "o-", label=n)
    ax.set_xlabel("tau (s) = temp_time_offset_s applied to the temperature record")
    ax.set_ylabel("single-file RMSE (K)"); ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout(); fig.savefig(out / "align_scan.png", dpi=140); plt.close(fig)
    print("""
How to read:
  * all files bottom out near the SAME tau and RMSE falls to a few K -> constant
    pyrometer/power timing offset. Set temp_time_offset_s = that tau (same sign) for
    every file in EXPERIMENT_DEFAULTS. A negative best tau means the temperature
    record LAGS the power record by |tau| s. Then run FINAL with PREROLL_FILES=[].
  * files bottom out at DIFFERENT tau -> per-file processing differs; check how each
    *_processed.csv power file was aligned.
  * no tau helps (RMSE stays > ~10 K) -> not timing: look at the power calibration
    (commanded % vs delivered W), the pyrometer setting, and the start state.""")
    return d


# ============================ INSPECT MODE ============================

def inspect_mode(exps):
    """No FEM, no calibration, seconds to run: what do the raw power and temperature
    records look like, and how much laser energy does each file need to reach 200/300/
    400/600 C? Wildly different energies for the same temperature point to power
    scaling/units, a trimmed record, or an offset in that file."""
    out = OUTPUT_DIR / "inspect"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    fig, axes = plt.subplots(len(exps), 1, figsize=(10, 3.3 * len(exps)), squeeze=False)
    fig2, ax2 = plt.subplots(figsize=(8.5, 5))
    for e, ax in zip(exps, axes[:, 0]):
        tp, pw, tt, T = e["tp"], e["power"], e["tt"], e["temp"]
        grid = np.unique(np.r_[tp, tt])
        Pg = np.interp(grid, tp, pw, left=0.0, right=0.0)
        E = np.r_[0.0, np.cumsum(0.5 * (Pg[1:] + Pg[:-1]) * np.diff(grid))]
        Et = np.interp(tt, grid, E)
        floor_C = float(np.median(T[:20]) - 273.15)
        pk = float(pw.max())
        t_p = lambda f: float(tp[np.flatnonzero(pw >= f * pk)[0]])
        row = {"file": e["name"], "peak_W": pk, "total_E_kJ": float(E[-1] / 1e3),
               "temp_floor_C": floor_C, "t_P_1pct_s": t_p(0.01), "t_P_50pct_s": t_p(0.5),
               "T_peak_C": float(T.max() - 273.15)}
        for Tc in (200, 300, 400, 600):
            thr = Tc + 273.15
            idx = [i for i in range(len(tt) - 10) if np.all(T[i:i + 10] >= thr)]
            row[f"t_{Tc}C_s"] = float(tt[idx[0]]) if idx else float("nan")
            row[f"E_{Tc}C_J"] = float(Et[idx[0]]) if idx else float("nan")
        rows.append(row)
        axp = ax.twinx()
        axp.plot(tp, pw, "b-", lw=1.2, label="power (W)")
        ax.plot(tt, T - 273.15, "k.", ms=2, label="measured T")
        ax.set_ylabel("T (C)"); axp.set_ylabel("power (W)", color="b")
        ax.axvline(e["ramp_end_s"], color="r", ls=":")
        ax.set_title(f"{e['name']}  (floor {floor_C:.0f} C, peak {pk:.0f} W, ramp_end_s {e['ramp_end_s']:g})")
        ax.grid(alpha=0.25)
        ax2.plot(Et / 1e3, T - 273.15, ".", ms=2, label=e["name"])
    axes[-1, 0].set_xlabel("Time (s)")
    fig.tight_layout(); fig.savefig(out / "raw_records.png", dpi=130); plt.close(fig)
    ax2.set_xlabel("cumulative laser energy sent (kJ)"); ax2.set_ylabel("measured T (C)")
    ax2.set_xlim(0, None); ax2.grid(alpha=0.25); ax2.legend()
    fig2.tight_layout(); fig2.savefig(out / "T_vs_cumulative_energy.png", dpi=140); plt.close(fig2)
    d = pd.DataFrame(rows)
    d.to_csv(out / "inspect_table.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40,
                           "display.float_format", "{:.1f}".format):
        print("\n" + "=" * 78 + "\nINSPECT: raw records\n" + "=" * 78)
        print(d.set_index("file").T)
    print("""
How to read:
  * temp_floor_C: reading while power is ~0 W. If it is far above ambient (e.g. 172-246 C)
    that is the pyrometer's floor, NOT the plate temperature; those samples must not be used.
  * E_xxxC_J: laser energy sent when the file first holds xxx C. The ramps are different, so
    do not expect equality, but a factor >2 between files at the same T (check 200/300 C
    first) points to power scaling/units, a time offset, or a trimmed record for the outlier.
  * raw_records.png: power onset vs temperature onset; a temperature that rises BEFORE
    the power does means the files are not aligned at t=0.
  * T_vs_cumulative_energy.png: curves for similar early ramps should stack; an outlier
    is the file with the problem.""")
    return d


# ============================ SCALE MODE ============================

SCALE_K = [1.00]     # 1x1 grid = a ~1 min joint-fit check. (Widen to scan properties again.)
SCALE_C = [1.00]                 # multiplies rho*cp(T)
SCALE_N_STARTS = 2


def _scale_task(args):
    fk, fc = args
    exps, network, kappa = CTX["exps"], CTX["network"], CTX["kappa"]
    tab = {k: np.array(v, float) for k, v in CTX["table0"].items()}
    tab["k"] = tab["k"] * fk
    tab["rhocp"] = tab["rhocp"] * fc
    base.set_property_table(tab)
    prob = Problem(MODEL_LIBRARY["T_LINEAR"], exps, network, kappa)
    z, J, _ = fit_problem(prob, SCALE_N_STARTS, SEED)
    x = prob.x_from_z(z)
    per = {e["name"]: evaluate(x, e, network, kappa)[0]["rmse_K"] for e in exps}
    zd = prob.zdict(z)
    r = {"f_k": fk, "f_c": fc, "mean_rmse_K": float(np.mean(list(per.values()))),
         "a_mid": zd["a_mid"], "slope": zd["slope"], **per}
    print(f"[scan f_k={fk:.2f} f_c={fc:.2f}] mean {r['mean_rmse_K']:.1f} K  "
          f"{ {k: round(v, 1) for k, v in per.items()} }  a_mid={zd['a_mid']:.2f} slope={zd['slope']:.2f}",
          flush=True)
    return r


def scale_mode(exps, network, kappa):
    """Surrogate-only (no FEM, ~10-15 min). Scale k(T) and rho*cp(T) by constants and fit ONE
    shared T_LINEAR alpha(T) to all files. Best cell far below (1.0,1.0) => a constant
    property/geometry scale is wrong (alpha was absorbing it)."""
    global USE_FILE_INITIAL_TEMP
    USE_FILE_INITIAL_TEMP = False
    out = OUTPUT_DIR / "scale_scan"
    out.mkdir(parents=True, exist_ok=True)
    CTX.update(exps=exps, network=network, kappa=kappa,
               table0={k: np.array(v, float) for k, v in base.PROPERTY_TABLE.items()})
    tasks = [(fk, fc) for fk in SCALE_K for fc in SCALE_C]
    print(f"\nSCALE: {len(tasks)} joint T_LINEAR fits over all {len(exps)} files, {N_WORKERS} worker(s)")
    if N_WORKERS > 1:
        with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=mp.get_context("fork")) as pool:
            rows = list(pool.map(_scale_task, tasks))
    else:
        rows = [_scale_task(t) for t in tasks]
    base.set_property_table(CTX["table0"])
    d = pd.DataFrame(rows)
    d.to_csv(out / "scale_scan.csv", index=False)
    piv = d.pivot_table(index="f_k", columns="f_c", values="mean_rmse_K")
    print("\n" + "=" * 70 + "\nMean RMSE (K) over all files vs property scale\n" + "=" * 70)
    with pd.option_context("display.float_format", "{:.1f}".format):
        print(piv)
    b = d.loc[d.mean_rmse_K.idxmin()]
    b0 = d[(d.f_k == 1.0) & (d.f_c == 1.0)].iloc[0]
    names = [c for c in d.columns if c.startswith("profile_")]
    print(f"\nBaseline (1.0, 1.0): {b0.mean_rmse_K:.1f} K")
    print(f"Best: f_k={b.f_k:.2f}, f_c={b.f_c:.2f} -> {b.mean_rmse_K:.1f} K (a_mid={b.a_mid:.2f}, slope={b.slope:.2f})")
    print("  per file at best: " + ", ".join(f"{n}={b[n]:.1f}" for n in names))
    if b.f_k in (min(SCALE_K), max(SCALE_K)) or b.f_c in (min(SCALE_C), max(SCALE_C)):
        print("  NOTE: best cell is on the edge of the grid; widen SCALE_K / SCALE_C.")
    print("""
How to read:
  * best cell far below the (1.0,1.0) cell (e.g. 40 K -> <8 K): a constant property/geometry
    scale is wrong. Apply the best f_k, f_c to k_equation / cp_equation in FEM_EXTRA_PARAMETERS
    (or the beam radius), delete the calibration folder, rerun FINAL.
  * every cell stays > ~15 K: not a constant scale. Next suspects: low-T k/cp, beam profile
    (top hat vs Gaussian), pyrometer spot size / lag.""")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([f"{c:g}" for c in piv.columns])
    ax.set_yticks(range(len(piv.index))); ax.set_yticklabels([f"{c:g}" for c in piv.index])
    ax.set_xlabel("rho*cp scale"); ax.set_ylabel("k scale")
    fig.colorbar(im, label="mean RMSE (K)")
    fig.tight_layout(); fig.savefig(out / "scale_scan.png", dpi=140); plt.close(fig)
    return d


# ============================ POWERSCALE MODE ============================

POWERSCALE_REF = "profile_900C"          # its scale is fixed at 1 (reference)
POWERSCALE_BOUNDS = (0.6, 1.6)
POWERSCALE_MODELS = ["T_LINEAR", "T_LINEAR_OXIDE_PHASE"]
POWERSCALE_N_STARTS = 3


def _powerscale_task(model):
    exps, network, kappa = CTX["exps"], CTX["network"], CTX["kappa"]
    cfg = MODEL_LIBRARY[model]
    names = [e["name"] for e in exps if e["name"] != POWERSCALE_REF]
    prob = Problem(cfg, exps, network, kappa, pscale_names=names)
    z, J, _ = fit_problem(prob, POWERSCALE_N_STARTS, SEED)
    x = prob.x_from_z(z)
    sm = prob.scale_map(z)
    configure_base_for_model(cfg, prob.tref)
    per = {}
    for e in exps:
        es = dict(e)
        es["power"] = e["power"] * sm.get(e["name"], 1.0)
        per[e["name"]] = evaluate(x, es, network, kappa)[0]["rmse_K"]
    at_b = [n for n, v, lo_, hi_ in zip(prob.free, z, prob.lo, prob.hi)
            if v <= lo_ + 0.01 * (hi_ - lo_) or v >= hi_ - 0.01 * (hi_ - lo_)]
    zd = prob.zdict(z)
    print(f"[powerscale {model}] mean RMSE {np.mean(list(per.values())):.1f} K "
          f"{ {k: round(v, 1) for k, v in per.items()} }  scales "
          f"{ {k: round(v, 3) for k, v in sm.items()} }  {'AT BOUND: ' + ','.join(at_b) if at_b else ''}",
          flush=True)
    return {"model": model, "mean_rmse_K": float(np.mean(list(per.values()))), "per_file": per,
            "scales": {POWERSCALE_REF: 1.0, **sm}, "z": zd, "free": prob.free, "at_bound": at_b}


def powerscale_mode(exps, network, kappa):
    """Joint fit of ONE shared alpha(T) law plus a power-scale factor per file (reference file
    fixed at 1). If RMSE collapses, the files differ by a multiplicative factor (delivered laser
    power vs commanded %, beam/pyrometer geometry) and alpha(T) itself is fine."""
    global USE_FILE_INITIAL_TEMP
    USE_FILE_INITIAL_TEMP = False
    if POWERSCALE_REF not in [e["name"] for e in exps]:
        raise ValueError("POWERSCALE_REF not among the experiments")
    out = OUTPUT_DIR / "powerscale"
    out.mkdir(parents=True, exist_ok=True)
    CTX.update(exps=exps, network=network, kappa=kappa)
    models = list(POWERSCALE_MODELS)
    if N_WORKERS > 1 and len(models) > 1:
        with ProcessPoolExecutor(max_workers=min(N_WORKERS, len(models)),
                                 mp_context=mp.get_context("fork")) as pool:
            rs = list(pool.map(_powerscale_task, models))
    else:
        rs = [_powerscale_task(m) for m in models]
    peak = {e["name"]: float(e["power"].max()) for e in exps}
    rows = []
    for r in rs:
        for n, sc in r["scales"].items():
            rows.append({"model": r["model"], "file": n, "peak_commanded_W": peak[n],
                         "power_scale": sc, "implied_delivered_peak_W": peak[n] * sc,
                         "rmse_K": r["per_file"][n]})
    d = pd.DataFrame(rows)
    d.to_csv(out / "powerscale.csv", index=False)
    (out / "powerscale.json").write_text(json.dumps(rs, indent=2, default=str), encoding="utf-8")
    print("\n" + "=" * 78 + "\nJOINT FIT: one alpha(T) law + per-file power scale\n" + "=" * 78)
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print(d.sort_values(["model", "peak_commanded_W"]))
    for r in rs:
        print(f"\n{r['model']}: mean RMSE {r['mean_rmse_K']:.1f} K; shared law a_mid={r['z']['a_mid']:.3f}, "
              f"slope={r['z']['slope']:.3f}")
    print("""
How to read:
  * mean RMSE falls to a few K with scales that differ from 1: the files differ by a power-like
    factor. If the scale rises/falls systematically with peak commanded power, it is the laser's
    power-vs-command calibration (measure it, or fit a smooth correction P_actual(P_cmd)).
  * RMSE falls and scales are all ~1 (+/-5%): then it was just the law's shape/bounds.
  * RMSE stays > ~15 K even with free scales: the alpha(T) law shape, history, or file data
    still disagree; send me the per-file residual plots (DIAGNOSE mode).
  * scale values AT BOUND (0.6/1.6): that file's data is inconsistent with the others.""")
    return d


# ============================ NUISANCE MODE ============================

PYRO_EFF_BOUNDS = (0.08, 0.80)
NUISANCE_REF_FILES = ["profile_900C", "profile_600C"]   # consistent pair: nuisance fixed (scale 1, nominal setting)
NUISANCE_MODELS = ["T_LINEAR_OXIDE_PHASE"]
NUISANCE_VARIANTS = ["power", "pyro"]     # "power": per-file power scale; "pyro": per-file effective pyrometer emissivity


def _nuisance_task(args):
    model, variant = args
    exps, network, kappa = CTX["exps"], CTX["network"], CTX["kappa"]
    cfg = MODEL_LIBRARY[model]
    free_files = [e["name"] for e in exps if e["name"] not in NUISANCE_REF_FILES]
    prob = Problem(cfg, exps, network, kappa,
                   pscale_names=free_files if variant == "power" else (),
                   pyro_names=free_files if variant == "pyro" else ())
    z, J, _ = fit_problem(prob, POWERSCALE_N_STARTS, SEED)
    x = prob.x_from_z(z)
    sm, em = prob.scale_map(z), prob.pyro_map(z)
    configure_base_for_model(cfg, prob.tref)
    per, val = {}, {}
    for e in exps:
        es = dict(e)
        es["power"] = e["power"] * sm.get(e["name"], 1.0)
        es["pyro_eps_setting"] = em.get(e["name"], e["pyro_eps_setting"])
        per[e["name"]] = evaluate(x, es, network, kappa)[0]["rmse_K"]
        val[e["name"]] = sm.get(e["name"], 1.0) if variant == "power" else es["pyro_eps_setting"]
    at_b = [n for n, v, lo_, hi_ in zip(prob.free, z, prob.lo, prob.hi)
            if v <= lo_ + 0.01 * (hi_ - lo_) or v >= hi_ - 0.01 * (hi_ - lo_)]
    zd = prob.zdict(z)
    print(f"[nuisance {model} | {variant}] mean RMSE {np.mean(list(per.values())):.1f} K "
          f"{ {k: round(v, 1) for k, v in per.items()} }  values { { k: round(v, 3) for k, v in val.items()} } "
          f"{'AT BOUND: ' + ','.join(at_b) if at_b else ''}", flush=True)
    return {"model": model, "variant": variant, "mean_rmse_K": float(np.mean(list(per.values()))),
            "per_file": per, "values": val, "z": zd, "at_bound": at_b}


def nuisance_mode(exps, network, kappa):
    """Joint shared alpha law; the files NOT in NUISANCE_REF_FILES get either a power scale or an
    effective pyrometer emissivity. Whichever explains the outliers with plausible values tells
    you what differs about those files."""
    global USE_FILE_INITIAL_TEMP
    USE_FILE_INITIAL_TEMP = False
    out = OUTPUT_DIR / "nuisance"
    out.mkdir(parents=True, exist_ok=True)
    CTX.update(exps=exps, network=network, kappa=kappa)
    tasks = [(m, v) for m in NUISANCE_MODELS for v in NUISANCE_VARIANTS]
    if N_WORKERS > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(N_WORKERS, len(tasks)),
                                 mp_context=mp.get_context("fork")) as pool:
            rs = list(pool.map(_nuisance_task, tasks))
    else:
        rs = [_nuisance_task(t) for t in tasks]
    rows = []
    nominal = {e["name"]: e["pyro_eps_setting"] for e in exps}
    for r in rs:
        for n, v in r["values"].items():
            rows.append({"model": r["model"], "variant": r["variant"], "file": n,
                         "nominal_pyro_setting": nominal[n],
                         "fitted_value": v, "rmse_K": r["per_file"][n]})
    d = pd.DataFrame(rows)
    d.to_csv(out / "nuisance.csv", index=False)
    print("\n" + "=" * 78 + "\nNUISANCE: which per-file correction explains the outliers?\n" + "=" * 78)
    with pd.option_context("display.width", 200, "display.float_format", "{:.2f}".format):
        print(d.sort_values(["model", "variant", "file"]))
    for r in rs:
        print(f"{r['model']} | {r['variant']}: mean RMSE {r['mean_rmse_K']:.1f} K")
    print("""
How to read:
  * 'pyro' variant reaches a few K and the fitted emissivities are plausible (0.15-0.5) while
    'power' does not -> those files' temperature scale/setting differs from what the filename
    says (check the pyrometer range/setting actually used, and whether T_used_C is raw or corrected).
  * 'power' variant reaches a few K and 'pyro' does not -> a real absorbed-power difference
    (laser output, optics/alignment, specimen surface) for those files.
  * both fall similarly -> they are degenerate at this data; use lab notes to decide.
  * neither reaches ~10 K -> the files' shapes (ramp rate/history) differ, not just a scale.""")
    return d

# ============================ REPORTING ============================

def summarise(results, exps):
    rows, prow = [], []
    for r in results:
        if "error" in r:
            continue
        for name, m in r["metrics"].items():
            rows.append({"model": r["model"], "fold": r["fold"], "experiment": name,
                         "n_free": len(r["free"]), **m})
        prow.append({"model": r["model"], "fold": r["fold"], "objective": r["objective"],
                     "tref_K": r["tref"], "at_bound": ",".join(r["at_bound"]),
                     "k_ref_s_inv": math.exp(r["z"]["log_k"]) if "log_k" in r["free"] else float("nan"),
                     **{n: r["z"][n] for n in r["free"] if n != "log_k"}, **r["alphas"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "cv_summary.csv", index=False)
    pd.DataFrame(prow).to_csv(OUTPUT_DIR / "cv_parameters.csv", index=False)

    held = df[df.role == "held_out"]
    if held.empty:
        print("No held-out results.")
        return df
    tab = held.pivot_table(index="model", columns="experiment", values="rmse_K")
    tab["mean_heldout_RMSE_K"] = tab.mean(axis=1)
    tab["worst_heldout_RMSE_K"] = tab.drop(columns="mean_heldout_RMSE_K").max(axis=1)
    train_mean = (df[(df.role == "train") & (df.fold != "ALL")]
                  .groupby("model").rmse_K.mean())
    tab["mean_train_RMSE_K"] = train_mean
    tab["n_free"] = df.groupby("model").n_free.first()
    tab = tab.sort_values("mean_heldout_RMSE_K")
    tab.to_csv(OUTPUT_DIR / "cv_table.csv")
    print("\n" + "=" * 78 + "\nCROSS-VALIDATION (held-out RMSE, K; lower is better)\n" + "=" * 78)
    with pd.option_context("display.width", 200, "display.max_columns", 30,
                           "display.float_format", "{:.2f}".format):
        print(tab)
    print("\nChoose the simplest model whose mean/worst held-out RMSE is within ~1 K of the best.")
    print("A model that wins on train RMSE but loses on held-out RMSE is fitting "
          "missing physics, not absorptivity.")
    return df


def plot_cv_bars(df):
    held = df[df.role == "held_out"]
    if held.empty:
        return
    tab = held.pivot_table(index="experiment", columns="model", values="rmse_K")
    ax = tab.plot(kind="bar", figsize=(9, 5))
    ax.set_ylabel("Held-out RMSE (K)"); ax.set_xlabel("held-out file")
    ax.grid(alpha=0.25, axis="y")
    plt.tight_layout(); plt.savefig(OUTPUT_DIR / "cv_heldout_rmse.png", dpi=150)
    plt.close()


def plot_heldout(r):
    for name, m in r["metrics"].items():
        if m["role"] != "held_out":
            continue
        d = pd.read_csv(OUTPUT_DIR / "runs" / r["model"] / r["fold"] / f"{name}.csv")
        fig, (ax, ar) = plt.subplots(2, 1, figsize=(9, 6.5), sharex=True,
                                     gridspec_kw={"height_ratios": [3, 1]})
        ax.plot(d.time_s, d.measured_K - 273.15, "k.", ms=3, label="measured")
        ax.plot(d.time_s, d.predicted_pyrometer_K - 273.15, "r-", lw=1.8,
                label="predicted (pyrometer-apparent)")
        ax.plot(d.time_s, d.predicted_true_surface_K - 273.15, "--", color="tab:orange",
                lw=1, label="predicted true surface T")
        ax.set_ylabel("Temperature (C)"); ax.grid(alpha=0.25); ax.legend()
        ax.set_title(f"{r['model']}: HELD-OUT {name}  RMSE {m['rmse_K']:.1f} K "
                     f"(ramp {m['ramp_rmse_K']:.1f} / hold {m['hold_rmse_K']:.1f}), "
                     f"bias {m['bias_K']:+.1f} K")
        inw = d.in_fit.to_numpy()
        ar.plot(d.time_s[inw], d.residual_K[inw], "b-", lw=1)
        ar.axhline(0, color="k", lw=0.8); ar.grid(alpha=0.25)
        ar.set_xlabel("Time (s)"); ar.set_ylabel("model - data (K)")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"heldout_{r['model']}_{name}.png", dpi=150)
        plt.close(fig)


def plot_alpha_models(results, model):
    rs = [r for r in results if r["model"] == model and "error" not in r]
    if not rs:
        return
    cfg = MODEL_LIBRARY[model]
    Tg = np.linspace(200.0, 1050.0, 120)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for r in rs:
        configure_base_for_model(cfg, r["tref"])
        x = np.asarray(r["x13"])
        al = [alpha_dose_free(T + 273.15, x) for T in Tg]
        if r["fold"] == "ALL":
            a1.plot(Tg, al, "k-", lw=2.5, label="all-data fit")
        else:
            a1.plot(Tg, al, lw=1, label=r["fold"].replace("holdout_", "w/o "))
    a1.set_xlabel("T (C)"); a1.set_ylabel("alpha (zero dose)")
    a1.set_title(f"{model}: spread across folds = extrapolation uncertainty")
    a1.grid(alpha=0.25); a1.legend(fontsize=7)
    allr = [r for r in rs if r["fold"] == "ALL"]
    if allr:
        for name in allr[0]["metrics"]:
            d = pd.read_csv(OUTPUT_DIR / "runs" / model / "ALL" / f"{name}.csv")
            m = d.in_fit.to_numpy()
            a2.plot(d.predicted_true_surface_K[m] - 273.15, d.alpha[m], label=name)
        a2.set_xlabel("True surface T (C)"); a2.set_ylabel("alpha along trajectory")
        a2.set_title("all-data fit: alpha actually seen by each file")
        a2.grid(alpha=0.25); a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"alpha_models_{model}.png", dpi=150)
    plt.close(fig)


def save_final_parameters(results):
    for r in results:
        if "error" in r or r["fold"] != "ALL":
            continue
        out = {"model": r["model"], "x13": r["x13"],
               "x13_names": list(base.OPT_NAMES), "T_ref_K": r["tref"],
               "free_parameters": r["free"], "z": r["z"],
               "k_ref_s_inv": math.exp(r["z"]["log_k"]),
               "settings_for_stage_D": {
                   "HISTORY_MODEL": ("NONE" if not MODEL_LIBRARY[r["model"]]["history"] else
                                     "CONSTANT_DOSE" if MODEL_LIBRARY[r["model"]]["kinetics"] == "CONSTANT"
                                     else "ARRHENIUS_DOSE"),
                   "ABSORPTIVITY_MODEL": "PHASE_BIMODAL" if MODEL_LIBRARY[r["model"]]["phase"] else "LEGACY",
                   "TEMP_LAW": "ANCHORED_MONOTONE", "TEMP_RESPONSE_ORDER": 2,
                   "ALPHA_SATURATION": ALPHA_SATURATION,
                   "ALPHA_MIN": ALPHA_MIN, "ALPHA_MAX": ALPHA_MAX,
                   "HISTORY_EXPONENT_FIXED": HISTORY_P_FIXED,
                   "T_REF_K": r["tref"]},
               "metrics": r["metrics"]}
        (OUTPUT_DIR / f"final_parameters_{r['model']}.json").write_text(
            json.dumps(out, indent=2), encoding="utf-8")


def fem_check(results, exps, network, kappa):
    """Run your Stage D (3D FEM with the live law) for held-out files."""
    rs = [r for r in results if r["model"] == FEM_CHECK_MODEL
          and "error" not in r and r["holdout"]]
    if not rs:
        print("FEM check: no held-out folds for", FEM_CHECK_MODEL)
        return
    cfg = MODEL_LIBRARY[FEM_CHECK_MODEL]
    for r in rs:
        configure_base_for_model(cfg, r["tref"])
        x = np.asarray(r["x13"])
        for e in exps:
            if e["name"] not in r["holdout"]:
                continue
            base.EMISSIVITY = float(e["eps_total"])
            base.PYROMETER_ASSUMED_EMISSIVITY = float(e["pyro_eps_setting"])
            base.LUMPED_DT_S = BASE_DT
            base.FEM_VALIDATION_DIR = OUTPUT_DIR / "fem_check" / FEM_CHECK_MODEL / r["fold"]
            try:
                base.stage_d(e, x, network, kappa)
            except Exception:
                traceback.print_exc()


# ============================ MAIN ============================

def main():
    global base, BASE_DT
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base = load_base(BASE_SCRIPT)
    BASE_DT = float(base.LUMPED_DT_S)
    configure_base_once()
    exps = load_experiments()
    if len(exps) < 3 and CV_MODE == "LOO":
        raise ValueError("LOO needs at least 3 files (>=2 to train on).")
    for m in MODELS_TO_RUN:
        if m not in MODEL_LIBRARY:
            raise ValueError(f"Unknown model {m!r}")

    if MODE == "INSPECT":
        inspect_mode(exps)
        print(f"\nINSPECT complete. Outputs: {OUTPUT_DIR.resolve()}")
        return
    network, kappa = calibrate(exps)
    CTX.update(exps=exps, network=network, kappa=kappa)
    print(f"\nkappa = {kappa:.3f}; fitting dt = {FIT_DT_S} s; reporting dt = {BASE_DT} s")

    (OUTPUT_DIR / "run_settings.json").write_text(json.dumps({
        "experiments": [{"name": e["name"], "pyro_eps_setting": e["pyro_eps_setting"],
                         "eps_total": e["eps_total"], "ramp_end_s": e["ramp_end_s"]}
                        for e in exps],
        "mode": MODE, "use_file_initial_temp": USE_FILE_INITIAL_TEMP, "models": MODELS_TO_RUN, "cv_mode": CV_MODE, "holdout": HOLDOUT_NAMES,
        "eps_cal": EPS_CAL, "h_conv": H_CONV, "alpha_bounds": [ALPHA_MIN, ALPHA_MAX],
        "pyro_actual_model": PYRO_ACTUAL_MODEL, "n_starts": N_STARTS,
        "loss": LOSS}, indent=2), encoding="utf-8")

    if RUN_FREE_ALPHA_DIAGNOSTIC and MODE != "FREEALPHA":
        print("\nModel-free alpha(t) diagnostic ...")
        free_alpha_diagnostic(exps, network, kappa)

    if MODE == "NUISANCE":
        nuisance_mode(exps, network, kappa)
        print(f"\nNUISANCE complete. Outputs: {OUTPUT_DIR.resolve()}")
        return
    if MODE == "POWERSCALE":
        powerscale_mode(exps, network, kappa)
        print(f"\nPOWERSCALE complete. Outputs: {OUTPUT_DIR.resolve()}")
        return
    if MODE == "SCALE":
        scale_mode(exps, network, kappa)
        print(f"\nSCALE complete. Outputs: {OUTPUT_DIR.resolve()}")
        return
    if MODE == "FREEALPHA":
        free_alpha_diagnostic(exps, network, kappa)
        print(f"\nFREEALPHA complete. Outputs: {OUTPUT_DIR.resolve()}")
        return
    if MODE == "ALIGN":
        align_mode(exps, network, kappa)
        print(f"\nALIGN complete. Outputs: {OUTPUT_DIR.resolve()}")
        return
    if MODE == "FINAL":
        final_pipeline(exps, network, kappa)
        print(f"\nFINAL complete. Outputs: {OUTPUT_DIR.resolve()}")
        return
    if MODE == "DIAGNOSE":
        diagnose(exps, network, kappa)
        print(f"\nDIAGNOSE complete. Outputs: {OUTPUT_DIR.resolve()}")
        return
    if MODE == "FEM":
        fem_mode(exps, network, kappa)
        print(f"\nFEM mode complete. Outputs: {OUTPUT_DIR.resolve()}")
        return
    if MODE != "CV":
        raise ValueError("MODE must be NUISANCE, POWERSCALE, SCALE, INSPECT, FREEALPHA, ALIGN, FINAL, DIAGNOSE, FEM or CV")

    if CV_MODE == "LOO":
        folds = [(e["name"],) for e in exps]
    elif CV_MODE == "FIXED":
        folds = [tuple(HOLDOUT_NAMES)]
    else:
        raise ValueError("CV_MODE must be LOO or FIXED")
    tasks = [(m, f) for m in MODELS_TO_RUN for f in folds]
    if FIT_ALL_FINAL:
        tasks += [(m, ()) for m in MODELS_TO_RUN]
    tasks.sort(key=lambda t: len(t[1]))            # all-data (longest) first
    print(f"\n{len(tasks)} fit tasks, {N_WORKERS} worker(s)\n")
    results = run_all_tasks(tasks)

    bad = [r for r in results if "error" in r]
    for r in bad:
        print(f"FAILED [{r['model']} | {r['fold']}]: {r['error']}")
    df = summarise(results, exps)
    if not df.empty:
        plot_cv_bars(df)
    for r in results:
        if "error" not in r and r["holdout"]:
            plot_heldout(r)
    for m in MODELS_TO_RUN:
        plot_alpha_models(results, m)
    save_final_parameters(results)
    if RUN_FEM_CHECK:
        fem_check(results, exps, network, kappa)
    print(f"\nOutputs: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
