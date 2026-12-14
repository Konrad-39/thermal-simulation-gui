#!/usr/bin/env python3
"""
Dual-profile, selectable effective-absorptivity fit with six-node FEM
calibration and live-law 3D FEM forward validation (model M2 + optional
temperature-dependent history sensitivity, plus selectable history-kinetics branches and an optional phase-aware
bimodal absorptivity branch.

Absorptivity law (shared by all experiments; surface state starts at 0 in each):
    theta = (T - T_REF_K) / 1000
    raw   = am0 + am1*theta + am2*theta**2
            + (dA + dA_T*theta)*(1 - exp(-sqrt(u)))  [new model]
    alpha = smooth_saturate(raw, ALPHA_MIN, ALPHA_MAX)
    du/dt = k_ref * exp[-Ea/R * (1/T - 1/T_REF_K)]
Fitted: x = [am0, am1, dA, am2, log(k_ref), Ea_kJ_mol, dA_T].
The original history models fix dA_T=0. The new model changes only the
optical sensitivity to history; it does not calculate oxide thickness.
Emissivity is held CONSTANT
(EMISSIVITY), as used during data collection, so the fitted alpha is an
EFFECTIVE absorptivity that also absorbs property / network errors.
T_REF_K is fixed from the fitted data; for Arrhenius kinetics it is chosen from the exposure-weighted harmonic reference temperature when available.

Optional PHASE_BIMODAL branch: the original pre-transition law is retained,
while a second post-transition curve is represented by a fitted offset and
slope change. A logistic phase fraction blends the curves continuously.
Transition temperature and width are fixed initially to avoid an
unidentifiable tradeoff with the phase-curve offset; set
FIT_PHASE_TRANSITION_SHAPE=True only with sufficient data spanning both sides:
  f_beta(T) = 1/(1+exp(-(T-T_beta)/w_beta))
  alpha_raw = alpha_legacy(T,u) + f_beta*(Delta_alpha_0
                                             + Delta_alpha_1*theta)
The transition temperature and width are fitted within physically constrained
bounds. This is a phenomenological optical model, not a phase-fraction or
transformation-kinetics calculation. History kinetics remain the existing
selected model and are shared across the two phases.

Stages
  A  3D FEM per experiment with CONSTANT alpha (native oxidation model off).
  B  Joint six-node network calibration + surface closure kappa; then frozen.
  D0 (optional) free-form alpha(t) diagnostic per profile: the lowest error ANY
     absorptivity law could reach with the frozen network.
  C  C1: Ea-fixed fit, then C2: optional Ea fit, with parameter count
     depending on selected history model.
     Optional single-profile fits and Ea profile.
     Experiments with "use_in_fit": False are HELD OUT: predicted, not fitted.
  D  3D FEM per experiment with the fitted law injected at runtime by an
     instance-level wrapper. No experimental temperature is used.

Only the USER SETTINGS section should need editing. For model comparison, run
separate copies with HISTORY_MODEL set to ARRHENIUS_DOSE, EXP_TEMP_DOSE, and
CONSTANT_DOSE. Stage A/B cache compatibility is checked; compare Stage C and D
with identical profile/mesh/weight settings. Absorptivity is smoothly bounded
inside (0,1), with ALPHA_MIN/MAX defaulting to 0.001/0.999.
Dependencies: numpy, pandas, scipy, matplotlib; FEniCS (dolfin) for A and D.
"""

from pathlib import Path
import json
import sys
import time
import math
import traceback
import shutil

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import qmc
from scipy.ndimage import gaussian_filter1d

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================ USER SETTINGS ============================

SIMULATION_REPO = Path("/home/kmuly/Thermal-sim-github/thermal-simulation-gui")
OUTPUT_ROOT = Path(
    "/home/kmuly/Thermal-sim-github/thermal-simulation-gui/"
    "ti_surface_history_fit_selectable")
OUTPUT_DIR = OUTPUT_ROOT  # main() assigns a unique mode/model subfolder.
# Reuse a prior Stage A/B calibration only if its data/mesh settings match.
CALIBRATION_CACHE_DIR = Path(
    "/home/kmuly/Thermal-sim-github/thermal-simulation-gui/"
    "dual_profile_absorptivity_fit_6node")
ALLOW_LEGACY_STAGE_A_CACHE = True  # force metadata-verified cache only
ALLOW_LEGACY_STAGE_B_CACHE = True  # avoid stale calibration reuse

# ---- Experiments (edit paths; add/remove entries as needed, >= 2 advised) ----
# Any key in EXPERIMENT_DEFAULTS can be overridden per experiment.
# Set "use_in_fit": False to HOLD OUT a profile (predicted, never fitted).
EXPERIMENT_DEFAULTS = {
    "power_has_header": False,
    "power_time_col": 0,
    "power_value_col": 1,
    "power_is_watts": False,        # False -> percent of PEAK_POWER_W
    "temp_has_header": True,
    "temp_time_col": "t_rel_s",
    "temp_value_col": "T_used_C",
    "temp_unit": "C",               # "C" or "K"
    "power_time_offset_s": 0.0,
    "temp_time_offset_s": 0.0,
    "fit_start_s": 3.0,             # skip pyrometer floor
    "fit_end_s": None,              # None -> end of overlap
    "use_in_fit": True,
    "fit_min_temp_C": 200,          # minimum temperature for fitting (C)
    "fit_initial_temp_C": None,
}
EXPERIMENTS = [
    {"name": "profile_1000C",
     "fit_initial_temp_C": 246.67,
     "ramp_end_s": 62.0,          # 60 s ramp, then 30 s hold
     "power_file": Path(
         "/home/kmuly/Thermal-sim-github/thermal-simulation-gui/"
         "thermal_simulation/example_in/1mmTi_1000_60-30_e0.35_processed.csv"),
     "temp_file": Path(
         "/mnt/c/Users/kmuly/OneDrive - Johns Hopkins/HELP/High Temp Paper stuff/"
         "HL_data_Model_cal/1mmTi_1000_60-30_e0.35.csv")},

    {"name": "profile_600C",
     "ramp_end_s": 32.0,          # 30 s ramp, then 30 s hold
     "power_file": Path(
         "/home/kmuly/Thermal-sim-github/thermal-simulation-gui/"
         "thermal_simulation/example_in/1mmTi_600_30-30_e0.35_processed.csv"),
     "temp_file": Path(
         "/mnt/c/Users/kmuly/OneDrive - Johns Hopkins/HELP/High Temp Paper stuff/"
         "HL_data_Model_cal/1mmTi_600_30-30_e0.35.csv")},
]
PEAK_POWER_W = 300.0

# ---- FIT AND MODEL SELECTION ----
# "HIGH_ONLY": fit only HIGH_TEMP_PROFILE_NAME; other profiles are held out.
# "BOTH": jointly fit all listed profiles.
# "CUSTOM": respect each experiment's use_in_fit flag below.
FIT_MODE = "HIGH_ONLY"
HIGH_TEMP_PROFILE_NAME = "profile_1000C"

# Reduced-order network calibration:
# "ALL_PROFILES" uses both constant-alpha FEM runs to calibrate the six-node
# network, regardless of FIT_MODE. This keeps the thermal-network calibration
# identical when comparing HIGH_ONLY against BOTH (recommended).
# "FIT_PROFILES" uses only the profiles selected for Stage C; this is a stricter
# holdout, but changes the reduced-order calibration between fit modes.
NETWORK_CALIBRATION_MODE = "ALL_PROFILES"

# Select ONE kinetics branch per run. Run the same data/mesh settings for each
# branch to compare models without changing the thermal calibration:
# "ARRHENIUS_DOSE": u_dot=k_ref*exp[-Ea/R*(1/T-1/Tref)]; stretched-exponential response.
# "EXP_TEMP_DOSE": u_dot=k_ref*exp[b_k*(T-Tref)/1000]; empirical non-Arrhenius dose.
# "CONSTANT_DOSE": u_dot=k_ref; history accumulation independent of T, while
#                  dA_T may still make the optical sensitivity temperature-dependent.
# "TEMP_DEPENDENT_DOSE": legacy Arrhenius dose + (dA+dA_T*theta) sensitivity.
# "PARABOLIC_DOSE": legacy Arrhenius dose with fixed p=0.5 by default.
# "FIRST_ORDER_STATE": dxi/dt=k(T)*(1-xi), using Arrhenius kinetics.
# "NONE": no history term; instantaneous temperature-only law.
# All dose states are phenomenological exposure variables, not oxide thickness.
HISTORY_MODEL = "PARABOLIC_DOSE"
# Set True to run the three candidate dose kinetics in separate output folders.
# This repeats Stage A/B unless compatible caches exist; leave False for one run.
RUN_MODEL_SUITE = True
MODEL_SUITE = [ "EXP_TEMP_DOSE", "CONSTANT_DOSE"]#"ARRHENIUS_DOSE"
TEMP_LAW = "ANCHORED_MONOTONE"
# ---- Stretched-exponential history response ----
# "FIXED": use HISTORY_EXPONENT_FIXED
# "FIT": optimize history_p along with the other absorptivity parameters
HISTORY_EXPONENT_MODE = "FIT"

HISTORY_EXPONENT_FIXED = 0.50
HISTORY_EXPONENT_INITIAL = 0.50
HISTORY_EXPONENT_BOUNDS = (0.15, 1.5)


# Pointwise temperature error penalty
USE_POINTWISE_PENALTY = True

POINTWISE_TOL_K = 1.0
POINTWISE_PENALTY_WEIGHT = 2.0

# Instantaneous temperature law:
# 1 -> linear in temperature; 2 -> quadratic in temperature.
TEMP_RESPONSE_ORDER = 2

# "SMOOTH" is differentiable for least-squares; "CLIP" reproduces the hard
# alpha bounds used by the older single-profile script.
ALPHA_SATURATION = "SMOOTH"

# Fit activation energy in the final C2 stage. Set False to reproduce the
# fixed-Ea first-order baseline (e.g. FIXED_EA_KJ_MOL=205 for the old model).
FIT_EA = False
FIXED_EA_KJ_MOL = 205.0

# ---- Absorptivity model selection ----
# "LEGACY": exactly the existing temperature/history law (phase parameters frozen).
# "PHASE_BIMODAL": adds a separate post-beta baseline and slope, smoothly
# blended across the alpha->beta transition. This is the recommended test.
ABSORPTIVITY_MODEL = "PHASE_BIMODAL"
PHASE_TRANSITION_INITIAL_K = 1160.0
PHASE_TRANSITION_BOUNDS_K = (1135.0, 1185.0)
PHASE_TRANSITION_WIDTH_INITIAL_K = 10.0
PHASE_TRANSITION_WIDTH_BOUNDS_K = (2.0, 40.0)
# Keep transition location/width fixed initially; set True only when the data
# resolve a broad temperature interval on BOTH sides of the transition.
FIT_PHASE_TRANSITION_SHAPE = False

# ---- Absorptivity law parameter bounds / initial guess ----
# T_REF_K is reset in main() to the midpoint of the pooled measured fit range.
T_REF_K = 880.0
R_GAS = 8.314462618
ALPHA_MIN, ALPHA_MAX = 0.001, 0.999  # strictly inside physical [0,1]
# x = [am0, am1, dA, am2, log(k_ref), Ea_kJ_mol, dA_T]
# dA_T is active only for TEMP_DEPENDENT_DOSE; it is fixed at zero for the
# original history models, preserving their previous equations.
LAW_NAMES = [
    "am0",
    "am1",
    "dA",
    "am2",
    "k_ref",
    "Ea_kJ_mol",
    "dA_T",
    "history_p",
]

LAW_LOWER = [
    0.05, -3.80, -0.30, -1.50,
    1e-6, 80.0, -1.0,
    HISTORY_EXPONENT_BOUNDS[0],
]

LAW_UPPER = [
    0.70, 2.80, 0.60, 1.50,
    1.0, 350.0, 1.0,
    HISTORY_EXPONENT_BOUNDS[1],
]

LAW_X0 = [
    0.35, 0.15, 0.20, 0.00,
    1e-2, 150.0, 0.0,
    HISTORY_EXPONENT_INITIAL,
]

if TEMP_LAW == "ANCHORED_MONOTONE":
    #            am0   am1  dA    am2  k_ref  Ea     dA_T
    LAW_LOWER = [0.005, 0.0, 0.0,  0.0, 1e-7,  80.0, -0.5, HISTORY_EXPONENT_BOUNDS[0]]
    LAW_UPPER = [0.990, 1.8, 0.9,  1.8, 5.0,  350.0,  0.5, HISTORY_EXPONENT_BOUNDS[1]]
    LAW_X0    = [0.55, 0.2, 0.0,  0.0, 1e-2, 150.0,  0.1, HISTORY_EXPONENT_INITIAL]

# Four additive parameters for the optional phase-aware branch:
# [phase_delta_alpha, phase_delta_slope, T_transition_K, width_K].
# Delta terms are applied to the post-transition curve relative to the
# pre-transition curve. Bounds prevent an unphysical discontinuous jump.
LAW_NAMES += ["phase_delta_alpha", "phase_delta_slope",
              "phase_transition_K", "phase_width_K"]
LAW_LOWER += [-0.45, -0.60, PHASE_TRANSITION_BOUNDS_K[0],
              PHASE_TRANSITION_WIDTH_BOUNDS_K[0]]
LAW_UPPER += [ 0.45,  0.60, PHASE_TRANSITION_BOUNDS_K[1],
              PHASE_TRANSITION_WIDTH_BOUNDS_K[1]]
LAW_X0 += [0.0, 0.0, PHASE_TRANSITION_INITIAL_K,
           PHASE_TRANSITION_WIDTH_INITIAL_K]
# Empirical exponential-in-temperature dose slope (active only for EXP_TEMP_DOSE).
LAW_NAMES += ["kinetic_temp_slope"]
LAW_LOWER += [-8.0]
LAW_UPPER += [8.0]
LAW_X0 += [0.0]

# Multistart uses a space-filling Latin-hypercube design, followed by a local
# linear-loss refinement of the best robust solution when enabled.
USE_LHS_MULTISTART = True
REFINE_BEST_WITH_LINEAR_LOSS = True
REPORT_JACOBIAN_IDENTIFIABILITY = True

LOSS = "soft_l1"                     # "huber"/"soft_l1" only once the fit is understood
N_STARTS_C1 = 50                    # phase model has four additional fitted parameters
N_STARTS_C2 = 30                   # C2: local starts around C1
C2_LOCAL_SIGMA = 0.15               # start spread as a fraction of bound range
MAX_NFEV = 1200
SEED = 17
TEMP_TOL_K = 1.0                    # residual scale
SLOPE_WEIGHT = 0.5                  # >0 adds a smoothed dT/dt residual term
SLOPE_TOL_K_S = 2.0
# Stage C objective weights. Renormalized over the experiments actually fitted.
PROFILE_WEIGHTS = {"profile_1000C": 0.50, "profile_600C": 0.50}
RAMP_HOLD_WEIGHTS = {
    "profile_1000C": {"ramp": 0.50, "hold": 0.50},
    "profile_600C": {"ramp": 0.50, "hold": 0.50},
}
RUN_FREE_ALPHA_DIAGNOSTIC = False    # lowest error any alpha law could reach
RUN_SINGLE_PROFILE_FITS = False     # fit each profile alone with C1 structure
N_STARTS_SINGLE = 10
N_EA_PROFILE = 9                    # Ea profile points across bounds
N_STARTS_EA_PROFILE = 6
RUN_EA_PROFILE = False              # adds many extra starts

# ---- Stage A/B ----
REUSE_STAGE_B = True
FEM_CAL_ALPHA = 0.55
REUSE_STAGE_A = True
CORR_NAMES = ["g12", "g23", "g34", "g45", "g56", "c_hot"]
CORR_FIT_FLAGS = {"g12": True, "g23": True, "g34": True, "g45": True,
                  "g56": True, "c_hot": False}
CORR_BOUNDS = (0.25, 4.0)
CORR_REG_WEIGHT = 0.05
NODE_TOL_K = 5.0
NODE_WEIGHTS = [2.0, 1.0, 1.0, 1.0, 1.0, 1.0]
CAL_START_S = 0.0
N_STARTS_CAL = 8
USE_SURFACE_CLOSURE = True          # False -> law sees node-1 temperature
KAPPA_BOUNDS = (0.1, 10.0)

# ---- Stage D ----
RUN_STAGE_D = True
FEM_MESH_CAL = "default"
FEM_MESH_VALIDATION = "default"
FEM_MESH_PRESETS = {
    "default": {
        "cells_across_beam": 8,
        "fine_zone_radius_factor": 1.25,
        "far_growth_ratio": 2,
        "z_first_layer_microns": 25,
        "z_growth_ratio": 1.5,
        # finer alternative:
        # "cells_across_beam": 8,
        # "fine_zone_radius_factor": 2.0,
        # "far_growth_ratio": 1.4,
        # "z_first_layer_microns": 25,
        # "z_growth_ratio": 1.3,
        "max_cells": 500000,
        "use_graded_mesh": True,
        "use_adaptive_mesh": False,
    },
}
FEM_DT_S = 0.05
FEM_OUTPUT_INTERVAL_S = 0.50
FEM_SOLVER_PROFILE = "balanced"
# Extra parameters copied verbatim into LaserHeatingSimulation.parameters.
FEM_EXTRA_PARAMETERS = {
    "solver_profile": FEM_SOLVER_PROFILE,
    'cp_equation':  'cp_base + 0.21*(T-298) - 0.21*(T-1160)/(1+exp(-(T-1160)/10))'
                ' + 8.8e4/(20*2.5066)*exp(-0.5*((T-1160)/20)**2)',
    'k_equation':   'k_base - 0.001*(T-298)'
                    ' + (1.8 + 0.0065*(T-1160))/(1+exp(-(T-1160)/12))',
    'rho_equation': 'rho_base * (1 - 2.6e-5 * (T - 298))',
    }
FEM_VALIDATION_DIR = OUTPUT_DIR / "fem_validation"
FEM_TEMPERATURE_ATTR = "u"
FEM_LASER_ON_ZMAX = True
SURFACE_OBS_RADIUS_M = 1.0e-3       # disk radius for surface average

# ---- Geometry / material / boundary conditions (same for ALL profiles) ----
AMBIENT_K = 298.0
RHO = 4506.0
CP = 523.0
K_THERMAL = 21.9
PLATE_L = 40.0e-3
PLATE_W = 40.0e-3
PLATE_H = 1.0e-3
BEAM_RADIUS = 1.0e-3
HOTSPOT_DEPTH = 0.10e-3
RADIAL_R1, RADIAL_R2, RADIAL_R3 = 3.0e-3, 8.0e-3, 16.0e-3
EMISSIVITY = 0.35                   # total/hemispherical thermal emissivity for FEM

# ---- 2.0 um pyrometer forward model (separate from FEM thermal emissivity) ----
PYROMETER_FORWARD_MODEL = True
PYROMETER_WAVELENGTH_UM = 2.0       # nominal center wavelength; monochromatic approximation
PYROMETER_ASSUMED_EMISSIVITY = 0.35 # enter the fixed emissivity setting used by the instrument
# Actual sample spectral emissivity at 2 um. Do NOT substitute total emissivity.
# FUNCTION uses the user-supplied CP-Ti expression below, with T in kelvin.
# CONSTANT is available as a baseline; TABLE reads T_K,epsilon_lambda columns.
PYROMETER_ACTUAL_EMISSIVITY_MODEL = "CONSTANT"  # "FUNCTION", "CONSTANT", or "TABLE"
PYROMETER_ACTUAL_EMISSIVITY_CONSTANT = 0.35
PYROMETER_EMISSIVITY_TABLE = None   # e.g. Path("/path/cp_ti_2um_emissivity.csv")
PYROMETER_TABLE_EXTRAPOLATION = "ERROR"  # "CLAMP" or "ERROR"
CONVECTION = 0.0
SIGMA = 5.670374419e-8
RADIATE_TOP = True
RADIATE_BOTTOM = True
RADIATE_OUTER_EDGE = False
USE_TEMP_DEP_PROPERTIES = True
PROPERTY_TABLE_T_RANGE = (250.0, 2500.0)

# ---- Six-node solver ----
LUMPED_DT_S = FEM_DT_S
NEWTON_MAX_ITER = 25
NEWTON_TOL_K = 1e-6

PROPERTY_TABLE = None               # filled at run time; do not edit


def mesh_signature(preset):
    """Content signature of the FEM settings that affect Stage A/B results."""
    return json.dumps({"mesh": FEM_MESH_PRESETS[preset],
                       "dt": FEM_DT_S, "out": FEM_OUTPUT_INTERVAL_S,
                       "extra": FEM_EXTRA_PARAMETERS}, sort_keys=True,
                      default=repr)


# ============================ DATA HANDLING ============================

def read_columns(path, has_header, t_col, y_col):
    df = pd.read_csv(path, header=0 if has_header else None)
    if isinstance(t_col, str):
        t = pd.to_numeric(df[t_col], errors="coerce").to_numpy(float)
        y = pd.to_numeric(df[y_col], errors="coerce").to_numpy(float)
    else:
        t = pd.to_numeric(df.iloc[:, t_col], errors="coerce").to_numpy(float)
        y = pd.to_numeric(df.iloc[:, y_col], errors="coerce").to_numpy(float)
    good = np.isfinite(t) & np.isfinite(y)
    t, y = t[good], y[good]
    order = np.argsort(t)
    u = pd.DataFrame({"t": t[order], "y": y[order]}).groupby(
        "t", as_index=False).mean()
    return u.t.to_numpy(float), u.y.to_numpy(float)


def load_experiment(cfg):
    c = dict(EXPERIMENT_DEFAULTS)
    c.update(cfg)
    for key in ("power_file", "temp_file"):
        if not Path(c[key]).exists():
            raise FileNotFoundError(f"[{c['name']}] {key} not found: {c[key]}")

    tp, power = read_columns(c["power_file"], c["power_has_header"],
                             c["power_time_col"], c["power_value_col"])
    tp = tp + c["power_time_offset_s"]
    if not c["power_is_watts"]:
        if power.min() < 0 or power.max() > 100:
            raise ValueError(f"[{c['name']}] power % must be in [0, 100].")
        power = power * PEAK_POWER_W / 100.0
    if np.any(power < 0) or len(tp) < 2:
        raise ValueError(f"[{c['name']}] bad power data.")

    tt, temp = read_columns(c["temp_file"], c["temp_has_header"],
                            c["temp_time_col"], c["temp_value_col"])
    tt = tt + c["temp_time_offset_s"]
    unit = c["temp_unit"].upper()
    if unit == "C":
        temp = temp + 273.15
    elif unit != "K":
        raise ValueError("temp_unit must be 'C' or 'K'.")
    if not (200.0 < np.median(temp) < 4000.0):
        raise ValueError(f"[{c['name']}] median temperature {np.median(temp):.1f} "
                         "K is implausible; check temp_unit.")

    lo = max(float(tp.min()), float(tt.min()))
    hi = min(float(tp.max()), float(tt.max()))
    fit_lo = lo if c["fit_start_s"] is None else max(lo, c["fit_start_s"])
    fit_hi = hi if c["fit_end_s"] is None else min(hi, c["fit_end_s"])
    if c["fit_min_temp_C"] is not None:
        thr = c["fit_min_temp_C"] + 273.15
        idx = [i for i in range(len(tt) - 10)
               if tt[i] >= fit_lo and np.min(temp[i:i + 10]) >= thr]
        if not idx:
            raise ValueError(f"[{c['name']}] never stays above "
                             f"{c['fit_min_temp_C']} C.")
        fit_lo = max(fit_lo, float(tt[idx[0]]))

    mask = (tt >= fit_lo) & (tt <= fit_hi)
    if mask.sum() < 10:
        raise ValueError(f"[{c['name']}] only {mask.sum()} samples in fit window.")
    return {
        "name": c["name"], "tp": tp, "power": power, "tt": tt, "temp": temp,
        "t_end": float(tt[-1]), "fit_lo": fit_lo, "fit_hi": fit_hi,
        "tfit": tt[mask], "yfit": temp[mask], "overlap": (lo, hi),
        "metrics_start": fit_lo, "ramp_end_s": float(c["ramp_end_s"]),
        "use_in_fit": bool(c["use_in_fit"]),
        "fit_initial_temp_K": (
            AMBIENT_K if c["fit_initial_temp_C"] is None
            else float(c["fit_initial_temp_C"]) + 273.15
        ),
    }


# ============================ PYROMETER RADIANCE MODEL ============================

_PLANCK_C2 = 1.438776877e-2  # h*c/k_B, m*K
_PYROMETER_EPS_TABLE = None

def eps_ti_2um(T_K):
    """User-supplied CP-Ti 2-um spectral-emissivity expression; T_K is kelvin."""
    T = np.asarray(T_K, dtype=float)
    # Stable logistic evaluation; equivalent to the user's expression.
    z = np.clip(-(T - 1155.0) / 5.0, -700.0, 700.0)
    eps = (0.365 + 4.5e-5 * (T - 300.0)
           - (3.0e-5 * (T - 1155.0)) / (1.0 + np.exp(z)))
    return float(eps) if eps.ndim == 0 else eps


def _load_pyrometer_emissivity_table():
    global _PYROMETER_EPS_TABLE
    if _PYROMETER_EPS_TABLE is not None:
        return _PYROMETER_EPS_TABLE
    if PYROMETER_ACTUAL_EMISSIVITY_MODEL in ("CONSTANT", "FUNCTION"):
        return None
    if PYROMETER_ACTUAL_EMISSIVITY_MODEL != "TABLE":
        raise ValueError("PYROMETER_ACTUAL_EMISSIVITY_MODEL must be FUNCTION, CONSTANT, or TABLE")
    if PYROMETER_EMISSIVITY_TABLE is None:
        raise ValueError("Set PYROMETER_EMISSIVITY_TABLE for TABLE mode")
    tab = pd.read_csv(PYROMETER_EMISSIVITY_TABLE)
    if not {"T_K", "epsilon_lambda"}.issubset(tab.columns):
        raise ValueError("Pyrometer emissivity CSV requires T_K,epsilon_lambda columns")
    tab = tab[["T_K", "epsilon_lambda"]].apply(pd.to_numeric, errors="coerce").dropna()
    tab = tab.sort_values("T_K").drop_duplicates("T_K")
    T = tab.T_K.to_numpy(float); eps = tab.epsilon_lambda.to_numpy(float)
    if len(T) < 2 or np.any(eps <= 0) or np.any(eps > 1) or np.any(np.diff(T) <= 0):
        raise ValueError("Invalid 2-um emissivity table: need >=2 increasing T_K rows and 0<epsilon<=1")
    _PYROMETER_EPS_TABLE = (T, eps)
    return _PYROMETER_EPS_TABLE


def pyrometer_actual_spectral_emissivity(T_K):
    """Actual sample spectral emissivity at the pyrometer wavelength."""
    T = np.asarray(T_K, dtype=float)
    if PYROMETER_ACTUAL_EMISSIVITY_MODEL == "FUNCTION":
        eps = np.asarray(eps_ti_2um(T), dtype=float)
    elif PYROMETER_ACTUAL_EMISSIVITY_MODEL == "CONSTANT":
        eps = np.full_like(T, float(PYROMETER_ACTUAL_EMISSIVITY_CONSTANT))
    elif PYROMETER_ACTUAL_EMISSIVITY_MODEL == "TABLE":
        table = _load_pyrometer_emissivity_table()
        ttab, etab = table
        if PYROMETER_TABLE_EXTRAPOLATION == "ERROR" and (np.any(T < ttab[0]) or np.any(T > ttab[-1])):
            raise ValueError("Temperature outside measured pyrometer emissivity table range")
        if PYROMETER_TABLE_EXTRAPOLATION != "CLAMP":
            raise ValueError("PYROMETER_TABLE_EXTRAPOLATION must be CLAMP or ERROR")
        eps = np.interp(T, ttab, etab)
    else:
        raise ValueError("PYROMETER_ACTUAL_EMISSIVITY_MODEL must be FUNCTION, CONSTANT, or TABLE")
    if np.any(~np.isfinite(eps)) or np.any(eps <= 0) or np.any(eps > 1):
        raise ValueError("Actual spectral emissivity must satisfy 0 < epsilon_lambda <= 1")
    return float(eps) if eps.ndim == 0 else eps


def pyrometer_apparent_temperature(T_true_K):
    """Monochromatic Planck inversion for a fixed-emissivity 2-um pyrometer.

    epsilon_setting * B_lambda(T_app) = epsilon_actual(T_true) * B_lambda(T_true).
    This assumes an opaque, gray-within-band target and negligible reflected
    background radiance. Use the instrument's actual bandpass/radiance model
    if its bandwidth is broad or it applies proprietary corrections.
    """
    T = np.asarray(T_true_K, dtype=float)
    if not PYROMETER_FORWARD_MODEL:
        return T.copy() if T.ndim else float(T)
    if np.any(T <= 0) or np.any(~np.isfinite(T)):
        raise ValueError("True temperature must be finite and >0 K")
    eps_set = float(PYROMETER_ASSUMED_EMISSIVITY)
    if not (0 < eps_set <= 1):
        raise ValueError("PYROMETER_ASSUMED_EMISSIVITY must be in (0,1]")
    eps_actual = np.asarray(pyrometer_actual_spectral_emissivity(T), dtype=float)
    lam = float(PYROMETER_WAVELENGTH_UM) * 1e-6
    if lam <= 0:
        raise ValueError("PYROMETER_WAVELENGTH_UM must be positive")
    x = _PLANCK_C2 / (lam * T)
    # expm1(x) is stable in the temperature range of interest.
    ratio = eps_actual / eps_set
    x_app = np.log1p(np.expm1(np.clip(x, 1e-12, 700.0)) / ratio)
    out = _PLANCK_C2 / (lam * x_app)
    return float(out) if out.ndim == 0 else out


# ============================ SIX-NODE NETWORK ============================

def build_network():
    r_eq = np.sqrt(PLATE_L * PLATE_W / np.pi)
    radii = np.array([BEAM_RADIUS, RADIAL_R1, RADIAL_R2, RADIAL_R3, r_eq])
    if not np.all(np.diff(radii) > 0):
        raise ValueError("Need BEAM_RADIUS < R1 < R2 < R3 < equal-area radius.")
    if not (0 < HOTSPOT_DEPTH < PLATE_H):
        raise ValueError("HOTSPOT_DEPTH must be between 0 and PLATE_H.")
    spot = np.pi * BEAM_RADIUS**2
    ann = np.pi * (radii[1:]**2 - radii[:-1]**2)
    vol = np.array([spot * HOTSPOT_DEPTH, spot * (PLATE_H - HOTSPOT_DEPTH),
                    ann[0] * PLATE_H, ann[1] * PLATE_H,
                    ann[2] * PLATE_H, ann[3] * PLATE_H])
    C = RHO * CP * vol
    A_top = np.array([spot, 0.0, ann[0], ann[1], ann[2], ann[3]])
    A_bot = np.array([0.0, spot, ann[0], ann[1], ann[2], ann[3]])
    A_edge = np.zeros(6)
    A_edge[5] = 2.0 * (PLATE_L + PLATE_W) * PLATE_H
    g12 = K_THERMAL * spot / (0.5 * PLATE_H)
    radial = 2.0 * np.pi * K_THERMAL * PLATE_H / np.log(radii[1:] / radii[:-1])
    G = np.r_[g12, radial]
    geom = {"equal_area_outer_radius_m": float(r_eq),
            "node_volumes_m3": vol.tolist(),
            "conductance_order": ["G12", "G23", "G34", "G45", "G56"]}
    return C, A_top, A_bot, A_edge, G, geom


def apply_corrections(network, corr):
    C, A_top, A_bot, A_edge, G, geom = network
    corr = np.asarray(corr, float)
    if np.any(corr <= 0):
        raise ValueError("Network corrections must be positive.")
    C2 = C.copy()
    C2[:2] *= corr[5]
    return C2, A_top, A_bot, A_edge, G * corr[:5], geom


def surface_resistance_nominal():
    return 0.5 * HOTSPOT_DEPTH / (K_THERMAL * np.pi * BEAM_RADIUS**2)


def node1_radiation(T1, network):
    if not RADIATE_TOP:
        return 0.0 * np.asarray(T1, float)
    return (EMISSIVITY * SIGMA * network[1][0]
            * (np.asarray(T1, float)**4 - AMBIENT_K**4))


# ================= TEMPERATURE-DEPENDENT PROPERTY TABLE =================

def set_property_table(table):
    global PROPERTY_TABLE
    PROPERTY_TABLE = None if table is None else {
        k: np.asarray(v, float) for k, v in table.items()}


def build_property_table(sim):
    lo, hi = PROPERTY_TABLE_T_RANGE
    T = np.arange(float(lo), float(hi) + 1.0, 1.0)
    k = np.empty_like(T); rho = np.empty_like(T); cp = np.empty_like(T)
    for i, Ti in enumerate(T):
        pr = sim.get_material_properties(float(Ti))
        k[i], rho[i], cp[i] = float(pr["k"]), float(pr["rho"]), float(pr["cp"])
    if not all(np.all(np.isfinite(a)) and np.all(a > 0) for a in (k, rho, cp)):
        raise ValueError("Property table has invalid values.")
    return {"T": T, "k": k, "rho": rho, "cp": cp, "rhocp": rho * cp}


def prop_factors(T):
    if PROPERTY_TABLE is None:
        return 1.0, 1.0
    t = PROPERTY_TABLE
    return (np.interp(T, t["T"], t["k"]) / K_THERMAL,
            np.interp(T, t["T"], t["rhocp"]) / (RHO * CP))


def surface_resistance(T1):
    kf, _ = prop_factors(T1)
    return surface_resistance_nominal() / kf


# ============================ ABSORPTIVITY LAW ============================

def surface_rate(T, Ea_J_mol, kinetic_temp_slope=0.0):
    """Temperature factor for the selected history-kinetics branch."""
    T_safe = max(float(T), 1.0)
    if HISTORY_MODEL in ("NONE", "CONSTANT_DOSE"):
        return 1.0
    if HISTORY_MODEL == "EXP_TEMP_DOSE":
        theta = (T_safe - T_REF_K) / 1000.0
        return float(np.exp(np.clip(float(kinetic_temp_slope) * theta, -40.0, 40.0)))
    # Arrhenius branches: normalized to unity at T_REF_K.
    exponent = -Ea_J_mol / R_GAS * (1.0 / T_safe - 1.0 / T_REF_K)
    return float(np.exp(np.clip(exponent, -60.0, 40.0)))


def advance_history_state(state, k_T, dt):
    """Advance the selected lumped history state exactly over one step."""
    if HISTORY_MODEL == "NONE":
        return 0.0
    
    if HISTORY_MODEL in ("PARABOLIC_DOSE", "TEMP_DEPENDENT_DOSE", "ARRHENIUS_DOSE", "EXP_TEMP_DOSE", "CONSTANT_DOSE"):
        # Cumulative Arrhenius-driven state u = integral k(T) dt.
        return float(max(state, 0.0) + max(k_T, 0.0) * max(dt, 0.0))
    if HISTORY_MODEL == "FIRST_ORDER_STATE":
        # Bounded irreversible state: dxi/dt = k(T) * (1-xi).
        return float(np.clip(
            1.0 - (1.0 - np.clip(state, 0.0, 1.0))
            * np.exp(-max(k_T, 0.0) * max(dt, 0.0)), 0.0, 1.0))
    raise ValueError(f"Unknown HISTORY_MODEL={HISTORY_MODEL!r}")


def history_response(state, history_p=None):
    """Map accumulated history dose to a stretched-exponential response."""

    if HISTORY_MODEL == "NONE":
        return 0.0

    if HISTORY_MODEL in ("PARABOLIC_DOSE", "TEMP_DEPENDENT_DOSE", "ARRHENIUS_DOSE", "EXP_TEMP_DOSE", "CONSTANT_DOSE"):
        p = (HISTORY_EXPONENT_FIXED if history_p is None
             else float(history_p))

        if not np.isfinite(p) or p <= 0.0:
            raise ValueError(f"Invalid history exponent p={p}")

        u = max(float(state), 0.0)

        # Numerically stable equivalent of 1 - exp(-u**p).
        return float(-np.expm1(-(u ** p)))

    if HISTORY_MODEL == "FIRST_ORDER_STATE":
        return float(np.clip(state, 0.0, 1.0))

    raise ValueError(f"Unknown HISTORY_MODEL={HISTORY_MODEL!r}")


def absorptivity(T, state, am0, am1, dA, am2, dA_T=0.0, history_p=None,
                 phase_delta_alpha=0.0, phase_delta_slope=0.0,
                 phase_transition_K=1160.0, phase_width_K=10.0):
    T_safe = max(float(T), 1.0)
    if TEMP_LAW == "ANCHORED_MONOTONE":
        theta = (T_safe - AMBIENT_K) / 1000.0     # 0 at room temperature
    else:
        theta = (T_safe - T_REF_K) / 1000.0
    temp_term = am2 * theta**2 if TEMP_RESPONSE_ORDER == 2 else 0.0
    history_sensitivity = (dA + dA_T * theta
                           if HISTORY_MODEL in ("TEMP_DEPENDENT_DOSE", "CONSTANT_DOSE", "EXP_TEMP_DOSE") else dA)
    raw = (am0 + am1 * theta + temp_term
           + history_sensitivity * history_response(state, history_p))
    if ABSORPTIVITY_MODEL == "PHASE_BIMODAL":
        width = max(float(phase_width_K), 1e-6)
        z_phase = np.clip((T_safe - float(phase_transition_K)) / width,
                          -60.0, 60.0)
        beta_fraction = 1.0 / (1.0 + np.exp(-z_phase))
        raw += beta_fraction * (float(phase_delta_alpha)
                                + float(phase_delta_slope) * theta)
    elif ABSORPTIVITY_MODEL != "LEGACY":
        raise ValueError("ABSORPTIVITY_MODEL must be LEGACY or PHASE_BIMODAL")
    if ALPHA_SATURATION == "CLIP":
        return float(np.clip(raw, ALPHA_MIN, ALPHA_MAX))
    if ALPHA_SATURATION == "SMOOTH":
        span = ALPHA_MAX - ALPHA_MIN
        z = np.clip(4.0 * (raw - 0.5 * (ALPHA_MAX + ALPHA_MIN)) / span,
                    -60.0, 60.0)
        return float(ALPHA_MIN + span / (1.0 + np.exp(-z)))
    raise ValueError("ALPHA_SATURATION must be SMOOTH or CLIP.")


def x_to_params(x):
    """Decode legacy parameters plus optional phase-bimodal parameters."""
    dA_T = float(x[6]) if len(x) > 6 else 0.0
    history_p = float(x[7]) if len(x) > 7 else HISTORY_EXPONENT_FIXED
    return {
        "am0": float(x[0]), "am1": float(x[1]), "dA": float(x[2]),
        "am2": float(x[3]) if TEMP_RESPONSE_ORDER == 2 else 0.0,
        "k_ref_s_inv": float(np.exp(x[4])),
        "Ea_kJ_mol": float(x[5]), "Ea_J_mol": float(x[5]) * 1e3,
        "dA_T": dA_T,
        "T_ref_K": float(T_REF_K),
        "alpha_min": float(ALPHA_MIN), "alpha_max": float(ALPHA_MAX),
        "history_model": HISTORY_MODEL,
        "kinetic_law": {"ARRHENIUS_DOSE": "normalized Arrhenius cumulative dose",
                        "EXP_TEMP_DOSE": "empirical exponential-in-temperature cumulative dose",
                        "CONSTANT_DOSE": "temperature-independent cumulative dose",
                        "TEMP_DEPENDENT_DOSE": "legacy Arrhenius dose with temperature-dependent optical sensitivity",
                        "PARABOLIC_DOSE": "legacy Arrhenius cumulative dose",
                        "FIRST_ORDER_STATE": "Arrhenius first-order irreversible state",
                        "NONE": "no history"}.get(HISTORY_MODEL, HISTORY_MODEL),
        "kinetic_temp_slope": float(x[12]) if len(x) > 12 else 0.0,
        "temperature_response_order": TEMP_RESPONSE_ORDER,
        "alpha_saturation": ALPHA_SATURATION,
        "history_p": history_p,
        "absorptivity_model": ABSORPTIVITY_MODEL,
        "phase_delta_alpha": float(x[8]) if len(x) > 8 else 0.0,
        "phase_delta_slope": float(x[9]) if len(x) > 9 else 0.0,
        "phase_transition_K": float(x[10]) if len(x) > 10 else PHASE_TRANSITION_INITIAL_K,
        "phase_width_K": float(x[11]) if len(x) > 11 else PHASE_TRANSITION_WIDTH_INITIAL_K,
    }


# ============================ SIX-NODE SOLVER ============================

def simulate(x, tp, power, tout, network, alpha_const=None,
             integration_times=None, surface_kappa=None, alpha_func=None, initial_temp_K=None):
    """
    Implicit six-node solver, exact radiation (Newton).
    x = [am0, am1, dA, am2, log_kref, Ea_kJ_mol, dA_T]; ignored when alpha_const or
    alpha_func is given (Stage A/B calibration or free-alpha diagnostic).
    Dose update order matches the FEM wrapper: dose is advanced from the
    pre-step surface temperature, then alpha is evaluated at the advanced dose.
    Returns (T_observed, T_surface, surface_state, alpha, T_nodes[6, n]).
    """
    C, A_top, A_bot, A_edge, G, _ = network
    tp = np.asarray(tp, float); power = np.asarray(power, float)
    tout = np.asarray(tout, float)
    if np.any(np.diff(tp) <= 0) or np.any(np.diff(tout) < 0) or len(tout) == 0:
        raise ValueError("Bad time arrays.")

    t_start = min(0.0, float(tp[0]), float(tout[0]))
    t_end = float(tout[-1])
    if integration_times is None:
        n = max(int(np.ceil((t_end - t_start) / LUMPED_DT_S)), 1)
        step_times = t_start + np.arange(n + 1) * LUMPED_DT_S
        step_times[-1] = t_end
    else:
        g = np.asarray(integration_times, float)
        step_times = np.r_[t_start, g[(g > t_start + 1e-12) & (g < t_end - 1e-12)],
                           t_end]
    step_dt = np.diff(step_times)

    use_law = alpha_const is None and alpha_func is None
    if use_law:
        am0, am1, dA, am2, logk, Ea_kJ = (float(v) for v in x[:6])
        dA_T = float(x[6]) if len(x) > 6 else 0.0
        history_p = float(x[7]) if len(x) > 7 else HISTORY_EXPONENT_FIXED
        phase_da = float(x[8]) if len(x) > 8 else 0.0
        phase_ds = float(x[9]) if len(x) > 9 else 0.0
        phase_T = float(x[10]) if len(x) > 10 else PHASE_TRANSITION_INITIAL_K
        phase_w = float(x[11]) if len(x) > 11 else PHASE_TRANSITION_WIDTH_INITIAL_K
        kinetic_temp_slope = float(x[12]) if len(x) > 12 else 0.0
        k_ref, Ea_J = float(np.exp(logk)), Ea_kJ * 1e3

    def build_L(Gv):
        d = np.zeros(6); d[:-1] += Gv; d[1:] += Gv
        return np.diag(d) - np.diag(Gv, 1) - np.diag(Gv, -1)

    L_static = build_L(G)
    rad_area = np.zeros(6)
    if RADIATE_TOP: rad_area += A_top
    if RADIATE_BOTTOM: rad_area += A_bot
    if RADIATE_OUTER_EDGE: rad_area += A_edge
    eS = EMISSIVITY * SIGMA * rad_area
    h_conv = CONVECTION * (A_top + A_bot + A_edge)
    Tamb4 = AMBIENT_K**4
    eps1 = eS[0]

    def eval_alpha(T1, xi_v, p_inc, t_eval=0.0):
        rad1 = eps1 * (T1**4 - Tamb4)

        def surf(a):
            if surface_kappa is None:
                return T1
            return max(T1 + surface_kappa * surface_resistance(T1)
                       * (a * p_inc - rad1), 1.0)
        if not use_law:
            a = float(alpha_func(t_eval)) if alpha_func is not None \
                else float(alpha_const)
            return a, surf(a)
        Ts = T1
        a = absorptivity(Ts, xi_v, am0, am1, dA, am2, dA_T, history_p,
                             phase_da, phase_ds, phase_T, phase_w)
        if surface_kappa is not None:
            for _ in range(3):
                Ts = surf(a)
                a = absorptivity(Ts, xi_v, am0, am1, dA, am2, dA_T, history_p,
                             phase_da, phase_ds, phase_T, phase_w)
        return a, Ts

    T0 = AMBIENT_K if initial_temp_K is None else float(initial_temp_K)
    T = np.full(6, T0)
    xi = 0.0
    T_hist = np.zeros((6, len(tout)))
    xi_hist = np.zeros(len(tout))
    a_hist = np.zeros(len(tout))

    t = t_start
    k = 0
    p0 = max(float(np.interp(t_start, tp, power, left=0.0, right=0.0)), 0.0)
    a_init, _ = eval_alpha(T[0], xi, p0, t_start)
    while k < len(tout) and tout[k] <= t + 1e-12:
        T_hist[:, k] = T; xi_hist[k] = xi; a_hist[k] = a_init; k += 1

    for i, dt in enumerate(step_dt):
        dt = float(dt)
        t_next = float(step_times[i + 1])
        t_mid = 0.5 * (t + t_next)
        p_inc = max(float(np.interp(t_mid, tp, power, left=0.0, right=0.0)), 0.0)
        alpha0, T_s = eval_alpha(T[0], xi, p_inc, t_mid)
        if use_law:
            kt = k_ref * surface_rate(T_s, Ea_J, kinetic_temp_slope)
            xi_adv = advance_history_state(xi, kt, dt)
            alpha = absorptivity(T_s, xi_adv, am0, am1, dA, am2, dA_T, history_p,
                                 phase_da, phase_ds, phase_T, phase_w)
        else:
            xi_adv = xi
            alpha = alpha0
        Q = np.zeros(6); Q[0] = alpha * p_inc

        if PROPERTY_TABLE is not None:
            k_if, _ = prop_factors(0.5 * (T[:-1] + T[1:]))
            _, c_fac = prop_factors(T)
            L = build_L(G * k_if)
            C_dt = C * c_fac / dt
        else:
            L = L_static
            C_dt = C / dt

        T_new = T.copy()
        for _ in range(NEWTON_MAX_ITER):
            F = (C_dt * (T_new - T) + L @ T_new + eS * (T_new**4 - Tamb4)
                 + h_conv * (T_new - AMBIENT_K) - Q)
            J = L + np.diag(C_dt + 4.0 * eS * T_new**3 + h_conv)
            dT = np.linalg.solve(J, -F)
            T_new = np.maximum(T_new + dT, 1.0)
            if np.max(np.abs(dT)) < NEWTON_TOL_K:
                break

        T_old, xi_old = T.copy(), xi
        xi_new = xi_adv
        T, xi, t = T_new, xi_new, t_next

        while k < len(tout) and tout[k] <= t + 1e-12:
            f = np.clip((tout[k] - (t - dt)) / dt, 0.0, 1.0)
            T_hist[:, k] = T_old + f * (T_new - T_old)
            xi_hist[k] = xi_old + f * (xi_new - xi_old)
            a_hist[k] = alpha
            k += 1

    if surface_kappa is None:
        T_surf = T_hist[0].copy()
    else:
        p_out = np.interp(tout, tp, power, left=0.0, right=0.0)
        q_in = a_hist * p_out - eps1 * (T_hist[0]**4 - Tamb4)
        T_surf = np.maximum(T_hist[0] + surface_kappa
                            * surface_resistance(T_hist[0]) * q_in, 1.0)
    return T_surf.copy(), T_surf, xi_hist, a_hist, T_hist


# ============================ METRICS ============================

def _safe_array(values):
    if isinstance(values, dict):
        if "avg_temp" in values:
            values = values["avg_temp"]
        else:
            raise TypeError(f"Unexpected dict keys {list(values)}")
    elif isinstance(values, (list, tuple, np.ndarray)):
        values = [v.get("avg_temp", np.nan) if isinstance(v, dict) else v
                  for v in values]
    return np.asarray(values, dtype=float).reshape(-1)


def _metrics(obs, pred):
    obs, pred = np.asarray(obs), np.asarray(pred)
    r = pred - obs
    ss_tot = float(np.sum((obs - obs.mean())**2))
    return {"n": int(len(r)), "rmse_K": float(np.sqrt(np.mean(r**2))),
            "mae_K": float(np.mean(np.abs(r))),
            "bias_K_model_minus_data": float(np.mean(r)),
            "max_abs_error_K": float(np.max(np.abs(r))),
            "r2": float(1 - np.sum(r**2) / ss_tot) if ss_tot > 0 else None}


def _node_metrics(T_fem, T_lump):
    return {f"node_{j + 1}": _metrics(T_fem[j], T_lump[j]) for j in range(6)}


# ============================ FEM HELPERS ============================

class NodeCollector:
    """
    Passive recorder called after each ACCEPTED FEM step. Records
      * volume-weighted averages over the six node regions (self.T),
      * top-surface disk average within SURFACE_OBS_RADIUS_M and top-surface
        peak within 2*BEAM_RADIUS (self.S = [[disk_avg, peak], ...]).
    Regions: 1: r<=beam & depth<=hotspot; 2: r<=beam & depth>hotspot;
    3: beam<r<=R1; 4: R1<r<=R2; 5: R2<r<=R3; 6: r>R3.
    Assumes serial legacy-dolfin with a scalar nodal Function.
    """

    def __init__(self):
        self.t, self.T, self.S = [], [], []
        self.fn = self.masks = self.weights = None
        self.w_top = self.surf_disk = self.surf_peak = None

    def _setup(self, sim):
        import dolfin as df
        fn = getattr(sim, FEM_TEMPERATURE_ATTR, None)
        if not isinstance(fn, df.Function):
            raise AttributeError(f"sim.{FEM_TEMPERATURE_ATTR} is not a Function.")
        self.fn = fn
        V = fn.function_space()
        gdim = V.mesh().geometry().dim()
        coords = V.tabulate_dof_coordinates().reshape(-1, gdim)
        if coords.shape[1] < 3:
            raise RuntimeError("FEM mesh must be 3D.")
        x, y, z = coords[:, 0], coords[:, 1], coords[:, 2]
        r = np.hypot(x - 0.5 * (x.min() + x.max()), y - 0.5 * (y.min() + y.max()))
        depth = (z.max() - z) if FEM_LASER_ON_ZMAX else (z - z.min())
        w = df.assemble(df.TestFunction(V) * df.dx).get_local()
        inner = r <= BEAM_RADIUS
        e = [BEAM_RADIUS, RADIAL_R1, RADIAL_R2, RADIAL_R3]
        masks = [inner & (depth <= HOTSPOT_DEPTH), inner & (depth > HOTSPOT_DEPTH),
                 (r > e[0]) & (r <= e[1]), (r > e[1]) & (r <= e[2]),
                 (r > e[2]) & (r <= e[3]), r > e[3]]
        for j, m in enumerate(masks):
            if not np.any(m) or w[m].sum() <= 0:
                raise RuntimeError(f"FEM region for node {j + 1} has no dofs.")
        self.masks, self.weights = masks, [w[m] for m in masks]
        try:
            self.w_top = df.assemble(df.TestFunction(V) * sim.ds_top).get_local()
            top = self.w_top > 0
            disk = top & (r <= SURFACE_OBS_RADIUS_M)
            peak = top & (r <= 2.0 * BEAM_RADIUS)
            if np.any(disk) and np.any(peak):
                self.surf_disk, self.surf_peak = disk, peak
        except Exception as exc:
            print(f"NOTE: top-surface sampling unavailable ({exc})")
        print(f"[NodeCollector] node dofs {[int(m.sum()) for m in masks]}; "
              f"top disk dofs "
              f"{0 if self.surf_disk is None else int(self.surf_disk.sum())}",
              flush=True)

    def record(self, sim, time_s):
        if self.masks is None:
            self._setup(sim)
        vals = self.fn.vector().get_local()
        self.T.append([float(np.dot(wj, vals[m]) / wj.sum())
                       for m, wj in zip(self.masks, self.weights)])
        self.t.append(float(time_s))
        if self.surf_disk is not None:
            wd = self.w_top[self.surf_disk]
            self.S.append([float(np.dot(wd, vals[self.surf_disk]) / wd.sum()),
                           float(np.max(vals[self.surf_peak]))])

    def arrays(self):
        if not self.t:
            raise RuntimeError("No FEM node snapshots recorded.")
        t = np.asarray(self.t); T = np.asarray(self.T).T
        o = np.argsort(t, kind="stable")
        tu, idx = np.unique(t[o], return_index=True)
        return tu, T[:, o][:, idx]

    def surface_arrays(self):
        if not self.S or len(self.S) != len(self.t):
            return None
        t = np.asarray(self.t); S = np.asarray(self.S).T
        o = np.argsort(t, kind="stable")
        tu, idx = np.unique(t[o], return_index=True)
        return tu, S[:, o][:, idx]


def _write_power_file(fem_dir, tp, power, t_end):
    pt = np.asarray(tp, float).copy(); pw = np.asarray(power, float).copy()
    if pt[0] > 0.0:
        pt, pw = np.r_[0.0, pt], np.r_[0.0, pw]
    if pt[-1] < t_end:
        pt, pw = np.r_[pt, t_end], np.r_[pw, 0.0]
    u = pd.DataFrame({"t": pt, "p": pw}).groupby("t", as_index=False).last()
    path = fem_dir / "power_profile_percent.csv"
    pd.DataFrame({0: u["t"].to_numpy(float),
                  1: u["p"].to_numpy(float) / PEAK_POWER_W * 100.0}).to_csv(
        path, index=False, header=False, float_format="%.10g")
    return path


def run_fem(fem_dir, tp, power, t_end, mesh_preset,
            alpha_const=None, native_law_x=None):
    """Run the repository FEM without editing laser_heating.py.

    Stage A: alpha_const selects the ordinary constant-alpha path.
    Stage D: native_law_x installs an instance-level law wrapper of
    update_laser_source. The wrapper evaluates the law at the FEM's own
    pre-step laser-spot surface temperature, advances the Arrhenius-driven state once
    per physical timestep, and updates the actual FEM laser_flux before the
    thermal solve.
    """
    if (alpha_const is None) == (native_law_x is None):
        raise ValueError("Give exactly one of alpha_const / native_law_x.")
    fem_dir = Path(fem_dir); fem_dir.mkdir(parents=True, exist_ok=True)
    repo = SIMULATION_REPO.expanduser().resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from thermal_simulation.simulation.laser_heating import (
        LaserHeatingSimulation, FENICS_AVAILABLE)
    if not FENICS_AVAILABLE:
        raise RuntimeError("FEniCS is unavailable in laser_heating.py.")
    if mesh_preset not in FEM_MESH_PRESETS:
        raise ValueError(f"Unknown mesh preset {mesh_preset!r}.")

    aligned_power = _write_power_file(fem_dir, tp, power, t_end)
    sim = LaserHeatingSimulation()
    p = sim.parameters
    p["laser_profile"] = "uniform"
    p.update({
        "total_time": float(t_end), "dt": float(FEM_DT_S),
        "output_time_interval": float(FEM_OUTPUT_INTERVAL_S),
        "length": float(PLATE_L), "width": float(PLATE_W),
        "height": float(PLATE_H),
        "rho": float(RHO), "cp": float(CP), "k": float(K_THERMAL),
        "T_ambient": float(AMBIENT_K),
        "peak_laser_power": float(PEAK_POWER_W),
        "power_profile": "from_file", "power_file": str(aligned_power),
        "beam_radius": float(BEAM_RADIUS),
        "emissivity": float(EMISSIVITY), "convection_coeff": float(CONVECTION),
        "use_top_radiation": bool(RADIATE_TOP),
        "use_bottom_radiation": bool(RADIATE_BOTTOM),
        "use_temperature_dependent_properties": bool(USE_TEMP_DEP_PROPERTIES),
        "k_base": float(K_THERMAL), "rho_base": float(RHO),
        "cp_base": float(CP),
        "alpha_dt_log": float(FEM_DT_S),
    })
    p.update(FEM_MESH_PRESETS[mesh_preset])
    p.update(FEM_EXTRA_PARAMETERS)
    # Disable every FEM-owned absorptivity model. In Stage D the instance-level
    # wrapper below is the ONLY path that computes alpha and updates laser_flux.
    p.update({"use_absorptivity_dose_model": False,
              "use_fitted_absorptivity_model": False,
              "use_absorptivity_state_model": False,
              "use_absorptivity_phenomenological_model": False,
              "use_logistic_kinetic_absorptivity_model": False,
              "use_oxidation_absorptivity_model": False})
    if native_law_x is None:
        p["absorptivity"] = float(alpha_const)
        m1_pr = None
    else:
        m1_pr = x_to_params(native_law_x)
        # Placeholder; the wrapper replaces it before every solve.
        p["absorptivity"] = float(m1_pr["am0"])

    def jv(v):
        if isinstance(v, (str, int, float, bool)) or v is None:
            return v
        if isinstance(v, (list, tuple)):
            return [jv(x) for x in v]
        return repr(v)
    (fem_dir / "fem_parameters_used.json").write_text(
        json.dumps({k: jv(v) for k, v in p.items()}, indent=2), encoding="utf-8")

    if USE_TEMP_DEP_PROPERTIES:
        if PROPERTY_TABLE is None:
            table = build_property_table(sim)
            set_property_table(table)
            np.savez(OUTPUT_DIR / "property_table.npz", **table)
    else:
        set_property_table(None)

    collector = NodeCollector()

    # Runtime-only law injection: replaces the bound method on this simulation
    # INSTANCE, not the class or file. The FEM calls update_laser_source(t, dt)
    # immediately before each thermal solve, so dt is the physical step size.
    if m1_pr is not None:
        sim._m1_parameters = m1_pr
        sim._m1_history = []
        sim._m1_pending_row = None

        def commit_m1_pending_row():
            row = sim._m1_pending_row
            if row is not None:
                sim._m1_history.append(row)
                sim._m1_pending_row = None

        def update_laser_source_m1(t_real, dt):
            dt = float(dt)
            if not np.isfinite(dt) or dt <= 0.0:
                raise RuntimeError(f"Invalid FEM timestep: {dt!r}")

            L = float(sim.parameters["length"])
            W = float(sim.parameters["width"])
            laser_x = sim.parameters.get("laser_x_position", L / 2.0)
            laser_y = sim.parameters.get("laser_y_position", W / 2.0)
            if laser_x is None or str(laser_x).lower() == "center":
                laser_x = L / 2.0
            if laser_y is None or str(laser_y).lower() == "center":
                laser_y = W / 2.0
            laser_x = max(0.0, min(float(laser_x), L))
            laser_y = max(0.0, min(float(laser_y), W))

            # Area-weighted average over the laser-facing spot (the same
            # observable the FEM's own source update uses).
            surface_stats = sim.get_average_surface_temperature_in_laser_spot()
            T_surface = float(surface_stats["avg_temp"])
            if not np.isfinite(T_surface) or T_surface <= 0.0:
                raise RuntimeError(f"Invalid surface temperature: {T_surface}")

            # State = dose from the last ACCEPTED step: independent of any
            # clipping/restore logic in laser_heating.py, and correct on retries.
            hist = sim._m1_history
            xi_old = float(hist[-1]["xi"]) if hist else 0.0
            k_T = (m1_pr["k_ref_s_inv"]
                   * surface_rate(T_surface, m1_pr["Ea_J_mol"], m1_pr["kinetic_temp_slope"]))
            xi_new = advance_history_state(xi_old, k_T, dt)
            alpha = absorptivity(
                T_surface,
                xi_new,
                m1_pr["am0"],
                m1_pr["am1"],
                m1_pr["dA"],
                m1_pr["am2"],
                m1_pr["dA_T"],
                m1_pr["history_p"],
                m1_pr["phase_delta_alpha"], m1_pr["phase_delta_slope"],
                m1_pr["phase_transition_K"], m1_pr["phase_width_K"],
            )

            sim.current_absorptivity_state = alpha
            sim.current_absorptivity = alpha

            current_power = float(sim.get_laser_power(float(t_real)))
            sim.laser_flux.set_parameters(
                current_power, laser_x, laser_y,
                float(sim.parameters["beam_radius"]), alpha
            )

            row = {
                "time_s": float(t_real),
                "dt_s": dt,
                "surface_temperature_K": T_surface,
                "xi": xi_new,                     # selected lumped history state
                "absorptivity": alpha,
                "incident_power_W": current_power,
                "absorbed_power_W": current_power * alpha,
                "flux_absorptivity": float(sim.laser_flux.absorptivity),
                "flux_power_W": float(sim.laser_flux.power),
                "rate_constant_s_inv": float(k_T),
            }
            # Committed only if the physical solve accepts this timestep.
            sim._m1_pending_row = row

            if sim.parameters.get("debug_laser_power_integral", False):
                sim.diagnose_laser_power_integral()

        sim.update_laser_source = update_laser_source_m1

    captured_dt = {"value": None}
    accepted_dt = []
    original_init = sim._initialize_solver

    def init_and_capture(*a, **kw):
        res = original_init(*a, **kw)
        if sim.time_solver is None:
            raise RuntimeError("FEM time_solver is None after initialization.")
        orig_update = sim.time_solver.update_dt

        def cap(dt, *aa, **kk):
            captured_dt["value"] = float(dt)
            return orig_update(dt, *aa, **kk)
        sim.time_solver.update_dt = cap
        return res
    sim._initialize_solver = init_and_capture

    original_solve = sim._solve_timestep_adaptive

    def solve_and_collect(step, t_real, *a, **kw):
        success, error = original_solve(step, t_real, *a, **kw)
        if success:                      # accepted steps only
            dt = captured_dt["value"]
            if dt is None or not np.isfinite(dt) or dt <= 0.0:
                raise RuntimeError(f"Invalid captured FEM dt {dt!r} at step {step}.")
            collector.record(sim, float(t_real) + dt)
            accepted_dt.append(dt)
            if m1_pr is not None:
                commit_m1_pending_row()
        return success, error
    sim._solve_timestep_adaptive = solve_and_collect

    if m1_pr is not None:
        original_recovery = sim._recover_from_solver_failure

        def recover_and_commit(step, t_real, *a, **kw):
            success = original_recovery(step, t_real, *a, **kw)
            if success:
                commit_m1_pending_row()
            else:
                sim._m1_pending_row = None
            return success

        sim._recover_from_solver_failure = recover_and_commit

    print("\n" + "=" * 72)
    print(f"RUNNING LaserHeatingSimulation.run()  mesh={mesh_preset}  "
          f"t_end={t_end:g}s  native_law={native_law_x is not None}")
    print("=" * 72, flush=True)
    t0 = time.time()
    results = sim.run()
    elapsed = time.time() - t0

    if m1_pr is not None:
        rows = list(getattr(sim, "_m1_history", []))
    else:
        rows = [r for r in getattr(sim, "absorptivity_history", [])
                if isinstance(r, dict)]
    pd.DataFrame(rows).to_csv(fem_dir / "native_alpha_history.csv", index=False)

    if not collector.t:
        raise RuntimeError("No FEM snapshots collected; the wrapper saw no "
                           "successful _solve_timestep_adaptive() calls.")
    t_hist, T_hist = collector.arrays()
    np.savez(fem_dir / "fem_run_snapshots.npz", t=t_hist, T=T_hist,
             accepted_dt=np.asarray(accepted_dt, float))
    print(f"FEM runtime {elapsed:.1f} s; accepted steps {len(accepted_dt)}")

    g = lambda key: [float(r.get(key, np.nan)) for r in rows]
    return {"results": results, "collector": collector, "elapsed": elapsed,
            "accepted_dt": np.asarray(accepted_dt, float),
            "alpha_time_log": g("time_s"), "alpha_dt_log": g("dt_s"),
            "alpha_log": g("absorptivity"),
            "xi_log": g("xi" if m1_pr is not None else "oxidation_state"),
            "law_T_log": g("surface_temperature_K"),
            "flux_alpha_log": g("flux_absorptivity"),
            "m1_runtime_wrapper": bool(m1_pr is not None)}


# ===================== STAGE A: CONSTANT-ALPHA FEM =====================

def stage_a(exp):
    d = OUTPUT_DIR / "stage_A_constant_alpha" / exp["name"]
    npz = d / "fem_node_histories.npz"
    cache_npz = (CALIBRATION_CACHE_DIR / "stage_A_constant_alpha" / exp["name"]
                 / "fem_node_histories.npz")
    cache_table = CALIBRATION_CACHE_DIR / "property_table.npz"
    tp, power, t_end = exp["tp"], exp["power"], exp["t_end"]
    candidate_npz = npz if npz.exists() else cache_npz
    candidate_table = (OUTPUT_DIR / "property_table.npz"
                       if (OUTPUT_DIR / "property_table.npz").exists()
                       else cache_table)
    sig = mesh_signature(FEM_MESH_CAL)

    if (REUSE_STAGE_A and candidate_npz.exists()
            and (candidate_table.exists() or not USE_TEMP_DEP_PROPERTIES)):
        z = np.load(candidate_npz)
        same = ("tp" in z.files and z["tp"].shape == tp.shape
                and z["power"].shape == power.shape
                and np.allclose(z["tp"], tp) and np.allclose(z["power"], power)
                and abs(float(z["t_end"]) - t_end) < 1e-9
                and str(z["mesh"]) == FEM_MESH_CAL
                and bool(z["tdp"]) == USE_TEMP_DEP_PROPERTIES
                and abs(float(z["alpha"]) - FEM_CAL_ALPHA) < 1e-12
                and np.all(np.isfinite(z["T_surf"])))
        if same and "mesh_sig" in z.files:
            same = str(z["mesh_sig"]) == sig
            if not same:
                print(f"Stage A cache for {exp['name']}: mesh/dt settings changed.")
        elif same:
            if ALLOW_LEGACY_STAGE_A_CACHE:
                print(f"WARNING [{exp['name']}]: legacy Stage A cache has no "
                      "mesh-content signature; verify the mesh settings match.")
            else:
                same = False
        if same:
            if USE_TEMP_DEP_PROPERTIES:
                tab = np.load(candidate_table)
                set_property_table({k: tab[k] for k in tab.files})
                if candidate_table != OUTPUT_DIR / "property_table.npz":
                    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(candidate_table, OUTPUT_DIR / "property_table.npz")
            if candidate_npz != npz:
                d.mkdir(parents=True, exist_ok=True)
                shutil.copy2(candidate_npz, npz)
            print(f"Reusing Stage A for {exp['name']} from {candidate_npz}")
            return {"t": z["t"], "T": z["T"], "T_surf": z["T_surf"],
                    "T_peak": z["T_peak"]}
        print(f"Cached Stage A for {exp['name']} does not match; rerunning.")

    run = run_fem(d, tp, power, t_end, FEM_MESH_CAL, alpha_const=FEM_CAL_ALPHA)
    a_log = np.asarray(run["alpha_log"], float)
    if a_log.size and np.nanmax(np.abs(a_log - FEM_CAL_ALPHA)) > 1e-6:
        print(f"WARNING [{exp['name']}]: native alpha log deviates from "
              f"{FEM_CAL_ALPHA}; an oxidation model may be active in Stage A.")
    col = run["collector"]
    t, T = col.arrays()
    surf = col.surface_arrays()
    if surf is None:
        print("WARNING: FEM top-surface averages unavailable.")
        T_surf = np.full_like(t, np.nan); T_peak = np.full_like(t, np.nan)
    else:
        T_surf, T_peak = surf[1][0], surf[1][1]
    np.savez(npz, t=t, T=T, T_surf=T_surf, T_peak=T_peak,
             tdp=np.array(USE_TEMP_DEP_PROPERTIES), mesh=np.array(FEM_MESH_CAL),
             mesh_sig=np.array(sig),
             alpha=np.array(FEM_CAL_ALPHA), tp=tp, power=power,
             t_end=np.array(float(t_end)))
    df = pd.DataFrame({"time_s": t})
    for j in range(6):
        df[f"fem_node_{j + 1}_K"] = T[j]
    df["fem_top_disk_avg_K"] = T_surf
    df["fem_top_peak_K"] = T_peak
    df.to_csv(d / "fem_node_histories.csv", index=False)
    return {"t": t, "T": T, "T_surf": T_surf, "T_peak": T_peak}


# ============== STAGE B: JOINT NETWORK + KAPPA CALIBRATION ==============

def fit_network_corrections(network_raw, exps, A):
    free = [i for i, n in enumerate(CORR_NAMES) if CORR_FIT_FLAGS[n]]
    wts = np.asarray(NODE_WEIGHTS, float)[:, None]
    cmp = []
    for e, a in zip(exps, A):
        m = (a["t"] >= max(CAL_START_S, 0.0)) & (a["t"] > 0.0)
        cmp.append((e, a, a["t"][m], a["T"][:, m]))

    def corr_from_x(x):
        c = np.ones(len(CORR_NAMES)); c[free] = np.exp(x); return c

    def lumped(corr, e, a, t_cmp):
        net = apply_corrections(network_raw, corr)
        return simulate(None, e["tp"], e["power"], t_cmp, net,
                        alpha_const=FEM_CAL_ALPHA, integration_times=a["t"])[4]

    def residual(x):
        corr = corr_from_x(x)
        parts = []
        for e, a, t_c, T_ref in cmp:      # equal weight per experiment
            n = T_ref.shape[1]
            r = (lumped(corr, e, a, t_c) - T_ref) / NODE_TOL_K * wts / np.sqrt(n * 6)
            parts.append(r.ravel())
        parts.append(CORR_REG_WEIGHT * np.asarray(x) / np.log(CORR_BOUNDS[1]))
        
        return np.concatenate(parts)

    def per_exp_metrics(corr):
        return {e["name"]: _node_metrics(T_ref, lumped(corr, e, a, t_c))
                for e, a, t_c, T_ref in cmp}

    before = per_exp_metrics(np.ones(len(CORR_NAMES)))
    if not free:
        corr = np.ones(len(CORR_NAMES))
    else:
        lo = np.full(len(free), np.log(CORR_BOUNDS[0]))
        hi = np.full(len(free), np.log(CORR_BOUNDS[1]))
        rng = np.random.default_rng(SEED)
        best = None
        for i in range(N_STARTS_CAL):
            x0 = np.zeros(len(free)) if i == 0 else np.clip(
                rng.normal(0.0, 0.3, len(free)), lo + 1e-8, hi - 1e-8)
            res = least_squares(residual, x0, bounds=(lo, hi), max_nfev=300)
            print(f"  Network start {i + 1}/{N_STARTS_CAL}: cost={res.cost:.6g}")
            if best is None or res.cost < best.cost:
                best = res
        corr = corr_from_x(best.x)
    after = per_exp_metrics(corr)

    corr_dict = {n: float(c) for n, c in zip(CORR_NAMES, corr)}
    print("\nFrozen network corrections (joint):")
    for n, v in corr_dict.items():
        flag = ("   <-- AT BOUND" if CORR_FIT_FLAGS[n] and (
            v <= CORR_BOUNDS[0] * 1.01 or v >= CORR_BOUNDS[1] * 0.99) else "")
        print(f"  {n}: {v:.4f}{flag}")
    for name in before:
        print(f"Node RMSE vs FEM [{name}] before -> after (K): " + ", ".join(
            f"{before[name][f'node_{j + 1}']['rmse_K']:.1f}->"
            f"{after[name][f'node_{j + 1}']['rmse_K']:.1f}" for j in range(6)))

    root = OUTPUT_DIR / "stage_B_network"
    root.mkdir(parents=True, exist_ok=True)
    (root / "network_corrections.json").write_text(json.dumps(
        {"fem_cal_alpha": FEM_CAL_ALPHA, "corrections": corr_dict,
         "profile_names": [e["name"] for e in exps],
         "correction_names": CORR_NAMES,
         "correction_fit_flags": CORR_FIT_FLAGS,
         "mesh_sig": mesh_signature(FEM_MESH_CAL),
         "metrics_before": before, "metrics_after": after}, indent=2),
        encoding="utf-8")
    for e, a, t_c, T_ref in cmp:
        T_b = lumped(np.ones(len(CORR_NAMES)), e, a, t_c)
        T_a = lumped(corr, e, a, t_c)
        fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
        for j, ax in enumerate(axes.ravel()):
            ax.plot(t_c, T_ref[j] - 273.15, "k-", lw=1.6, label="FEM")
            ax.plot(t_c, T_b[j] - 273.15, "b--", lw=1.1, label="raw")
            ax.plot(t_c, T_a[j] - 273.15, "r-", lw=1.3, label="corrected")
            ax.set_title(f"Node {j + 1}"); ax.grid(alpha=0.25)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"Network calibration: {e['name']}")
        fig.tight_layout()
        fig.savefig(root / f"network_calibration_{e['name']}.png", dpi=150)
        plt.close(fig)
    return corr, corr_dict


def fit_surface_closure(network, exps, A):
    """Joint closed-form kappa; each experiment weighted by 1/n."""
    num = den = 0.0
    store = []
    for e, a in zip(exps, A):
        ok = np.isfinite(a["T_surf"]) & (a["t"] > 0)
        if ok.sum() < 10:
            print("WARNING: FEM top-surface average unavailable; closure off.")
            return None
        t_c = a["t"][ok]
        _, _, _, a_h, T_all = simulate(None, e["tp"], e["power"], t_c, network,
                                       alpha_const=FEM_CAL_ALPHA,
                                       integration_times=a["t"])
        p_inc = np.interp(t_c, e["tp"], e["power"], left=0.0, right=0.0)
        X = surface_resistance(T_all[0]) * (a_h * p_inc
                                            - node1_radiation(T_all[0], network))
        y = a["T_surf"][ok] - T_all[0]
        w = 1.0 / len(t_c)
        num += w * float(np.sum(X * y)); den += w * float(np.sum(X * X))
        store.append((e["name"], t_c, X, y, T_all[0], a["T_surf"][ok]))
    kappa_raw = num / den if den > 0 else 1.0
    kappa = float(np.clip(kappa_raw, *KAPPA_BOUNDS))
    print(f"\nSurface closure (joint): kappa={kappa:.3f} (raw {kappa_raw:.3f})")
    if kappa <= KAPPA_BOUNDS[0] * 1.01 or kappa >= KAPPA_BOUNDS[1] * 0.99:
        print("  NOTE: kappa at a bound; the 1-D closure fits poorly.")
    info = {"kappa": kappa, "kappa_raw": kappa_raw,
            "profile_names": [e["name"] for e in exps]}
    for name, t_c, X, y, T1, Ts in store:
        info[f"rmse_node1_only_K_{name}"] = float(np.sqrt(np.mean(y**2)))
        info[f"rmse_with_closure_K_{name}"] = float(
            np.sqrt(np.mean((y - kappa * X)**2)))
        fig, ax = plt.subplots(figsize=(9, 4.5))
        ax.plot(t_c, Ts - 273.15, "k-", label="FEM top-surface disk avg")
        ax.plot(t_c, T1 - 273.15, "b--", label="Lumped node 1")
        ax.plot(t_c, T1 + kappa * X - 273.15, "r-",
                label=f"Lumped surface (kappa={kappa:.2f})")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("Temperature (°C)")
        ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
        fig.savefig(OUTPUT_DIR / "stage_B_network" / f"surface_closure_{name}.png",
                    dpi=150)
        plt.close(fig)
    (OUTPUT_DIR / "stage_B_network" / "surface_closure.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8")
    return kappa


# ============== FREE-FORM ALPHA DIAGNOSTIC ==============

def fit_free_alpha(e, network, kappa, n_knots=12, smooth=3.0):
    """Piecewise-linear alpha(t), fitted to ONE profile with the frozen
    network. Gives the lowest error any absorptivity law could reach."""
    t_k = np.linspace(e["fit_lo"], e["fit_hi"], n_knots)

    def afun(z):
        return lambda t: float(np.interp(t, t_k, z))

    def predict(z, tout):
        return simulate(None, e["tp"], e["power"], tout, network,
                        alpha_func=afun(z), surface_kappa=kappa)

    def res(z):
        r = (predict(z, e["tfit"])[0] - e["yfit"]) / TEMP_TOL_K \
            / np.sqrt(len(e["tfit"]))
        return np.r_[r, smooth * np.diff(z, 2) / np.sqrt(n_knots)]

    sol = least_squares(res, np.full(n_knots, 0.4), bounds=(0.02, 0.98))
    rmse = float(np.sqrt(np.mean((predict(sol.x, e["tfit"])[0] - e["yfit"])**2)))
    tg = np.linspace(e["fit_lo"], e["fit_hi"], 300)
    out = predict(sol.x, tg)
    return tg, out[1], out[3], rmse


def diagnose_free_alpha(exps, network, kappa):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    summary = {}
    for e in exps:
        tg, Ts, al, rmse = fit_free_alpha(e, network, kappa)
        print(f"[free alpha] {e['name']}: RMSE {rmse:.2f} K "
              f"(alpha range {al.min():.3f}-{al.max():.3f})")
        summary[e["name"]] = {"rmse_K": rmse, "alpha_min": float(al.min()),
                              "alpha_max": float(al.max())}
        a1.plot(Ts - 273.15, al, label=e["name"])
        a2.plot(tg, al, label=e["name"])
    a1.set_xlabel("Surface T (°C)"); a1.set_ylabel("effective alpha")
    a2.set_xlabel("Time (s)"); a2.set_ylabel("effective alpha")
    for a in (a1, a2):
        a.grid(alpha=0.25); a.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "free_alpha_diagnostic.png", dpi=150)
    plt.close(fig)
    (OUTPUT_DIR / "free_alpha_diagnostic.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# ============== STAGE C: JOINT EFFECTIVE-ABSORPTIVITY FIT ==============

LOWER_OPT = np.array([
    LAW_LOWER[0], LAW_LOWER[1], LAW_LOWER[2], LAW_LOWER[3],
    np.log(LAW_LOWER[4]), LAW_LOWER[5], LAW_LOWER[6],
    LAW_LOWER[7], LAW_LOWER[8], LAW_LOWER[9],
    LAW_LOWER[10], LAW_LOWER[11], LAW_LOWER[12],
])

UPPER_OPT = np.array([
    LAW_UPPER[0], LAW_UPPER[1], LAW_UPPER[2], LAW_UPPER[3],
    np.log(LAW_UPPER[4]), LAW_UPPER[5], LAW_UPPER[6],
    LAW_UPPER[7], LAW_UPPER[8], LAW_UPPER[9],
    LAW_UPPER[10], LAW_UPPER[11], LAW_UPPER[12],
])

X0_OPT = np.array([
    LAW_X0[0], LAW_X0[1], LAW_X0[2], LAW_X0[3],
    np.log(LAW_X0[4]), LAW_X0[5], LAW_X0[6],
    LAW_X0[7], LAW_X0[8], LAW_X0[9],
    LAW_X0[10], LAW_X0[11], LAW_X0[12],
])

OPT_NAMES = [
    "am0", "am1", "dA", "am2",
    "log_k_ref", "Ea_kJ_mol", "dA_T",
    "history_p", "phase_delta_alpha", "phase_delta_slope",
    "phase_transition_K", "phase_width_K", "kinetic_temp_slope",
]


def residual_vector(x, exps, network, kappa):
    """Independently normalized residuals for each file's ramp and hold.

    The squared residual sum is a weighted mean of the regional MSEs, each
    divided by N_region so sampling density does not change its weight.
    """
    parts = []
    for e in exps:
        name = e["name"]
        if name not in PROFILE_WEIGHTS or name not in RAMP_HOLD_WEIGHTS:
            raise KeyError(f"Missing Stage C objective weights for {name!r}.")
        pred_true = simulate(
            x, e["tp"], e["power"], e["tfit"], network,
            surface_kappa=kappa,
            initial_temp_K=e["fit_initial_temp_K"]
        )[0]
        pred = pyrometer_apparent_temperature(pred_true)
        err = pred - e["yfit"]
        if len(e["tfit"]) < 3:
            raise ValueError(f"[{name}] insufficient points in fit window.")
        region_masks = {"ramp": e["tfit"] <= e["ramp_end_s"],
                        "hold": e["tfit"] > e["ramp_end_s"]}
        region_weights = RAMP_HOLD_WEIGHTS[name]
        profile_weight = float(PROFILE_WEIGHTS[name])
        if not np.isclose(sum(region_weights.values()), 1.0):
            raise ValueError(f"[{name}] ramp/hold weights must sum to 1.")

        slope_err = None
        if SLOPE_WEIGHT > 0:
            sp = np.gradient(gaussian_filter1d(pred, 2.0, mode="nearest"), e["tfit"])
            sd = np.gradient(gaussian_filter1d(e["yfit"], 2.0, mode="nearest"),
                             e["tfit"])
            slope_err = sp - sd

        for region in ("ramp", "hold"):
            mask = region_masks[region]
            n = int(mask.sum())
            if n < 2:
                raise ValueError(f"[{name}] only {n} fit samples in {region}; "
                                 f"check ramp_end_s={e['ramp_end_s']}.")
            weight = profile_weight * float(region_weights[region])
            scale = np.sqrt(weight / n)
            parts.append(err[mask] / TEMP_TOL_K * scale)
            if USE_POINTWISE_PENALTY:
                abs_err = np.abs(err[mask])

                # Penalize only errors exceeding the specified tolerance.
                excess = np.maximum(
                    abs_err - POINTWISE_TOL_K,
                    0.0
                ) / POINTWISE_TOL_K

                point_scale = np.sqrt(
                    POINTWISE_PENALTY_WEIGHT * weight / n
                )

                parts.append(excess * point_scale)
            if slope_err is not None:
                parts.append(SLOPE_WEIGHT * slope_err[mask] / SLOPE_TOL_K_S * scale)
    return np.concatenate(parts)


def objective_value(x, exps, network, kappa):
    """Plain (non-robust) weighted mean-square normalized residual."""
    return float(np.sum(residual_vector(x, exps, network, kappa)**2))


def rms_from_J(J, exps):
    """Approximate RMS temperature error (K) implied by objective J."""
    wsum = sum(PROFILE_WEIGHTS[e["name"]] for e in exps)
    return float(TEMP_TOL_K * np.sqrt(J / wsum))


def report_bounds(x, label):
    for i, n in enumerate(OPT_NAMES):
        v, lo, hi = x[i], LOWER_OPT[i], UPPER_OPT[i]
        tag = ("  <-- AT BOUND" if v <= lo + 0.01 * (hi - lo)
               or v >= hi - 0.01 * (hi - lo) else "")
        shown = f"{v:.4g}" if n != "log_k_ref" else f"{v:.4g} (k_ref={np.exp(v):.3g}/s)"
        print(f"  {label} {n}: {shown}{tag}")


def multistart(exps, network, kappa, free_idx, x_fixed, n_starts, x_first,
               label="fit", local_sigma=None):
    """Multistart least squares over free_idx. Start 1 = x_first; others are
    uniform over the bounds, or Gaussian around x_first if local_sigma is set
    (as a fraction of each bound range)."""
    free_idx = np.asarray(free_idx)
    lo, hi = LOWER_OPT[free_idx], UPPER_OPT[free_idx]
    rng = np.random.default_rng(SEED)

    def expand(z):
        x = np.array(x_fixed, float); x[free_idx] = z; return x

    def fun(z):
        return residual_vector(expand(z), exps, network, kappa)

    region_counts = []
    for e in exps:
        region_counts.extend([int(np.sum(e["tfit"] <= e["ramp_end_s"])),
                              int(np.sum(e["tfit"] > e["ramp_end_s"]))])
    robust_f_scale = 1.0 / np.sqrt(np.mean(region_counts))

    rows, best = [], None
    lhs_points = (qmc.LatinHypercube(d=len(free_idx), seed=SEED)
                  .random(max(n_starts - 1, 1)) if USE_LHS_MULTISTART and n_starts > 1
                  else None)
    for i in range(n_starts):
        base = x_first[free_idx]
        if i == 0:
            z0 = np.clip(base, lo + 1e-8, hi - 1e-8)
        elif local_sigma is not None:
            z0 = np.clip(base + rng.normal(0.0, local_sigma * (hi - lo)),
                         lo + 1e-8, hi - 1e-8)
        elif lhs_points is not None:
            z0 = lo + lhs_points[i - 1] * (hi - lo)
        else:
            z0 = rng.uniform(lo, hi)
        res = least_squares(fun, z0, bounds=(lo, hi), max_nfev=MAX_NFEV,
                            x_scale="jac", loss=LOSS, f_scale=robust_f_scale)
        x_full = expand(res.x)
        J = objective_value(x_full, exps, network, kappa)
        rows.append({"start": i + 1, "objective": J, "success": bool(res.success),
                     "nfev": int(res.nfev),
                     **dict(zip(OPT_NAMES, x_full.tolist()))})
        print(f"  [{label}] start {i + 1:02d}/{n_starts}: J={J:.5g} "
              f"(~{rms_from_J(J, exps):.1f} K RMS)", flush=True)
        if best is None or J < best[0]:
            best = (J, x_full)
    if REFINE_BEST_WITH_LINEAR_LOSS and LOSS != "linear" and best is not None:
        z_best = best[1][free_idx]
        refined = least_squares(fun, z_best, bounds=(lo, hi), max_nfev=MAX_NFEV,
                                x_scale="jac", loss="linear")
        x_refined = expand(refined.x)
        J_refined = objective_value(x_refined, exps, network, kappa)
        rows.append({"start": "linear_refinement", "objective": J_refined,
                     "success": bool(refined.success), "nfev": int(refined.nfev),
                     **dict(zip(OPT_NAMES, x_refined.tolist()))})
        if J_refined <= best[0]:
            best = (J_refined, x_refined)
        print(f"  [{label}] linear refinement: J={J_refined:.5g} "
              f"(~{rms_from_J(J_refined, exps):.1f} K RMS)", flush=True)
    return best[1], best[0], rows


def evaluate_experiment(x, e, network, kappa):
    tout = e["tt"][(e["tt"] >= e["overlap"][0]) & (e["tt"] <= e["overlap"][1])]
    pred, Ts, xi, alpha, Tn = simulate(x, e["tp"], e["power"], tout, network,
                                       surface_kappa=kappa)
    meas = np.interp(tout, e["tt"], e["temp"])
    pred_pyro = pyrometer_apparent_temperature(Ts)
    inc = np.interp(tout, e["tp"], e["power"], left=0.0, right=0.0)
    df = pd.DataFrame({
        "time_s": tout, "measured_K": meas, "measured_C": meas - 273.15,
        "predicted_true_surface_K": Ts, "predicted_true_surface_C": Ts - 273.15,
        "predicted_pyrometer_apparent_K": pred_pyro,
        "predicted_pyrometer_apparent_C": pred_pyro - 273.15,
        "predicted_surface_K": Ts, "predicted_surface_C": Ts - 273.15,
        "predicted_node1_K": Tn[0], "residual_K_model_minus_measured": pred_pyro - meas,
        "surface_history_state": xi, "absorptivity": alpha,
        "incident_power_W": inc, "absorbed_power_W": alpha * inc,
        "in_fit_window": (tout >= e["fit_lo"]) & (tout <= e["fit_hi"])})
    for j in range(6):
        df[f"node_{j + 1}_temperature_K"] = Tn[j]
    return df


def plot_lumped_fit(df, e, path):
    fit = df["in_fit_window"].to_numpy()
    r = df["residual_K_model_minus_measured"].to_numpy()
    rmse = float(np.sqrt(np.mean(r[fit]**2)))
    fig, (ax, ar) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    ax.plot(df.time_s, df.measured_C, "k.", ms=3, label="Measured")
    ax.plot(df.time_s, df.predicted_pyrometer_apparent_C, "r-", lw=1.8,
            label="Forward-modeled pyrometer" if PYROMETER_FORWARD_MODEL else "Six-node true surface T")
    if PYROMETER_FORWARD_MODEL:
        ax.plot(df.time_s, df.predicted_true_surface_C, color="tab:orange", ls="--",
                lw=1.1, label="True model surface T")
    ax.axvspan(e["fit_lo"], e["fit_hi"], color="gray", alpha=0.12)
    ax.axvline(e["ramp_end_s"], color="b", ls=":", lw=1)
    ax.set_ylabel("Temperature (°C)")
    status = "fitted" if e["use_in_fit"] else "HELD OUT (prediction)"
    ax.set_title(f"{e['name']} [{status}]: RMSE = {rmse:.1f} K")
    ax.grid(alpha=0.25); ax.legend()
    ar.plot(df.time_s, r, lw=1); ar.axhline(0, color="k", lw=0.8)
    ar.set_xlabel("Time (s)"); ar.set_ylabel("Model-data (K)"); ar.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(path, dpi=170); plt.close(fig)
    return rmse


def ea_profile(exps, network, kappa, x_best):
    ea_vals = np.linspace(LAW_LOWER[5], LAW_UPPER[5], N_EA_PROFILE)
    free = ([0, 1, 2, 3, 4] if TEMP_RESPONSE_ORDER == 2
            else [0, 1, 2, 4])
    if HISTORY_MODEL in ("TEMP_DEPENDENT_DOSE", "CONSTANT_DOSE", "EXP_TEMP_DOSE"):
        free = free + [6]
    if HISTORY_MODEL == "EXP_TEMP_DOSE":
        free = free + [12]
    rows = []
    for ea in ea_vals:
        x_fixed = x_best.copy(); x_fixed[5] = ea
        print(f"\nEa profile point: Ea={ea:.1f} kJ/mol")
        x, J, _ = multistart(exps, network, kappa, free, x_fixed,
                             N_STARTS_EA_PROFILE, x_fixed, label=f"Ea={ea:.0f}",
                             local_sigma=C2_LOCAL_SIGMA)
        rows.append({"Ea_kJ_mol": float(ea), "objective": J,
                     "am0": x[0], "am1": x[1], "dA": x[2], "am2": x[3],
                     "k_ref_s_inv": float(np.exp(x[4])), "dA_T": x[6]})
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_DIR / "Ea_profile_objective.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df.Ea_kJ_mol, df.objective, "o-")
    ax.axvline(x_best[5], color="r", ls="--", label="joint best fit")
    ax.set_xlabel("Ea (kJ/mol)"); ax.set_ylabel("Profile objective")
    ax.set_yscale("log"); ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "Ea_profile_objective.png", dpi=150); plt.close(fig)
    return df


# ============== STAGE D: LIVE-LAW 3D FEM VALIDATION ==============

def check_native_law(run, x, tp=None, power=None):
    """Independently replay the law from logged FEM temperature and timestep."""
    t = np.asarray(run["alpha_time_log"], float)
    dt_log = np.asarray(run["alpha_dt_log"], float)
    Tlaw = np.asarray(run["law_T_log"], float)
    alpha_applied = np.asarray(run["alpha_log"], float)
    xi_applied = np.asarray(run["xi_log"], float)
    flux_alpha = np.asarray(run["flux_alpha_log"], float)

    if not run.get("m1_runtime_wrapper", False):
        raise RuntimeError("Stage D did not install the runtime law wrapper.")
    n = len(t)
    if n < 2 or not (len(dt_log) == len(Tlaw) == len(alpha_applied)
                     == len(xi_applied) == len(flux_alpha) == n):
        raise RuntimeError("Incomplete Stage D history; cannot validate the law.")
    if not all(np.all(np.isfinite(v)) for v in
               (t, dt_log, Tlaw, alpha_applied, xi_applied, flux_alpha)):
        raise RuntimeError("Non-finite values found in Stage D history.")

    pr = x_to_params(x)
    xi = 0.0
    alpha_replay = np.empty(n)
    xi_replay = np.empty(n)
    for i in range(n):
        dt_i = max(float(dt_log[i]), 0.0)
        k_T = pr["k_ref_s_inv"] * surface_rate(Tlaw[i], pr["Ea_J_mol"], pr["kinetic_temp_slope"])
        xi = advance_history_state(xi, k_T, dt_i)
        xi_replay[i] = xi
        alpha_replay[i] = absorptivity(
            Tlaw[i], xi,
            pr["am0"], pr["am1"],
            pr["dA"], pr["am2"],
            pr["dA_T"], pr["history_p"],
            pr["phase_delta_alpha"], pr["phase_delta_slope"],
            pr["phase_transition_K"], pr["phase_width_K"],
        )

    alpha_error = float(np.max(np.abs(alpha_applied - alpha_replay)))
    xi_error = float(np.max(np.abs(xi_applied - xi_replay)))
    flux_error = float(np.max(np.abs(flux_alpha - alpha_applied)))
    out = {
        "runtime_wrapper_installed": True,
        "history_rows": int(n),
        "max_abs_alpha_applied_minus_replay": alpha_error,
        "max_abs_history_state_applied_minus_replay": xi_error,
        "max_abs_flux_alpha_minus_applied_alpha": flux_error,
        "alpha_min": float(np.min(alpha_applied)),
        "alpha_max": float(np.max(alpha_applied)),
        "surface_temperature_min_K": float(np.min(Tlaw)),
        "surface_temperature_max_K": float(np.max(Tlaw)),
        "dt_min_s": float(np.min(dt_log)),
        "dt_max_s": float(np.max(dt_log)),
        "replay_passed": bool(alpha_error < 1e-10 and xi_error < 1e-8
                              and flux_error < 1e-12),
    }
    print("  Law runtime validation: "
          f"max |alpha-applied - replay|={alpha_error:.3e}; "
          f"max |state-applied - replay|={xi_error:.3e}; "
          f"max |flux alpha - applied alpha|={flux_error:.3e}")
    if not out["replay_passed"]:
        raise RuntimeError("Stage D law replay check failed; results are not valid.")
    return out


def stage_d(exp, x, network, kappa):
    d = FEM_VALIDATION_DIR / exp["name"]
    d.mkdir(parents=True, exist_ok=True)
    tp, power, tt, meas = exp["tp"], exp["power"], exp["tt"], exp["temp"]
    pr = x_to_params(x)
    (d / "fitted_parameters_used.json").write_text(json.dumps(pr, indent=2),
                                                   encoding="utf-8")

    run = run_fem(d, tp, power, exp["t_end"], FEM_MESH_VALIDATION, native_law_x=x)
    col, results = run["collector"], run["results"]
    t_n, T_n = col.arrays()
    surf = col.surface_arrays()
    if surf is None:
        raise RuntimeError("Surface disk/peak data unavailable from collector.")
    try:
        ft = _safe_array(results["times"])
        print(f"  time sync: FEM output [{ft.min():.2f}, {ft.max():.2f}] s vs "
              f"collector [{t_n.min():.2f}, {t_n.max():.2f}] s")
    except Exception:
        pass
    law_check = check_native_law(run, x, tp, power)

    # Observable consistency: what the law saw vs the disk average used to
    # calibrate kappa. Large differences mean the fit and FEM dose will differ.
    fd = np.interp(run["alpha_time_log"], surf[0], surf[1][0])
    dlaw = np.asarray(run["law_T_log"], float) - fd
    obs_check = {"mean_K": float(np.mean(dlaw)),
                 "max_abs_K": float(np.max(np.abs(dlaw)))}
    print(f"  law-seen T minus FEM disk avg: mean {obs_check['mean_K']:.1f} K, "
          f"max |.| {obs_check['max_abs_K']:.1f} K")

    start = exp["metrics_start"]
    m = (tt >= max(t_n.min(), start)) & (tt <= t_n.max())
    t_c, exp_c = tt[m], meas[m]
    lump = simulate(x, tp, power, t_c, network, surface_kappa=kappa)
    lump_app = pyrometer_apparent_temperature(lump[0])
    fem_disk = np.interp(t_c, surf[0], surf[1][0])
    fem_peak = np.interp(t_c, surf[0], surf[1][1])
    fem_n1 = np.interp(t_c, t_n, T_n[0])
    fem_disk_app = pyrometer_apparent_temperature(fem_disk)
    fem_peak_app = pyrometer_apparent_temperature(fem_peak)

    metrics = {
        "runtime_s": float(run["elapsed"]), "mesh_preset": FEM_MESH_VALIDATION,
        "held_out": not exp["use_in_fit"],
        "comparison_samples": int(len(t_c)), "fitted_parameters": pr,
        "surface_kappa": kappa, "native_law_check": law_check,
        "law_seen_vs_fem_disk_temperature": obs_check,
        "pyrometer_forward_model": {
            "enabled": bool(PYROMETER_FORWARD_MODEL),
            "wavelength_um": float(PYROMETER_WAVELENGTH_UM),
            "assumed_emissivity_setting": float(PYROMETER_ASSUMED_EMISSIVITY),
            "actual_emissivity_model": PYROMETER_ACTUAL_EMISSIVITY_MODEL,
            "actual_emissivity_constant": (float(PYROMETER_ACTUAL_EMISSIVITY_CONSTANT)
                if PYROMETER_ACTUAL_EMISSIVITY_MODEL == "CONSTANT" else None),
            "actual_emissivity_function": ("eps_ti_2um(T_K)"
                if PYROMETER_ACTUAL_EMISSIVITY_MODEL == "FUNCTION" else None),
        },
        "six_node_vs_experiment": _metrics(exp_c, lump_app),
        "six_node_true_temperature_vs_experiment_nonlike_for_like": _metrics(exp_c, lump[0]),
        "fem_surface_disk_avg_vs_experiment": _metrics(exp_c, fem_disk_app),
        "fem_surface_disk_true_temperature_vs_experiment_nonlike_for_like": _metrics(exp_c, fem_disk),
        "fem_surface_max_vs_experiment": _metrics(exp_c, fem_peak_app),
        "fem_node1_vs_experiment": _metrics(exp_c, pyrometer_apparent_temperature(fem_n1)),
        "fem_disk_vs_six_node": _metrics(lump[0], fem_disk),
    }
    try:
        m2 = t_n > 0
        Tl = simulate(x, tp, power, t_n[m2], network, integration_times=t_n,
                      surface_kappa=kappa)[4]
        metrics["node_fem_vs_lumped"] = _node_metrics(T_n[:, m2], Tl)
    except Exception as exc:
        print(f"NOTE: node comparison skipped ({exc})")

    a_time = np.asarray(run["alpha_time_log"], float)
    a_log = np.asarray(run["alpha_log"], float)
    inc = np.interp(a_time, tp, power, left=0.0, right=0.0)
    pd.DataFrame({"time_s": a_time,
                  "temperature_seen_by_law_K": run["law_T_log"],
                  "surface_history_state": run["xi_log"], "alpha": a_log,
                  "incident_power_W": inc,
                  "absorbed_power_W": a_log * inc}).to_csv(
        d / "fem_live_law_history.csv", index=False)
    pd.DataFrame({"time_s": t_c, "experiment_pyrometer_K": exp_c,
                  "six_node_true_K": lump[0], "six_node_pyrometer_apparent_K": lump_app,
                  "fem_surface_disk_true_K": fem_disk,
                  "fem_surface_disk_pyrometer_apparent_K": fem_disk_app,
                  "fem_surface_max_true_K": fem_peak,
                  "fem_surface_max_pyrometer_apparent_K": fem_peak_app,
                  "fem_node1_true_K": fem_n1,
                  "six_node_alpha": lump[3], "six_node_surface_state": lump[2]}).to_csv(
        d / "fem_validation_comparison.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    ax = axes[0]
    ax.plot(tt, meas - 273.15, "k.", ms=2, label="Experiment")
    ax.plot(t_c, lump_app - 273.15, "b-", lw=1.8, label="Six-node apparent pyrometer T")
    ax.plot(t_c, fem_disk_app - 273.15, color="orange", lw=1.6,
            label="FEM disk avg -> apparent pyrometer T")
    ax.plot(t_c, fem_peak_app - 273.15, color="purple", ls="-.", lw=1.2,
            label="FEM surface max -> apparent pyrometer T")
    if PYROMETER_FORWARD_MODEL:
        ax.plot(t_c, fem_disk - 273.15, color="tab:green", ls=":", lw=1.2,
                label="FEM true disk-average T")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title(f"{exp['name']}: FEM disk RMSE = "
                 f"{metrics['fem_surface_disk_avg_vs_experiment']['rmse_K']:.1f} K | "
                 f"six-node RMSE = {metrics['six_node_vs_experiment']['rmse_K']:.1f} K")
    ax.grid(alpha=0.25); ax.legend(fontsize=8)
    axes[1].plot(t_c, lump_app - exp_c, "b-", label="six-node apparent")
    axes[1].plot(t_c, fem_disk_app - exp_c, color="orange", label="FEM disk apparent")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xlabel("Time (s)"); axes[1].set_ylabel("Residual (K)")
    axes[1].grid(alpha=0.25); axes[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(d / "fem_temperature_fit.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(t_c, lump[3], "b-", label="Six-node alpha")
    ax.plot(a_time, a_log, "r--", label="FEM runtime alpha")
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Absorptivity")
    ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(d / "alpha_comparison.png", dpi=150); plt.close(fig)

    (d / "fem_validation_summary.json").write_text(json.dumps(metrics, indent=2),
                                                   encoding="utf-8")
    print(f"[{exp['name']}] FEM disk RMSE "
          f"{metrics['fem_surface_disk_avg_vs_experiment']['rmse_K']:.2f} K, "
          f"six-node {metrics['six_node_vs_experiment']['rmse_K']:.2f} K")
    return metrics


# ============================ MAIN ============================

def main():
    global T_REF_K, PROFILE_WEIGHTS, OUTPUT_DIR, FEM_VALIDATION_DIR
    # Separate folders preserve the HIGH_ONLY and BOTH results for direct
    # comparison instead of overwriting the previous fit.
    OUTPUT_DIR = OUTPUT_ROOT / (
        f"{FIT_MODE.lower()}_{HISTORY_MODEL.lower()}_{TEMP_LAW.lower()}"
        f"_T{TEMP_RESPONSE_ORDER}_{ALPHA_SATURATION.lower()}"
        f"_{ABSORPTIVITY_MODEL.lower()}")
    
    FEM_VALIDATION_DIR = OUTPUT_DIR / "fem_validation"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    exps = [load_experiment(c) for c in EXPERIMENTS]
    if FIT_MODE == "HIGH_ONLY":
        for e in exps:
            e["use_in_fit"] = (e["name"] == HIGH_TEMP_PROFILE_NAME)
    elif FIT_MODE == "BOTH":
        for e in exps:
            e["use_in_fit"] = True
    elif FIT_MODE != "CUSTOM":
        raise ValueError("FIT_MODE must be HIGH_ONLY, BOTH, or CUSTOM.")
    fit_exps = [e for e in exps if e["use_in_fit"]]
    held_out = [e for e in exps if not e["use_in_fit"]]
    if not fit_exps:
        raise ValueError("At least one experiment must have use_in_fit=True.")

    # Renormalize objective weights over the experiments actually fitted.
    tot = sum(PROFILE_WEIGHTS[e["name"]] for e in fit_exps)
    PROFILE_WEIGHTS = {e["name"]: PROFILE_WEIGHTS[e["name"]] / tot
                       for e in fit_exps}

    # Fixed, data-centered reference temperature (do not fit with k_ref, Ea).
    fit_temperatures = np.concatenate([e["yfit"] for e in fit_exps])
    # Center the Arrhenius log-rate over the sampled fitted-temperature range:
    # Tref = 1 / mean(1/T), reducing correlation between log(k_ref) and Ea.
    if HISTORY_MODEL in ("ARRHENIUS_DOSE", "TEMP_DEPENDENT_DOSE", "PARABOLIC_DOSE", "FIRST_ORDER_STATE"):
        T_REF_K = float(1.0 / np.mean(1.0 / np.maximum(fit_temperatures, 1.0)))
    else:
        T_REF_K = float(np.median(fit_temperatures))
    print(f"FIT_MODE={FIT_MODE}; NETWORK_CALIBRATION_MODE={NETWORK_CALIBRATION_MODE}; "
          f"HISTORY_MODEL={HISTORY_MODEL}; TEMP_RESPONSE_ORDER={TEMP_RESPONSE_ORDER}; "
          f"ALPHA_SATURATION={ALPHA_SATURATION}; FIT_EA={FIT_EA}; "
          f"ABSORPTIVITY_MODEL={ABSORPTIVITY_MODEL}")
    print(f"Using fixed T_ref = {T_REF_K:.2f} K "
          "(fixed, centered on fitted temperatures; never jointly optimized with k_ref/Ea)")
    if len(fit_exps) < 2:
        print("NOTE: fewer than two fitted experiments; not a multi-profile fit.")
    if held_out:
        print("Held out (predicted, not fitted): "
              + ", ".join(e["name"] for e in held_out))
    for e in fit_exps:
        n_ramp = int(np.sum(e["tfit"] <= e["ramp_end_s"]))
        n_hold = int(np.sum(e["tfit"] > e["ramp_end_s"]))
        pw = PROFILE_WEIGHTS[e["name"]]
        rw = RAMP_HOLD_WEIGHTS[e["name"]]
        print(f"{e['name']}: fit window {e['fit_lo']:.1f}-{e['fit_hi']:.1f} s, "
              f"ramp ends {e['ramp_end_s']:.1f} s ({n_ramp} points), "
              f"hold ({n_hold} points), peak {e['power'].max():.0f} W; "
              f"objective weights ramp/hold = "
              f"{100 * pw * rw['ramp']:.1f}%/{100 * pw * rw['hold']:.1f}%")

    # ---- Stage A ---- (all experiments, incl. held-out)
    A = [stage_a(e) for e in exps]

    # ---- Stage B ----
    # By default calibrate the six-node thermal surrogate against both
    # constant-alpha FEM runs. This calibration uses FEM node histories, not
    # measured experimental temperatures, and remains identical for HIGH_ONLY
    # and BOTH so the Stage-C absorptivity comparison is apples-to-apples.
    if NETWORK_CALIBRATION_MODE == "ALL_PROFILES":
        cal_exps, cal_A = exps, A
    elif NETWORK_CALIBRATION_MODE == "FIT_PROFILES":
        fit_indices = [next(i for i, e0 in enumerate(exps)
                            if e0["name"] == e["name"]) for e in fit_exps]
        cal_exps, cal_A = fit_exps, [A[i] for i in fit_indices]
    else:
        raise ValueError("NETWORK_CALIBRATION_MODE must be ALL_PROFILES or FIT_PROFILES.")
    network_raw = build_network()
    stage_b_dir = OUTPUT_DIR / "stage_B_network"
    corr_path = stage_b_dir / "network_corrections.json"
    kappa_path = stage_b_dir / "surface_closure.json"
    cache_corr_path = (CALIBRATION_CACHE_DIR / "stage_B_network"
                       / "network_corrections.json")
    cache_kappa_path = (CALIBRATION_CACHE_DIR / "stage_B_network"
                        / "surface_closure.json")
    if not corr_path.exists() and cache_corr_path.exists():
        corr_path = cache_corr_path
    if not kappa_path.exists() and cache_kappa_path.exists():
        kappa_path = cache_kappa_path
    expected_profiles = [e["name"] for e in cal_exps]
    reused_b = False
    if REUSE_STAGE_B and corr_path.exists() and (
            not USE_SURFACE_CLOSURE or kappa_path.exists()):
        try:
            cached = json.loads(corr_path.read_text(encoding="utf-8"))
            has_metadata = "profile_names" in cached
            compatible = (
                (cached.get("profile_names") == expected_profiles if has_metadata
                 else ALLOW_LEGACY_STAGE_B_CACHE)
                and abs(float(cached.get("fem_cal_alpha", np.nan))
                        - FEM_CAL_ALPHA) < 1e-12
                and set(cached.get("corrections", {}).keys()) == set(CORR_NAMES)
                and (cached.get("correction_names", CORR_NAMES) == CORR_NAMES)
                and (cached.get("correction_fit_flags", CORR_FIT_FLAGS)
                     == CORR_FIT_FLAGS)
                and (cached.get("mesh_sig", mesh_signature(FEM_MESH_CAL))
                     == mesh_signature(FEM_MESH_CAL))
            )
            if USE_SURFACE_CLOSURE:
                kc = json.loads(kappa_path.read_text(encoding="utf-8"))
                compatible = compatible and (
                    kc.get("profile_names") == expected_profiles
                    if "profile_names" in kc else ALLOW_LEGACY_STAGE_B_CACHE)
            if compatible:
                corr_dict = cached["corrections"]
                corr = np.array([float(corr_dict[n]) for n in CORR_NAMES])
                network = apply_corrections(network_raw, corr)
                kappa = (float(kc["kappa"]) if USE_SURFACE_CLOSURE else None)
                reused_b = True
                print("Reusing frozen Stage B network calibration and "
                      "surface closure.")
                if not has_metadata:
                    print("WARNING: using legacy Stage B cache; verify it used "
                          "the same profiles, geometry, properties, emissivity "
                          "and boundary conditions.")
            else:
                print("Stage B cache is incompatible with current "
                      "profiles/settings; recalibrating.")
        except Exception as exc:
            print(f"Stage B cache could not be loaded ({exc}); recalibrating.")
    if not reused_b:
        corr, corr_dict = fit_network_corrections(network_raw, cal_exps, cal_A)
        network = apply_corrections(network_raw, corr)       # FROZEN for C/D
        kappa = (fit_surface_closure(network, cal_exps, cal_A)
                 if USE_SURFACE_CLOSURE else None)
    C, _, _, _, G, geom = network

    # ---- Free-alpha diagnostic ----
    if RUN_FREE_ALPHA_DIAGNOSTIC:
        print("\nFREE-FORM ALPHA DIAGNOSTIC (lowest error any law could reach)")
        diagnose_free_alpha(exps, network, kappa)

    # ---- Stage C ----
    print("\nSTAGE C: effective-absorptivity fit")
    
    if HISTORY_MODEL not in ("NONE", "PARABOLIC_DOSE", "FIRST_ORDER_STATE",
                             "TEMP_DEPENDENT_DOSE", "ARRHENIUS_DOSE",
                             "EXP_TEMP_DOSE", "CONSTANT_DOSE"):
        raise ValueError("Unknown HISTORY_MODEL.")
    if TEMP_LAW not in ("ANCHORED_MONOTONE", "CENTERED_QUADRATIC"):
        raise ValueError("Unknown TEMP_LAW.")
    if ALPHA_SATURATION not in ("SMOOTH", "CLIP"):
        raise ValueError("ALPHA_SATURATION must be SMOOTH or CLIP.")
    if TEMP_RESPONSE_ORDER not in (1, 2):
        raise ValueError("TEMP_RESPONSE_ORDER must be 1 or 2.")
    temp_free = [0, 1, 3] if TEMP_RESPONSE_ORDER == 2 else [0, 1]
    if TEMP_RESPONSE_ORDER == 1:
        X0_OPT[3] = 0.0
    if HISTORY_MODEL == "NONE":
        if FIT_EA:
            raise ValueError("Set FIT_EA = False when HISTORY_MODEL = 'NONE'.")
        c1_free = list(temp_free)
        X0_OPT[2] = 0.0
        X0_OPT[6] = 0.0
    else:
        c1_free = temp_free + [2, 4]
        if HISTORY_MODEL in ("TEMP_DEPENDENT_DOSE", "CONSTANT_DOSE", "EXP_TEMP_DOSE"):
            c1_free = c1_free + [6]
        else:
            X0_OPT[6] = 0.0
        if HISTORY_MODEL == "EXP_TEMP_DOSE":
            c1_free = c1_free + [12]
        else:
            X0_OPT[12] = 0.0
        if HISTORY_MODEL in ("CONSTANT_DOSE", "EXP_TEMP_DOSE"):
            X0_OPT[5] = float(FIXED_EA_KJ_MOL)
            FIT_EA_LOCAL = False
        else:
            FIT_EA_LOCAL = FIT_EA
        # ---- Stretched-exponential exponent selection ----
        if HISTORY_EXPONENT_MODE == "FIXED":
            X0_OPT[7] = float(HISTORY_EXPONENT_FIXED)

        elif HISTORY_EXPONENT_MODE == "FIT":
            if HISTORY_MODEL not in ("PARABOLIC_DOSE", "TEMP_DEPENDENT_DOSE", "ARRHENIUS_DOSE", "EXP_TEMP_DOSE", "CONSTANT_DOSE"):
                raise ValueError(
                    "HISTORY_EXPONENT_MODE='FIT' requires a dose-based history model."
                )

            X0_OPT[7] = float(HISTORY_EXPONENT_INITIAL)

            # Fit p in both C1 (Ea fixed) and C2 (Ea free).
            c1_free = c1_free + [7]
            # c2_free = c2_free + [7]

        else:
            raise ValueError(
                "HISTORY_EXPONENT_MODE must be 'FIXED' or 'FIT'."
                )
    if ABSORPTIVITY_MODEL == "PHASE_BIMODAL":
        c1_free = c1_free + [8, 9]
        if FIT_PHASE_TRANSITION_SHAPE:
            c1_free = c1_free + [10, 11]
        else:
            X0_OPT[10] = PHASE_TRANSITION_INITIAL_K
            X0_OPT[11] = PHASE_TRANSITION_WIDTH_INITIAL_K
    elif ABSORPTIVITY_MODEL == "LEGACY":
        X0_OPT[8:12] = [0.0, 0.0, PHASE_TRANSITION_INITIAL_K,
                        PHASE_TRANSITION_WIDTH_INITIAL_K]
    else:
        raise ValueError("ABSORPTIVITY_MODEL must be LEGACY or PHASE_BIMODAL")
    c2_free = c1_free + [5]
    if HISTORY_MODEL in ("CONSTANT_DOSE", "EXP_TEMP_DOSE", "NONE"):
        FIT_EA_LOCAL = False
    else:
        FIT_EA_LOCAL = FIT_EA
    if not FIT_EA_LOCAL:
        X0_OPT[5] = float(FIXED_EA_KJ_MOL)
        c2_free = list(c1_free)
    print(f"C1: {len(c1_free)} free parameters, Ea fixed at its start value")
    x_c1, J_c1, rows_c1 = multistart(fit_exps, network, kappa, c1_free,
                                     X0_OPT, N_STARTS_C1, X0_OPT,
                                     label="C1 Ea fixed")
    pd.DataFrame(rows_c1).to_csv(OUTPUT_DIR / "multistart_C1.csv", index=False)
    print(f"C1 objective {J_c1:.5g} (~{rms_from_J(J_c1, fit_exps):.1f} K RMS)")
    report_bounds(x_c1, "C1")

    if RUN_SINGLE_PROFILE_FITS and len(fit_exps) > 1:
        print("\nSingle-profile fits (same structure as C1): does one law "
              "satisfy both?")
        for e in fit_exps:
            xs, Js, _ = multistart([e], network, kappa, c1_free,
                                   X0_OPT, N_STARTS_SINGLE, X0_OPT,
                                   label=f"C1 {e['name']} alone")
            print(f"{e['name']} alone: ~{rms_from_J(Js, [e]):.1f} K RMS")
            report_bounds(xs, f"  {e['name']}")

    if FIT_EA_LOCAL:
        print(f"\\nC2: optimize active parameters including Ea "
              f"(history={HISTORY_MODEL}, temperature order={TEMP_RESPONSE_ORDER})")
        x_best, J_best, rows = multistart(
            fit_exps, network, kappa, c2_free, x_c1, N_STARTS_C2, x_c1,
            label="joint", local_sigma=C2_LOCAL_SIGMA)
    else:
        print(f"\\nC2 skipped: Ea fixed at {FIXED_EA_KJ_MOL:.1f} kJ/mol.")
        x_best, J_best, rows = x_c1.copy(), J_c1, []
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "multistart.csv", index=False)
    pr = x_to_params(x_best)
    print(f"\nJoint objective {J_best:.5g} "
          f"(~{rms_from_J(J_best, fit_exps):.1f} K RMS); "
          f"C1 was {J_c1:.5g}")
    print("Best fit:", json.dumps(pr, indent=2))
    report_bounds(x_best, "joint")
    if REPORT_JACOBIAN_IDENTIFIABILITY:
        active = np.asarray(c1_free if not FIT_EA_LOCAL else c2_free, int)
        def _r_active(z):
            xx = x_best.copy(); xx[active] = z
            return residual_vector(xx, fit_exps, network, kappa)
        try:
            jac = least_squares(_r_active, x_best[active],
                                bounds=(LOWER_OPT[active], UPPER_OPT[active]),
                                max_nfev=2, loss="linear").jac
            sv = np.linalg.svd(jac, compute_uv=False)
            cond = float(sv[0] / max(sv[-1], 1e-15)) if len(sv) else float("inf")
            print(f"Jacobian singular values: {np.array2string(sv, precision=3)}")
            print(f"Jacobian condition estimate: {cond:.3e} "
                  "(large values indicate parameter non-identifiability)")
            (OUTPUT_DIR / "jacobian_identifiability.json").write_text(
                json.dumps({"active_parameters": [OPT_NAMES[i] for i in active],
                            "singular_values": sv.tolist(), "condition_estimate": cond}, indent=2),
                encoding="utf-8")
        except Exception as exc:
            print(f"Jacobian identifiability diagnostic skipped: {exc}")
    print("alpha(T) from the fitted law (no history):")
    for Tc in (25, 200, 400, 600, 800, 850, 875, 900, 925, 1000):
        print(f"  T={Tc:5d} C  alpha={absorptivity(Tc + 273.15, 0.0, x_best[0], x_best[1], x_best[2], x_best[3], x_best[6], x_best[7], x_best[8], x_best[9], x_best[10], x_best[11]):.3f}")
    
    per_exp = {}
    for e in exps:
        df = evaluate_experiment(x_best, e, network, kappa)
        df.to_csv(OUTPUT_DIR / f"{e['name']}_lumped_fit.csv", index=False)
        rmse = plot_lumped_fit(df, e, OUTPUT_DIR / f"{e['name']}_lumped_fit.png")
        fit = df["in_fit_window"].to_numpy()
        per_exp[e["name"]] = _metrics(df.measured_K[fit],
                                      df.predicted_pyrometer_apparent_K[fit])
        per_exp[e["name"]]["true_temperature_vs_pyrometer_data_not_like_for_like"] = _metrics(
            df.measured_K[fit], df.predicted_true_surface_K[fit])
        per_exp[e["name"]]["held_out"] = not e["use_in_fit"]
        for region, region_mask in (
            ("ramp", fit & (df.time_s.to_numpy() <= e["ramp_end_s"])),
            ("hold", fit & (df.time_s.to_numpy() > e["ramp_end_s"])),
        ):
            if np.any(region_mask):
                per_exp[e["name"]][region] = _metrics(
                    df.measured_K[region_mask],
                    df.predicted_pyrometer_apparent_K[region_mask])
        tag = "HELD-OUT " if not e["use_in_fit"] else ""
        rr = per_exp[e["name"]].get("ramp", {}).get("rmse_K", float("nan"))
        hr = per_exp[e["name"]].get("hold", {}).get("rmse_K", float("nan"))
        print(f"{tag}{e['name']}: in-window RMSE {rmse:.2f} K "
              f"(ramp {rr:.1f} / hold {hr:.1f}), "
              f"alpha {df.absorptivity.iloc[0]:.3f}->{df.absorptivity.iloc[-1]:.3f}, "
              f"dose_end {df.surface_history_state.iloc[-1]:.3g}")

    (OUTPUT_DIR / "joint_fitted_parameters.json").write_text(json.dumps({
        "parameters": pr, "joint_objective": J_best, "c1_objective": J_c1,
        "fitted_profiles": [e["name"] for e in fit_exps],
        "held_out_profiles": [e["name"] for e in held_out],
        "objective_weighting": {
            "profile_weights": PROFILE_WEIGHTS,
            "ramp_hold_weights_within_profile": {
                n: RAMP_HOLD_WEIGHTS[n] for n in PROFILE_WEIGHTS},
            "overall_region_weights": {
                name: {region: float(PROFILE_WEIGHTS[name]
                                     * RAMP_HOLD_WEIGHTS[name][region])
                       for region in ("ramp", "hold")}
                for name in PROFILE_WEIGHTS},
            "ramp_end_s": {e["name"]: e["ramp_end_s"] for e in exps},
            "temperature_residual_scale_K": TEMP_TOL_K,
        },
        "per_experiment_lumped_metrics": per_exp,
        "bounds": {n: [lo, hi] for n, lo, hi in zip(LAW_NAMES, LAW_LOWER,
                                                    LAW_UPPER)},
        "surface_kappa": kappa,
        "law_evaluated_at": "surface" if kappa is not None else "node1",
        "thermal_total_emissivity_constant": EMISSIVITY,
        "pyrometer_forward_model": {
            "enabled": bool(PYROMETER_FORWARD_MODEL),
            "wavelength_um": float(PYROMETER_WAVELENGTH_UM),
            "assumed_emissivity_setting": float(PYROMETER_ASSUMED_EMISSIVITY),
            "actual_emissivity_model": PYROMETER_ACTUAL_EMISSIVITY_MODEL,
            "actual_emissivity_constant": (float(PYROMETER_ACTUAL_EMISSIVITY_CONSTANT)
                if PYROMETER_ACTUAL_EMISSIVITY_MODEL == "CONSTANT" else None),
            "actual_emissivity_function": ("eps_ti_2um(T_K)"
                if PYROMETER_ACTUAL_EMISSIVITY_MODEL == "FUNCTION" else None),
            "emissivity_table": str(PYROMETER_EMISSIVITY_TABLE) if PYROMETER_EMISSIVITY_TABLE else None,
        },
        "network_corrections": corr_dict,
        "frozen_conductances_W_per_K": G.tolist(),
        "frozen_capacities_J_per_K": C.tolist(),
        "temp_dep_properties": bool(USE_TEMP_DEP_PROPERTIES),
        "T_ref_K_fixed": float(T_REF_K),
        "model": "selectable_lumped_surface_history",
        "absorptivity_model": ABSORPTIVITY_MODEL,
        "history_model": HISTORY_MODEL,
        "kinetic_law": {"ARRHENIUS_DOSE": "normalized Arrhenius cumulative dose",
                        "EXP_TEMP_DOSE": "empirical exponential-in-temperature cumulative dose",
                        "CONSTANT_DOSE": "temperature-independent cumulative dose",
                        "TEMP_DEPENDENT_DOSE": "legacy Arrhenius dose with temperature-dependent optical sensitivity",
                        "PARABOLIC_DOSE": "legacy Arrhenius cumulative dose",
                        "FIRST_ORDER_STATE": "Arrhenius first-order irreversible state",
                        "NONE": "no history"}.get(HISTORY_MODEL, HISTORY_MODEL),
        "kinetic_temp_slope": float(X0_OPT[12]) if len(X0_OPT) > 12 else 0.0,
        "temperature_response_order": TEMP_RESPONSE_ORDER,
        "alpha_saturation": ALPHA_SATURATION,
        "fit_Ea": FIT_EA_LOCAL,
        "fixed_Ea_kJ_mol": FIXED_EA_KJ_MOL if not FIT_EA_LOCAL else None,
        "fit_mode": FIT_MODE,
        "network_calibration_mode": NETWORK_CALIBRATION_MODE,
    }, indent=2), encoding="utf-8")

    if RUN_EA_PROFILE:
        ea_profile(fit_exps, network, kappa, x_best)

    # ---- Stage D ---- (all experiments, incl. held-out)
    if RUN_STAGE_D:
        summaries = {}
        for e in exps:
            try:
                summaries[e["name"]] = stage_d(e, x_best, network, kappa)
            except Exception as exc:
                traceback.print_exc()
                summaries[e["name"]] = {"error": str(exc)}
        (OUTPUT_DIR / "all_fem_validation_summaries.json").write_text(
            json.dumps(summaries, indent=2, default=str), encoding="utf-8")
    print(f"\nOutputs: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    if RUN_MODEL_SUITE:
        original_history_model = HISTORY_MODEL
        try:
            for model in MODEL_SUITE:
                print(f"\n{'=' * 72}\nRunning history model: {model}\n{'=' * 72}")
                HISTORY_MODEL = model
                main()
        finally:
            HISTORY_MODEL = original_history_model
    else:
        main()