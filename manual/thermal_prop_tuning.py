"""
======================================================================
TEMPERATURE-DEPENDENT THERMAL PROPERTY SOLVER
======================================================================

Fits temperature-dependent:

    alpha(T) = laser absorptivity
    k(T)     = thermal conductivity
    cp(T)    = specific heat capacity

from experimental:

    Power(t)
    Temperature(t)

The thermal model is:

    rho*cp(T)*dT/dt = d/dx [ k(T) dT/dx ]

with laser heating at the front surface:

    q_laser(t) = alpha(T_surface) * P(t) / A_laser

Each property is fitted independently.

IMPORTANT
---------
When fitting alpha(T):

    alpha(T) -> fitted
    k(T)     -> reference/known
    cp(T)    -> reference/known

When fitting k(T):

    alpha(T) -> reference/known
    k(T)     -> fitted
    cp(T)    -> reference/known

When fitting cp(T):

    alpha(T) -> reference/known
    k(T)     -> reference/known
    cp(T)     -> fitted

All user inputs are at the top of the script.

======================================================================
"""

# ====================================================================
#                         USER INPUTS
# ====================================================================

# --------------------------------------------------------------------
# 1. EXPERIMENT FILES
# --------------------------------------------------------------------

POWER_FILE = "/home/kmuly/Thermal-sim-github/thermal-simulation-gui/thermal_simulation/example_in/1mmTi_600_30-30_e0.35_processed.csv"

TEMPERATURE_FILE = "/mnt/c/Users/kmuly/OneDrive - Johns Hopkins/HELP/High Temp Paper stuff/HL_data_Model_cal/1mmTi_600_30-30_e0.35.csv"
# --------------------------------------------------------------------
# 2. CSV FORMAT
# --------------------------------------------------------------------
#
# Set these to True if your CSV has a header row.
#
# Example WITH header:
#
# Time,Power
# 0.0,10.2
# 0.1,10.5
#
# Example WITHOUT header:
#
# 0.0,10.2
# 0.1,10.5

POWER_HAS_HEADER = False
TEMPERATURE_HAS_HEADER = False


# --------------------------------------------------------------------
# 3. COLUMN NUMBERS
# --------------------------------------------------------------------
#
# Python uses zero-based column numbering:
#
#     0 = first column
#     1 = second column
#     2 = third column
#
# Example:
#
# time | power
#  0   | 100
#  1   | 110
#
# POWER_TIME_COLUMN = 0
# POWER_COLUMN      = 1

POWER_TIME_COLUMN = 0
POWER_COLUMN = 1

TEMPERATURE_TIME_COLUMN = 0
TEMPERATURE_COLUMN = 1


# --------------------------------------------------------------------
# 4. TIME UNITS
# --------------------------------------------------------------------
#
# Allowed:
#
#     "s"
#     "ms"
#     "us"
#     "ns"

POWER_TIME_UNIT = "s"
TEMPERATURE_TIME_UNIT = "s"


# --------------------------------------------------------------------
# 5. POWER UNITS
# --------------------------------------------------------------------
#
# The thermal solver uses Watts.
#
# If your power is already in W:
#
#     POWER_SCALE = 1.0
#
# If your power is in mW:
#
#     POWER_SCALE = 1e-3
#
# If your power is in kW:
#
#     POWER_SCALE = 1e3

POWER_SCALE = 1.0


# --------------------------------------------------------------------
# 6. TEMPERATURE UNITS
# --------------------------------------------------------------------
#
# Allowed:
#
#     "K"
#     "C"

TEMPERATURE_UNIT = "C"


# --------------------------------------------------------------------
# 7. SAMPLE PROPERTIES
# --------------------------------------------------------------------

# Density [kg/m^3]
DENSITY = 3200.0

# Sample thickness [m]
THICKNESS = 1.0e-3

# Laser spot area [m^2]
LASER_AREA = 1.0e-6


# --------------------------------------------------------------------
# 8. ENVIRONMENT
# --------------------------------------------------------------------

# Ambient temperature [K]
AMBIENT_TEMPERATURE = 293.15

# Convection coefficient [W/m^2/K]
H_CONVECTION = 10.0

# Surface emissivity for radiation
SURFACE_EMISSIVITY = 0.8

# Stefan-Boltzmann constant
SIGMA = 5.670374419e-8


# --------------------------------------------------------------------
# 9. WHICH PROPERTY SHOULD BE FIT?
# --------------------------------------------------------------------
#
# Options:
#
#     "alpha"
#     "k"
#     "cp"
#     "all"
#
# "all" fits the three properties independently using the
# reference functions defined below.

PROPERTY_TO_FIT = "all"


# --------------------------------------------------------------------
# 10. FIT TEMPERATURE RANGE
# --------------------------------------------------------------------
#
# Kelvin.

FIT_TEMPERATURE_MIN = 300.0
FIT_TEMPERATURE_MAX = 2500.0


# --------------------------------------------------------------------
# 11. PHYSICAL BOUNDS
# --------------------------------------------------------------------

# Absorptivity must remain between 0 and 1.
ALPHA_MIN = 0.001
ALPHA_MAX = 0.999


# Thermal conductivity [W/m/K]
K_MIN = 0.1
K_MAX = 500.0


# Specific heat [J/kg/K]
CP_MIN = 100.0
CP_MAX = 5000.0


# --------------------------------------------------------------------
# 12. INITIAL GUESSES
# --------------------------------------------------------------------

INITIAL_ALPHA = 0.70

INITIAL_K = 20.0

INITIAL_CP = 750.0


# --------------------------------------------------------------------
# 13. NUMBER OF PARAMETERS IN FUNCTION
# --------------------------------------------------------------------
#
# The fitted property is represented as a smooth bounded function.
#
# 3 -> relatively simple temperature dependence
# 4 -> moderate
# 5 -> flexible
# 6+ -> more flexible but easier to overfit
#
# Five is a reasonable starting point.

N_FUNCTION_PARAMETERS = 5


# --------------------------------------------------------------------
# 14. NUMERICAL MODEL
# --------------------------------------------------------------------

# Number of nodes through sample thickness.
N_NODES = 30

# Maximum optimizer iterations.
MAX_OPTIMIZER_ITERATIONS = 300

# Maximum internal timestep [s].
#
# Reduce this if you have very fast heating.
MAX_TIME_STEP = 1.0e-5

# Save all solver output relative to this script instead of the shell's
# current working directory.
OUTPUT_DIRECTORY = "thermal_property_results"

# Set False on a headless Linux machine. Figures are always saved.
SHOW_PLOTS = False


# --------------------------------------------------------------------
# 15. OPTIMIZATION SETTINGS
# --------------------------------------------------------------------

# Relative/absolute tolerances.
OPT_X_TOL = 1e-6
OPT_F_TOL = 1e-6
OPT_G_TOL = 1e-6


# --------------------------------------------------------------------
# 16. REFERENCE PROPERTY FUNCTIONS
# --------------------------------------------------------------------
#
# These functions are used when a DIFFERENT property is being fit.
#
# Temperature T is always in Kelvin.
#
# Replace these with your known/literature/independently measured
# temperature-dependent properties.
#
# You can make these as complicated as you want.


def reference_alpha(T):
    """
    Known/reference absorptivity.

    Used when fitting k(T) or cp(T).
    """

    T = np.asarray(T, dtype=float)
    return np.full_like(T, 0.70, dtype=float)


def reference_k(T):
    """
    Known/reference thermal conductivity [W/m/K].

    Used when fitting alpha(T) or cp(T).
    """

    T = np.asarray(T, dtype=float)
    return np.full_like(T, 20.0, dtype=float)


def reference_cp(T):
    """
    Known/reference specific heat [J/kg/K].

    Used when fitting alpha(T) or k(T).
    """

    T = np.asarray(T, dtype=float)
    return np.full_like(T, 750.0, dtype=float)


# ====================================================================
#                         END USER INPUTS
# ====================================================================


# ====================================================================
# IMPORTS
# ====================================================================

from pathlib import Path
import sys
import os

import numpy as np
import pandas as pd

# Use a non-interactive backend when DISPLAY is unavailable.
import matplotlib
if not SHOW_PLOTS and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.optimize import least_squares
from scipy.interpolate import interp1d


# --------------------------------------------------------------------
# Linux/WSL runtime setup
# --------------------------------------------------------------------
try:
    SCRIPT_DIRECTORY = Path(__file__).resolve().parent
except NameError:
    # Running interactively in the VS Code Python REPL
    SCRIPT_DIRECTORY = Path.cwd()

OUTPUT_DIRECTORY_PATH = SCRIPT_DIRECTORY / OUTPUT_DIRECTORY
OUTPUT_DIRECTORY_PATH.mkdir(parents=True, exist_ok=True)
def resolve_input_path(path_string):
    """Resolve an input path in Linux/WSL and provide a useful error."""
    path = Path(path_string).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            "Input file not found:\n"
            f"  {path}\n\n"
            "This Linux version expects Linux/WSL paths.\n"
            "For a Windows C: drive use /mnt/c/... ."
        )
    return path


# ====================================================================
# DATA LOADING
# ====================================================================

def convert_time_to_seconds(time, unit):
    """Convert time to seconds."""

    unit = unit.lower()

    if unit == "s":
        return np.asarray(time, dtype=float)

    if unit == "ms":
        return np.asarray(time, dtype=float) * 1e-3

    if unit == "us":
        return np.asarray(time, dtype=float) * 1e-6

    if unit == "ns":
        return np.asarray(time, dtype=float) * 1e-9

    raise ValueError(
        f"Unknown time unit: {unit}"
    )


def convert_temperature_to_kelvin(T, unit):
    """Convert temperature to Kelvin."""

    unit = unit.upper()

    T = np.asarray(T, dtype=float)

    if unit == "K":
        return T

    if unit == "C":
        return T + 273.15

    raise ValueError(
        f"Unknown temperature unit: {unit}"
    )


def load_csv_columns(
    filename,
    has_header,
    time_column,
    value_column
):
    """
    Load a two-column time/value dataset from CSV.

    Works with or without a header.
    """

    if has_header:
        data = pd.read_csv(filename)
    else:
        data = pd.read_csv(
            filename,
            header=None
        )

    if data.shape[1] <= max(
        time_column,
        value_column
    ):
        raise ValueError(
            f"{filename} does not contain enough columns."
        )

    time = pd.to_numeric(
        data.iloc[:, time_column],
        errors="coerce"
    )

    value = pd.to_numeric(
        data.iloc[:, value_column],
        errors="coerce"
    )

    # Remove invalid rows
    valid = (
        np.isfinite(time)
        &
        np.isfinite(value)
    )

    time = time[valid].to_numpy()
    value = value[valid].to_numpy()

    # Sort by time
    order = np.argsort(time)

    time = time[order]
    value = value[order]

    # Remove duplicate timestamps
    time, unique_indices = np.unique(
        time,
        return_index=True
    )

    value = value[unique_indices]

    return time, value


def load_experiment():

    power_path = resolve_input_path(POWER_FILE)
    temperature_path = resolve_input_path(TEMPERATURE_FILE)

    print()
    print("Loading power data...")
    print(f"  {power_path}")
    
    power_time, power = load_csv_columns(
        power_path,
        POWER_HAS_HEADER,
        POWER_TIME_COLUMN,
        POWER_COLUMN
    )

    print()
    print("Loading temperature data...")
    print(f"  {temperature_path}")

    temperature_time, temperature = load_csv_columns(
        temperature_path,
        TEMPERATURE_HAS_HEADER,
        TEMPERATURE_TIME_COLUMN,
        TEMPERATURE_COLUMN
    )

    # Convert units
    power_time = convert_time_to_seconds(
        power_time,
        POWER_TIME_UNIT
    )

    temperature_time = convert_time_to_seconds(
        temperature_time,
        TEMPERATURE_TIME_UNIT
    )

    temperature = convert_temperature_to_kelvin(
        temperature,
        TEMPERATURE_UNIT
    )

    # Convert power to Watts
    power = power * POWER_SCALE

    return (
        power_time,
        power,
        temperature_time,
        temperature
    )


# ====================================================================
# BOUNDED FUNCTION
# ====================================================================

def sigmoid(x):
    """
    Numerically stable sigmoid.
    """

    x = np.clip(
        x,
        -50.0,
        50.0
    )

    return 1.0 / (
        1.0 + np.exp(-x)
    )


def bounded_function(
    T,
    parameters,
    lower,
    upper
):
    """
    Smooth temperature-dependent function that is guaranteed
    to remain between lower and upper.

    The function is:

        property(T) =
            lower
            +
            (upper-lower)*sigmoid(f(T))

    where f(T) is a polynomial-like basis expansion.
    """

    T = np.asarray(T)

    # Normalize temperature to approximately [-1, 1].
    x = (
        2.0
        *
        (
            T - FIT_TEMPERATURE_MIN
        )
        /
        (
            FIT_TEMPERATURE_MAX
            -
            FIT_TEMPERATURE_MIN
        )
        -
        1.0
    )

    # Build basis.
    basis = [
        np.ones_like(x),
        x,
        x**2,
        x**3,
        x**4
    ]

    # Add/remove basis terms according to user setting.
    basis = basis[:N_FUNCTION_PARAMETERS]

    raw = np.zeros_like(x)

    for parameter, basis_function in zip(
        parameters,
        basis
    ):
        raw += (
            parameter
            *
            basis_function
        )

    return (
        lower
        +
        (
            upper - lower
        )
        *
        sigmoid(raw)
    )


def alpha_function(T, parameters):

    return bounded_function(
        T,
        parameters,
        ALPHA_MIN,
        ALPHA_MAX
    )


def k_function(T, parameters):

    return bounded_function(
        T,
        parameters,
        K_MIN,
        K_MAX
    )


def cp_function(T, parameters):

    return bounded_function(
        T,
        parameters,
        CP_MIN,
        CP_MAX
    )


# ====================================================================
# INITIAL PARAMETER GENERATION
# ====================================================================

def inverse_sigmoid(y):

    y = np.clip(
        y,
        1e-6,
        1.0 - 1e-6
    )

    return np.log(
        y / (1.0 - y)
    )


def create_initial_parameters(
    initial_value,
    lower,
    upper
):
    """
    Creates a constant initial function.
    """

    normalized = (
        initial_value - lower
    ) / (
        upper - lower
    )

    first_parameter = inverse_sigmoid(
        normalized
    )

    parameters = np.zeros(
        N_FUNCTION_PARAMETERS
    )

    parameters[0] = first_parameter

    return parameters


# ====================================================================
# PROPERTY SELECTION
# ====================================================================

def get_properties(
    T,
    fitted_property,
    parameters
):
    """
    Returns alpha(T), k(T), and cp(T).
    """

    if fitted_property == "alpha":

        alpha = alpha_function(
            T,
            parameters
        )

        k = np.asarray(
            reference_k(T)
        )

        cp = np.asarray(
            reference_cp(T)
        )

    elif fitted_property == "k":

        alpha = np.asarray(
            reference_alpha(T)
        )

        k = k_function(
            T,
            parameters
        )

        cp = np.asarray(
            reference_cp(T)
        )

    elif fitted_property == "cp":

        alpha = np.asarray(
            reference_alpha(T)
        )

        k = np.asarray(
            reference_k(T)
        )

        cp = cp_function(
            T,
            parameters
        )

    else:

        raise ValueError(
            f"Unknown property: {fitted_property}"
        )

    return alpha, k, cp


# ====================================================================
# POWER INTERPOLATION
# ====================================================================

def create_power_interpolator(
    power_time,
    power
):

    return interp1d(
        power_time,
        power,
        kind="linear",
        bounds_error=False,
        fill_value=(
            0.0,
            0.0
        )
    )


# ====================================================================
# THERMAL MODEL
# ====================================================================

def solve_temperature(
    measurement_times,
    power_time,
    power,
    fitted_property,
    parameters
):
    """
    Solve the transient 1-D heat conduction problem.

    Returns the modeled front-surface temperature.
    """

    # Spatial discretization
    dx = (
        THICKNESS
        /
        (N_NODES - 1)
    )

    # Initial temperature field
    T = np.full(
        N_NODES,
        AMBIENT_TEMPERATURE,
        dtype=float
    )

    # Power interpolation
    power_function = create_power_interpolator(
        power_time,
        power
    )

    predicted_temperature = []

    current_time = measurement_times[0]

    # Initialize at ambient
    T[:] = AMBIENT_TEMPERATURE

    # Handle each measurement time
    for target_time in measurement_times:

        total_dt = (
            target_time
            -
            current_time
        )

        if total_dt < 0:

            raise ValueError(
                "Temperature time data must be increasing."
            )

        # Number of internal timesteps
        n_steps = max(
            1,
            int(
                np.ceil(
                    total_dt
                    /
                    MAX_TIME_STEP
                )
            )
        )

        dt = total_dt / n_steps

        for _ in range(n_steps):

            T_old = T.copy()

            # --------------------------------------------------------
            # Temperature-dependent properties
            # --------------------------------------------------------

            alpha, k, cp = get_properties(
                T_old,
                fitted_property,
                parameters
            )

            # --------------------------------------------------------
            # Interior nodes
            # --------------------------------------------------------

            T_new = T_old.copy()

            for i in range(
                1,
                N_NODES - 1
            ):

                k_left = (
                    k[i-1] + k[i]
                ) / 2.0

                k_right = (
                    k[i] + k[i+1]
                ) / 2.0

                conductive_term = (
                    k_right
                    *
                    (
                        T_old[i+1]
                        -
                        T_old[i]
                    )
                    -
                    k_left
                    *
                    (
                        T_old[i]
                        -
                        T_old[i-1]
                    )
                ) / dx**2

                T_new[i] = (
                    T_old[i]
                    +
                    dt
                    *
                    conductive_term
                    /
                    (
                        DENSITY
                        *
                        cp[i]
                    )
                )

            # --------------------------------------------------------
            # Laser surface
            # --------------------------------------------------------

            laser_power = float(
                power_function(
                    target_time
                )
            )

            # Absorbed laser power
            absorbed_power = (
                alpha[0]
                *
                laser_power
            )

            # Absorbed heat flux
            q_laser = (
                absorbed_power
                /
                LASER_AREA
            )

            # Heat conducted into sample
            conductive_flux = (
                k[0]
                *
                (
                    T_old[1]
                    -
                    T_old[0]
                )
                /
                dx
            )

            # Surface energy balance
            surface_rate = (
                q_laser
                +
                conductive_flux
            ) / (
                DENSITY
                *
                cp[0]
                *
                dx
                /
                2.0
            )

            T_new[0] = (
                T_old[0]
                +
                dt
                *
                surface_rate
            )

            # --------------------------------------------------------
            # Back surface
            # --------------------------------------------------------

            conductive_flux_back = (
                k[-1]
                *
                (
                    T_old[-2]
                    -
                    T_old[-1]
                )
                /
                dx
            )

            convection_loss = (
                H_CONVECTION
                *
                (
                    T_old[-1]
                    -
                    AMBIENT_TEMPERATURE
                )
            )

            radiation_loss = (
                SURFACE_EMISSIVITY
                *
                SIGMA
                *
                (
                    T_old[-1]**4
                    -
                    AMBIENT_TEMPERATURE**4
                )
            )

            back_rate = (
                conductive_flux_back
                -
                convection_loss
                -
                radiation_loss
            ) / (
                DENSITY
                *
                cp[-1]
                *
                dx
                /
                2.0
            )

            T_new[-1] = (
                T_old[-1]
                +
                dt
                *
                back_rate
            )

            # Update temperature
            T = T_new

        current_time = target_time

        # Surface temperature
        predicted_temperature.append(
            T[0]
        )

    return np.asarray(
        predicted_temperature
    )


# ====================================================================
# OPTIMIZER RESIDUAL
# ====================================================================

def calculate_residuals(
    parameters,
    fitted_property,
    power_time,
    power,
    temperature_time,
    measured_temperature
):
    """
    Calculate normalized model-experiment residuals.
    """

    modeled_temperature = solve_temperature(
        temperature_time,
        power_time,
        power,
        fitted_property,
        parameters
    )

    residual = (
        modeled_temperature
        -
        measured_temperature
    )

    scale = max(
        np.std(measured_temperature),
        1.0
    )

    return residual / scale


# ====================================================================
# FIT PROPERTY
# ====================================================================

def fit_property(
    fitted_property,
    power_time,
    power,
    temperature_time,
    measured_temperature
):
    """
    Fit one property.
    """

    # Initial guess
    if fitted_property == "alpha":

        initial_parameters = (
            create_initial_parameters(
                INITIAL_ALPHA,
                ALPHA_MIN,
                ALPHA_MAX
            )
        )

    elif fitted_property == "k":

        initial_parameters = (
            create_initial_parameters(
                INITIAL_K,
                K_MIN,
                K_MAX
            )
        )

    elif fitted_property == "cp":

        initial_parameters = (
            create_initial_parameters(
                INITIAL_CP,
                CP_MIN,
                CP_MAX
            )
        )

    else:

        raise ValueError(
            "Property must be alpha, k, or cp."
        )

    print()
    print("=" * 70)
    print(
        f"FITTING {fitted_property.upper()}(T)"
    )
    print("=" * 70)

    result = least_squares(
        calculate_residuals,
        initial_parameters,
        args=(
            fitted_property,
            power_time,
            power,
            temperature_time,
            measured_temperature
        ),
        max_nfev=MAX_OPTIMIZER_ITERATIONS,
        xtol=OPT_X_TOL,
        ftol=OPT_F_TOL,
        gtol=OPT_G_TOL,
        verbose=1
    )

    print()
    print(
        f"{fitted_property}(T) fit complete."
    )

    print(
        f"Optimization cost: {result.cost:.6e}"
    )

    print(
        f"Optimizer status: {result.status}"
    )

    return result


# ====================================================================
# SAVE PROPERTY
# ====================================================================

def save_property(
    property_name,
    parameters
):
    """
    Save fitted function to CSV.
    """

    temperatures = np.linspace(
        FIT_TEMPERATURE_MIN,
        FIT_TEMPERATURE_MAX,
        500
    )

    if property_name == "alpha":

        values = alpha_function(
            temperatures,
            parameters
        )

        filename = OUTPUT_DIRECTORY_PATH / "fitted_absorptivity.csv"

    elif property_name == "k":

        values = k_function(
            temperatures,
            parameters
        )

        filename = OUTPUT_DIRECTORY_PATH / "fitted_thermal_conductivity.csv"

    elif property_name == "cp":

        values = cp_function(
            temperatures,
            parameters
        )

        filename = OUTPUT_DIRECTORY_PATH / "fitted_heat_capacity.csv"

    else:

        raise ValueError(
            "Unknown property."
        )

    output = pd.DataFrame({
        "Temperature_K": temperatures,
        property_name: values
    })

    output.to_csv(
        filename,
        index=False
    )

    print()
    print(
        f"Saved: {filename}"
    )

    return temperatures, values


# ====================================================================
# SAVE PARAMETERS
# ====================================================================

def save_parameters(
    property_name,
    parameters
):
    """
    Save the actual fitted function parameters.
    """

    filename = OUTPUT_DIRECTORY_PATH / (
        f"{property_name}_function_parameters.csv"
    )

    output = pd.DataFrame({
        "Parameter": [
            f"a{i}"
            for i in range(
                len(parameters)
            )
        ],
        "Value": parameters
    })

    output.to_csv(
        filename,
        index=False
    )

    print(
        f"Saved function parameters: {filename}"
    )


# ====================================================================
# PLOT PROPERTY
# ====================================================================

def plot_property(
    property_name,
    temperatures,
    values
):

    plt.figure(
        figsize=(7, 5)
    )

    plt.plot(
        temperatures,
        values,
        linewidth=2
    )

    plt.xlabel(
        "Temperature [K]"
    )

    if property_name == "alpha":

        plt.ylabel(
            "Absorptivity, α"
        )

        plt.ylim(
            0,
            1
        )

    elif property_name == "k":

        plt.ylabel(
            "Thermal conductivity, k [W/m/K]"
        )

    elif property_name == "cp":

        plt.ylabel(
            "Specific heat, cp [J/kg/K]"
        )

    plt.title(
        f"Fitted {property_name}(T)"
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    output_path = OUTPUT_DIRECTORY_PATH / f"fitted_{property_name}.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


# ====================================================================
# PLOT TEMPERATURE FIT
# ====================================================================

def plot_temperature_fit(
    temperature_time,
    measured_temperature,
    modeled_temperature
):

    plt.figure(
        figsize=(8, 5)
    )

    plt.plot(
        temperature_time,
        measured_temperature,
        label="Experiment",
        linewidth=2
    )

    plt.plot(
        temperature_time,
        modeled_temperature,
        "--",
        label="Model",
        linewidth=2
    )

    plt.xlabel(
        "Time [s]"
    )

    plt.ylabel(
        "Temperature [K]"
    )

    plt.title(
        "Experimental vs. modeled temperature"
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    output_path = OUTPUT_DIRECTORY_PATH / "temperature_fit.png"
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"Saved: {output_path}")

    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


# ====================================================================
# CALCULATE FIT QUALITY
# ====================================================================

def calculate_fit_quality(
    measured,
    modeled
):

    residual = (
        measured
        -
        modeled
    )

    rmse = np.sqrt(
        np.mean(
            residual**2
        )
    )

    ss_res = np.sum(
        residual**2
    )

    ss_tot = np.sum(
        (
            measured
            -
            np.mean(measured)
        )**2
    )

    if ss_tot > 0:

        r_squared = (
            1.0
            -
            ss_res / ss_tot
        )

    else:

        r_squared = np.nan

    return rmse, r_squared


# ====================================================================
# FIT ONE PROPERTY
# ====================================================================

def run_single_fit(
    property_name,
    power_time,
    power,
    temperature_time,
    temperature
):

    result = fit_property(
        property_name,
        power_time,
        power,
        temperature_time,
        temperature
    )

    parameters = result.x

    # Save function
    fitted_temperatures, fitted_values = (
        save_property(
            property_name,
            parameters
        )
    )

    # Save raw optimizer parameters
    save_parameters(
        property_name,
        parameters
    )

    # Calculate final modeled temperature
    modeled_temperature = solve_temperature(
        temperature_time,
        power_time,
        power,
        property_name,
        parameters
    )

    # Fit quality
    rmse, r_squared = (
        calculate_fit_quality(
            temperature,
            modeled_temperature
        )
    )

    print()
    print("-" * 70)
    print(
        f"{property_name.upper()} FIT QUALITY"
    )
    print("-" * 70)

    print(
        f"RMSE:      {rmse:.4f} K"
    )

    print(
        f"R²:        {r_squared:.6f}"
    )

    # Save model comparison
    comparison = pd.DataFrame({
        "Time_s": temperature_time,
        "Experimental_Temperature_K":
            temperature,
        "Modeled_Temperature_K":
            modeled_temperature,
        "Residual_K":
            temperature - modeled_temperature
    })

    comparison_filename = OUTPUT_DIRECTORY_PATH / (
        f"{property_name}_temperature_fit.csv"
    )

    comparison.to_csv(
        comparison_filename,
        index=False
    )

    print(
        f"Saved: {comparison_filename}"
    )

    # Plot
    plot_property(
        property_name,
        fitted_temperatures,
        fitted_values
    )

    plot_temperature_fit(
        temperature_time,
        temperature,
        modeled_temperature
    )

    return result


# ====================================================================
# MAIN
# ====================================================================

def main():

    print()
    print("=" * 70)
    print("TEMPERATURE-DEPENDENT THERMAL PROPERTY SOLVER")
    print("=" * 70)
    print(f"Python:   {sys.executable}")
    print(f"Platform: {sys.platform}")
    print(f"Output:   {OUTPUT_DIRECTORY_PATH}")

    # ---------------------------------------------------------------
    # Load data
    # ---------------------------------------------------------------

    (
        power_time,
        power,
        temperature_time,
        temperature
    ) = load_experiment()

    # ---------------------------------------------------------------
    # Print data summary
    # ---------------------------------------------------------------

    print()
    print("-" * 70)
    print("EXPERIMENT SUMMARY")
    print("-" * 70)

    print(
        f"Power points:       {len(power)}"
    )

    print(
        f"Temperature points: {len(temperature)}"
    )

    print(
        f"Power range:        "
        f"{power.min():.4g} - "
        f"{power.max():.4g} W"
    )

    print(
        f"Temperature range:  "
        f"{temperature.min():.2f} - "
        f"{temperature.max():.2f} K"
    )

    print(
        f"Experiment duration:"
        f" {temperature_time[-1] - temperature_time[0]:.6g} s"
    )

    # ---------------------------------------------------------------
    # Fit requested property
    # ---------------------------------------------------------------

    if PROPERTY_TO_FIT in [
        "alpha",
        "k",
        "cp"
    ]:

        run_single_fit(
            PROPERTY_TO_FIT,
            power_time,
            power,
            temperature_time,
            temperature
        )

    # ---------------------------------------------------------------
    # Fit all properties independently
    # ---------------------------------------------------------------

    elif PROPERTY_TO_FIT == "all":

        print()
        print("=" * 70)
        print("FITTING ALL THREE PROPERTIES INDEPENDENTLY")
        print("=" * 70)

        # -----------------------------------------------------------
        # Absorptivity
        # -----------------------------------------------------------

        run_single_fit(
            "alpha",
            power_time,
            power,
            temperature_time,
            temperature
        )

        # -----------------------------------------------------------
        # Thermal conductivity
        # -----------------------------------------------------------

        run_single_fit(
            "k",
            power_time,
            power,
            temperature_time,
            temperature
        )

        # -----------------------------------------------------------
        # Heat capacity
        # -----------------------------------------------------------

        run_single_fit(
            "cp",
            power_time,
            power,
            temperature_time,
            temperature
        )

    else:

        raise ValueError(
            "PROPERTY_TO_FIT must be "
            "'alpha', 'k', 'cp', or 'all'."
        )

    print()
    print("=" * 70)
    print("DONE")
    print("=" * 70)


# ====================================================================
# START PROGRAM
# ====================================================================

if __name__ == "__main__":
    main()
