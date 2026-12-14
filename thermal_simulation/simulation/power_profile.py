"""Power-history file parsing shared by the laser simulation workflows."""
from __future__ import annotations

import numpy as np
import pandas as pd


def read_power_profile_file(path):
    """Read either a controller export or a legacy time/percent table."""
    is_excel = str(path).lower().endswith((".xlsx", ".xls"))
    read_table = pd.read_excel if is_excel else pd.read_csv
    named_df = read_table(path)
    columns = {
        str(column).lstrip("\ufeff").strip().lower(): column
        for column in named_df.columns
    }
    time_column = next(
        (columns[name] for name in ("t_rel_s", "time_rel", "time_rel_s", "t_rel")
         if name in columns), None)
    command_column = columns.get("v_cmd")
    temperature_column = next(
        (columns[name] for name in ("t_used_c", "t_used") if name in columns), None)
    controller_format = time_column is not None or command_column is not None

    if controller_format:
        if time_column is None or command_column is None:
            raise ValueError(
                "Controller CSV must include t_rel_s (or time_rel) and V_cmd columns")
        times = pd.to_numeric(named_df[time_column], errors="coerce").to_numpy(dtype=float)
        power_percentages = (
            10.0 * pd.to_numeric(named_df[command_column], errors="coerce").to_numpy(dtype=float))
        if temperature_column is not None:
            experimental_temperatures = pd.to_numeric(
                named_df[temperature_column], errors="coerce").to_numpy(dtype=float)
        else:
            experimental_temperatures = None
    else:
        df = read_table(path, header=None)
        if df.shape[1] < 2:
            raise ValueError(
                "Power file must contain t_rel_s and V_cmd columns, or two columns: "
                "time and power percentage")
        times = pd.to_numeric(df.iloc[:, 0], errors="coerce").to_numpy(dtype=float)
        power_percentages = pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(dtype=float)
        experimental_temperatures = None

    if len(times) < 2:
        raise ValueError("Power file must contain at least two data rows")
    if not np.all(np.isfinite(times)) or not np.all(np.isfinite(power_percentages)):
        raise ValueError("Power profile time and power values must be numeric and finite")
    if np.any(power_percentages < 0) or np.any(power_percentages > 100):
        raise ValueError(
            "Power percentages must be between 0 and 100; controller files use 10 * V_cmd")

    order = np.argsort(times)
    times = times[order]
    power_percentages = power_percentages[order]
    if np.any(np.diff(times) <= 0):
        raise ValueError("Power profile times must be unique")

    experimental_profile = None
    if experimental_temperatures is not None:
        experimental_temperatures = experimental_temperatures[order]
        valid_temperatures = np.isfinite(experimental_temperatures)
        experimental_profile = {
            "times": times[valid_temperatures],
            "temperatures_c": experimental_temperatures[valid_temperatures],
        }

    return times, power_percentages, experimental_profile
