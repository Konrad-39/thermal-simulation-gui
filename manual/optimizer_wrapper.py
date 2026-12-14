from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ramp_optimizer import *
import numpy as np
import matplotlib.pyplot as plt

ti = MATERIALS["Ti (CP grade 2)"]

# Optional: use the same temperature-dependent k and cp as your laser_heating.py
ti = replace(
    ti,
    k=lambda T: 21.9 + 0.012 * (T - 298.0),
    cp=lambda T: 523.0 + 0.15 * (T - 298.0),
)

cfg = ProblemConfig(
    material=ti,
    target_temp=1000.0,                       # K
    height=0.0002, length=0.0508, width=0.0508,
    beam_radius=0.001,                      # 1.5 mm diameter circle
    analysis_radius=0.00075,
    through_limit=Limit(5.0, "pct_target"),  # or Limit(150.0, "abs_K")
    lateral_limit=Limit(5.0, "pct_target"),
    absorptivity=0.4,                         # or a function of surface T
    emissivity=0.35,
    h_conv=0.0,
    laser_max_power=300.0,
    safety_factor=1.0,                        # see note below
    ramp_bounds=(1.0, 100.0),                 # K/s
    verbose=True,                             # prints each ramp rate as it is scanned
)

result = optimize_profile(cfg)
print_report(result)
plot_report(result, "ti_report.png")

print("PID inputs -> ramp:", result.best.ramp_rate, "K/s, hold:", result.best.hold_time, "s")
