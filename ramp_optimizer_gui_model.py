"""Compatibility exports for the GUI's ramp optimizer adapter.

The optimizer implementation lives in ``ramp_optimizer.py`` so the GUI and
standalone entry point use the same model and numerical fixes.
"""
from ramp_optimizer import (
    MATERIALS,
    Evaluation,
    Grid,
    Limit,
    Material,
    OptimizationResult,
    ProblemConfig,
    ThermalHistory,
    analytic_power_checks,
    evaluate,
    optimize_profile,
    plot_report,
    print_report,
    simulate_thermal,
    stress_history,
    verify_with_fenics,
)

__all__ = [
    "MATERIALS", "Evaluation", "Grid", "Limit", "Material",
    "OptimizationResult", "ProblemConfig", "ThermalHistory",
    "analytic_power_checks", "evaluate", "optimize_profile", "plot_report",
    "print_report", "simulate_thermal", "stress_history", "verify_with_fenics",
]
