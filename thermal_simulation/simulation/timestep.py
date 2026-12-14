# timestep.py
"""
Adaptive time stepping and solver configuration for thermal simulations.

This version:
- uses solver profiles from base.py
- keeps dt_param synchronized with FEniCS Constant
- limits timestep growth
- optionally caps timestep based on mesh diffusion length
- provides a post-AMR timestep clamp
"""

import numpy as np
import dolfin as df

from .base import SimulationBase

class PhysicalAdaptiveStepper:
    def __init__(self, params):
        self.params = params
        self.current_dt = params.get("dt_initial", 1e-3)
        self.dt_min = params.get("dt_min", 1e-6)
        self.dt_max = params.get("dt_max", 1e-1)
        self.max_growth = params.get("max_dt_growth", 1.25)
        self.max_shrink = params.get("max_dt_shrink", 0.5)

    def update_dt(self, current_max_temp, prev_max_temp, current_power=None, prev_power=None):
        dT = abs(current_max_temp - prev_max_temp)

        target_dT = self.params.get("target_dT_per_step", 2.0)
        large_dT = self.params.get("large_dT_per_step", 10.0)
        small_dT = self.params.get("small_dT_per_step", 0.5)

        dt = self.current_dt

        # Temperature-change control
        if dT > large_dT:
            shrink = max(0.3, target_dT / max(dT, 1e-12))
            dt *= shrink
        elif dT < small_dT:
            dt *= self.max_growth

        # Optional power-change control
        if current_power is not None and prev_power is not None:
            dP = abs(current_power - prev_power)
            power_threshold = self.params.get("power_change_threshold", 0.05)
            if dP > power_threshold:
                dt *= 0.8

        # Clamp
        dt = max(self.dt_min, min(dt, self.dt_max))
        self.current_dt = dt
        return dt


class TimeSteppingSolver:
    def __init__(self, parameters, function_space=None, mesh_handler=None):
        self.parameters = parameters
        self.V = function_space
        self.mesh_handler = mesh_handler

        self.solver_profile = self.parameters.get("solver_profile", "balanced")
        self.solver_params = SimulationBase.get_solver_params_by_profile(
            self.solver_profile
        )

        self.dt_param = None
        self.current_dt = float(self.parameters.get("dt", 1e-3))
        self.parameters["current_dt"] = self.current_dt

    # ------------------------------------------------------------
    # Solver handling
    # ------------------------------------------------------------

    def get_time_stepping_info(self):
        """Return current timestep settings used by the simulation."""
        return {
            "total_time": self.parameters.get("total_time", 10.0),
            "dt": self.parameters.get("dt", 1e-3),
            "current_dt": self.current_dt,
            "dt_min": self.parameters.get("dt_min", 1e-8),
            "dt_max": self.parameters.get("dt_max", self.parameters.get("dt", 1e-3)),
            "output_interval": self.parameters.get("output_interval", 10),
            "output_time_interval": self.parameters.get("output_time_interval", 0.5),
            "time_scale_factor": self.parameters.get("time_scale_factor", 1.0),
            "solver_profile": self.solver_profile,
            "limit_dt_by_diffusion": self.parameters.get("limit_dt_by_diffusion", True),
            "implicit_dt_diffusion_factor": self.parameters.get(
                "implicit_dt_diffusion_factor", 10.0
            ),
        }

    def set_solver_profile(self, profile):
        """Update solver profile and reload solver parameters from base.py."""
        self.solver_profile = profile
        self.solver_params = SimulationBase.get_solver_params_by_profile(profile)

    def set_dt_param(self, dt_param):
        """Attach a FEniCS Constant for dt updates."""
        self.dt_param = dt_param
        self.dt_param.assign(float(self.current_dt))

    def update_dt(self, new_dt):
        """
        Update current dt and FEniCS Constant if available.

        Do not overwrite parameters['dt']; that is treated as the base timestep.
        Store adaptive timestep in parameters['current_dt'].
        """
        new_dt = float(new_dt)

        self.current_dt = new_dt
        self.parameters["current_dt"] = new_dt

        if self.dt_param is not None:
            self.dt_param.assign(new_dt)

    # ------------------------------------------------------------
    # Mesh/diffusion timestep limits
    # ------------------------------------------------------------

    def calculate_mesh_limited_dt(self):
        """
        Estimate an accuracy timestep limit based on mesh diffusion length.

        For implicit schemes, this is not a strict stability limit.
        It is an accuracy limiter to keep timesteps reasonable after refinement.
        """
        if self.mesh_handler is None:
            return None

        if getattr(self.mesh_handler, "mesh", None) is None:
            return None

        try:
            dt_diff = self.mesh_handler.calculate_stable_time_step()
        except Exception as e:
            print(f"Could not calculate mesh-limited dt: {e}")
            return None

        implicit_factor = float(
            self.parameters.get("implicit_dt_diffusion_factor", 10.0)
        )

        return implicit_factor * dt_diff

    def clamp_dt_after_mesh_change(self):
        """
        Reduce current timestep after AMR if the new mesh requires a smaller dt.
        """
        if not self.parameters.get("limit_dt_by_diffusion", True):
            return self.current_dt

        dt_mesh = self.calculate_mesh_limited_dt()

        if dt_mesh is None:
            return self.current_dt

        if self.current_dt > dt_mesh:
            print(f"  AMR dt clamp: {self.current_dt:.3e} -> {dt_mesh:.3e}")
            self.update_dt(dt_mesh)

        return self.current_dt

    # ------------------------------------------------------------
    # Main timestep calculation
    # ------------------------------------------------------------

    def calculate_optimal_timestep(
        self,
        t,
        current_max_temp,
        prev_max_temp,
        base_dt,
        power_interpolator=None,
    ):
        """
        Calculate adaptive timestep.

        Parameters
        ----------
        t : float
            Current simulation time.
        current_max_temp : float
            Current max temperature.
        prev_max_temp : float
            Previous max temperature.
        base_dt : float
            Base timestep.
        power_interpolator : callable or None
            Optional power interpolator for power-file simulations.
        """

        base_dt = float(base_dt)

        dt_min = float(self.parameters.get("dt_min", 1e-8))
        dt_max = float(self.parameters.get("dt_max", base_dt))

        max_growth = float(self.parameters.get("max_dt_growth_factor", 1.25))
        max_shrink = float(self.parameters.get("max_dt_shrink_factor", 0.2))

        # Start from previous dt, not always base_dt.
        dt = float(self.current_dt)

        # Do not allow dt to exceed user/base maximum.
        dt = min(dt, dt_max)

        # ------------------------------------------------------------
        # Temperature-change based adjustment
        # ------------------------------------------------------------
        dT = abs(float(current_max_temp) - float(prev_max_temp))

        target_temp_change = float(
            self.parameters.get("target_temp_change_per_step", 10.0)
        )

        large_temp_change = float(
            self.parameters.get("large_temp_change_per_step", 50.0)
        )

        small_temp_change = float(
            self.parameters.get("small_temp_change_per_step", 2.0)
        )

        if dT > large_temp_change:
            # Too much temperature change: shrink dt
            shrink = max(0.2, target_temp_change / max(dT, 1e-12))
            dt *= shrink

        elif dT < small_temp_change:
            # Very little change: allow growth
            dt *= max_growth

        # ------------------------------------------------------------
        # Optional power-based adjustment
        # ------------------------------------------------------------
        current_power = 0.0

        if power_interpolator is not None:
            try:
                current_power = float(power_interpolator(t))
            except Exception:
                current_power = 0.0
        else:
            current_power = float(self.parameters.get("peak_laser_power", 0.0))

        high_power_threshold = float(
            self.parameters.get("high_power_threshold", 100.0)
        )

        if current_power > high_power_threshold:
            # Be more conservative at high power.
            power_factor = float(self.parameters.get("high_power_dt_factor", 0.5))
            dt = min(dt, base_dt * power_factor)

        # ------------------------------------------------------------
        # Mesh diffusion accuracy cap
        # ------------------------------------------------------------
        if self.parameters.get("limit_dt_by_diffusion", True):
            dt_mesh = self.calculate_mesh_limited_dt()

            if dt_mesh is not None and dt > dt_mesh:
                print(
                    f"  Reducing dt for mesh diffusion accuracy: "
                    f"{dt:.3e} -> {dt_mesh:.3e}"
                )
                dt = dt_mesh

        # ------------------------------------------------------------
        # Growth/shrink limiting relative to current dt
        # ------------------------------------------------------------
        old_dt = max(float(self.current_dt), dt_min)

        dt_upper = old_dt * max_growth
        dt_lower = old_dt * max_shrink

        dt = min(dt, dt_upper)
        dt = max(dt, dt_lower)

        # ------------------------------------------------------------
        # Absolute min/max clamp
        # ------------------------------------------------------------
        dt = max(dt_min, min(dt, dt_max))

        return float(dt)

    # ------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------

    def check_stability(self):
        """
        Print timestep diagnostic.

        For implicit schemes this is not a strict stability condition,
        but it is useful for accuracy.
        """
        if self.mesh_handler is None:
            print("No mesh handler available for timestep check.")
            return None

        try:
            dt_est = self.mesh_handler.calculate_stable_time_step()
        except Exception as e:
            print(f"Could not check timestep stability: {e}")
            return None

        dt_user = float(self.parameters.get("dt", self.current_dt))

        implicit_factor = float(
            self.parameters.get("implicit_dt_diffusion_factor", 10.0)
        )
        recommended = implicit_factor * dt_est

        print("\n" + "=" * 70)
        print("TIMESTEP DIAGNOSTIC")
        print("=" * 70)
        print(f"  User/base dt:                 {dt_user:.3e} s")
        print(f"  Current dt:                   {self.current_dt:.3e} s")
        print(f"  Mesh diffusion dt estimate:   {dt_est:.3e} s")
        print(f"  Implicit accuracy multiplier: {implicit_factor:.2f}")
        print(f"  Recommended dt cap:           {recommended:.3e} s")

        if dt_user > recommended:
            print("  WARNING: base dt may be too large for mesh-scale diffusion accuracy.")
        else:
            print("  Base dt looks reasonable for current mesh.")

        print("=" * 70 + "\n")

        return dt_est

    # ------------------------------------------------------------
    # Solve helper
    # ------------------------------------------------------------

    def solve_time_step(self, F, u, bc=None, step=None, t=None):
        """
        Solve one nonlinear timestep.

        This helper is optional. If laser_heating.py already solves directly,
        you do not need to use this method.
        """
        try:
            J = df.derivative(F, u)
            problem = df.NonlinearVariationalProblem(F, u, bc, J)
            solver = df.NonlinearVariationalSolver(problem)

            solver.parameters.update(self.solver_params)

            solver.solve()

            return True, None

        except Exception as e:
            if step is None:
                step_msg = "unknown"
            else:
                step_msg = str(step)

            if t is None:
                time_msg = "unknown"
            else:
                time_msg = f"{t:.6e}"

            error_msg = (
                f"Solver failed at step {step_msg}, time {time_msg}: {e}"
            )

            return False, error_msg