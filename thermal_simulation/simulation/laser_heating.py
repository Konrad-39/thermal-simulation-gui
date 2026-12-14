
# laser_heating.py
"""
3D Laser heating simulation using FEniCS.
Includes stationary heat source, phase change, and advanced heat transfer.
"""

import numpy as np
import matplotlib.pyplot as plt
import math
import pandas as pd
from scipy.interpolate import interp1d

from .base import SimulationBase
from .Mesh import ThermalMesh
from .timestep import TimeSteppingSolver, PhysicalAdaptiveStepper
from .equation_parser import EquationParser
from .power_profile import read_power_profile_file

# import numpy as np
# import matplotlib.pyplot as plt
# import math
# # from base import SimulationBase
# from scipy.interpolate import interp1d
# import pandas as pd  
# # from Mesh import ThermalMesh
# # from timestep import TimeSteppingSolver , PhysicalAdaptiveStepper
# # from equation_parser import EquationParser  # NEW IMPORT
# from .timestep import TimeSteppingSolver, PhysicalAdaptiveStepper
# from .Mesh import ThermalMesh
# from .equation_parser import EquationParser
# from .base import SimulationBase

try:
    import dolfin as df
    from dolfin import *
    FENICS_AVAILABLE = True
except ImportError:
    FENICS_AVAILABLE = False
    df = None
    print("Warning: FEniCS not available. Using fallback implementation.")

if FENICS_AVAILABLE:
    class GaussianLaserFlux(df.UserExpression):
        """
        Gaussian laser surface flux expression.
        
        For a Gaussian beam, the intensity distribution is:
        I(r) = I0 * exp(-2*r²/w²)
        
        Where:
        - I0 = 2*P/(π*w²) is the peak intensity
        - P is the total power
        - w is the beam radius (1/e² radius)
        - r is the radial distance from beam center
        """
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.power = 0.0
            self.center_x = 0.0
            self.center_y = 0.0
            self.beam_radius = 0.001  # 1/e² radius
            self.absorptivity = 1.0
            
        def set_parameters(self, power, center_x, center_y, beam_radius, absorptivity):
            """Update laser parameters"""
            self.power = power
            self.center_x = center_x
            self.center_y = center_y
            self.beam_radius = beam_radius
            self.absorptivity = absorptivity
            
        def eval(self, value, x):
            """Evaluate the flux at position x"""
            # Radial distance from beam center
            r_squared = (x[0] - self.center_x)**2 + (x[1] - self.center_y)**2
            
            # Peak intensity (W/m²)
            # Factor of 2 comes from Gaussian beam theory
            I0 = (2.0 * self.power * self.absorptivity) / (np.pi * self.beam_radius**2)
            
            # Gaussian distribution
            # exp(-2*r²/w²) gives 1/e² (13.5%) intensity at r = w
            value[0] = I0 * np.exp(-2.0 * r_squared / self.beam_radius**2)
            
        def value_shape(self):
            return ()


    # class UniformLaserFlux(df.UserExpression):
    #     """
    #     Smoothed uniform (top-hat) laser flux with soft edges.
    #     Uses a tanh function to smooth the edge transition.
    #     """
    #     def __init__(self, edge_smoothing=0.1, **kwargs):
    #         """
    #         edge_smoothing: fraction of beam radius for edge transition (default 10%)
    #         """
    #         super().__init__(**kwargs)
    #         self.power = 0.0
    #         self.norm = 1.0
    #         self.center_x = 0.0
    #         self.center_y = 0.0
    #         self.beam_radius = 0.001
    #         self.absorptivity = 1.0
    #         self.edge_smoothing = edge_smoothing  # Fraction of radius for smooth edge
            
    #     def set_parameters(self, power, center_x, center_y, beam_radius, absorptivity):
    #         """Update laser parameters"""
    #         self.power = power
    #         self.center_x = center_x
    #         self.center_y = center_y
    #         self.beam_radius = beam_radius
    #         self.absorptivity = absorptivity
            
    #     def eval(self, value, x):
    #         """Evaluate the flux at position x"""
    #         # Radial distance from beam center
    #         r = np.sqrt((x[0] - self.center_x)**2 + (x[1] - self.center_y)**2)
            
    #         # Uniform intensity (W/m²)
    #         # I0 = (self.power * self.absorptivity) / (np.pi * self.beam_radius**2)
    #         I0 = (self.power * self.absorptivity * self.norm) / (np.pi * self.beam_radius**2)

    #         # Smooth transition width
    #         edge_width = self.edge_smoothing * self.beam_radius
            
    #         # Smooth step function using tanh
    #         # Goes from 1 (inside) to 0 (outside) over edge_width
    #         if edge_width > 0:
    #             smooth_factor = 0.5 * (1.0 - np.tanh((r - self.beam_radius) / edge_width))
    #         else:
    #             smooth_factor = 1.0 if r <= self.beam_radius else 0.0
            
    #         value[0] = I0 * smooth_factor
            
    #     def value_shape(self):
    #         return ()

    class UniformLaserFlux(df.UserExpression):
        """
        Hard-edged uniform (top-hat) laser flux.

        The flux is constant for r <= beam_radius and exactly zero for
        r > beam_radius. The norm factor is used to normalize the
        integrated flux on the current FEM mesh.
        """

        def __init__(self, **kwargs):
            super().__init__(**kwargs)

            self.power = 0.0
            self.center_x = 0.0
            self.center_y = 0.0
            self.beam_radius = 0.001
            self.absorptivity = 1.0
            self.norm = 1.0

        def set_parameters(
            self, power, center_x, center_y, beam_radius, absorptivity
        ):
            self.power = float(power)
            self.center_x = float(center_x)
            self.center_y = float(center_y)
            self.beam_radius = float(beam_radius)
            self.absorptivity = float(absorptivity)

        def eval(self, value, x):
            dx = x[0] - self.center_x
            dy = x[1] - self.center_y
            r_squared = dx * dx + dy * dy

            if r_squared <= self.beam_radius**2:
                intensity = (
                    self.power * self.absorptivity * self.norm
                    / (np.pi * self.beam_radius**2)
                )
            else:
                intensity = 0.0

            value[0] = intensity

        def value_shape(self):
            return ()

    class LaserHeatingSimulation(SimulationBase):
        """
        3D Laser heating simulation using FEniCS with power scaling for computational efficiency.
        
        Features:
        - Gaussian laser heat source with Beer-Lambert absorption
        - Power scaling for accelerated thermal diffusion
        - Temperature-dependent material properties (optional)
        - Surface temperature analysis and pyrometer simulation
        - Real-time adaptive time stepping
        
        Args:
            None - uses default parameters, call set_parameters() to customize
            
        Example:
            sim = LaserHeatingSimulation()
            sim.set_parameters({'peak_laser_power': 500.0, 'time_scale_factor': 1000.0})
            results = sim.run()
            sim.plot_results(results, axes)
        """
        
        def __init__(self):
            super().__init__()

            # Initialize handlers as None - will be created after parameters are set
            self.mesh_handler = None
            self.time_solver = None
            self.colorbars = []
            self.last_adaptation_time = -1.0
            self.current_absorptivity_state = None
            self.current_dose_state = None
            self.absorptivity_history = []
            self.absorptivity_history = []
            self.default_parameters = {
                # Material properties (SiC)
                'k': 21.9,           # Thermal conductivity W/m·K
                'rho': 4506.0,        # Density kg/m³
                'cp': 523.0,          # Specific heat J/kg·K
                'T_ambient': 298.0,   # Ambient temperature K
                'T_melt': 1941.0,     # Melting temperature K
                
                # Temperature-dependent properties (advanced users)
                'use_temperature_dependent_properties': True,
                'property_variation_type': 'custom_equation',
                # 'k_equation': 'k_base +0.012*(T-298)',
                # 'rho_equation': 'rho_base * (1 - 1.2e-5 * (T - 298))',
                # 'cp_equation': 'cp_base +0.15*(T-298)',
                # 'cp_equation': 'cp_base + 0.15*(T-298) + 8.7e4/(35*2.5066)*exp(-0.5*((T-1250)/35)**2)',
                # 'k_equation':  'k_base + 0.012*(T-298) + 2.0/(1+exp(-(T-1250)/20))',
                # 'rho_equation': 'rho_base * (1 - 1.2e-5 * (T - 298))',   # unchanged
                'cp_equation':  'cp_base + 0.21*(T-298) - 0.21*(T-1160)/(1+exp(-(T-1160)/10))'
                ' + 8.8e4/(20*2.5066)*exp(-0.5*((T-1160)/20)**2)',
                'k_equation':   'k_base - 0.001*(T-298) + (1.8 + 0.0065*(T-1160))/(1+exp(-(T-1160)/12))',
                'rho_equation': 'rho_base * (1 - 2.6e-5 * (T - 298))',
                # Time step control
                'dt_min': 0.001,
                'dt_max': 1,
                'max_dt_growth_factor': 1.25,
                'max_dt_shrink_factor': 0.2,
                'target_temp_change_per_step': 10.0,
                'large_temp_change_per_step': 50.0,
                'small_temp_change_per_step': 2.0,
                'limit_dt_by_diffusion': True,
                'implicit_dt_diffusion_factor': 10.0,
                'high_power_threshold': 150.0,
                'high_power_dt_factor': 0.8,

                # Geometry (3D)
                'length': 0.0508,      # m (x-direction)
                'width': 0.0508,       # m (y-direction)
                'height': 0.001,     # m (z-direction)
                'mesh_resolution': 35,
                
                # Laser parameters
                'peak_laser_power': 300.0,    # W
                'beam_radius': 0.001,        # m 1mm beam radius (1/e²)
                'absorptivity': 0.4,         # Absorption coefficient
                'power_profile': 'constant',  # 'constant' or 'from_file'
                'power_file': '',             # Path to power file
                'laser_profile': 'uniform', ## 'gaussian' or 'uniform'

                # Heat transfer
                'convection_coeff': 0.0,      # W/m²·K
                'emissivity': 0.35,            # Surface emissivity
                'stefan_boltzmann': 5.67e-8,  # W/m²·K⁴

                #Temperature-dependent emissivity
                'use_temperature_dependent_emissivity': False,
                'emissivity_base': 0.22,      # Base emissivity (polished Ti)
                'emissivity_equation': "min(0.81, emissivity_base + 0.59* max(0,1 - exp(-(T - 838)/72)))",
                'emissivity_pyro': 0.35,


                # ============================================================
                # OXIDATION-AWARE ABSORPTIVITY MODEL
                # ============================================================
                "use_oxidation_absorptivity_model": True,
                "oxidation_alpha0": 0.6641522665392655,
                "oxidation_alpha_T_slope": -0.9837324469568148,
                "oxidation_delta_alpha": 0.2964125355329249,
                "oxidation_k_ref": 0.0024277176609741667,
                "oxidation_Ea": 205000.0,
                "oxidation_T_ref": 873.15,
                "oxidation_xi_initial": 0.0,
                
                
                # ============================================================
                # CUMULATIVE-DOSE ABSORPTIVITY MODEL PARAMETERS
                # ============================================================
                # 'use_absorptivity_dose_model': False,  # Set True to enable

                # # Dose rate: k(T) = k_min + (k_max - k_min) * sigmoid(d0 + d1*Tn + d2*Tn²)
                # 'dose_d0': -4.1844942252286605,           # Sigmoid offset
                # 'dose_d1': -2.905868296925747,             # Linear temperature coefficient
                # 'dose_d2': 0.18704663629159496,             # Quadratic temperature coefficient (NEW)

                # # Dose accumulation and saturation
                # 'dose_D_scale': 144.27686431901063,      # Dose scale for saturation
                # 'dose_D_scale_T_coeff': 0.0,  # Temperature dependence of D_scale (NEW)
                # 'dose_k_min': 0.0,          # Minimum dose rate
                # 'dose_k_max': 3.0,          # Maximum dose rate

                # # Initial and limit absorptivity
                # 'dose_alpha0': 0.4,        # Initial (clean surface) absorptivity

                # # Time correction factors (NEW)
                # 'dose_time_correction_a': 0.0,  # Linear time correction
                # 'dose_time_correction_b': 0.0,  # Quadratic time correction

                # Absorptivity bounds (shared with other models)
                'absorptivity_T_min': 290.0,
                'absorptivity_T_max': 1500.0,
                'absorptivity_alpha_min': 0.001,
                'absorptivity_alpha_max': 0.999,
                # Radiation environment / vacuum chamber
                'use_dynamic_radiation_env': False,
                'radiation_env_tau': 20.0,
                'radiation_env_gain': 0.3,
                'radiation_env_power_ref': 300.0,
                'radiation_env_min_temp': 298.0,
                'radiation_env_max_temp': 400.0,
                'use_top_radiation': True,
                'use_bottom_radiation': True,

                # Simulation
                'total_time': 60.0,           # s
                'dt': 0.05,                  # s
                'output_interval': 10,        # steps4
                'output_time_interval': 0.5,  # s
                'time_scale_factor': 1.0,     # Acceleration factor
                'scale_thermal_properties': False,  # Enable scaling of thermal properties for faster simulation

                #Solver Params
                'solver_profile': 'balanced',           # Choose: 'accurate', 'balanced', 'fast', 'iterative'
                'use_adaptive_solver': False,        # Let it adapt automatically
                'force_solver_profile': False,      # Set True to never change from above
                'solver_check_interval': 10, 

                # Mesh settings
                'use_graded_mesh': True,
                "cells_across_beam": 16,
                "fine_zone_radius_factor": 2.0,
                "far_growth_ratio": 1.4,
                "z_first_layer_microns": 10.0,
                "z_growth_ratio": 1.30,
                "max_cells": 600000,

                # Adaptive mesh refinement
                'use_adaptive_mesh': False,
                'amr_interval': 25,
                'min_amr_time': 0.0,
                'min_time_between_adaptations': 0.0,
                'use_conservative_interpolation': False,
                'amr_indicator_percentile': 97.0,
                'max_amr_marked_fraction': 0.05,
                'amr_max_refine_radius_factor': 10.0,
                'max_cells_across_beam_after_amr': 4,
                'max_initial_marked_fraction': 0.10,

                # Refinement for new mesh parameters
                # Physical mesh resolution
                # 'use_graded_mesh': True,
                # 'cells_across_beam': 10,
                # 'gradient_time_min': 1.0e-3,
                # 'z_resolution_max_microns': 25.0,
                # 'hotspot_depth': 0.10e-3,
                # 'edge_cell_factor': 1000.0,

                # # Mesh-generation limits
                # 'max_cells': 300000,
                # 'initial_refinement_passes': 4,
                # 'max_initial_marked_fraction': 0.10,

                # Boundary/debug settings
                'boundary_marker_tolerance': 1e-8,

                'debug_laser_power_integral': False,

                'use_physical_adaptive_timestep': True,

            }

            # Initialize power interpolator
            self.power_interpolator = None
            self.experimental_temperature_profile = None

            self.current_dose_state= None

            self.parameters = self.default_parameters.copy()

            self.T_rad_env_value = self.parameters.get('radiation_environment_temp', 298.0)
            self.T_rad_env = None

            # FEniCS objects
            self.mesh = None
            self.V = None
            self.u = None
            self.u_n = None
            self.laser_source = None

            # Initialize handlers after parameters are set
            self.initialize_handlers()

        def initialize_handlers(self):
            """Initialize mesh and time stepping handlers after parameters are set"""
            try:
                if self.mesh_handler is None:
                    self.mesh_handler = ThermalMesh(self.parameters)
                    print("Mesh handler initialized")
                
                # Don't initialize time_solver here yet - wait until we have a mesh
                print("Handlers initialization completed")
                
            except Exception as e:
                print(f"Error initializing handlers: {e}")
                # Set to None to prevent further errors
                self.mesh_handler = None
                self.time_solver = None

        def get_radiation_environment_temp(self, t_real, current_power = 0.0):
            T_ambient = float(self.parameters.get('T_ambient', 298.0))
            gain = float(self.parameters.get('radiation_env_gain', 0.3))
            power_ref = float(self.parameters.get('radiation_env_power_ref', 100.0))
            T_min = float(self.parameters.get('radiation_env_min_temp', T_ambient))
            T_max = float(self.parameters.get('radiation_env_max_temp', 500.0))

            # Normalize power
            p_norm = max(0.0, float(current_power) / max(power_ref, 1e-12))

            # Example equilibrium model:
            # warms from ambient toward a higher equilibrium as power increases
            T_eq = T_ambient + gain * p_norm * (T_max - T_ambient)

            # Clamp
            T_eq = max(T_min, min(T_eq, T_max))
            return T_eq

        
        def update_radiation_environment(self, t_real, current_power=0.0, dt=None):
            """
            Update effective radiation environment temperature.
            If dynamic env is off, fall back to fixed env.
            """
            if not hasattr(self, 'T_rad_env'):
                return

            if not self.parameters.get('use_dynamic_radiation_env', False):
                T_rad = self.parameters.get('radiation_environment_temp', self.parameters.get('T_ambient', 298.0))
                self.T_rad_env.assign(float(T_rad))
                return

            tau = float(self.parameters.get('radiation_env_tau', 30.0))
            tau = max(tau, 1e-12)

            if dt is None:
                dt = float(self.parameters.get('dt', 0.01))

            T_eq = self.get_radiation_environment_temp(t_real, current_power)
            T_old = float(self.T_rad_env)

            # Forward Euler update
            T_new = T_old + (dt / tau) * (T_eq - T_old)
            self.T_rad_env.assign(float(T_new))

        def load_power_profile(self):
            """Load power profile from CSV or Excel file"""
            if self.parameters['power_profile'] != 'from_file':
                print("DEBUG: Power profile is not 'from_file', skipping file load")
                return
                
            power_file = self.parameters['power_file']
            
            if not power_file:
                raise ValueError("Power file path is required when using 'from_file' power profile")
            
            try:
                (times, power_percentages,
                 self.experimental_temperature_profile) = read_power_profile_file(power_file)
                
                power_derivatives = np.gradient(power_percentages, times)
                peak_power = self.parameters['peak_laser_power']
                power_derivatives_watts = power_derivatives*peak_power/100

                # Create interpolator
                scaled_times = self.get_scaled_time(times)

                self.power_times = times
                self.power_interpolator = interp1d(
                    times, power_percentages,  #scaled_times old value
                    kind='linear', 
                    bounds_error=False, 
                    fill_value=(power_percentages[0], power_percentages[-1])
                )
                
                print(f"Loaded power profile with {len(times)} points")
                print(f"Time range: {times[0]:.3f} - {times[-1]:.3f} s")
                print(f"Power range: {power_percentages.min():.1f} - {power_percentages.max():.1f} %")
                
                self.power_derivative_interpolator = interp1d(
                    times, np.abs(power_derivatives_watts),
                    kind='linear',
                    bounds_error=False,
                    fill_value=(0, 0)
                )
                
                print(f"Max power change rate: {np.max(np.abs(power_derivatives)):.1f} W/s")

            except Exception as e:
                raise ValueError(f"Error loading power profile file: {str(e)}")
        
        def get_laser_power(self, t):
            """Get laser power at time t"""
            peak_power = self.parameters['peak_laser_power']
            
            if self.parameters['power_profile'] == 'constant':
                # Use 100% of peak power for constant profile
                return peak_power
            elif self.parameters['power_profile'] == 'from_file':
                if self.power_interpolator is None:
                    print(f"Warning: Power profile set to 'from_file' but no file loaded. Using constant power: {peak_power}W")
                    return peak_power
                # Get power percentage and convert to actual power
                power_percent = self.power_interpolator(t)
                return peak_power * (power_percent / 100.0)
            else:
                raise ValueError(f"Unknown power profile: {self.parameters['power_profile']}") 
        
        
        def get_power_change_rate(self, t):
            """Get power change rate at time t"""
            if hasattr(self, 'power_derivative_interpolator'):
                return self.power_derivative_interpolator(t)
            else:
                return 0.0

        def apply_time_scaling(self):
            """Apply time scaling with actual computational speedup"""
            if not self.parameters.get('scale_thermal_properties', False):
                return
            
            scale_factor = self.parameters.get('time_scale_factor', 1.0)
            if scale_factor == 1.0:
                return
            
            # Store originals BEFORE scaling
            self.parameters['original_total_time'] = self.parameters['total_time']
            self.parameters['original_dt'] = self.parameters['dt']
            self.parameters['original_k'] = self.parameters['k']
            self.parameters['original_rho'] = self.parameters['rho']
            self.parameters['original_cp'] = self.parameters['cp']
            self.parameters['original_peak_laser_power'] = self.parameters['peak_laser_power']  # Store but DON'T scale
            
            print(f"=== SMART TIME SCALING: {scale_factor}x ===")
            print(f"Stored original values: k={self.parameters['original_k']}, "
                f"rho={self.parameters['original_rho']}, cp={self.parameters['original_cp']}")
            
            # Calculate original thermal diffusivity
            k = self.parameters['k']
            alpha_original = k / (self.parameters['rho'] * self.parameters['cp'])
            print(f"Original α: {alpha_original:.2e} m²/s")
            
            # Scale thermal properties to make heat diffuse faster
            sqrt_factor = scale_factor ** 0.5
            self.parameters['rho'] = self.parameters['rho'] / sqrt_factor
            self.parameters['cp'] = self.parameters['cp'] / sqrt_factor
            
            # DO NOT SCALE POWER - the reduced thermal mass handles acceleration
            # REMOVE THIS LINE: self.parameters['peak_laser_power'] = self.parameters['peak_laser_power'] / scale_factor
            
            # Calculate new thermal diffusivity
            alpha_new = k / (self.parameters['rho'] * self.parameters['cp'])
            print(f"New α: {alpha_new:.2e} m²/s (increased {alpha_new/alpha_original:.0f}x)")
            
            print(f"Simulating {self.parameters['total_time']}s with {scale_factor}x faster physics")
            print(f"Power kept at {self.parameters['peak_laser_power']}W (NOT scaled)")
            print("=" * 50)
        
        def get_scaled_time(self, simulation_time):
            """Convert simulation time back to real time for output"""
            scale_factor = self.parameters.get('time_scale_factor', 1.0)
            return simulation_time * scale_factor

        def get_real_time(self, scaled_time):
            """Convert computational time to real time"""
            scale_factor = self.parameters.get('time_scale_factor', 1.0)
            if scale_factor == 1.0:
                return scaled_time
            
            # Real time should be scaled UP from computational time
            return scaled_time * scale_factor

        
        def _solve_timestep_adaptive(self, step, t_scaled):
            """
            Solve one timestep using the current variational form and solver profile.
            """
            if self.time_solver is None:
                return False, "Time solver is not initialized."

            if self.F is None:
                return False, "Variational form self.F is not initialized."

            if self.u is None:
                return False, "Solution function self.u is not initialized."

            try:
                success, error = self.time_solver.solve_time_step(
                    self.F,
                    self.u,
                    self.bcs,
                    step,
                    t_scaled
                )

                # Track iterations if available
                if hasattr(self.time_solver, "last_iterations"):
                    self.solver_stats["total_iterations"] += self.time_solver.last_iterations

                if not success:
                    self.solver_stats["failures"] += 1

                return success, error

            except Exception as e:
                if hasattr(self, "solver_stats"):
                    self.solver_stats["failures"] += 1

                return False, f"Solver exception at step {step}, t={t_scaled:.6e}: {e}"

        
        def should_output_at_time(self, current_time, existing_times):
            """Determine if we should output results at current time based on time interval"""
            output_interval = self.parameters.get('output_time_interval', 0.1)  # Reduced to 0.1s
            max_outputs = 1000  # Limit total outputs
            
            # Always output at t=0
            if len(existing_times) == 0:
                return True
            
            # Don't exceed max outputs
            if len(existing_times) >= max_outputs:
                return False
            
            # Check if enough time has passed since last output
            last_output_time = existing_times[-1] if existing_times else 0
            time_since_last = current_time - last_output_time
            
            # Output if interval passed OR if this is near the end of simulation
            total_time = self.parameters.get('total_time', 10.0)
            near_end = current_time > (total_time * 0.9)  # Last 10% of simulation
            
            should_output = (time_since_last >= output_interval) or near_end
            
            return should_output

        def diagnose_laser_power_integral(self):
            """
            Integrate laser flux over top surface and compare with expected absorbed power.
            """
            if not hasattr(self, 'laser_flux') or not hasattr(self, 'ds_top'):
                print("Laser power diagnostic unavailable.")
                return

            try:
                integrated_power = df.assemble(self.laser_flux * self.ds_top)
                expected_power = self.laser_flux.power * self.laser_flux.absorptivity

                print("\nLASER POWER INTEGRAL CHECK")
                print(f"  Integrated top flux: {integrated_power:.6f} W")
                print(f"  Expected absorbed:   {expected_power:.6f} W")

                if expected_power > 0:
                    print(f"  Ratio:               {integrated_power / expected_power:.6f}")

                print("")

            except Exception as e:
                print(f"Laser power integral check failed: {e}")
        
        def setup_fenics_problem(self):
            """Setup 3D FEniCS mesh and function spaces with surface flux heating
            
            Boundary conditions for thin sheet:
            - Top surface: Laser input (no radiation loss)
            - Bottom surface: Radiation loss (main heat sink)
            - Edge surfaces: Adiabatic (negligible area for thin sheet)
            """
            if not FENICS_AVAILABLE:
                raise ImportError("FEniCS is required for this simulation")
                
            comm = None
            
            try:    
                self.load_power_profile()
            
                # Ensure handlers are initialized
                if self.mesh_handler is None:
                    print("Initializing handlers in setup_fenics_problem...")
                    self.initialize_handlers()
                
                if self.mesh_handler is None:
                    raise RuntimeError("Failed to initialize mesh handler")
                
                # Create mesh using mesh handler
                self.mesh_handler = ThermalMesh(self.parameters, comm)
                self.mesh = self.mesh_handler.create_mesh(comm)
                self.mesh_handler.mesh = self.mesh

                self.mesh_handler.print_beam_resolution_report(self.mesh)

                is_ok, msg = self.mesh_handler.check_diffusion_length(self.parameters['dt'])
                print(f"Diffusion check: {msg}")
                if not is_ok:
                    print("WARNING: Time step may be too large for accurate heat diffusion!")
                
                # Define function space BEFORE time solver
                self.V = df.FunctionSpace(self.mesh, 'P', 1)
                
                # NOW initialize time solver with the mesh and function space
                if self.time_solver is None:
                    self.time_solver = TimeSteppingSolver(self.parameters, self.V, self.mesh_handler)
                    print("Time solver initialized")
                        
                # Check stability
                self.time_solver.set_solver_profile(self.parameters.get('solver_profile', 'balanced'))
                self.time_solver.check_stability()

                # Get geometry parameters
                L = self.parameters['length']
                W = self.parameters['width'] 
                H = self.parameters['height']
                
                # Material properties
                k = self.parameters['k']
                rho = self.parameters['rho']
                cp = self.parameters['cp']
                dt = self.parameters['dt']
                h_conv = self.parameters['convection_coeff']
                T_ambient = self.parameters['T_ambient']

                # Effective radiation environment temperature
                initial_T_rad = self.get_radiation_environment_temp(0.0)
                self.T_rad_env = df.Constant(float(initial_T_rad))

                print(f"Initial radiation environment temperature: {initial_T_rad:.2f} K")

                # Thermal analysis
                volume = L * W * H
                mass = rho * volume
                power = self.parameters['peak_laser_power']
                
                estimated_temp_rise_per_sec = power / (mass * cp)
                print(f"Expected temperature rise: {estimated_temp_rise_per_sec:.1f} K/s")
                print(f"In {dt} seconds: {estimated_temp_rise_per_sec * dt:.3f} K")
                
                # ================================================================
                # CREATE BOUNDARY MARKERS FOR THIN SHEET
                # ================================================================
                boundaries = df.MeshFunction("size_t", self.mesh, self.mesh.topology().dim()-1)
                boundaries.set_all(0)  # Default: adiabatic (edges)
                
                tol = float(self.parameters.get('boundary_marker_tolerance', 1e-8))
                
                # Define bottom surface (z = 0) - radiation loss
                class BottomSurface(df.SubDomain):
                    def inside(self, x, on_boundary):
                        return on_boundary and df.near(x[2], 0.0, tol)
                
                # Define top surface (z = H) - laser input
                class TopSurface(df.SubDomain):
                    def inside(self, x, on_boundary):
                        return on_boundary and df.near(x[2], H, tol)
                
                # Mark boundaries
                bottom_surface = BottomSurface()
                bottom_surface.mark(boundaries, 1)  # 1 = bottom (radiation loss)
                
                top_surface = TopSurface()
                top_surface.mark(boundaries, 2)  # 2 = top (laser input)
                
                self._print_boundary_marker_counts(boundaries)
                # Edges remain 0 = adiabatic (no heat loss)
                
                # Create boundary measures
                ds = df.Measure('ds', domain=self.mesh, subdomain_data=boundaries)
                self.ds_bottom = ds(1)  # Bottom surface measure
                self.ds_top = ds(2)     # Top surface measure
                self.ds_edges = ds(0)   # Edge surfaces (not used)
                
                # Calculate and report surface areas
                one = df.Constant(1.0)
                A_bottom = df.assemble(one * self.ds_bottom)
                A_top = df.assemble(one * self.ds_top)
                A_edges = df.assemble(one * self.ds_edges)
                A_total = A_bottom + A_top + A_edges
                
                print(f"\n{'='*70}")
                print(f"THIN SHEET BOUNDARY CONDITIONS")
                print(f"{'='*70}")
                print(f"Geometry: {L*1000:.1f}mm × {W*1000:.1f}mm × {H*1000:.1f}mm")
                print(f"")
                print(f"Surface areas:")
                print(f"  Top:    {A_top*1e6:.1f} mm² ({A_top/A_total*100:.1f}%)")
                print(f"  Bottom: {A_bottom*1e6:.1f} mm² ({A_bottom/A_total*100:.1f}%)")
                print(f"  Edges:  {A_edges*1e6:.1f} mm² ({A_edges/A_total*100:.1f}%)")
                print(f"  Total:  {A_total*1e6:.1f} mm²")
                print(f"")
                print(f"Boundary conditions:")
                if self.parameters.get('use_top_radiation', True):
                    print(f"  Top surface:    Laser input + Radiation loss (ε={self.parameters['emissivity']})")
                else:
                    print(f"  Top surface:    Laser input (NO radiation loss)")
                print(f"  Bottom surface: Radiation loss (ε={self.parameters['emissivity']})")
                print(f"  Edge surfaces:  Adiabatic (no heat loss)")
                print(f"")
                print(f"Physics:")
                print(f"  - Edges ignored (only {A_edges/A_total*100:.1f}% of area)")
                print(f"  - Bottom is main heat sink")
                print(f"  - Top receives laser, no competing radiation loss")
                print(f"{'='*70}\n")
                
                # ================================================================
                # DEFINE SOLUTION FUNCTIONS
                # ================================================================
                v = df.TestFunction(self.V)
                self.u = df.Function(self.V)    # Current solution
                self.u_n = df.Function(self.V)  # Previous time step solution

                # Set initial conditions
                # self.u.assign(df.Constant(T_ambient))
                # self.u_n.assign(df.Constant(T_ambient))
                T_initial = float(self.parameters.get('T_initial', T_ambient))
                self.u.assign(df.Constant(T_initial))
                self.u_n.assign(df.Constant(T_initial))

                # ================================================================
                # INITIALIZE LASER FLUX
                # ================================================================
                laser_profile = self.parameters.get('laser_profile', 'gaussian')

                if laser_profile == 'uniform':
                    print("Using UNIFORM (top-hat) laser profile...")
                    self.laser_flux = UniformLaserFlux(degree=2)
                else:
                    print("Using GAUSSIAN laser profile...")
                    self.laser_flux = GaussianLaserFlux(degree=2)

                L = self.parameters['length']
                W = self.parameters['width']

                laser_x0 = self.parameters.get('laser_x_position', L / 2.0)
                laser_y0 = self.parameters.get('laser_y_position', W / 2.0)

                self.laser_flux.set_parameters(
                    0.0,
                    laser_x0,
                    laser_y0,
                    self.parameters['beam_radius'],
                    self.parameters['absorptivity']
                )

                if isinstance(self.laser_flux, UniformLaserFlux):
                    self.normalize_laser_flux()
                                
                # No Dirichlet BC - using natural BCs only
                self.bcs = []

                # Time stepping parameter
                self.dt_param = df.Constant(self.parameters['dt'])
                self.time_solver.set_dt_param(self.dt_param)

                # Radiation parameters
                emissivity = self.parameters['emissivity']
                sigma = self.parameters['stefan_boltzmann']

                # ================================================================
                # SETUP VARIATIONAL FORM
                # ================================================================
                if self.parameters.get('use_temperature_dependent_properties', False):
                    print("Setting up temperature-dependent variational form...")
                    self.setup_temperature_dependent_form(
                        v, T_ambient, h_conv, emissivity, sigma
                    )
                else:
                    print("Using constant material properties...")
                    
                    if self.parameters.get('use_temperature_dependent_emissivity', False):
                        emissivity = self.parameters.get('emissivity', 0.35)
                        self.emissivity_func = df.Function(self.V)
                        self.emissivity_func.assign(df.Constant(emissivity))
                        print(f"  Temp-dependent emissivity enabled (starting at ε={emissivity})")

                    # Time derivative: ρ·cp·(T^{n+1} - T^n)/Δt
                    self.F = (rho * cp * (self.u - self.u_n) / self.dt_param * v) * df.dx


                    # Conduction: k·∇T·∇v
                    self.F += (k * df.dot(df.grad(self.u), df.grad(v))) * df.dx
                    
                    rad_term = emissivity * sigma * (self.u**4 - self.T_rad_env**4)

                    if self.parameters.get('use_bottom_radiation', True):
                        self.F += rad_term * v * self.ds_bottom

                    if self.parameters.get('use_top_radiation', True):
                        self.F += rad_term * v * self.ds_top


                    # Convection ONLY on bottom surface (if enabled)
                    if h_conv > 0:
                        self.F += h_conv * (self.u - T_ambient) * v * self.ds_bottom
                    
                    # Laser input on top surface (negative = source)
                    self.F -= self.laser_flux * v * self.ds_top
                    
                    # Edges: adiabatic (no boundary term)

                # Solver parameters
                self.solver_params = self.get_solver_params_by_profile(
                    self.parameters.get('solver_profile', 'balanced')
)                
                print("FEniCS problem setup complete with thin sheet boundary conditions\n")

            except Exception as e:
                raise RuntimeError(f"Failed to set up simulation: {str(e)}")

        def normalize_laser_flux(self):
            """
            Normalize the laser flux so its integral over the top surface
            equals incident power * absorptivity.

            This is a numerical correction for finite-mesh integration.
            It does not change the physical beam radius or extend the
            flux outside that radius.
            """
            if not hasattr(self, "laser_flux") or not hasattr(self, "ds_top"):
                raise RuntimeError("Laser flux or top-surface measure unavailable.")

            f = self.laser_flux

            saved = (
                f.power,
                f.center_x,
                f.center_y,
                f.beam_radius,
                f.absorptivity,
            )

            f.norm = 1.0

            # Use unit incident power and absorptivity to calculate
            # the mesh-integrated profile normalization.
            f.set_parameters(
                1.0,
                saved[1],
                saved[2],
                saved[3],
                1.0,
            )

            integral = float(df.assemble(f * self.ds_top))

            if not np.isfinite(integral) or integral <= 0.0:
                raise RuntimeError(
                    f"Invalid laser normalization integral: {integral}"
                )

            f.norm = 1.0 / integral

            # Restore the actual operating conditions.
            f.set_parameters(*saved)

            print(
                f"Laser normalization: norm={f.norm:.8f}, "
                f"unit-profile integral={integral:.8f}"
            )
        
        def diagnose_heat_balance(self):
            """
            Calculate and report heat balance for thin sheet
            Shows input power vs output power by surface
            """
            if self.u is None:
                print("No solution available for heat balance calculation")
                return
            
            # Get parameters
            emissivity = self.parameters['emissivity']
            sigma = self.parameters['stefan_boltzmann']
            T_ambient = self.parameters['T_ambient']
            h_conv = self.parameters['convection_coeff']
            
            # Calculate absorbed laser power
            absorbed_power = self.parameters['peak_laser_power'] * self.parameters['absorptivity']
            
            # Sample temperatures on each surface type
            n_samples = 30
            L = self.parameters['length']
            W = self.parameters['width']
            H = self.parameters['height']
            Q_top = 0.0        # <-- add these three lines here
            Q_bottom = 0.0
            Q_edges = 0.0
            # Bottom surface temperatures
            bottom_temps = []
            for x in np.linspace(0, L, n_samples):
                for y in np.linspace(0, W, n_samples):
                    try:
                        point = df.Point(x, y, 0.0)
                        bottom_temps.append(self.u(point))
                    except:
                        pass
            
            # Top surface temperatures
            top_temps = []
            for x in np.linspace(0, L, n_samples):
                for y in np.linspace(0, W, n_samples):
                    try:
                        point = df.Point(x, y, H)
                        top_temps.append(self.u(point))
                    except:
                        pass
            
            # Edge temperatures (sample one edge as representative)
            edge_temps = []
            for x in np.linspace(0, L, n_samples):
                for z in np.linspace(0, H, n_samples):
                    try:
                        point = df.Point(x, 0.0, z)
                        edge_temps.append(self.u(point))
                    except:
                        pass
            
            # Calculate average temperatures
            T_bottom_avg = np.mean(bottom_temps) if bottom_temps else T_ambient
            T_top_avg = np.mean(top_temps) if top_temps else T_ambient
            T_edge_avg = np.mean(edge_temps) if edge_temps else T_ambient
            
            # Calculate surface areas
            A_top_bottom = L * W
            A_edges = 2 * (L + W) * H
            
            # Calculate heat losses
            # Bottom: radiation + convection
            T_rad_env = self.get_radiation_environment_temp(
                    self.parameters.get('total_time', 0.0)
                )
            print(f"  Radiation environment temp: {T_rad_env:.1f} K")
            rad_flux = (
                self.parameters["emissivity"]
                * self.parameters["stefan_boltzmann"]
                * (self.u**4 - self.T_rad_env**4)
            )

            Q_rad_top = df.assemble(rad_flux * self.ds_top)
            Q_rad_bottom = df.assemble(rad_flux * self.ds_bottom)
            Q_conv_bottom = 0.0
            Q_top = Q_rad_top
            Q_bottom = Q_rad_bottom + Q_conv_bottom
            Q_edges = 0.0

            # Total output
            Q_total_out = Q_bottom + Q_top + Q_edges
            
            # Heat balance
            balance = absorbed_power - Q_total_out
            
            # Report
            print(f"\n{'='*70}")
            print(f"HEAT BALANCE ANALYSIS (Thin Sheet Model)")
            print(f"{'='*70}")
            print(f"")
            print(f"INPUT:")
            print(f"  Laser power:     {self.parameters['peak_laser_power']:.1f} W")
            print(f"  Absorptivity:    {self.parameters['absorptivity']:.3f}")
            print(f"  Absorbed power:  {absorbed_power:.1f} W")
            print(f"")
            print(f"SURFACE TEMPERATURES:")
            print(f"  Top (laser):     {T_top_avg:.1f} K ({T_top_avg-273:.1f}°C)")
            print(f"  Bottom:          {T_bottom_avg:.1f} K ({T_bottom_avg-273:.1f}°C)")
            print(f"  Edges (avg):     {T_edge_avg:.1f} K ({T_edge_avg-273:.1f}°C)")
            print(f"")
            print(f"HEAT LOSSES BY SURFACE:")
            print(f"  Bottom surface:")
            print(f"    Area:          {A_top_bottom*1e6:.1f} mm²")
            print(f"    Radiation:     {Q_rad_bottom:.1f} W")
            print(f"    Convection:    {Q_conv_bottom:.1f} W")
            print(f"    Total:         {Q_bottom:.1f} W")
            print(f"  Top surface:")
            print(f"    Heat loss:     {Q_top:.1f} W (adiabatic except laser input)")
            print(f"  Edge surfaces:")
            print(f"    Area:          {A_edges*1e6:.1f} mm²")
            print(f"    Heat loss:     {Q_edges:.1f} W (adiabatic)")
            print(f"")
            print(f"TOTAL OUTPUT:      {Q_total_out:.1f} W")
            print(f"")
            print(f"HEAT BALANCE:")
            print(f"  Input:           {absorbed_power:.1f} W")
            print(f"  Output:          {Q_total_out:.1f} W")
            print(f"  Difference:      {balance:+.1f} W")
            print(f"  Balance ratio:   {Q_total_out/absorbed_power:.3f}")
            print(f"")
            
            if abs(balance) < 10:
                print(f"  ✓ At steady-state (|balance| < 10W)")
            elif balance > 10:
                print(f"  ⚠️  Heating up (input > output)")
            else:
                print(f"  ⚠️  Cooling down (output > input)")
            
            print(f"{'='*70}\n")
            
            return {
                'absorbed_power': absorbed_power,
                'Q_bottom': Q_bottom,
                'Q_top': Q_top,
                'Q_edges': Q_edges,
                'Q_total_out': Q_total_out,
                'balance': balance,
                'T_top_avg': T_top_avg,
                'T_bottom_avg': T_bottom_avg,
                'T_edge_avg': T_edge_avg
            }

        def setup_temperature_dependent_form(self, v, T_ambient, h_conv, emissivity, sigma):
            """Setup variational form with temperature-dependent properties and surface flux."""

            self.k_func = df.Function(self.V)
            self.rho_func = df.Function(self.V)
            self.cp_func = df.Function(self.V)

            self.emissivity_func = df.Function(self.V)
            self.emissivity_func.assign(df.Constant(emissivity))

            k_base = self.parameters['k_base']
            rho_base = self.parameters['rho_base']
            cp_base = self.parameters['cp_base']

            self.k_func.assign(df.Constant(k_base))
            self.rho_func.assign(df.Constant(rho_base))
            self.cp_func.assign(df.Constant(cp_base))

            # Time derivative
            F_time = (
                self.rho_func
                * self.cp_func
                * (self.u - self.u_n)
                / self.dt_param
                * v
                * df.dx
            )

            # Conduction
            F_conduction = self.k_func * df.dot(df.grad(self.u), df.grad(v)) * df.dx

            if self.parameters.get('use_temperature_dependent_emissivity', False):
                rad_coeff = self.emissivity_func
                print("Using TEMPERATURE-DEPENDENT emissivity in variational form")
            else:
                rad_coeff = emissivity

            rad_term = rad_coeff * sigma * (self.u**4 - self.T_rad_env**4)

            F_radiation = df.Constant(0.0) * v * df.dx
            if self.parameters.get('use_bottom_radiation', True):
                F_radiation += rad_term * v * self.ds_bottom
            if self.parameters.get('use_top_radiation', True):
                F_radiation += rad_term * v * self.ds_top

            # Convection on BOTTOM surface only
            if h_conv > 0:
                F_convection = h_conv * (self.u - T_ambient) * v * self.ds_bottom
            else:
                F_convection = df.Constant(0.0) * v * self.ds_bottom

            # Laser input on TOP surface only
            F_laser = self.laser_flux * v * self.ds_top

            self.F = F_time + F_conduction + F_radiation + F_convection - F_laser
        
        def update_material_properties(self):
            """Update material properties based on current temperature field"""
            if not self.parameters.get('use_temperature_dependent_properties', False):
                return
            
            # Get temperature values at all nodes
            temp_values = self.u.vector().get_local()
            
            # Calculate properties at each node
            k_values = np.zeros_like(temp_values)
            rho_values = np.zeros_like(temp_values)
            cp_values = np.zeros_like(temp_values)
            
            for i, T in enumerate(temp_values):
                props = self.get_material_properties(T)
                k_values[i] = props['k']
                rho_values[i] = props['rho']
                cp_values[i] = props['cp']
            
            # Update the property functions
            self.k_func.vector().set_local(k_values)
            self.rho_func.vector().set_local(rho_values)
            self.cp_func.vector().set_local(cp_values)
            
            # Apply changes
            self.k_func.vector().apply('insert')
            self.rho_func.vector().apply('insert')
            self.cp_func.vector().apply('insert')
            
        
            min_temp = np.min(temp_values)
            max_temp = np.max(temp_values)
            avg_k = np.mean(k_values)
            avg_rho = np.mean(rho_values)
            avg_cp = np.mean(cp_values)
            
            # Calculate new thermal diffusivity
            avg_alpha = avg_k / (avg_rho * avg_cp)
            
            print(f"TEMP-DEP PROPS: T_range=[{min_temp:.1f}-{max_temp:.1f}]K, "
                f"avg_k={avg_k:.1f}, avg_rho={avg_rho:.1f}, avg_cp={avg_cp:.1f}, "
                f"α={avg_alpha:.2e} m²/s")

        def update_emissivity(self):
            """Update emissivity function based on current temperature field"""
            if not self.parameters.get('use_temperature_dependent_emissivity', False):
                return
            
            if not hasattr(self, 'emissivity_func'):
                return
            
            if self.emissivity_func.vector().size() != self.u.vector().size():
                print(f"  Recreating emissivity_func (mesh changed: {self.emissivity_func.vector().size()} → {self.u.vector().size()})")
                self.emissivity_func = df.Function(self.V)

            # Get temperature values at all nodes
            temp_values = self.u.vector().get_local()
            
            # Calculate emissivity at each node
            emissivity_values = np.array([self.get_emissivity(T) for T in temp_values])
            
            # Update the emissivity function
            self.emissivity_func.vector().set_local(emissivity_values)
            self.emissivity_func.vector().apply('insert')
            
            # Debug output (occasionally)
            if hasattr(self, '_emissivity_update_count'):
                self._emissivity_update_count += 1
            else:
                self._emissivity_update_count = 1
            
            if self._emissivity_update_count % 10 == 1:  # Print every 100 updates
                min_eps = np.min(emissivity_values)
                max_eps = np.max(emissivity_values)
                avg_eps = np.mean(emissivity_values)
                print(f"TEMP-DEP EMISSIVITY: ε_range=[{min_eps:.3f}-{max_eps:.3f}], avg_ε={avg_eps:.3f}")    
        
        def update_laser_source(self, t_real, dt):
            """Update laser surface flux for current time step"""
            import math
            
            # Get geometry
            L = self.parameters['length']
            W = self.parameters['width']
            
            laser_x = self.parameters.get('laser_x_position', L / 2)
            laser_y = self.parameters.get('laser_y_position', W / 2)

            if laser_x is None or str(laser_x).lower() == "center":
                laser_x = L / 2

            if laser_y is None or str(laser_y).lower() == "center":
                laser_y = W / 2

            laser_x = float(laser_x)
            laser_y = float(laser_y)

            # Clamp to domain
            laser_x = max(0.0, min(laser_x, L))
            laser_y = max(0.0, min(laser_y, W))
            
            # Get current power using the proper method
            current_power = self.get_laser_power(t_real)
            if self.power_interpolator is not None:
                power_percent = self.power_interpolator(t_real)
                print(f"DEBUG: Laser Power Percentage: {power_percent:.1f}%, Power={current_power:.1f}W")
            else:
                print(f"DEBUG: Laser Power: {current_power:.1f}W (constant 100%)")
            
            print(f"DEBUG: t_real={t_real:.4f}s, power={current_power:.1f}W")
                
            # current_absorptivity = float(self.parameters.get('absorptivity', 0.45))

            # ------------------------------------------------------------
            # Representative laser-facing surface temperature
            # ------------------------------------------------------------
            surface_temp_stats = self.get_average_surface_temperature_in_laser_spot()
            T_top_avg = float(surface_temp_stats['avg_temp'])

            # ------------------------------------------------------------
            # Update absorptivity model
            # ------------------------------------------------------------
            if self.parameters.get('use_oxidation_absorptivity_model', False):

                self.current_absorptivity = self.update_absorptivity_oxidation(
                    dt=float(dt),
                    T_current_K=T_top_avg
                )

            else:

                self.current_absorptivity = self.get_fitted_absorptivity(
                    T_top_avg,
                    t_real
                )

            # ------------------------------------------------------------
            # Store diagnostic history
            # ------------------------------------------------------------
            if not hasattr(self, 'absorptivity_history'):
                self.absorptivity_history = []

            self.absorptivity_history.append({
                'time_s': float(t_real),
                'dt_s': float(dt),
                'surface_temperature_K': T_top_avg,
                'oxidation_state': (
                    float(self.current_oxidation_state)
                    if self.current_oxidation_state is not None
                    else 0.0
                ),
                'absorptivity': float(self.current_absorptivity),
            })
            
            print(f"DEBUG: T_top_avg={T_top_avg:.1f}K, t={t_real:.4f}s, absorptivity={self.current_absorptivity:.4f}")

            # Update flux parameters with current (possibly T-dependent) absorptivity
            self.laser_flux.set_parameters(
                current_power,
                laser_x,
                laser_y,
                self.parameters['beam_radius'],
                self.current_absorptivity  # FIX: Use current_absorptivity, not constant!
            )
            
            if self.parameters.get('debug_laser_power_integral', False):
                self.diagnose_laser_power_integral()

            # Calculate and display key information (FIX: use current_absorptivity)
            absorbed_power = current_power * self.current_absorptivity

            beam_area = np.pi * self.parameters['beam_radius']**2

            if self.parameters.get('laser_profile', 'uniform') == 'gaussian':
                peak_intensity = 2.0 * absorbed_power / beam_area
            else:
                peak_intensity = absorbed_power / beam_area

            print(f"Laser at ({laser_x*1000:.2f}, {laser_y*1000:.2f}) mm")
            print(f"Power: {current_power:.1f}W, Absorbed: {absorbed_power:.1f}W (α={self.current_absorptivity:.3f})")
            print(f"Beam radius: {self.parameters['beam_radius']*1000:.2f}mm")
            print(f"Peak intensity: {peak_intensity/1e6:.1f} MW/m²")
            print(f"\n=== LASER DEBUG at t={t_real:.4f}s ===")
            print(f"  current_power = {current_power:.1f} W")
            print(f"  absorptivity = {self.current_absorptivity:.3f}")
            print(f"  absorbed = {current_power * self.current_absorptivity:.1f} W")
            # print(f"  laser_x = {self.laser_flux.laser_x}")
            # print(f"  laser_y = {self.laser_flux.laser_y}")
            print(f"  beam_radius = {self.laser_flux.beam_radius}")
            # print(f"  amplitude = {self.laser_flux.amplitude}")

        def get_laser_position(self, t):
            """Get laser position at time t (stationary at center) Could be changed to move the laser"""
            L = self.parameters['length']
            W = self.parameters['width']
            
            # Use custom positions if provided, otherwise use center
            laser_x = self.parameters.get('laser_x_position', L / 2)
            laser_y = self.parameters.get('laser_y_position', W / 2)

            return laser_x, laser_y

        def _get_custom_equation_properties(self, T):
            """Calculate properties using custom equations"""
            base_vars = {
                'k_base': self.parameters['k_base'],
                'rho_base': self.parameters['rho_base'],
                'cp_base': self.parameters['cp_base'],
            }
            
            # Initialize parsers if not already done
            if not hasattr(self, '_equation_parsers'):
                self._equation_parsers = {}
                
                for prop in ['k', 'rho', 'cp']:
                    equation_key = f'{prop}_equation'
                    if equation_key in self.parameters:
                        try:
                            self._equation_parsers[prop] = EquationParser(
                                self.parameters[equation_key], 
                                base_vars
                            )
                        except Exception as e:
                            print(f"Warning: Invalid {prop} equation: {e}")
                            # Fall back to constant value
                            self._equation_parsers[prop] = None
            
            # Evaluate equations
            result = {}
            for prop in ['k', 'rho', 'cp']:
                if prop in self._equation_parsers and self._equation_parsers[prop] is not None:
                    try:
                        result[prop] = self._equation_parsers[prop].evaluate(T=T)
                    except Exception as e:
                        print(f"Warning: Error evaluating {prop} equation at T={T}: {e}")
                        # Fall back to base value
                        result[prop] = base_vars[f'{prop}_base']
                else:
                    # Use base value if no equation
                    result[prop] = base_vars[f'{prop}_base']
            
            return result

        def get_material_properties(self, temperature):
            """Get material properties at given temperature"""
            if not self.parameters['use_temperature_dependent_properties']:
                return {
                    'k': self.parameters['k'],
                    'rho': self.parameters['rho'],
                    'cp': self.parameters['cp']
                }
            
            variation_type = self.parameters['property_variation_type']
            
            if variation_type == 'linear':
                return self._get_linear_properties(temperature)
            elif variation_type == 'polynomial':
                return self._get_polynomial_properties(temperature)
            elif variation_type == 'piecewise':
                return self._get_piecewise_properties(temperature)
            elif variation_type == 'from_file':
                return self._get_file_properties(temperature)
            elif variation_type == 'custom_equation':
                return self._get_custom_equation_properties(temperature)
            else:
                raise ValueError(f"Unknown property variation type: {variation_type}")

        def get_emissivity(self, temperature):
            """Get emissivity at given temperature"""
            if not self.parameters.get('use_temperature_dependent_emissivity', False):
                return self.parameters['emissivity']
            
            # Evaluate emissivity equation
            emissivity_base = self.parameters.get('emissivity_base', self.parameters['emissivity'])
            equation = self.parameters.get('emissivity_equation', 'emissivity_base')
            
            try:
                import math
                eval_vars = {
                    'T': temperature,
                    'emissivity_base': emissivity_base,
                    'exp': math.exp,
                    'sin': math.sin,
                    'cos': math.cos,
                    'log': math.log,
                    'sqrt': math.sqrt,
                    'abs': abs,
                    'min': min,
                    'max': max,
                    'pow': pow,
                    'pi': math.pi,
                    'e': math.e
                }
                result = eval(equation, {"__builtins__": {}}, eval_vars)
                
                # Clamp to valid range [0, 1]
                return max(0.0, min(1.0, result))
                
            except Exception as e:
                print(f"Warning: Error evaluating emissivity at T={temperature}: {e}")
                return emissivity_base

        def get_fitted_absorptivity(self, T_K, t_real):
            """
            Empirical fitted absorptivity law from the inverse model.

            Two mutually exclusive modes, controlled by
            'absorptivity_quadratic_T' / 'absorptivity_time_dependence':

                quadratic-T (matches Thermal_sim_prep.py's alpha_from_params):
                    alpha(T) = alpha_min + (alpha_max-alpha_min)
                            * sigmoid(a0 + a1*Tn + a2*Tn**2)

                time-dependent (legacy):
                    alpha(t,T) = alpha_min + (alpha_max-alpha_min)
                                * sigmoid(a0 + a1*Tn + a2*tn)

            a2 means different things in each mode -- only one mode is
            active at a time, set explicitly by the two flags above.
            """

            if not self.parameters.get('use_fitted_absorptivity_model', False):
                return float(self.parameters.get('absorptivity', 0.45))

            T_min = float(self.parameters['absorptivity_T_min'])
            T_max = float(self.parameters['absorptivity_T_max'])

            alpha_min = float(self.parameters['absorptivity_alpha_min'])
            alpha_max = float(self.parameters['absorptivity_alpha_max'])

            a0 = float(self.parameters['absorptivity_a0'])
            a1 = float(self.parameters['absorptivity_a1'])
            a2 = float(self.parameters.get('absorptivity_a2', 0.0))

            Tn = 2.0 * (T_K - T_min) / (T_max - T_min) - 1.0

            use_quadratic_T = self.parameters.get('absorptivity_quadratic_T', False)
            use_time_dependence = self.parameters.get('absorptivity_time_dependence', False)

            if use_quadratic_T and use_time_dependence:
                raise ValueError(
                    "absorptivity_quadratic_T and absorptivity_time_dependence "
                    "cannot both be True -- a2 can only represent one of "
                    "Tn**2 or tn at a time."
                )

            raw = a0 + a1 * Tn

            if use_quadratic_T:
                raw += a2 * Tn**2

            elif use_time_dependence:
                t_min = float(self.parameters['absorptivity_t_min'])
                t_max = float(self.parameters['absorptivity_t_max'])
                tn = 2.0 * (t_real - t_min) / (t_max - t_min) - 1.0
                raw += a2 * tn

            # numerically stable sigmoid
            raw = max(-50.0, min(50.0, raw))
            sigmoid = 1.0 / (1.0 + math.exp(-raw))

            alpha = alpha_min + (alpha_max - alpha_min) * sigmoid

            return max(0.0, min(1.0, alpha))
        
        # def _absorptivity_A0(self, T_K):
        #     """Instantaneous Hagen-Rubens absorptivity at temperature T (no time-dependence)."""
        #     T_ref = self.parameters.get('resistivity_T_ref', 293.0)
        #     rho0 = self.parameters['rho0_ohm_m']
        #     a1 = self.parameters['resistivity_alpha1']
        #     a2 = self.parameters['resistivity_alpha2']
        #     dT = T_K - T_ref
        #     rho_T = rho0 * (1 + a1 * dT + a2 * dT**2)
        #     omega = self.parameters['laser_angular_frequency']  # or however you defined it
        #     eps0 = 8.8541878128e-12
        #     import math
        #     A0 = 2.0 * math.sqrt(2.0 * eps0 * omega * rho_T)
        #     return min(A0, 1.0)

        # def _absorptivity_Ainf(self, T_K):
        #     """Saturated (long-time) absorptivity, using rho0_saturated."""
        #     rho_sat = self.parameters['rho0_saturated_ohm_m']
        #     omega = self.parameters['laser_angular_frequency']
        #     eps0 = 8.8541878128e-12
        #     import math
        #     A_inf = 2.0 * math.sqrt(2.0 * eps0 * omega * rho_sat)
        #     # No artificial floor — let the physical curve determine A_inf.
        #     # Clamp only to the [0,1] physical bound.
        #     return min(max(A_inf, 0.0), 1.0)

        # def _absorptivity_tau(self, T_K):
        #     """Arrhenius saturation timescale at temperature T."""
        #     tau0 = self.parameters['tau0_s']
        #     Q = self.parameters['oxidation_activation_energy_J_per_mol']
        #     R = 8.314
        #     import math
        #     return tau0 * math.exp(Q / (R * T_K)) 

        def update_absorptivity_state(self, dt, T_current_K):
            """Advance the absorptivity state one timestep using the local temperature."""
            import math

            if self.current_absorptivity_state is None:
                # Initialize to the instantaneous (unoxidized) value at first call
                self.current_absorptivity_state = self._absorptivity_A0(T_current_K)

            A_inf = self._absorptivity_Ainf(T_current_K)
            tau = self._absorptivity_tau(T_current_K)

            A_old = self.current_absorptivity_state
            A_new = A_inf - (A_inf - A_old) * math.exp(-dt / tau)

            self.current_absorptivity_state = A_new
            return A_new       

        def update_absorptivity_oxidation(self, dt, T_current_K):
            """
            Oxidation-aware absorptivity model.

            Absorptivity:
                alpha(T, xi) =
                    alpha0
                    + alpha_T_slope * (T - T_ref) / 1000
                    + delta_alpha * xi

            Surface evolution:
                dxi/dt = k(T) * (1 - xi)

            Arrhenius rate:
                k(T) = k_ref * exp[
                    -Ea/R * (1/T - 1/T_ref)
                ]

            Parameters
            ----------
            dt : float
                Physical timestep in seconds.

            T_current_K : float
                Representative laser-facing surface temperature in Kelvin.

            Returns
            -------
            float
                Updated absorptivity, bounded between 0.001 and 0.999.

            Notes
            -----
            This method uses an exact state update assuming constant temperature
            over the current timestep. Call it once per physical timestep, not
            repeatedly inside nonlinear solver residual evaluations.
            """

            import math

            p = self.parameters

            # ------------------------------------------------------------
            # Read fitted parameters
            # ------------------------------------------------------------
            alpha0 = float(p['oxidation_alpha0'])
            alpha_T_slope = float(p['oxidation_alpha_T_slope'])
            delta_alpha = float(p['oxidation_delta_alpha'])

            k_ref = float(p['oxidation_k_ref'])
            Ea = float(p['oxidation_Ea'])
            T_ref = float(p['oxidation_T_ref'])

            R = 8.314462618  # J/(mol K)

            # ------------------------------------------------------------
            # Validate temperature and timestep
            # ------------------------------------------------------------
            T = max(float(T_current_K), 1.0)
            dt = max(float(dt), 0.0)

            # ------------------------------------------------------------
            # Initialize surface state if necessary
            # ------------------------------------------------------------
            if self.current_oxidation_state is None:
                self.current_oxidation_state = float(
                    p.get('oxidation_xi_initial', 0.0)
                )

            xi_old = float(self.current_oxidation_state)

            # Keep state physically bounded
            xi_old = max(0.0, min(1.0, xi_old))

            # ------------------------------------------------------------
            # Temperature-dependent Arrhenius rate
            # ------------------------------------------------------------
            exponent = -Ea / R * (
                1.0 / T - 1.0 / T_ref
            )

            # Numerical protection against exponential overflow
            exponent = max(-60.0, min(40.0, exponent))

            k_T = k_ref * math.exp(exponent)

            # ------------------------------------------------------------
            # Exact state update for constant temperature over dt
            #
            # xi_new = 1 - (1 - xi_old) * exp(-k(T) * dt)
            # ------------------------------------------------------------
            xi_new = 1.0 - (1.0 - xi_old) * math.exp(-k_T * dt)

            xi_new = max(0.0, min(1.0, xi_new))

            self.current_oxidation_state = xi_new

            # ------------------------------------------------------------
            # Calculate absorptivity
            # ------------------------------------------------------------
            alpha = (
                alpha0
                + alpha_T_slope * (T - T_ref) / 1000.0
                + delta_alpha * xi_new
            )

            # Physical absorptivity bounds
            alpha = max(0.001, min(0.999, alpha))

            self.current_absorptivity_state = alpha

            return alpha
        
        # def update_absorptivity_dose(self, dt, T_current_K):
        #     """
        #     Enhanced monotonic cumulative-dose absorptivity model:
        #         dD/dt = k(T)    where k(T) = k_min + (k_max - k_min) * sigmoid(d0 + d1*Tn + d2*Tn²)
        #         alpha = alpha_min + (alpha_max - alpha_min) * (1 - exp(-D / D_scale(T)))
            
        #     Features:
        #         - Quadratic temperature dependence in dose rate
        #         - Temperature-dependent saturation scale
        #         - Optional time correction for systematic bias
        #     """
        #     import math
            
        #     # Get bounds
        #     alpha_min = float(self.parameters['absorptivity_alpha_min'])
        #     alpha_max = float(self.parameters['absorptivity_alpha_max'])
            
        #     # Base D_scale with optional temperature dependence
        #     D_scale_base = float(self.parameters['dose_D_scale'])
        #     D_scale_T_coeff = float(self.parameters.get('dose_D_scale_T_coeff', 0.0))
            
        #     # Normalize temperature to [-1, 1]
        #     T_min = float(self.parameters['absorptivity_T_min'])
        #     T_max = float(self.parameters['absorptivity_T_max'])
        #     Tn = 2.0 * (T_current_K - T_min) / (T_max - T_min) - 1.0
        #     Tn = max(-1.0, min(1.0, Tn))  # Clamp to valid range
            
        #     # Temperature-dependent D_scale
        #     D_scale = D_scale_base * (1.0 + D_scale_T_coeff * Tn)
        #     D_scale = max(D_scale, 10.0)  # Prevent negative/zero
            
        #     # Initialize dose state if needed
        #     if self.current_dose_state is None:
        #         a0 = float(self.parameters.get('dose_alpha0', alpha_min))
        #         # Clamp initial alpha to valid range
        #         a0 = max(alpha_min + 0.001, min(a0, alpha_max - 0.001))
        #         frac = (a0 - alpha_min) / (alpha_max - alpha_min)
        #         frac = max(0.001, min(frac, 0.999))
        #         self.current_dose_state = -D_scale_base * math.log(1.0 - frac)
            
        #     # Get dose rate parameters
        #     d0 = float(self.parameters['dose_d0'])
        #     d1 = float(self.parameters['dose_d1'])
        #     d2 = float(self.parameters.get('dose_d2', 0.0))  # Quadratic term
        #     k_min = float(self.parameters['dose_k_min'])
        #     k_max = float(self.parameters['dose_k_max'])
            
        #     # Compute dose rate with quadratic temperature dependence
        #     raw = d0 + d1 * Tn + d2 * Tn * Tn
        #     raw = max(-50.0, min(50.0, raw))  # Numerical stability
        #     sigmoid_val = 1.0 / (1.0 + math.exp(-raw))
        #     rate = k_min + (k_max - k_min) * sigmoid_val
            
        #     # Accumulate dose (always non-negative increment)
        #     self.current_dose_state += max(0.0, rate * dt)
            
        #     # Compute absorptivity from accumulated dose
        #     exp_term = math.exp(-self.current_dose_state / D_scale)
        #     alpha = alpha_min + (alpha_max - alpha_min) * (1.0 - exp_term)
            
        #     # Apply optional time correction for systematic bias
        #     if hasattr(self, 'current_time'):
        #         total_time = float(self.parameters.get('total_time', 60.0))
        #         t_norm = self.current_time / max(total_time, 1.0)
        #         t_norm = max(0.0, min(1.0, t_norm))
                
        #         corr_a = float(self.parameters.get('dose_time_correction_a', 0.0))
        #         corr_b = float(self.parameters.get('dose_time_correction_b', 0.0))
        #         time_correction = 1.0 + corr_a * t_norm + corr_b * t_norm * t_norm
                
        #         alpha = alpha * time_correction
            
        #     # Final clamp to valid range
        #     alpha = max(alpha_min, min(alpha_max, alpha))
            
        #     self.current_absorptivity_state = alpha
        #     return alpha

        
        def diagnose_fit_residuals(self, sim_results, exp_times, exp_temps, quantity='laser_spot_max_temperatures'):
            """
            Analyze where the model fails to guide parameter adjustment.
            
            Args:
                sim_results: Dictionary from simulation run
                exp_times: Experimental time points (array)
                exp_temps: Experimental temperatures (array)
                quantity: Which simulated quantity to compare
            
            Returns:
                dict: Diagnostic information
            """
            import numpy as np
            from scipy.interpolate import interp1d
            
            sim_times = np.array(sim_results['times'])
            sim_temps = np.array(sim_results.get(quantity, sim_results['max_temperatures']))
            exp_times = np.array(exp_times)
            exp_temps = np.array(exp_temps)
            
            # Interpolate simulation to experimental time points
            if len(sim_times) < 2:
                print("ERROR: Not enough simulation data points")
                return None
            
            interp_func = interp1d(sim_times, sim_temps, kind='linear', 
                                bounds_error=False, fill_value='extrapolate')
            sim_at_exp_times = interp_func(exp_times)
            
            # Calculate residuals (positive = simulation too hot)
            residuals = sim_at_exp_times - exp_temps
            
            # Overall statistics
            mean_residual = np.mean(residuals)
            std_residual = np.std(residuals)
            rmse = np.sqrt(np.mean(residuals**2))
            max_abs_residual = np.max(np.abs(residuals))
            
            # Time-dependent analysis
            t_median = np.median(exp_times)
            early_mask = exp_times < t_median
            late_mask = ~early_mask
            
            early_bias = np.mean(residuals[early_mask]) if np.any(early_mask) else 0
            late_bias = np.mean(residuals[late_mask]) if np.any(late_mask) else 0
            
            # Temperature-dependent analysis
            T_median = np.median(exp_temps)
            cold_mask = exp_temps < T_median
            hot_mask = ~cold_mask
            
            cold_bias = np.mean(residuals[cold_mask]) if np.any(cold_mask) else 0
            hot_bias = np.mean(residuals[hot_mask]) if np.any(hot_mask) else 0
            
            # Heating vs cooling phase analysis (based on temperature derivative)
            temp_derivative = np.gradient(exp_temps, exp_times)
            heating_mask = temp_derivative > 5  # Heating faster than 5 K/s
            cooling_mask = temp_derivative < -5  # Cooling faster than 5 K/s
            steady_mask = ~heating_mask & ~cooling_mask
            
            heating_bias = np.mean(residuals[heating_mask]) if np.any(heating_mask) else 0
            cooling_bias = np.mean(residuals[cooling_mask]) if np.any(cooling_mask) else 0
            steady_bias = np.mean(residuals[steady_mask]) if np.any(steady_mask) else 0
            
            # Find worst regions
            worst_idx = np.argmax(np.abs(residuals))
            worst_time = exp_times[worst_idx]
            worst_temp = exp_temps[worst_idx]
            worst_residual = residuals[worst_idx]
            
            # Print diagnostic report
            print("\n" + "=" * 70)
            print("FIT RESIDUAL DIAGNOSTICS")
            print("=" * 70)
            print(f"\nOVERALL STATISTICS:")
            print(f"  RMSE:              {rmse:.2f} K")
            print(f"  Mean bias:         {mean_residual:+.2f} K {'(sim too hot)' if mean_residual > 0 else '(sim too cold)'}")
            print(f"  Std deviation:     {std_residual:.2f} K")
            print(f"  Max |residual|:    {max_abs_residual:.2f} K at t={worst_time:.2f}s")
            
            print(f"\nTIME-DEPENDENT BIAS:")
            print(f"  Early time (t < {t_median:.1f}s):  {early_bias:+.2f} K")
            print(f"  Late time (t >= {t_median:.1f}s): {late_bias:+.2f} K")
            if abs(late_bias - early_bias) > 10:
                print(f"  >>> SIGNIFICANT time-dependent bias detected!")
                print(f"  >>> Consider adjusting dose_time_correction_a or dose_d1")
            
            print(f"\nTEMPERATURE-DEPENDENT BIAS:")
            print(f"  Cold (T < {T_median:.0f}K):  {cold_bias:+.2f} K")
            print(f"  Hot (T >= {T_median:.0f}K):  {hot_bias:+.2f} K")
            if abs(hot_bias - cold_bias) > 10:
                print(f"  >>> SIGNIFICANT temperature-dependent bias detected!")
                print(f"  >>> Consider adjusting dose_d2 (quadratic term)")
            
            print(f"\nPHASE-DEPENDENT BIAS:")
            print(f"  Heating phase:  {heating_bias:+.2f} K ({np.sum(heating_mask)} points)")
            print(f"  Steady state:   {steady_bias:+.2f} K ({np.sum(steady_mask)} points)")
            print(f"  Cooling phase:  {cooling_bias:+.2f} K ({np.sum(cooling_mask)} points)")
            
            print(f"\nWORST FIT REGION:")
            print(f"  Time:        {worst_time:.2f} s")
            print(f"  Exp temp:    {worst_temp:.1f} K")
            print(f"  Residual:    {worst_residual:+.1f} K")
            
            print(f"\nRECOMMENDATIONS:")
            if abs(mean_residual) > 5:
                if mean_residual > 0:
                    print(f"  - Reduce dose_alpha0 or dose_k_max (simulation too hot)")
                else:
                    print(f"  - Increase dose_alpha0 or dose_k_max (simulation too cold)")
            
            if abs(late_bias - early_bias) > 10:
                if late_bias > early_bias:
                    print(f"  - Increase dose_D_scale (saturation too fast)")
                else:
                    print(f"  - Decrease dose_D_scale (saturation too slow)")
            
            if abs(hot_bias - cold_bias) > 10:
                if hot_bias > cold_bias:
                    print(f"  - Decrease dose_d1 or add negative dose_d2")
                else:
                    print(f"  - Increase dose_d1 or add positive dose_d2")
            
            print("=" * 70 + "\n")
            
            return {
                'rmse': rmse,
                'mean_bias': mean_residual,
                'std': std_residual,
                'max_abs_residual': max_abs_residual,
                'early_bias': early_bias,
                'late_bias': late_bias,
                'cold_bias': cold_bias,
                'hot_bias': hot_bias,
                'heating_bias': heating_bias,
                'cooling_bias': cooling_bias,
                'steady_bias': steady_bias,
                'worst_time': worst_time,
                'worst_residual': worst_residual,
                'residuals': residuals,
                'times': exp_times,
            }
        
        # def _eval_phenom_param_function(self, T_K, which):
        #     """Evaluate A_inf(T) or tau(T) for the phenomenological model."""
        #     T_min = float(self.parameters['absorptivity_T_min'])
        #     T_max = float(self.parameters['absorptivity_T_max'])
        #     Tn = 2.0 * (T_K - T_min) / (T_max - T_min) - 1.0

        #     if which == 'A_inf':
        #         b0 = float(self.parameters['phenom_b0'])
        #         b1 = float(self.parameters['phenom_b1'])
        #         alpha_min = float(self.parameters['absorptivity_alpha_min'])
        #         alpha_max = float(self.parameters['absorptivity_alpha_max'])
        #         raw = max(-50.0, min(50.0, b0 + b1 * Tn))
        #         return alpha_min + (alpha_max - alpha_min) * (1.0 / (1.0 + math.exp(-raw)))

        #     elif which == 'tau':
        #         c0 = float(self.parameters['phenom_c0'])
        #         c1 = float(self.parameters['phenom_c1'])
        #         tau_min = float(self.parameters.get('phenom_tau_min', 0.5))
        #         tau_max = float(self.parameters.get('phenom_tau_max', 200.0))
        #         raw = max(-50.0, min(50.0, c0 + c1 * Tn))
        #         return tau_min + (tau_max - tau_min) * (1.0 / (1.0 + math.exp(-raw)))

        #     raise ValueError(f"Unknown phenom function: {which}")


        def update_absorptivity_phenomenological(self, dt, T_current_K):
            """
            Generic relaxation-toward-saturation absorptivity model, no
            physical material parameters required:
                dA/dt = (A_inf(T) - A) / tau(T)
            A_inf and tau are arbitrary fitted functions of T.
            """
            if self.current_absorptivity_state is None:
                self.current_absorptivity_state = float(
                    self.parameters.get('absorptivity_alpha_min', 0.001)
                )

            A_inf = self._eval_phenom_param_function(T_current_K, 'A_inf')
            tau = self._eval_phenom_param_function(T_current_K, 'tau')

            A_old = self.current_absorptivity_state
            A_new = A_inf - (A_inf - A_old) * math.exp(-dt / max(tau, 1e-6))

            self.current_absorptivity_state = A_new
            return A_new

        def run(self, progress_callback=None):
            """Run the 3D laser heating simulation with adaptive solver optimization"""
            if not FENICS_AVAILABLE:
                return self._run_fallback(progress_callback)
            
            rank = 0

            # Validate parameters
            errors = self.validate_parameters()
            if errors:
                raise ValueError(f"Parameter validation failed: {', '.join(errors)}")
            
            try:
                print("Starting 3D FEniCS laser heating simulation...")

                # Apply time scaling before starting
                # self.apply_time_scaling()
                self.stepper = PhysicalAdaptiveStepper(self.parameters)
                # ============================================================
                # SETUP FEniCS PROBLEM FIRST 
                # ============================================================
                self.setup_fenics_problem()
                # ============================================================
                # INITIALIZE ADAPTIVE SOLVER
                # ============================================================
                self._initialize_solver()
                
                # Get time stepping info
                time_info = self.time_solver.get_time_stepping_info()
                
                # Time stepping parameters
                total_time = time_info['total_time']
                base_dt = time_info['dt']
                output_interval = time_info['output_interval']

                # Storage for results - Store RAW (uncorrected) data
                times = []
                max_temperatures = []
                temperature_fields = []
                avg_surface_temperatures = []
                surface_temp_stats_list = []
                laser_spot_max_temps = []
                laser_spot_pyrometer_temps = []
                avg_temperatures_opposite_laser = []
                laser_spot_avg_temp = []
                laser_pyro_avg_temp = []
                avg_temp_outside_laser = []

                # Time stepping loop
                # t_scaled = 0
                t_real = 0
                step = 0
                prev_max_temp = self.parameters['T_ambient']
                last_solver_check = 0  # Track when we last updated solver

                L = self.parameters['length']
                W = self.parameters['width']
                laser_x = self.parameters.get('laser_x_position', L / 2)
                laser_y = self.parameters.get('laser_y_position', W / 2)
                beam_radius = self.parameters['beam_radius']

                print(f"\nSIMULATION SETUP:")
                print(f"  Total time: {self.parameters.get('total_time')} s")
                print(f"  Output interval: {self.parameters.get('output_time_interval', 0.1)} s")
                print(f"  Time scale factor: {self.parameters.get('time_scale_factor', 1.0)}")
                print(f"  Initial solver profile: {self.current_solver_profile}")
                print(f"  Adaptive solver: {self.parameters.get('use_adaptive_solver', True)}")

                # ============================================================
                # MAIN TIME LOOP
                # ============================================================
                scale_factor = self.parameters.get('time_scale_factor', 1.0)
                computational_end_time = total_time  #/ scale_factor

                
                # New physically-based loop
                t_real = 0.0
                dt = float(base_dt)
                prev_max_temp = self.parameters.get('ambient_temp', 298.0)
                prev_power = 0.0
                self.current_oxidation_state = None
                self.current_absorptivity_state = None
                self.absorptivity_history = []

                # Make sure the stepper exists
                if not hasattr(self, 'stepper') or self.stepper is None:
                    self.stepper = PhysicalAdaptiveStepper(self.parameters)

                while t_real < total_time:
                    if self.stop_requested:
                        break

                    # --------------------------------------------------------
                    # Current state BEFORE solving this step
                    # --------------------------------------------------------
                    self.current_time = t_real

                    if hasattr(self, 'u'):
                        current_max_temp = float(self.u.vector().max())
                    else:
                        current_max_temp = prev_max_temp

                    # Current laser power at this physical time
                    current_power = 0.0
                    if hasattr(self, 'laser_flux') and self.laser_flux is not None:
                        try:
                            current_power = float(self.get_laser_power(t_real))
                        except Exception:
                            current_power = float(getattr(self.laser_flux, 'power', 0.0))
                    else:
                        try:
                            current_power = float(self.get_laser_power(t_real))
                        except Exception:
                            current_power = 0.0

                    self.update_radiation_environment(t_real, current_power=current_power, dt=dt)

                    # --------------------------------------------------------
                    # Adaptive physical timestep selection
                    # --------------------------------------------------------
                    dt = self.stepper.update_dt(
                        current_max_temp=current_max_temp,
                        prev_max_temp=prev_max_temp,
                        current_power=current_power,
                        prev_power=prev_power
                    )

                    # Clamp to end time
                    if t_real + dt > total_time:
                        dt = total_time - t_real

                    # Push dt into solver
                    self.time_solver.update_dt(dt)
                    print(f"DEBUG timestep: base_dt={base_dt:.3e}, dt={dt:.3e}")

                    # --------------------------------------------------------
                    # SOLVER UPDATE CHECK
                    # --------------------------------------------------------
                    solver_check_interval = self.parameters.get('solver_check_interval', 10)

                    if step - last_solver_check >= solver_check_interval:
                        max_temp_change = abs(current_max_temp - prev_max_temp)

                        self._update_solver_if_needed(
                            t_real,
                            current_power,
                            max_temp_change,
                            self.mesh.num_cells(),
                            step
                        )
                        last_solver_check = step

                    # --------------------------------------------------------
                    # ADAPTIVE MESH REFINEMENT
                    # --------------------------------------------------------
                    if self.parameters.get('use_adaptive_mesh', False):

                        if self.mesh_handler.should_adapt_mesh(self.u, t_real, step):

                            print(f"\n=== AMR CHECK at step {step}, t={t_real:.6f}s ===")

                            old_mesh = self.mesh
                            old_u = self.u
                            old_u_n = self.u_n

                            new_mesh, mesh_changed = self.mesh_handler.adapt_mesh(
                                old_u,
                                time=t_real,
                                max_cells=int(self.parameters.get('max_cells', 300000))
                            )

                            if mesh_changed:
                                print(f"=== MESH ADAPTED at step {step} ===")

                                V_new = df.FunctionSpace(new_mesh, 'P', 1)

                                # Safe transfer first: projection only
                                u_new = self.mesh_handler.transfer_solution_with_projection(old_u, V_new)
                                u_n_new = self.mesh_handler.transfer_solution_with_projection(old_u_n, V_new)

                                # Optional conservative correction; keep disabled while debugging
                                if self.parameters.get('use_conservative_interpolation', False):
                                    self.mesh_handler.conservative_interpolation(
                                        old_u,
                                        old_mesh,
                                        u_new,
                                        new_mesh
                                    )
                                    self.mesh_handler.conservative_interpolation(
                                        old_u_n,
                                        old_mesh,
                                        u_n_new,
                                        new_mesh
                                    )

                                # Update simulation state only after transfer is done
                                self.mesh = new_mesh
                                self.V = V_new
                                self.u = u_new
                                self.u_n = u_n_new

                                # Keep mesh handler synchronized
                                self.mesh_handler.mesh = new_mesh

                                # Keep time solver synchronized
                                if hasattr(self, 'time_solver') and self.time_solver is not None:
                                    self.time_solver.V = V_new
                                    self.time_solver.mesh_handler = self.mesh_handler
                                    dt = self.time_solver.clamp_dt_after_mesh_change()
                                    self.time_solver.update_dt(dt)

                                # Rebuild forms and boundary measures on the new mesh
                                self._rebuild_variational_form_after_amr()

                                # Diagnostics
                                self.mesh_handler.print_beam_resolution_report(new_mesh)

                                is_ok, msg = self.mesh_handler.check_diffusion_length(dt)
                                print(f"Diffusion check after AMR: {msg}")

                                if not is_ok:
                                    print("WARNING: timestep may be too large after AMR.")

                                print(f"Mesh updated: {self.mesh.num_cells():,} cells")
                                print("====================================\n")

                    # --------------------------------------------------------
                    # APPLY CURRENT TIME STEP AND SOLVE
                    # --------------------------------------------------------
                    self.time_solver.update_dt(dt)

                    # Update source terms at current physical time
                    # self.update_laser_source(t_real,dt)
                    self.update_radiation_environment(t_real)

                    xi_before_step = self.current_oxidation_state

                    self.update_laser_source(t_real, dt)

                    # success, error = self._solve_timestep_adaptive(step, t_real)
                    success, error = self._solve_timestep_adaptive(step, t_real)

                    
                    if not success:
                        success = self._recover_from_solver_failure(step, t_real)

                        if not success:
                            # Restore oxidation state because the timestep was not accepted
                            self.current_oxidation_state = xi_before_step
                            break


                    # --------------------------------------------------------
                    # OPTIONAL MATERIAL UPDATES
                    # --------------------------------------------------------
                    if self.parameters.get('use_temperature_dependent_properties', False):
                        self.update_material_properties()

                    self.update_emissivity()

                    # --------------------------------------------------------
                    # POST-SOLVE DIAGNOSTICS
                    # --------------------------------------------------------
                    current_max_temp = float(self.u.vector().max())

                    # Max temperature in laser spot
                    laser_spot_stats = self.get_max_temperature_in_laser_spot()
                    laser_spot_max_temp = laser_spot_stats['max_temp']

                    # Average surface temperature in laser spot
                    surface_temp_stats = self.get_average_surface_temperature_in_laser_spot()
                    current_avg_surface_temp = surface_temp_stats['avg_temp']

                    # Pyrometer-equivalent reading
                    laser_spot_pyrometer_temp = self.convert_to_pyrometer_reading(current_avg_surface_temp)

                    # Outside spot average
                    temp_outside = self.get_average_temperature_outside_laser_spot(
                        inner_radius_mm=0,   # Uses beam_radius as inner
                        outer_radius_mm=1.75
                    )
                    

                    # --------------------------------------------------------
                    # PROGRESS REPORTING
                    # --------------------------------------------------------
                    if step % 100 == 0 or step < 20:
                        if rank == 0:
                            print(
                                f"Step {step:4d}, Real Time: {t_real:.4f}s, "
                                f"Max Temp: {current_max_temp:.1f}K, "
                                f"Avg Surface (laser spot): {current_avg_surface_temp:.1f}K, "
                                f"Pyrometer: {laser_spot_pyrometer_temp:.1f}K, "
                                f"Solver: {self.current_solver_profile}"
                            )

                    # --------------------------------------------------------
                    # STORE OUTPUT
                    # --------------------------------------------------------
                    if self.should_output_at_time(t_real, times):
                        temp_values = self.u.vector().get_local()

                        temp_spot = self.get_average_surface_temperature_in_laser_spot()
                        temp_pyro_spot = self.get_average_surface_temperature_in_laser_spot(custom_radius_mm=1.75)
                        avg_temp_outside_laser.append(temp_outside)

                        print(f"STORING RAW DATA: Step {step}, t_real={t_real:.4f}, max_temp={current_max_temp:.1f}K")
                        self.absorptivity_history.append(self.current_absorptivity)
                        times.append(t_real)
                        max_temperatures.append(current_max_temp)
                        temperature_fields.append(temp_values.tolist())
                        avg_surface_temperatures.append(current_avg_surface_temp)
                        surface_temp_stats_list.append(surface_temp_stats)
                        laser_spot_max_temps.append(laser_spot_max_temp)
                        laser_spot_pyrometer_temps.append(laser_spot_pyrometer_temp)
                        bottom_avg_temp = self.get_average_temperature_in_laser_spot_bottom_surface(self.u)
                        avg_temperatures_opposite_laser.append(bottom_avg_temp)
                        laser_spot_avg_temp.append(temp_spot)
                        laser_pyro_avg_temp.append(temp_pyro_spot)

                        print(f"  Total data points stored: {len(times)}")

                        if progress_callback:
                            real_progress = (t_real / self.parameters['total_time']) * 100
                            progress_callback(real_progress)

                    # --------------------------------------------------------
                    # UPDATE FOR NEXT STEP
                    # --------------------------------------------------------
                    self.u_n.assign(self.u)
                    prev_max_temp = current_max_temp
                    prev_power = current_power
                    t_real += dt
                    step += 1

                # ============================================================
                # FINALIZE AND REPORT
                # ============================================================
                print("\nTime stepping complete. Preparing results...")
                print(f"Total time points stored: {len(times)}")
                
                # Print solver statistics
                self._print_solver_statistics(step)
                
                print("Extracting surface temperature fields...")
                
                # Extract top surface temperature field
                top_surface_temps = self.extract_surface_temperature_field(self.u, z='top')
                
                # Extract bottom surface temperature field  
                bottom_surface_temps = self.extract_surface_temperature_field(self.u, z='bottom')

                # Compile RAW results
                raw_results = {
                    'times': times,
                    'max_temperatures': max_temperatures,
                    'temperature_fields': temperature_fields,
                    'avg_surface_temperatures': avg_surface_temperatures,
                    'surface_temp_stats': surface_temp_stats_list, 
                    'laser_spot_max_temperatures': laser_spot_max_temps,
                    'laser_spot_pyrometer_temperatures': laser_spot_pyrometer_temps,
                    'avg_temperatures_opposite_laser': avg_temperatures_opposite_laser,
                    'laser_spot_avg_temperatures': laser_spot_avg_temp,
                    'laser_pyro_avg_temperatures': laser_pyro_avg_temp,
                    'final_temperature_function': self.u.copy(),
                    'parameters': self.parameters.copy(),
                    'top_surface_field': top_surface_temps,
                    'bottom_surface_field': bottom_surface_temps,
                    'avg_temp_outside_laser': avg_temp_outside_laser,
                    'absorptivity_history': self.absorptivity_history,
                    'solver_stats': self.solver_stats,  # Add solver statistics
                }
                print("\n" + "="*70)
                print("SIMULATION COMPLETE")
                print("="*70)
                    
                # Run heat balance diagnostic
                heat_balance = self.diagnose_heat_balance()
                print("Simulation complete!")
                if self.parameters.get('use_temperature_dependent_emissivity', False) and hasattr(self, 'emissivity_func'):
                    eps_values = self.emissivity_func.vector().get_local()
                    print(f"\nEMISSIVITY SUMMARY:")
                    print(f"  Min emissivity: {np.min(eps_values):.3f}")
                    print(f"  Max emissivity: {np.max(eps_values):.3f}")
                    print(f"  Avg emissivity: {np.mean(eps_values):.3f}")
                else:
                    print(f"\nEmissivity: constant ε = {self.parameters['emissivity']:.3f}")
                return raw_results
                    
            except Exception as e:
                if rank == 0:
                    print(f"Simulation error: {e}")
                    import traceback
                    traceback.print_exc()
                raise

        def _initialize_solver(self):
            """Initialize solver parameters and tracking"""
            # Get initial solver profile
            profile = self.parameters.get('solver_profile', 'balanced')
            
            # Override to 'fast' for long simulations if not specified
            if 'solver_profile' not in self.parameters:
                total_time = self.parameters.get('total_time', 0)
                if total_time > 60:  # If simulation is longer than 1 minute
                    profile = 'fast'
                    print(f"Auto-selecting 'fast' solver for long simulation ({total_time}s)")
            
            self.current_solver_profile = profile
            self.solver_params = self.get_solver_params_by_profile(profile)
            if self.time_solver is not None:
                self.time_solver.set_solver_profile(profile)

            print(f"\n{'='*70}")
            print(f"SOLVER INITIALIZATION")
            print(f"{'='*70}")
            print(f"Profile: {profile}")
            self.print_solver_info()
            
            # Track solver statistics
            self.solver_stats = {
                'profile_changes': 0,
                'failures': 0,
                'recoveries': 0,
                'total_iterations': 0,
                'profile_history': [(0, profile)],  # (step, profile)
            }

        def _update_solver_if_needed(self, t_real, power, max_temp_change, mesh_size, step):
            """Check if solver profile should be updated"""
            
            # Skip if user disabled adaptive solver
            if not self.parameters.get('use_adaptive_solver', True):
                return
            
            # Select optimal profile
            new_profile = self._select_solver_profile(
                t_real, power, max_temp_change, mesh_size
            )
            
            # Update if changed
            if new_profile != self.current_solver_profile:
                print(f"\n{'='*60}")
                print(f"SOLVER PROFILE CHANGE at step {step}, t={t_real:.2f}s")
                print(f"  {self.current_solver_profile} → {new_profile}")
                print(f"  Power: {power:.1f}W, Temp change: {max_temp_change:.1f}K")
                print(f"{'='*60}\n")
                
                self.current_solver_profile = new_profile
                self.solver_params = self.get_solver_params_by_profile(new_profile)

                if self.time_solver is not None:
                    self.time_solver.set_solver_profile(new_profile)

                self.solver_stats['profile_changes'] += 1
                self.solver_stats['profile_history'].append((step, new_profile))

        def _select_solver_profile(self, t_real, power, max_temp_change, mesh_size):
            """
            Select optimal solver profile based on simulation state
            CUSTOMIZE THIS FOR YOUR SPECIFIC PROCESS
            """
            
            # Check if user forced a specific profile
            if self.parameters.get('force_solver_profile', False):
                return self.parameters.get('solver_profile', 'balanced')
            
            # Rule 1: Large mesh → use iterative solver
            if mesh_size > 100000:
                return 'iterative'
            
            # Rule 2: Very rapid heating → use balanced solver
            if power > 100 and max_temp_change > 100:
                return 'balanced'
            
            # Rule 3: Active heating but stable → use fast solver
            elif power > 50 and max_temp_change < 50:
                return 'fast'
            
            # Rule 4: Low power or cooling → use fast solver
            elif power < 50:
                return 'fast'
            
            # Rule 5: Early in simulation → use balanced for accuracy
            elif t_real < 5.0:
                return 'balanced'
            
            # Default: fast (for long simulations)
            else:
                return 'fast'

        def _recover_from_solver_failure(self, step, t_scaled):
            """Try to recover from solver failure with robust settings"""
            print(f"\n{'='*60}")
            print(f"SOLVER RECOVERY at step {step}")
            print(f"{'='*60}")
            
            # Try with most robust solver
            print("Attempting with 'accurate' solver...")
            accurate_params = self.get_solver_params_by_profile('accurate')
            
            # Use your time solver with accurate params
            success, error = self.time_solver.solve_time_step(
                self.F,
                self.u,
                self.bcs,
                step,
                t_scaled,
                solver_params=accurate_params  # ← Pass accurate params
            )
            
            if success:
                print("Recovery successful!")
                self.solver_stats['recoveries'] += 1
                self.current_solver_profile = 'accurate'
                self.solver_params = accurate_params  # Update current params
                return True
            else:
                print(f"Recovery failed: {error}")
                return False

        def _print_solver_statistics(self, total_steps):
            """Print solver performance statistics"""
            print(f"\n{'='*70}")
            print(f"SOLVER STATISTICS")
            print(f"{'='*70}")
            print(f"Total steps: {total_steps}")
            print(f"Profile changes: {self.solver_stats['profile_changes']}")
            print(f"Solver failures: {self.solver_stats['failures']}")
            print(f"Successful recoveries: {self.solver_stats['recoveries']}")
            print(f"Total Newton iterations: {self.solver_stats['total_iterations']}")
            print(f"Avg iterations/step: {self.solver_stats['total_iterations'] / max(1, total_steps):.1f}")
            
            if len(self.solver_stats['profile_history']) > 1:
                print(f"\nProfile timeline:")
                for step, profile in self.solver_stats['profile_history']:
                    print(f"  Step {step:6d}: {profile}")
            
            print(f"{'='*70}\n")

        def _rebuild_variational_form_after_amr(self):
            """Rebuild variational form after mesh adaptation - MUST MATCH setup_fenics_problem EXACTLY"""
            
            L = self.parameters['length']
            W = self.parameters['width']
            H = self.parameters['height']
            k = self.parameters['k']
            rho = self.parameters['rho']
            cp = self.parameters['cp']
            h_conv = self.parameters['convection_coeff']
            T_ambient = self.parameters['T_ambient']
            if not hasattr(self, 'T_rad_env'):
                initial_T_rad = self.get_radiation_environment_temp(0.0)
                self.T_rad_env = df.Constant(float(initial_T_rad))
                        

            emissivity = self.parameters['emissivity']
            sigma = self.parameters['stefan_boltzmann']
            
            # ================================================================
            # RECREATE BOUNDARY MARKERS - MUST MATCH setup_fenics_problem
            # ================================================================
            boundaries = df.MeshFunction("size_t", self.mesh, self.mesh.topology().dim()-1)
            boundaries.set_all(0)  # 0 = edges (adiabatic)
            
            tol = float(self.parameters.get('boundary_marker_tolerance', 1e-8))

            class BottomSurface(df.SubDomain):
                def inside(self, x, on_boundary):
                    return on_boundary and df.near(x[2], 0.0, tol)

            class TopSurface(df.SubDomain):
                def inside(self_inner, x, on_boundary):
                    return on_boundary and df.near(x[2], H, tol)
                    
            bottom_surface = BottomSurface()
            bottom_surface.mark(boundaries, 1)  # 1 = bottom (radiation loss)
            
            top_surface = TopSurface()
            top_surface.mark(boundaries, 2)  # 2 = top (laser input)
            
            self._print_boundary_marker_counts(boundaries)
            
            # Create boundary measures - MUST USE SEPARATE ds_bottom and ds_top
            ds = df.Measure('ds', domain=self.mesh, subdomain_data=boundaries)
            self.ds_bottom = ds(1)  # Bottom surface measure
            self.ds_top = ds(2)     # Top surface measure
            self.ds_edges = ds(0)   # Edge surfaces (not used)
            
            # Create new test function for new function space
            v = df.TestFunction(self.V)
            
            # ================================================================
            # REBUILD VARIATIONAL FORM - MUST MATCH setup_fenics_problem EXACTLY
            # ================================================================
            if self.parameters.get('use_temperature_dependent_properties', False):
                # Rebuild temp-dependent property functions
                self.k_func = df.Function(self.V)
                self.rho_func = df.Function(self.V)
                self.cp_func = df.Function(self.V)
                
                k_base = self.parameters['k_base']
                rho_base = self.parameters['rho_base']
                cp_base = self.parameters['cp_base']
                
                self.k_func.assign(df.Constant(k_base))
                self.rho_func.assign(df.Constant(rho_base))
                self.cp_func.assign(df.Constant(cp_base))
                
                # Time derivative: ρ·cp·(T^{n+1} - T^n)/Δt  (DIVIDED by dt_param!)
                self.F = (self.rho_func * self.cp_func * (self.u - self.u_n) / self.dt_param * v) * df.dx
                
                # Heat conduction (NO dt_param multiplier)
                self.F += (self.k_func * df.dot(df.grad(self.u), df.grad(v))) * df.dx
                
                # Radiation on BOTTOM surface only (NO dt_param multiplier)
                # Radiation on BOTTOM surface only
                if self.parameters.get('use_temperature_dependent_emissivity', False):
                    self.emissivity_func = df.Function(self.V)
                    self.emissivity_func.assign(df.Constant(emissivity))
                    rad_coeff = self.emissivity_func
                    rad_term = rad_coeff * sigma * (self.u**4 - self.T_rad_env**4)

                    if self.parameters.get('use_bottom_radiation', True):
                        self.F += rad_term * v * self.ds_bottom
                    if self.parameters.get('use_top_radiation', True):
                        self.F += rad_term * v * self.ds_top
                else:
                    self.F += emissivity * sigma * (self.u**4 - T_ambient**4) * v * self.ds_bottom


                # Convection if enabled (NO dt_param multiplier)
                if h_conv > 0:
                    self.F += h_conv * (self.u - T_ambient) * v * self.ds_bottom
                
                # Laser input on TOP surface only (NO dt_param multiplier)
                self.F -= self.laser_flux * v * self.ds_top
                
            else:
                # Standard constant properties
                
                # Time derivative: ρ·cp·(T^{n+1} - T^n)/Δt  (DIVIDED by dt_param!)
                self.F = (rho * cp * (self.u - self.u_n) / self.dt_param * v) * df.dx
                
                # Heat conduction (NO dt_param multiplier)
                self.F += (k * df.dot(df.grad(self.u), df.grad(v))) * df.dx
                
                rad_term = emissivity * sigma * (self.u**4 - self.T_rad_env**4)

                if self.parameters.get('use_bottom_radiation', True):
                    self.F += rad_term * v * self.ds_bottom
                if self.parameters.get('use_top_radiation', True):
                    self.F += rad_term * v * self.ds_top


                # Convection if enabled (NO dt_param multiplier)
                if h_conv > 0:
                    self.F += h_conv * (self.u - T_ambient) * v * self.ds_bottom
                
                # Laser input on TOP surface only (NO dt_param multiplier)
                self.F -= self.laser_flux * v * self.ds_top
            
            print("  Variational form rebuilt for new mesh (matching setup_fenics_problem)")

        def _print_boundary_marker_counts(self, boundaries):
            """
            Print number of facets assigned to each boundary marker.
            Useful after initial setup and after AMR.
            """
            bottom = 0
            top = 0
            edges = 0

            for facet in df.facets(self.mesh):
                marker = boundaries[facet]

                if marker == 1:
                    bottom += 1
                elif marker == 2:
                    top += 1
                else:
                    edges += 1

            print(f"Boundary marker counts: bottom={bottom}, top={top}, edges={edges}")

            if bottom == 0:
                print("WARNING: no bottom facets marked!")

            if top == 0:
                print("WARNING: no top facets marked!")

        def get_average_temperature_in_laser_spot_bottom_surface(self, temp_function=None):
            """
            Calculate average temperature on the bottom surface within the laser spot radius
            
            Args:
                temp_function: Temperature function to evaluate (uses self.u if None)
            
            Returns:
                float: Average temperature in laser spot area on bottom surface
            """
            if temp_function is None:
                temp_function = self.u
            
            if temp_function is None:
                return self.parameters['T_ambient']
            
            # Get laser parameters
            L = self.parameters['length']
            W = self.parameters['width']
            laser_radius = self.parameters['beam_radius']
            
            # Laser position (same x,y as top, but z=0)
            laser_x = self.parameters.get('laser_x_position', L / 2)
            laser_y = self.parameters.get('laser_y_position', W / 2)
            
            # Sample points within laser spot on bottom surface
            n_samples = 30  # Number of sampling points
            temperatures = []
            
            # Sample in concentric circles within laser radius
            for r_frac in np.linspace(0, 1, 10):  # Radial positions
                r = r_frac * laser_radius
                if r == 0:
                    # Center point
                    try:
                        point = df.Point(laser_x, laser_y, 0.0)  # z=0 for bottom
                        temp = temp_function(point)
                        temperatures.append(temp)
                    except RuntimeError:
                        temperatures.append(self.parameters['T_ambient'])
                else:
                    # Points on circle
                    n_angular = max(8, int(2 * np.pi * r / (laser_radius / 5)))  # More points for larger circles
                    for theta in np.linspace(0, 2 * np.pi, n_angular, endpoint=False):
                        x = laser_x + r * np.cos(theta)
                        y = laser_y + r * np.sin(theta)
                        
                        # Check if point is within domain
                        if 0 <= x <= L and 0 <= y <= W:
                            try:
                                point = df.Point(x, y, 0.0)  # z=0 for bottom
                                temp = temp_function(point)
                                temperatures.append(temp)
                            except RuntimeError:
                                temperatures.append(self.parameters['T_ambient'])
            
            # Calculate average
            if temperatures:
                avg_temp = np.mean(temperatures)
            else:
                avg_temp = self.parameters['T_ambient']
            
            return avg_temp

        def _run_fallback(self, progress_callback=None):
            """Fallback implementation when FEniCS is not available"""
            print("Warning: Running fallback simulation (FEniCS not available)")
            
            # Simple analytical approximation
            total_time = self.parameters['total_time']
            dt = self.parameters['dt']
            n_steps = int(total_time / dt)
            
            times = []
            max_temperatures = []
            
            T_ambient = self.parameters['T_ambient']
            peak_power = self.parameters['peak_laser_power']
            
            for step in range(n_steps):
                t = step * dt
                times.append(t)
                
                # Simple exponential heating model
                temp_rise = (peak_power / 1000) * (1 - np.exp(-t/0.1))  # Simplified
                max_temp = T_ambient + temp_rise
                max_temperatures.append(max_temp)
                
                if progress_callback:
                    progress_callback((step + 1) / n_steps * 100)
            
            return {
                'times': times,
                'max_temperatures': max_temperatures,
                'melt_pool_volumes': [0.0] * len(times),
                'heat_fluxes': [0.0] * len(times),
                'temperature_fields': [],
                'parameters': self.parameters.copy()
            }

        def extract_surface_temperature_field(self, temp_function, z='top'):
            """Extract temperature field on top or bottom surface"""
            if temp_function is None:
                return None
                
            L = self.parameters['length']
            W = self.parameters['width']
            H = self.parameters['height']
            
            # Grid resolution for extraction
            nx = ny = 50
            x = np.linspace(0, L, nx)
            y = np.linspace(0, W, ny)
            
            # Set z coordinate based on surface
            z_coord = H if z == 'top' else 0.0
            
            # Extract temperatures
            surface_data = {
                'x': x.tolist(),
                'y': y.tolist(),
                'nx': nx,
                'ny': ny,
                'temperatures': []
            }
            
            for yi in y:
                row = []
                for xi in x:
                    try:
                        point = df.Point(xi, yi, z_coord)
                        temp = float(temp_function(point))
                    except:
                        temp = float(self.parameters['T_ambient'])
                    row.append(temp)
                surface_data['temperatures'].append(row)
            
            return surface_data

        def extract_temperature_field(self):
            """Extract temperature field on a regular grid for visualization"""
            # Create regular grid for visualization
            nx = ny = 50
            nz = 20
            
            L = self.parameters['length']
            W = self.parameters['width']
            H = self.parameters['height']
            
            x = np.linspace(0, L, nx)
            y = np.linspace(0, W, ny)
            z = np.linspace(0, H, nz)
            
            # Extract temperature at grid points
            temp_field = np.zeros((nx, ny, nz))
            
            for i, xi in enumerate(x):
                for j, yj in enumerate(y):
                    for k, zk in enumerate(z):
                        try:
                            point = df.Point(xi, yj, zk)
                            temp_field[i, j, k] = self.u(point)
                        except:
                            temp_field[i, j, k] = self.parameters['T_ambient']
                            
            return {
                'x': x,
                'y': y,
                'z': z,
                'temperature': temp_field
            }

        def get_max_temperature_in_laser_spot(self, temp_function=None):
            """
            Calculate maximum temperature on the surface within the laser spot radius
            
            Args:
                temp_function: Temperature function to evaluate (uses self.u if None)
            
            Returns:
                dict: Contains max temperature, location, and other statistics
            """
            if temp_function is None:
                temp_function = self.u
            
            if temp_function is None:
                return {'max_temp': self.parameters['T_ambient'], 'num_points': 0}
            
            # Get laser parameters
            # L = self.parameters['length']
            # W = self.parameters['width'] 
            # H = self.parameters['height']
            # laser_radius = self.parameters['beam_radius']
            
            # Laser position (center of surface)
            # laser_x = L / 2
            # laser_y = W / 2
            # laser_z = H  # Top surface
            
            L = self.parameters['length']
            W = self.parameters['width'] 
            H = self.parameters['height']
            laser_radius = self.parameters['beam_radius']
            
            # FIX: Use parameters instead of hardcoded center
            laser_x = self.parameters.get('laser_x_position', L / 2)
            laser_y = self.parameters.get('laser_y_position', W / 2)
            laser_z = H  # Top surface

            # Create sampling points within the laser spot
            n_radial = 50  # Number of radial divisions
            n_angular = 50  # Number of angular divisions
            
            temperatures = []
            valid_points = 0
            
            # Sample at center point
            try:
                center_point = df.Point(laser_x, laser_y, laser_z)
                center_temp = temp_function(center_point)
                temperatures.append(center_temp)
                valid_points += 1
            except RuntimeError:
                pass
            
            # Sample in concentric circles
            for r_idx in range(1, n_radial + 1):
                radius = (r_idx / n_radial) * laser_radius * 2  # 2x radius for larger sampling area
                
                for theta_idx in range(n_angular):
                    theta = (theta_idx / n_angular) * 2 * np.pi
                    
                    # Calculate point coordinates
                    x = laser_x + radius * np.cos(theta)
                    y = laser_y + radius * np.sin(theta)
                    z = laser_z
                    
                    # Check if point is within mesh bounds
                    if (0 <= x <= L) and (0 <= y <= W):
                        try:
                            point = df.Point(x, y, z)
                            temp = temp_function(point)
                            temperatures.append(temp)
                            valid_points += 1
                        except RuntimeError:
                            # Point outside mesh domain
                            continue
            
            if valid_points == 0:
                return {
                    'max_temp': self.parameters['T_ambient'],
                    'min_temp': self.parameters['T_ambient'],
                    'avg_temp': self.parameters['T_ambient'],
                    'num_points': 0,
                    'std_temp': 0.0,
                    'sampling_radius_mm': laser_radius * 2 * 1000
                }
            
            temperatures = np.array(temperatures)
            
            return {
                'max_temp': np.max(temperatures),
                'min_temp': np.min(temperatures),
                'avg_temp': np.mean(temperatures),
                'num_points': valid_points,
                'std_temp': np.std(temperatures),
                'sampling_radius_mm': laser_radius * 2 * 1000
            }
            
        def convert_to_pyrometer_reading(self, actual_temp, surface_emissivity=None):
            """
            Convert actual temperature to pyrometer reading assuming black body
            
            Args:
                actual_temp: Actual surface temperature (K)
                surface_emissivity: Surface emissivity (uses parameter if None)
            
            Returns:
                pyrometer_temp: Temperature the pyrometer would display (K)
                            Returns NaN if below detection threshold
            """
            if surface_emissivity is None:
                surface_emissivity = self.parameters['emissivity']
            
            sigma = self.parameters['stefan_boltzmann']
            T_ambient = self.parameters['T_ambient']
            
            # Calculate actual radiated power per unit area
            actual_radiated_power = surface_emissivity * sigma * (actual_temp**4 - T_ambient**4)
            
            # Calculate what temperature a black body would need to emit this power
            if actual_radiated_power <= 0:
                return float('nan')  # Below detection
            
            pyrometer_temp_4th = (actual_radiated_power / sigma) + T_ambient**4
            pyrometer_temp = pyrometer_temp_4th**(1/4)
            
            # Apply minimum detection threshold
            pyrometer_min_temp = self.parameters.get('pyrometer_min_temp', 463.0)  # ~190°C
            if pyrometer_temp < pyrometer_min_temp:
                return float('nan')  # Below pyrometer detection threshold
            
            return pyrometer_temp
        
        # def get_average_surface_temperature_in_laser_spot(self, temp_function=None, custom_radius_mm = None):
        #     """
        #     Calculate average temperature on the surface within the laser spot radius
        #     """
        #     if temp_function is None:
        #         temp_function = self.u
            
        #     if temp_function is None:
        #         return {'avg_temp': self.parameters['T_ambient'], 'num_points': 0}
            
        #     # Get laser parameters
        #     L = self.parameters['length']
        #     W = self.parameters['width'] 
        #     H = self.parameters['height']
        #     if custom_radius_mm is not None:
        #         laser_radius = custom_radius_mm / 1000.0  # Convert mm to m
        #     else:
        #         laser_radius = self.parameters['beam_radius']
            
        #     # Laser position
        #     laser_x = self.parameters.get('laser_x_position', L / 2)
        #     laser_y = self.parameters.get('laser_y_position', W / 2)
        #     laser_z = H  # Top surface
            
        #     # Create sampling points within the laser spot
        #     n_radial = 10   # Match bottom surface sampling
        #     n_angular = 30  # Angular divisions
            
        #     temperatures = []
        #     valid_points = 0
            
        #     # Sample at center point
        #     try:
        #         center_point = df.Point(laser_x, laser_y, laser_z)
        #         center_temp = temp_function(center_point)
        #         temperatures.append(center_temp)
        #         valid_points += 1
        #     except RuntimeError:
        #         pass
            
        #     # Sample in concentric circles - FIXED to match bottom surface
        #     for r_frac in np.linspace(0, 1, n_radial):
        #         r = r_frac * laser_radius  # REMOVED the *10*4 multiplier!
                
        #         if r == 0:
        #             continue  # Already sampled center
                    
        #         # Points on circle
        #         n_theta = max(8, int(2 * np.pi * r / (laser_radius / 5)))
        #         for theta in np.linspace(0, 2 * np.pi, n_theta, endpoint=False):
        #             x = laser_x + r * np.cos(theta)
        #             y = laser_y + r * np.sin(theta)
                    
        #             # Check if point is within mesh bounds
        #             if 0 <= x <= L and 0 <= y <= W:
        #                 try:
        #                     point = df.Point(x, y, laser_z)
        #                     temp = temp_function(point)
        #                     temperatures.append(temp)
        #                     valid_points += 1
        #                 except RuntimeError:
        #                     continue
            
        #     if valid_points == 0:
        #         return {
        #             'avg_temp': self.parameters['T_ambient'],
        #             'min_temp': self.parameters['T_ambient'],
        #             'max_temp': self.parameters['T_ambient'],
        #             'num_points': 0,
        #             'std_temp': 0.0,
        #             'sampling_radius_mm': laser_radius * 1000  # Actual laser radius
        #         }
            
        #     temperatures = np.array(temperatures)
            
        #     return {
        #         'avg_temp': np.mean(temperatures),
        #         'min_temp': np.min(temperatures),
        #         'max_temp': np.max(temperatures),
        #         'num_points': valid_points,
        #         'std_temp': np.std(temperatures),
        #         'sampling_radius_mm': laser_radius * 1000  # Actual laser radius
        #     }

        def get_average_surface_temperature_in_laser_spot(self, temp_function=None, custom_radius_mm=None):
            """
            Area-weighted average temperature of the top (laser-side) surface inside
            a disk centred on the laser.

            Uses the lumped boundary-area weights w_i = integral(phi_i ds_top) of the
            P1 nodes on the top surface, so it is the discrete surface integral of T
            over the disk divided by the disk area. Weights are cached per
            (mesh size, radius, laser position) and rebuilt automatically after AMR.
            """
            if temp_function is None:
                temp_function = self.u
            if temp_function is None:
                return {'avg_temp': self.parameters['T_ambient'], 'num_points': 0}

            L = self.parameters['length']
            W = self.parameters['width']
            H = self.parameters['height']
            radius = (custom_radius_mm / 1000.0 if custom_radius_mm is not None
                    else self.parameters['beam_radius'])
            laser_x = float(self.parameters.get('laser_x_position', L / 2))
            laser_y = float(self.parameters.get('laser_y_position', W / 2))

            V = temp_function.function_space()
            key = (V.dim(), round(radius, 12), round(laser_x, 9), round(laser_y, 9))
            cache = getattr(self, '_spot_cache', None)
            if cache is None:
                cache = self._spot_cache = {}

            if key not in cache:
                coords = V.tabulate_dof_coordinates().reshape(-1, 3)
                r = np.hypot(coords[:, 0] - laser_x, coords[:, 1] - laser_y)

                try:
                    w = df.assemble(df.TestFunction(V) * self.ds_top).get_local()
                except Exception:
                    # fallback: unweighted nodes on the top face
                    w = (np.abs(coords[:, 2] - H) < 1e-9).astype(float)

                mask = (w > 0) & (r <= radius)
                if not np.any(mask):
                    # radius smaller than node spacing: use the nearest top node
                    top = np.flatnonzero(w > 0)
                    mask = np.zeros_like(w, dtype=bool)
                    mask[top[np.argmin(r[top])]] = True
                cache.clear()                      # keep only the current mesh
                cache[key] = (np.flatnonzero(mask), w[mask])

            idx, wts = cache[key]
            vals = temp_function.vector().get_local()[idx]
            avg = float(np.dot(wts, vals) / wts.sum())
            std = float(np.sqrt(np.dot(wts, (vals - avg) ** 2) / wts.sum()))

            return {
                'avg_temp': avg,
                'min_temp': float(vals.min()),
                'max_temp': float(vals.max()),
                'num_points': int(len(idx)),
                'std_temp': std,
                'sampling_radius_mm': radius * 1000.0,
            }
        
        def plot_results(self, results, axes):
            """
            Plots for 3D FEniCS simulation with power scaling.
            Shows surface heat maps, cross-sections, and average laser spot temperatures.
            """
            if not results:
                return

            print(f"DEBUG: Received {len(axes)} axes")  # Add this line

            ax1 = axes[0] if len(axes) > 0 else None
            ax2 = axes[1] if len(axes) > 1 else None
            ax3 = axes[2] if len(axes) > 2 else None
            ax4 = axes[3] if len(axes) > 3 else None
            ax5 = axes[4] if len(axes) > 4 else None
            ax6 = axes[5] if len(axes) > 5 else None 
            print(f"DEBUG: ax6 is {ax6}")  # Add this line

            # ax1, ax2, ax3, ax4, ax5, ax6 = axes
            if len(axes) >= 6:
                ax1, ax2, ax3, ax4, ax5, ax6 = axes[:6]
            else:
                ax1, ax2, ax3, ax4, ax5 = axes[:5]
                ax6 = None

            for ax in axes:
                if ax is not None:
                    ax.clear()

            # Store reference to colorbars if not exists
            if not hasattr(self, 'colorbars'):
                self.colorbars = []
            
            # Clear any existing colorbars
            for cbar in self.colorbars:
                try:
                    cbar.remove()
                except:
                    pass
            self.colorbars.clear()
            
            # Get final temperature function
            final_temp_func = results.get('final_temperature_function', None)
            
            # Plot 1: Surface temperature heat map (TOP SURFACE - LASER SIDE)
            ax1.clear()
            if final_temp_func is not None:
                try:
                    surface_data = self.extract_surface_temperature_from_function(final_temp_func)
                    if surface_data:
                        X, Y = surface_data['X'], surface_data['Y']
                        surface_temp = surface_data['temperature']
                        
                        im = ax1.contourf(X*1000, Y*1000, surface_temp, levels=50, cmap='hot')
                        try:
                            cbar = plt.colorbar(im, ax=ax1, label='Temperature (K)', shrink=0.8)
                            self.colorbars.append(cbar)
                        except:
                            pass
                        
                        # Add melting contour if applicable
                        T_melt = self.parameters['T_melt']
                        if np.max(surface_temp) > T_melt:
                            ax1.contour(X*1000, Y*1000, surface_temp, levels=[T_melt], 
                                    colors='cyan', linewidths=2, linestyles='--')
                        
                        ax1.set_xlabel('X (mm)')
                        ax1.set_ylabel('Y (mm)')
                        ax1.set_title('Temperature On Laser Side Surface')
                        ax1.set_aspect('equal')
                    else:
                        ax1.set_title('Surface Temperature - No Data Available')
                except Exception as e:
                    ax1.set_title('Surface Temperature - Error')
            else:
                ax1.set_title('Surface Temperature - No Temperature Function')
            
            # Plot 2: BOTTOM SURFACE temperature heat map (NEW)
            ax2.clear()
            if final_temp_func is not None:
                try:
                    result = self.extract_bottom_surface_temperature_from_function(final_temp_func)
                    if result is not None:
                        X, Y, temp_surface = result
                        
                        im = ax2.contourf(X*1000, Y*1000, temp_surface, levels=50, cmap='hot')
                        ax2.set_xlabel('X (mm)')
                        ax2.set_ylabel('Y (mm)')
                        ax2.set_title('Temp Opposite Laser Side')
                        ax2.set_aspect('equal')
                        
                        # Add colorbar
                        try:
                            cbar = plt.colorbar(im, ax=ax2, label='Temperature (K)', shrink=0.8)
                            self.colorbars.append(cbar)
                        except:
                            pass
                        
                        # Add temperature info
                        temp_min = np.min(temp_surface)
                        temp_max = np.max(temp_surface)
                        temp_info = f'Range: {temp_min:.1f} - {temp_max:.1f} K'
                        props = dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7)
                        ax2.text(0.02, 0.98, temp_info, transform=ax2.transAxes, fontsize=9,
                                verticalalignment='top', bbox=props)
                    else:
                        ax2.set_title('Bottom Surface - No Data Available')
                except Exception as e:
                    ax2.set_title('Bottom Surface - Error')
                    print(f"Error plotting bottom surface: {e}")
            else:
                ax2.set_title('Bottom Surface - No Temperature Function')
            
            # Plot 3: X-Z Cross-section
            ax3.clear()
            if final_temp_func is not None:
                try:
                    self.plot_xz_cross_section_from_function(ax3, final_temp_func)
                except Exception as e:
                    ax3.set_title('X-Z Cross-Section - Error')
            else:
                ax3.set_title('X-Z Cross-Section - No Data Available')
            
            # Plot 4: Y-Z Cross-section  
            ax4.clear()
            if final_temp_func is not None:
                try:
                    self.plot_yz_cross_section_from_function(ax4, final_temp_func)
                except Exception as e:
                    ax4.set_title('Y-Z Cross-Section - Error')
            else:
                ax4.set_title('Y-Z Cross-Section - No Data Available')
            
            # ============================================================
            # Plot 5: Temperature vs Time (3 curves)
            # ============================================================
            ax5.clear()
            
            if 'times' not in results or len(results['times']) == 0:
                ax5.set_title('No Time Data Available')
            else:
                times = results['times']
                beam_radius_mm = self.parameters['beam_radius'] * 1000

                if 'laser_spot_max_temperatures' in results and len(results['laser_spot_max_temperatures']) == len(times):
                    ax5.plot(times, results['laser_spot_max_temperatures'], 'r-', 
                            linewidth=2.5, label='Max Temp (laser spot)')
                
                # 1. MAX TEMPERATURE (global maximum)
                if 'max_temperatures' in results and len(results['max_temperatures']) == len(times):
                    ax5.plot(times, results['max_temperatures'], 'r-', 
                            linewidth=2.5, label='Max Temp (global)')
                
                # 2. BOTTOM SURFACE - average temp opposite laser
                if 'avg_temperatures_opposite_laser' in results and len(results['avg_temperatures_opposite_laser']) == len(times):
                    ax5.plot(times, results['avg_temperatures_opposite_laser'], 'b-', 
                            linewidth=2, label='Avg Temp (bottom surface)')
                
                # # 3. OUTSIDE LASER SPOT - annular region average (NEW!)
                # if 'avg_temp_outside_laser' in results and len(results['avg_temp_outside_laser']) == len(times):
                #     ax5.plot(times, results['avg_temp_outside_laser'], 'g--', 
                #             linewidth=2, label=f'Avg Temp (= 0-1.5mm)')
                    
                # if 'laser_spot_pyrometer_temperatures' in results and len(results['laser_spot_pyrometer_temperatures']) == len(times):
                #     ax5.plot(times, results['laser_spot_pyrometer_temperatures'], 'm-', 
                #             linewidth=2.5, label='Pyrometer Reading (ε-corrected)', linestyle='--')
                
                # Styling
                ax5.set_xlabel('Time (s)', fontsize=11)
                ax5.set_ylabel('Temperature (K)', fontsize=11)
                ax5.set_title('Temperature Evolution')
                ax5.grid(True, alpha=0.3)
                ax5.legend(loc='best', fontsize=10)
                
                # Add ambient reference line
                T_ambient = self.parameters.get('T_ambient', 298)
                ax5.axhline(y=T_ambient, color='gray', linestyle=':', alpha=0.5)

            # Plot 5: Temperature vs time - AVERAGE LASER SPOT TEMPERATURES
            # ax5.clear()
            
            # if 'times' not in results or len(results['times']) == 0:
            #     ax5.set_title('No Time Data Available')
            #     return
                
            # times = results['times']
            
            # # Plot average surface temperatures in laser spot (main curve)
            # if 'avg_surface_temperatures' in results and len(results['avg_surface_temperatures']) == len(times):
            #     ax5.plot(times, results['avg_surface_temperatures'], 'r-', 
            #             linewidth=3, label='Average Surface Temp (Laser Spot)')
            
            # # Plot pyrometer reading (what you'd actually measure)
            # # if 'laser_spot_pyrometer_temperatures' in results and len(results['laser_spot_pyrometer_temperatures']) == len(times):
            # #     ax5.plot(times, results['laser_spot_pyrometer_temperatures'], 'b-', 
            # #             linewidth=2, label='Pyrometer Reading', linestyle='--')
            
            # # Plot global max for reference (thinner line)
            # if 'max_temperatures' in results and len(results['max_temperatures']) == len(times):
            #     ax5.plot(times, results['max_temperatures'], 'g-', 
            #             linewidth=1.5, label='Global Max Temperature', alpha=0.7)
                
            #         # ADD THIS: Plot bottom surface maximum temperature
            # if 'avg_temperatures_opposite_laser' in results and len(results['avg_temperatures_opposite_laser']) == len(times):
            #     ax5.plot(times, results['avg_temperatures_opposite_laser'], 'm-', 
            #             linewidth=2, label='Avg Bottom Temp (Laser Spot)', linestyle=':')
            
            # # Add setpoint if using temperature control
            # # if 'setpoint_temperatures' in results and len(results['setpoint_temperatures']) > 0:
            # #     setpoint_times = times[:len(results['setpoint_temperatures'])]
            # #     ax5.plot(setpoint_times, results['setpoint_temperatures'], 'k--', 
            # #             label='Temperature Setpoint', linewidth=2, alpha=0.7)
            
            # # Styling
            # ax5.set_xlabel('Time (s)', fontsize=12)
            # ax5.set_ylabel('Temperature (K)', fontsize=12)
            # ax5.set_title('Temperature vs Time')
            # ax5.grid(True, alpha=0.3)
            # ax5.legend(loc = 'best')

            # ============================================================
            # Plot 6: ZOOMED X-Z Cross-Section (±1.5mm around laser) - NEW!
            # ============================================================
            if ax6 is not None:
                ax6.clear()
                print("DEBUG: Plotting to ax6...")  # Add this debug line
                if final_temp_func is not None:
                    try:
                        self.plot_zoomed_xz_cross_section(ax6, final_temp_func)
                        print("DEBUG: ax6 plot completed")  # Add this
                    except Exception as e:
                        print(f"DEBUG: ax6 error: {e}")  # Add this
                        import traceback
                        traceback.print_exc()
                        ax6.set_title(f'Zoomed X-Z - Error: {e}')
                else:
                    ax6.set_title('Zoomed X-Z - No Data')
                    print("DEBUG: ax6 - no temp function")  # Add this
            else:
                print("DEBUG: ax6 is None!")  # Add this

        def get_average_temperature_outside_laser_spot(self, temp_function=None, 
                                                    inner_radius_mm=0, 
                                                    outer_radius_mm=0.5):
            """
            Calculate average temperature on the top surface in an annular region
            OUTSIDE the laser spot.
            
            Parameters:
            -----------
            temp_function : FEniCS Function
                Temperature field (uses self.u if None)
            inner_radius_mm : float
                Inner radius in mm (defaults to beam_radius if None)
            outer_radius_mm : float
                Outer radius in mm (default 1.5mm)
            
            Returns:
            --------
            float : Average temperature in the annular region
            """
            if temp_function is None:
                temp_function = self.u
            
            if temp_function is None:
                return self.parameters['T_ambient']
            
            # Get parameters
            L = self.parameters['length']
            W = self.parameters['width']
            H = self.parameters['height']
            
            # Inner radius: use beam_radius if not specified
            # if inner_radius_mm is None:
            #     inner_radius = self.parameters['beam_radius']
            # else:
            #     inner_radius = inner_radius_mm / 1000.0  # Convert mm to m
            inner_radius = inner_radius_mm / 1000.0 if inner_radius_mm else 0  # 0 or None → include center


            # Outer radius
            outer_radius = outer_radius_mm / 1000.0  # Convert mm to m
            
            # Laser position
            laser_x = self.parameters.get('laser_x_position', L / 2)
            laser_y = self.parameters.get('laser_y_position', W / 2)
            laser_z = H  # Top surface
            
            # Sample points in the annular region
            temperatures = []
            
            if inner_radius == 0:
                try:
                    center_point = df.Point(laser_x, laser_y, laser_z)
                    center_temp = temp_function(center_point)
                    temperatures.append(center_temp)
                except RuntimeError:
                    pass


            # Sample in concentric circles between inner and outer radius
            n_radial = 15  # Number of radial divisions
            
            for r_frac in np.linspace(0, 1, n_radial + 1):
                # Radius between inner and outer
                r = inner_radius + r_frac * (outer_radius - inner_radius)
                
                if r <= inner_radius:
                    continue  # Skip points inside inner radius
                
                # Number of angular points (more for larger circles)
                # n_angular = max(12, int(2 * np.pi * r / (inner_radius / 3)))
                n_angular = max(12, int(2 * np.pi * r / (outer_radius / 10)))

                for theta in np.linspace(0, 2 * np.pi, n_angular, endpoint=False):
                    x = laser_x + r * np.cos(theta)
                    y = laser_y + r * np.sin(theta)
                    
                    # Check if point is within domain
                    if 0 <= x <= L and 0 <= y <= W:
                        try:
                            point = df.Point(x, y, laser_z)
                            temp = temp_function(point)
                            temperatures.append(temp)
                        except RuntimeError:
                            pass
            
            # Calculate average
            if temperatures:
                avg_temp = np.mean(temperatures)
            else:
                avg_temp = self.parameters['T_ambient']
            
            return avg_temp

        def plot_zoomed_xz_cross_section(self, ax, temp_function, zoom_half_width_mm=1.5):
            """
            Plot zoomed X-Z cross section centered on laser.
            
            Parameters:
            -----------
            ax : matplotlib axis
            temp_function : FEniCS Function
                Temperature field
            zoom_half_width_mm : float
                Half-width of zoom region in mm (default ±1.5mm)
            """
            import numpy as np
            import dolfin as df
            
            # Get parameters from self.parameters (no need to pass them in!)
            L = self.parameters['length']
            W = self.parameters['width']
            H = self.parameters['height']
            laser_x = self.parameters.get('laser_x_position', L/2)
            laser_y = self.parameters.get('laser_y_position', W/2)
            beam_radius = self.parameters['beam_radius']
            
            # Convert zoom width to meters
            zoom_radius = zoom_half_width_mm * 1e-3
            
            # Define zoom region
            x_min = max(0, laser_x - zoom_radius)
            x_max = min(L, laser_x + zoom_radius)
            
            # High resolution for zoomed view
            nx = 100  # Points in X
            nz = 50   # Points in Z
            
            # Create grid
            x = np.linspace(x_min, x_max, nx)
            z = np.linspace(0, H, nz)
            X, Z = np.meshgrid(x, z)
            
            # Sample temperature at y = laser_y (through beam center)
            temp_values = np.zeros_like(X)
            
            for i in range(nz):
                for j in range(nx):
                    try:
                        point = df.Point(X[i, j], laser_y, Z[i, j])
                        temp_values[i, j] = temp_function(point)
                    except RuntimeError:
                        temp_values[i, j] = np.nan
            
            # Convert to mm for plotting, Z to microns for better visibility
            X_mm = (X - laser_x) * 1000  # Center on laser, convert to mm
            Z_um = Z * 1e6               # Convert to microns
            
            # Plot filled contour
            levels = 50
            im = ax.contourf(X_mm, Z_um, temp_values, levels=levels, cmap='hot')
            
            # Add colorbar
            try:
                cbar = plt.colorbar(im, ax=ax, label='Temperature (K)', shrink=0.8)
                if hasattr(self, 'colorbars'):
                    self.colorbars.append(cbar)
            except:
                pass
            
            # Mark beam boundaries
            beam_left_mm = -beam_radius * 1000
            beam_right_mm = beam_radius * 1000
            ax.axvline(beam_left_mm, color='white', linestyle='--', linewidth=2, alpha=0.8)
            ax.axvline(beam_right_mm, color='white', linestyle='--', linewidth=2, alpha=0.8)
            
            # Add beam region shading at top
            ax.axvspan(beam_left_mm, beam_right_mm, ymin=0.95, ymax=1.0, 
                    color='cyan', alpha=0.5, label='Beam')
            
            # Add melting temperature contour if applicable
            T_melt = self.parameters.get('T_melt', 1811)
            if np.nanmax(temp_values) > T_melt:
                cs = ax.contour(X_mm, Z_um, temp_values, levels=[T_melt], 
                            colors='cyan', linewidths=2, linestyles='-')
                ax.clabel(cs, inline=True, fontsize=8, fmt=f'{T_melt:.0f}K')
            
            # Add temperature annotations
            temp_min = np.nanmin(temp_values)
            temp_max = np.nanmax(temp_values)
            temp_info = f'T: {temp_min:.0f} - {temp_max:.0f} K'
            ax.text(0.02, 0.98, temp_info, transform=ax.transAxes, fontsize=9,
                    verticalalignment='top', color='white',
                    bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
            
            # Labels and formatting
            ax.set_xlabel('X - X_laser (mm)', fontsize=10)
            ax.set_ylabel('Z (μm)', fontsize=10)
            ax.set_title(f'Zoomed X-Z Section (±{zoom_half_width_mm:.1f}mm)', fontsize=11)
            
            # Set aspect ratio - don't use 'equal' since units differ
            ax.set_aspect('auto')
            
            # Invert Y-axis so top surface is at top
            ax.invert_yaxis()
            
            ax.grid(True, alpha=0.3, color='white')
        
        def extract_surface_temperature_from_function(self, temp_function):
            """Extract temperature on the top surface using provided function"""
            if temp_function is None:
                return None
            
            # Get geometry parameters
            L = self.parameters['length']
            W = self.parameters['width']
            H = self.parameters['height']
            
            # Create surface grid
            nx = ny = 50
            x = np.linspace(0, L, nx)
            y = np.linspace(0, W, ny)
            X, Y = np.meshgrid(x, y)
            
            # Extract temperature at each surface point
            surface_temp = np.zeros((ny, nx))
            
            for i in range(ny):
                for j in range(nx):
                    try:
                        # Point on top surface (z = H)
                        point = df.Point(X[i, j], Y[i, j], H)
                        surface_temp[i, j] = temp_function(point)
                    except RuntimeError:
                        # Point outside mesh domain
                        surface_temp[i, j] = self.parameters['T_ambient']
            
            return {
                'x': x,
                'y': y,
                'X': X,
                'Y': Y,
                'temperature': surface_temp
            }

        def extract_bottom_surface_temperature_from_function(self, temp_function):
            """Extract temperature on the bottom surface (z=0) using provided function"""
            if temp_function is None:
                return None
            
            # Get geometry parameters
            L = self.parameters['length']
            W = self.parameters['width']
            
            # Create surface grid
            nx = ny = 50
            x = np.linspace(0, L, nx)
            y = np.linspace(0, W, ny)
            X, Y = np.meshgrid(x, y)
            
            # Extract temperature at z = 0 (bottom surface)
            temp_surface = np.zeros((ny, nx))
            
            for i in range(ny):
                for j in range(nx):
                    try:
                        point = df.Point(X[i, j], Y[i, j], 0.0)  # z = 0 for bottom
                        temp_surface[i, j] = temp_function(point)
                    except RuntimeError:
                        temp_surface[i, j] = self.parameters['T_ambient']
            
            return X, Y, temp_surface

        def plot_xz_cross_section_from_function(self, ax, temp_function):
            """Plot X-Z cross section at Y=W/2"""
            if temp_function is None:
                return
            
            L = self.parameters['length']
            W = self.parameters['width']
            H = self.parameters['height']
            
            # Create grid for cross-section
            nx = 100
            nz = 50
            x = np.linspace(0, L, nx)
            z = np.linspace(0, H, nz)
            X, Z = np.meshgrid(x, z)
            
            # Extract temperature at y = W/2
            y_mid = W / 2
            temp_cross = np.zeros((nz, nx))
            
            for i in range(nz):
                for j in range(nx):
                    try:
                        point = df.Point(X[i, j], y_mid, Z[i, j])
                        temp_cross[i, j] = temp_function(point)
                    except RuntimeError:
                        temp_cross[i, j] = self.parameters['T_ambient']
            
            # Plot with Z-axis in microns
            im = ax.contourf(X*1000, Z*1e6, temp_cross, levels=50, cmap='hot')  # Z in microns
            
            # Add colorbar
            try:
                cbar = plt.colorbar(im, ax=ax, label='Temperature (K)')
                self.colorbars.append(cbar)
            except:
                pass
            
            ax.set_xlabel('X (mm)')
            ax.set_ylabel('Z (μm)')  # Changed to microns
            ax.set_title('X-Z Cross-Section at Y=W/2')
            ax.set_aspect('auto')  # Don't force equal aspect ratio
            
            # Add temperature info
            temp_min = np.min(temp_cross)
            temp_max = np.max(temp_cross)
            temp_info = f'Range: {temp_min:.1f} - {temp_max:.1f} K'
            props = dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7)
            ax.text(0.02, 0.98, temp_info, transform=ax.transAxes, fontsize=9,
                    verticalalignment='top', bbox=props)

        def plot_yz_cross_section_from_function(self, ax, temp_function):
            """Plot Y-Z cross section at X=L/2"""
            if temp_function is None:
                return
            
            L = self.parameters['length']
            W = self.parameters['width']
            H = self.parameters['height']
            
            # Create grid for cross-section
            ny = 100
            nz = 50
            y = np.linspace(0, W, ny)
            z = np.linspace(0, H, nz)
            Y, Z = np.meshgrid(y, z)
            
            # Extract temperature at x = L/2
            x_mid = L / 2
            temp_cross = np.zeros((nz, ny))
            
            for i in range(nz):
                for j in range(ny):
                    try:
                        point = df.Point(x_mid, Y[i, j], Z[i, j])
                        temp_cross[i, j] = temp_function(point)
                    except RuntimeError:
                        temp_cross[i, j] = self.parameters['T_ambient']
            
            # Plot with Z-axis in microns
            im = ax.contourf(Y*1000, Z*1e6, temp_cross, levels=50, cmap='hot')  # Z in microns
            
            # Add colorbar
            try:
                cbar = plt.colorbar(im, ax=ax, label='Temperature (K)')
                self.colorbars.append(cbar)
            except:
                pass
            
            ax.set_xlabel('Y (mm)')
            ax.set_ylabel('Z (μm)')  # Changed to microns
            ax.set_title('Y-Z Cross-Section at X=L/2')
            ax.set_aspect('auto')  # Don't force equal aspect ratio
            
            # Add temperature info
            temp_min = np.min(temp_cross)
            temp_max = np.max(temp_cross)
            temp_info = f'Range: {temp_min:.1f} - {temp_max:.1f} K'
            props = dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7)
            ax.text(0.02, 0.98, temp_info, transform=ax.transAxes, fontsize=9,
                    verticalalignment='top', bbox=props)

        def validate_parameters(self):
            """Validate parameters specific to laser heating simulation"""
            errors = []
            print(f"DEBUG: Validating parameters: {self.parameters}")
        
            # Check if peak_laser_power exists and is positive
            if 'peak_laser_power' not in self.parameters:
                errors.append("Missing parameter: peak_laser_power")
            elif self.parameters['peak_laser_power'] <= 0:
                errors.append(f"peak_laser_power must be positive, got: {self.parameters['peak_laser_power']}")
        
            # Check required parameters
            required = ['k', 'rho', 'cp', 'T_ambient', 'peak_laser_power', 'beam_radius',
                    'absorptivity', 'length', 'width', 'height', 'total_time', 'dt']
            
            for param in required:
                if param not in self.parameters:
                    errors.append(f"Missing parameter: {param}")
                    
            # Check positive values
            positive_params = ['k', 'rho', 'cp', 'peak_laser_power', 'beam_radius',
                            'length', 'width', 'height', 'total_time', 'dt']
            
            for param in positive_params:
                if param in self.parameters and self.parameters[param] <= 0:
                    errors.append(f"Parameter {param} must be positive")
                    
            # Check ranges
            if 'absorptivity' in self.parameters:
                if not (0 <= self.parameters['absorptivity'] <= 1):
                    errors.append("Absorptivity must be between 0 and 1")
                    
            return errors

        def cleanup(self):
            """Clean up resources to free memory"""
            # Call parent cleanup
            super().cleanup()
            
            # Clean up laser-specific attributes
            if hasattr(self, 'laser_source'):
                del self.laser_source
            if hasattr(self, 'F'):
                del self.F
            if hasattr(self, 'bcs'):
                del self.bcs
    