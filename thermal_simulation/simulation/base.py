
"""
Base class for all thermal simulations with optimized solver configurations
"""
import json
import numpy as np

class SimulationBase:
    """Base class for all thermal simulations"""
    
    def __init__(self):
        self.parameters = {}
        self.results = None
        self.stop_requested = False
        self.solver_profile = 'balanced'  # Default profile
        
    def set_parameters(self, params):
        """Set simulation parameters"""
        self.parameters.update(params)
        
        # Set solver profile if specified
        if 'solver_profile' in params:
            self.solver_profile = params['solver_profile']
        
    def get_parameters(self):
        """Get current parameters"""
        return self.parameters.copy()
        
    def validate_parameters(self):
        """Validate simulation parameters"""
        errors = []
        # Override in subclasses
        return errors
        
    def stop(self):
        """Request simulation stop"""
        self.stop_requested = True
        
    def run(self, progress_callback=None):
        """Run simulation - override in subclasses"""
        raise NotImplementedError("Subclasses must implement run method")
        
    def plot_results(self, results, axes):
        """Plot results - override in subclasses"""
        raise NotImplementedError("Subclasses must implement plot_results method")
        
    def save_results(self, results, filename):
        """Save results to file"""
        # Convert numpy arrays and FEniCS objects to serializable format
        def convert_for_json(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif hasattr(obj, '__class__') and 'dolfin' in str(obj.__class__):
                # Skip FEniCS function objects
                return None
            elif isinstance(obj, dict):
                return {k: convert_for_json(v) for k, v in obj.items() if v is not None}
            elif isinstance(obj, list):
                return [convert_for_json(item) for item in obj]
            else:
                return obj
        
        # Remove non-serializable items
        serializable_results = {}
        for key, value in results.items():
            if key == 'final_temperature_function':
                continue  # Skip FEniCS function
            converted = convert_for_json(value)
            if converted is not None:
                serializable_results[key] = converted
        
        with open(filename, 'w') as f:
            json.dump({
                'parameters': self.parameters,
                'results': serializable_results
            }, f, indent=2)
            
    def load_config(self, filename):
        """Load configuration from file"""
        with open(filename, 'r') as f:
            config = json.load(f)
        
        if 'parameters' in config:
            self.set_parameters(config['parameters'])
            
    def cleanup(self):
        """Clean up resources to free memory"""
        if hasattr(self, 'mesh'):
            del self.mesh
        if hasattr(self, 'V'):
            del self.V
        if hasattr(self, 'u'):
            del self.u
        if hasattr(self, 'u_n'):
            del self.u_n

    def verify_solver_consistency(self, other_simulation):
        """Verify that two simulations use the same solver parameters"""
        my_params = self.get_default_solver_params()
        other_params = other_simulation.get_default_solver_params()
        
        def compare_dicts(d1, d2, path=""):
            differences = []
            for key in set(d1.keys()) | set(d2.keys()):
                if key not in d1:
                    differences.append(f"{path}.{key}: missing in first")
                elif key not in d2:
                    differences.append(f"{path}.{key}: missing in second")
                elif isinstance(d1[key], dict) and isinstance(d2[key], dict):
                    differences.extend(compare_dicts(d1[key], d2[key], f"{path}.{key}"))
                elif d1[key] != d2[key]:
                    differences.append(f"{path}.{key}: {d1[key]} != {d2[key]}")
            return differences
        
        differences = compare_dicts(my_params, other_params)
        
        if differences:
            print("Solver parameter differences found:")
            for diff in differences:
                print(f"  {diff}")
            return False
        else:
            print("✓ Solver parameters are consistent")
            return True

    # ============================================================================
    # SOLVER CONFIGURATION METHODS
    # ============================================================================
    
    @staticmethod
    def get_default_solver_params():
        """Get default solver parameters - OPTIMIZED FOR LONG SIMULATIONS"""
        return {
            'nonlinear_solver': 'newton',
            'newton_solver': {
                'linear_solver': 'mumps',
                'relative_tolerance': 1e-6,      # Relaxed from 1e-9
                'absolute_tolerance': 1e-7,      # Relaxed from 1e-10
                'maximum_iterations': 50,        # Reduced from 100
                'preconditioner': 'default',
                'relaxation_parameter': 0.8,     # Increased from 0.5
                'error_on_nonconvergence': False, # Changed from True
                'convergence_criterion': 'incremental',
                'report': False,                 # Don't spam console
            }
        }
    
    @staticmethod
    def get_solver_params_accurate():
        """High accuracy solver - use for validation/short simulations"""
        return {
            'nonlinear_solver': 'newton',
            'newton_solver': {
                'linear_solver': 'mumps',
                'relative_tolerance': 1e-9,
                'absolute_tolerance': 1e-10,
                'maximum_iterations': 100,
                'preconditioner': 'default',
                'relaxation_parameter': 0.5,
                'error_on_nonconvergence': True,
                'convergence_criterion': 'incremental',
                'report': True,
            }
        }
    
    @staticmethod
    def get_solver_params_fast():
        """Fast solver - use for long simulations/parameter studies"""
        return {
            'nonlinear_solver': 'newton',
            'newton_solver': {
                'linear_solver': 'mumps',
                'relative_tolerance': 1e-5,
                'absolute_tolerance': 1e-6,
                'maximum_iterations': 30,
                'preconditioner': 'default',
                'relaxation_parameter': 0.9,
                'error_on_nonconvergence': False,
                'convergence_criterion': 'incremental',
                'report': False,
            }
        }
    
    @staticmethod
    def get_solver_params_iterative():
        """Iterative solver - use for large meshes (>50k cells)"""
        return {
            'nonlinear_solver': 'newton',
            'newton_solver': {
                'linear_solver': 'gmres',
                'preconditioner': 'ilu',
                'relative_tolerance': 1e-6,
                'absolute_tolerance': 1e-7,
                'maximum_iterations': 50,
                'relaxation_parameter': 0.8,
                'krylov_solver': {
                    'relative_tolerance': 1e-6,
                    'absolute_tolerance': 1e-8,
                    'maximum_iterations': 1000,
                    'monitor_convergence': False,
                    'nonzero_initial_guess': True,
                },
                'error_on_nonconvergence': False,
                'convergence_criterion': 'incremental',
                'report': False,
            }
        }
    
    @staticmethod
    def get_solver_params_by_profile(profile='balanced'):
        """
        Get solver parameters by profile name
        
        Parameters:
        -----------
        profile : str
            'accurate' - Tight tolerances, for validation
            'balanced' - Good accuracy, reasonable speed (default)
            'fast' - Relaxed tolerances, for long simulations
            'iterative' - For large meshes
        """
        profiles = {
            'accurate': SimulationBase.get_solver_params_accurate(),
            'balanced': SimulationBase.get_default_solver_params(),
            'fast': SimulationBase.get_solver_params_fast(),
            'iterative': SimulationBase.get_solver_params_iterative(),
        }
        
        if profile not in profiles:
            print(f"Warning: Unknown profile '{profile}', using 'balanced'")
            profile = 'balanced'
        
        return profiles[profile]
    
    def get_adaptive_solver_params(self, t_real, power, max_temp_change, mesh_size):
        """
        Get solver parameters that adapt based on simulation state
        
        Parameters:
        -----------
        t_real : float
            Current real time (seconds)
        power : float
            Current laser power (Watts)
        max_temp_change : float
            Maximum temperature change in last timestep (K)
        mesh_size : int
            Number of cells in mesh
        """
        
        # Choose base profile based on mesh size
        if mesh_size > 100000:
            base_params = self.get_solver_params_iterative()
        else:
            base_params = self.get_default_solver_params()
        
        # Adjust tolerances based on simulation phase
        if power > 100 and max_temp_change > 50:
            # Rapid heating - tighter tolerances
            base_params['newton_solver']['relative_tolerance'] = 1e-7
            base_params['newton_solver']['absolute_tolerance'] = 1e-8
            base_params['newton_solver']['relaxation_parameter'] = 0.7
            
        elif power > 10 and max_temp_change < 10:
            # Steady state - relaxed tolerances
            base_params['newton_solver']['relative_tolerance'] = 1e-5
            base_params['newton_solver']['absolute_tolerance'] = 1e-6
            base_params['newton_solver']['relaxation_parameter'] = 0.9
            
        else:
            # Cooling - very relaxed
            base_params['newton_solver']['relative_tolerance'] = 1e-4
            base_params['newton_solver']['absolute_tolerance'] = 1e-5
            base_params['newton_solver']['relaxation_parameter'] = 1.0
            base_params['newton_solver']['maximum_iterations'] = 20
        
        return base_params
    
    def print_solver_info(self):
        """Print information about current solver configuration"""
        params = self.get_solver_params_by_profile(self.solver_profile)
        
        print(f"\n{'='*70}")
        print(f"SOLVER CONFIGURATION: {self.solver_profile.upper()}")
        print(f"{'='*70}")
        print(f"Nonlinear solver: {params['nonlinear_solver']}")
        
        newton = params['newton_solver']
        print(f"\nNewton solver settings:")
        print(f"  Linear solver:      {newton['linear_solver']}")
        print(f"  Relative tolerance: {newton['relative_tolerance']:.2e}")
        print(f"  Absolute tolerance: {newton['absolute_tolerance']:.2e}")
        print(f"  Max iterations:     {newton['maximum_iterations']}")
        print(f"  Relaxation:         {newton['relaxation_parameter']}")
        print(f"  Error on failure:   {newton['error_on_nonconvergence']}")
        
        if newton['linear_solver'] == 'gmres':
            krylov = newton.get('krylov_solver', {})
            print(f"\nKrylov solver settings:")
            print(f"  Relative tolerance: {krylov.get('relative_tolerance', 'N/A')}")
            print(f"  Max iterations:     {krylov.get('maximum_iterations', 'N/A')}")
        
        print(f"{'='*70}\n")
    
    @staticmethod
    def estimate_speedup(profile_from='accurate', profile_to='fast'):
        """Estimate speedup from changing solver profile"""
        speedups = {
            ('accurate', 'balanced'): 2.5,
            ('accurate', 'fast'): 4.0,
            ('accurate', 'iterative'): 3.0,
            ('balanced', 'fast'): 1.6,
            ('balanced', 'iterative'): 1.2,
            ('fast', 'iterative'): 0.8,
        }
        
        key = (profile_from, profile_to)
        if key in speedups:
            return speedups[key]
        elif (profile_to, profile_from) in speedups:
            return 1.0 / speedups[(profile_to, profile_from)]
        else:
            return 1.0