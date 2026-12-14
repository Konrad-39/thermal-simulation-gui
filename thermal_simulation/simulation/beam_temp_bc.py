# beam_temp_bc.py
"""
Beam-shaped temperature boundary condition simulation with programmable profiles.
Uses graded mesh and adaptive time stepping from laser heating simulation.
"""

import numpy as np
from fenics import *
import dolfin as df
from scipy.interpolate import interp1d
from .base import SimulationBase
from .timestep import TimeSteppingSolver
from .Mesh import ThermalMesh
import matplotlib.pyplot as plt

class CircularTemperatureBC(df.UserExpression):
    """Circular uniform temperature distribution for boundary condition"""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.peak_temp = 298.0
        self.ambient_temp = 298.0
        self.center_x = 0.0
        self.center_y = 0.0
        self.beam_radius = 0.001
        
    def set_parameters(self, peak_temp, ambient_temp, center_x, center_y, beam_radius):
        """Update temperature distribution parameters"""
        self.peak_temp = peak_temp
        self.ambient_temp = ambient_temp
        self.center_x = center_x
        self.center_y = center_y
        self.beam_radius = beam_radius
        
    def eval(self, value, x):
        """Evaluate temperature at position x"""
        # Distance from beam center
        r = np.sqrt((x[0] - self.center_x)**2 + (x[1] - self.center_y)**2)
        
        # Uniform temperature within beam radius, ambient outside
        if r <= self.beam_radius:
            value[0] = self.peak_temp
        else:
            value[0] = self.ambient_temp
        
    def value_shape(self):
        return ()

class BeamTempBCSimulation(SimulationBase):
    """Simulation with circular uniform temperature boundary condition"""
    
    def __init__(self):
        super().__init__()
        self.default_parameters = {
            # Material properties
            'k': 45.0,           # W/m·K
            'rho': 7850.0,       # kg/m³
            'cp': 460.0,         # J/kg·K
            'T_ambient': 298.0,  # K
            
            # Geometry
            'length': 0.01,      # m
            'width': 0.01,       # m
            'height': 0.002,     # m
            'mesh_resolution': 32,
            
            # Beam parameters
            'beam_radius': 0.0005,     # m
            'beam_x_position': None,   # None = center
            'beam_y_position': None,   # None = center
            
            # Temperature profile
            'temp_profile_type': 'programmable',  # 'constant', 'from_file', 'programmable'
            'peak_temperature': 1000.0,  # K (for constant mode)
            'temp_profile_file': '',      # For from_file mode
            
            # Programmable profile (will be set by GUI)
            'profile_segments': [],  # List of dicts with target_temp, ramp_rate, hold_time
            'initial_temperature': 298.0,
            
            # Heat transfer
            'convection_coeff': 10.0,     # W/m²·K
            'emissivity': 0.8,            # Surface emissivity
            'stefan_boltzmann': 5.67e-8,  # W/m²·K⁴
            
            # Simulation
            'total_time': 10.0,           # s
            'dt': 0.001,                  # s
            'output_interval': 10,        # steps
            'output_time_interval': 0.1,  # s
            
            # Mesh parameters (from laser heating)
            'use_graded_mesh': True,
            'cells_across_beam': 4,
            'z_resolution_microns': 10,
            'edge_cell_factor': 10.0,
            'mesh_resolution': 32,

           'max_mesh_cells': 500000,  # Practical limit
            'use_coarse_z_mesh': True,  # Use fewer Z layers

            # Adaptive time stepping
            'use_adaptive_timestep': True,
            'min_dt': 1e-6,
            'max_dt': 0.1,
            
            # AMR parameters
            'use_adaptive_mesh': False,  # Can enable if needed
            'amr_interval': 20,
            'max_cells': 150000,
        }
        self.parameters = self.default_parameters.copy()
        
        # FEniCS objects
        self.mesh = None
        self.V = None
        self.u = None
        self.u_n = None
        self.mesh_handler = None
        self.time_solver = None
        self.ds = None

    def create_practical_mesh(self):
        """Create a mesh that balances accuracy and computational cost"""
        import numpy as np
        from dolfin import Point, BoxMesh, MeshFunction, refine, cells
        
        L = self.parameters['length']
        W = self.parameters['width']
        H = self.parameters['height']
        beam_radius = self.parameters['beam_radius']
        
        # Get beam position
        beam_x = self.parameters.get('beam_x_position', L/2)
        beam_y = self.parameters.get('beam_y_position', W/2)
        if beam_x is None or (isinstance(beam_x, str) and beam_x.lower() == "center"):
            beam_x = L / 2
        if beam_y is None or (isinstance(beam_y, str) and beam_y.lower() == "center"):
            beam_y = W / 2
        
        # For beam temp BC, we don't need as fine a mesh as laser heating
        # Use coarser base mesh
        nx_base = 20  # Fixed reasonable value
        ny_base = 20  # Fixed reasonable value
        nz_base = 10  # Fewer Z layers
        
        print(f"\nCreating practical mesh:")
        print(f"  Domain: {L*1000:.1f} x {W*1000:.1f} x {H*1000:.1f} mm")
        print(f"  Beam radius: {beam_radius*1000:.1f} mm")
        print(f"  Base mesh: {nx_base} x {ny_base} x {nz_base} = {nx_base*ny_base*nz_base:,} cells")
        
        # Create base mesh
        mesh = BoxMesh(Point(0, 0, 0), Point(L, W, H), nx_base, ny_base, nz_base)
        
        # Apply targeted refinement only where needed
        if self.parameters.get('use_graded_mesh', True):
            max_cells = self.parameters.get('max_mesh_cells', 50000)
            
            # Do 2 levels of refinement near beam
            for level in range(2):
                if mesh.num_cells() * 8 > max_cells:
                    print(f"  Stopping refinement at level {level} to stay under {max_cells} cells")
                    break
                    
                cell_markers = MeshFunction("bool", mesh, mesh.topology().dim())
                cell_markers.set_all(False)
                
                cells_marked = 0
                for cell in cells(mesh):
                    midpoint = cell.midpoint()
                    # Distance from beam center (in XY plane)
                    dist_xy = np.sqrt((midpoint.x() - beam_x)**2 + (midpoint.y() - beam_y)**2)
                    # Distance from top surface
                    dist_z = H - midpoint.z()
                    
                    # Only refine very close to beam and top surface
                    if level == 0:
                        # First level: refine beam region and top layer
                        if (dist_xy < beam_radius * 2 and dist_z < H/3):
                            cell_markers[cell] = True
                            cells_marked += 1
                    else:
                        # Second level: only refine very close to beam
                        if (dist_xy < beam_radius * 1.5 and dist_z < H/5):
                            cell_markers[cell] = True
                            cells_marked += 1
                
                if cells_marked > 0:
                    mesh = refine(mesh, cell_markers)
                    print(f"  Refinement level {level+1}: marked {cells_marked} cells → {mesh.num_cells()} total cells")
                else:
                    print(f"  No cells marked for refinement at level {level+1}")
                    break
        
        print(f"  Final mesh: {mesh.num_cells()} cells")
        return mesh

    def setup_temperature_profile(self):
        """Setup temperature vs time profile"""
        profile_type = self.parameters['temp_profile_type']
        
        if profile_type == 'constant':
            # Constant temperature
            times = np.array([0, self.parameters['total_time']])
            temps = np.array([self.parameters['peak_temperature']] * 2)
            
        elif profile_type == 'programmable':
            # Build profile from segments
            times = [0]
            temps = [self.parameters['initial_temperature']]
            
            current_time = 0
            current_temp = self.parameters['initial_temperature']
            
            for segment in self.parameters['profile_segments']:
                target_temp = segment['target_temp']
                ramp_rate = segment['ramp_rate']  # K/s
                hold_time = segment['hold_time']  # s
                
                # Ramp phase
                if ramp_rate > 0:
                    ramp_time = abs(target_temp - current_temp) / ramp_rate
                    times.append(current_time + ramp_time)
                    temps.append(target_temp)
                    current_time += ramp_time
                else:
                    # Instantaneous change
                    times.append(current_time)
                    temps.append(target_temp)
                
                # Hold phase
                if hold_time > 0:
                    times.append(current_time + hold_time)
                    temps.append(target_temp)
                    current_time += hold_time
                
                current_temp = target_temp
            
            times = np.array(times)
            temps = np.array(temps)
            
            # Ensure we have at least initial and final points
            if len(times) == 0:
                times = np.array([0, self.parameters['total_time']])
                temps = np.array([self.parameters['initial_temperature']] * 2)
            
        elif profile_type == 'from_file':
            # Load from file (implement as needed)
            times, temps = self.load_temperature_profile()
            
        else:
            raise ValueError(f"Unknown temperature profile type: {profile_type}")
        
        # Create interpolator
        self.temperature_interpolator = interp1d(
            times, temps, 
            kind='linear',
            bounds_error=False,
            fill_value=(temps[0], temps[-1])
        )
        
        print(f"Temperature profile created with {len(times)} points")
        print(f"Time range: {times[0]:.1f} - {times[-1]:.1f} s")
        print(f"Temperature range: {temps.min():.1f} - {temps.max():.1f} K")
        
        return times, temps
    
    # Modified beam_temp_bc.py - using solver parameters from base.py

    def run(self, progress_callback=None):
        """Run the beam temperature BC simulation"""
        print("\n=== Beam Temperature BC Simulation ===")
        
        # Setup temperature profile
        profile_times, profile_temps = self.setup_temperature_profile()
        
        # Create practical mesh
        self.mesh = self.create_practical_mesh()
        print(f"Mesh created: {self.mesh.num_cells()} cells")
        
        # Initialize mesh handler with the created mesh
        self.mesh_handler = ThermalMesh(self.parameters)
        self.mesh_handler.mesh = self.mesh  # Set the mesh in handler
        
        # Create boundary markers
        boundaries = df.MeshFunction("size_t", self.mesh, self.mesh.topology().dim()-1)
        boundaries.set_all(0)
        
        H = self.parameters['height']
        
        # Define top surface subdomain
        class TopSurface(df.SubDomain):
            def inside(self, x, on_boundary):
                return on_boundary and df.near(x[2], H)
        
        # Mark top surface as 1
        top_surface = TopSurface()
        top_surface.mark(boundaries, 1)
        
        # Create measure for boundary integration
        self.ds = df.Measure('ds', domain=self.mesh, subdomain_data=boundaries)
        
        # Function space
        self.V = df.FunctionSpace(self.mesh, 'P', 1)
        
        # Initialize time stepping solver
        self.time_solver = TimeSteppingSolver(self.parameters, self.V, self.mesh_handler)
        
        # Initial condition
        self.u = df.Function(self.V)
        self.u_n = df.Function(self.V)
        T_ambient = self.parameters['T_ambient']
        self.u.assign(df.Constant(T_ambient))
        self.u_n.assign(df.Constant(T_ambient))
        
        # Setup circular temperature BC
        L = self.parameters['length']
        W = self.parameters['width']
        
        beam_x_param = self.parameters.get('beam_x_position', None)
        beam_y_param = self.parameters.get('beam_y_position', None)
        
        # Handle "center" string or None values
        if beam_x_param is None or (isinstance(beam_x_param, str) and beam_x_param.lower() == "center"):
            beam_x = L / 2
        else:
            beam_x = float(beam_x_param)
        
        if beam_y_param is None or (isinstance(beam_y_param, str) and beam_y_param.lower() == "center"):
            beam_y = W / 2
        else:
            beam_y = float(beam_y_param)
        
        print(f"Beam center: ({beam_x*1000:.1f}, {beam_y*1000:.1f}) mm")
        print(f"Beam radius: {self.parameters['beam_radius']*1000:.1f} mm")
        
        self.circular_temp_bc = CircularTemperatureBC(degree=2)
        self.circular_temp_bc.set_parameters(
            T_ambient,  # Will be updated each time step
            T_ambient,
            beam_x,
            beam_y,
            self.parameters['beam_radius']
        )
        
        # Apply BC to top surface
        bc = df.DirichletBC(self.V, self.circular_temp_bc, top_surface)
        bcs = [bc]
        
        # Weak form
        v = df.TestFunction(self.V)
        dt = df.Constant(self.parameters['dt'])
        self.time_solver.set_dt_param(dt)  # Link dt to time solver
        
        k = self.parameters['k']
        rho = self.parameters['rho']
        cp = self.parameters['cp']
        
        F = (rho * cp * (self.u - self.u_n) * v + 
            dt * k * df.dot(df.grad(self.u), df.grad(v))) * df.dx
        
        # Add radiation and convection on all surfaces except top
        emissivity = self.parameters['emissivity']
        sigma = self.parameters['stefan_boltzmann']
        h_conv = self.parameters['convection_coeff']
        
        # Radiation: ε*σ*(T^4 - T_amb^4)
        # Convection: h*(T - T_amb)
        for boundary_id in [0]:  # All surfaces except top (id=1)
            F += dt * (
                emissivity * sigma * (self.u**4 - T_ambient**4) +
                h_conv * (self.u - T_ambient)
            ) * v * self.ds(boundary_id)
        
        # Get solver parameters from base class
        solver_params = self.get_default_solver_params()
        
        # Time stepping
        t = 0
        step = 0
        times = []
        max_temperatures = []
        avg_temperatures = []
        temperature_fields = []
        beam_temperatures = []
        
        total_time = self.parameters['total_time']
        dt_val = float(self.parameters['dt'])
        output_time_interval = self.parameters.get('output_time_interval', 0.1)
        
        # Calculate when to output
        output_times = np.arange(0, total_time + output_time_interval, output_time_interval)
        next_output_idx = 0
        
        print(f"\nStarting time stepping...")
        print(f"Total time: {total_time} s, initial dt: {dt_val} s")
        print(f"Output every {output_time_interval} s")
        
        # Check initial stability
        self.time_solver.check_stability()
        
        prev_max_temp = T_ambient
        
        while t <= total_time:
            if self.stop_requested:
                break
            
            # Update temperature BC
            current_peak_temp = float(self.temperature_interpolator(t))
            self.circular_temp_bc.set_parameters(
                current_peak_temp,
                T_ambient,
                beam_x,
                beam_y,
                self.parameters['beam_radius']
            )
            
            # Adaptive time stepping
            if self.parameters.get('use_adaptive_timestep', True) and step > 0:
                current_max_temp = self.u.vector().max()
                dt_optimal = self.time_solver.calculate_optimal_timestep(
                    t, current_max_temp, prev_max_temp, dt_val, self.temperature_interpolator
                )
                
                if abs(dt_optimal - dt_val) / dt_val > 0.1:  # Significant change
                    dt_val = dt_optimal
                    dt.assign(dt_val)
                    if step % 100 == 0:
                        print(f"  Adjusted dt to {dt_val:.2e} at t={t:.3f}")
                
                prev_max_temp = current_max_temp
            
            # Solve using the solver parameters from base.py
            if t > 0:  # Skip first solve at t=0
                try:
                    # Create Jacobian
                    J = df.derivative(F, self.u)
                    
                    # Create nonlinear problem
                    problem = df.NonlinearVariationalProblem(F, self.u, bcs, J)
                    
                    # Create solver with parameters from base.py
                    solver = df.NonlinearVariationalSolver(problem)
                    solver.parameters.update(solver_params)
                    
                    # Solve
                    solver.solve()
                    
                except Exception as e:
                    print(f"Solver failed at step {step}, time {t:.3f}: {e}")
                    break
            
            # Store results at output times
            if next_output_idx < len(output_times) and abs(t - output_times[next_output_idx]) < dt_val/2:
                times.append(t)
                max_temperatures.append(self.u.vector().max())
                avg_temperatures.append(self.u.vector().sum() / self.u.vector().size())
                
                # Get temperature in beam region (sample at top surface)
                beam_temp_samples = []
                n_samples = 10
                for i in range(n_samples):
                    for j in range(n_samples):
                        x = beam_x + (i - n_samples/2) * self.parameters['beam_radius'] / n_samples * 2
                        y = beam_y + (j - n_samples/2) * self.parameters['beam_radius'] / n_samples * 2
                        r = np.sqrt((x - beam_x)**2 + (y - beam_y)**2)
                        if r <= self.parameters['beam_radius'] and 0 <= x <= L and 0 <= y <= W:
                            try:
                                temp = self.u(x, y, H)
                                beam_temp_samples.append(temp)
                            except:
                                pass
                
                beam_temp = np.mean(beam_temp_samples) if beam_temp_samples else current_peak_temp
                beam_temperatures.append(beam_temp)
                
                # Store field snapshot
                temperature_fields.append(self.u.vector().get_local().copy())
                
                if step % 10 == 0:
                    print(f"  t={t:.2f}s: T_beam_set={current_peak_temp:.1f}K, "
                        f"T_beam_actual={beam_temp:.1f}K, T_max={max_temperatures[-1]:.1f}K")
                
                next_output_idx += 1
            
            # Update solution
            if t > 0:
                self.u_n.assign(self.u)
            
            # Progress
            if progress_callback:
                progress_callback(100 * t / total_time)
            
            # Advance time
            t += dt_val
            step += 1
        
        print(f"\nSimulation completed. Total steps: {step}")
        
        # Return results
        return {
            'times': np.array(times),
            'max_temperatures': np.array(max_temperatures),
            'avg_temperatures': np.array(avg_temperatures),
            'beam_temperatures': np.array(beam_temperatures),
            'temperature_fields': temperature_fields,
            'profile_times': profile_times,
            'profile_temperatures': profile_temps,
            'final_temperature_function': self.u.copy(),
            'parameters': self.parameters.copy(),
            'mesh': self.mesh,
            'V': self.V
        }

    def plot_results(self, results, axes):
        """Plot beam temperature BC results with improved visualization"""
        if len(axes) < 5:
            print("Need 5 axes for beam temp BC plots")
            return
            
        # Import matplotlib.pyplot locally to avoid the error
        import matplotlib.pyplot as plt
        from scipy.interpolate import griddata
        
        # Clear axes
        for ax in axes:
            if ax:
                ax.clear()
                ax.grid(True, alpha=0.3)
        
        times = results.get('times', [])
        L = results['parameters']['length']
        W = results['parameters']['width']
        H = results['parameters']['height']
        
        # Get beam position
        beam_x_param = results['parameters'].get('beam_x_position', None)
        beam_y_param = results['parameters'].get('beam_y_position', None)
        
        if beam_x_param is None or (isinstance(beam_x_param, str) and beam_x_param.lower() == "center"):
            beam_x = L / 2
        else:
            beam_x = float(beam_x_param)
        
        if beam_y_param is None or (isinstance(beam_y_param, str) and beam_y_param.lower() == "center"):
            beam_y = W / 2
        else:
            beam_y = float(beam_y_param)
        
        beam_r = results['parameters']['beam_radius']
        
        # Plot 1: Temperature profile (prescribed vs actual)
        ax1 = axes[0]
        if ax1 and 'profile_times' in results:
            ax1.plot(results['profile_times'], results['profile_temperatures'], 'r-', 
                    linewidth=2, label='Prescribed Temperature')
            if 'beam_temperatures' in results and len(results['beam_temperatures']) == len(times):
                ax1.plot(times, results['beam_temperatures'], 'b--', 
                        linewidth=2, label='Actual Beam Temp', alpha=0.7)
            ax1.set_xlabel('Time (s)')
            ax1.set_ylabel('Temperature (K)')
            ax1.set_title('Temperature Profile')
            ax1.legend()
        
        # Plot 2: Front (top) surface temperature distribution
        ax2 = axes[1]
        if ax2 and 'final_temperature_function' in results:
            try:
                u_final = results['final_temperature_function']
                
                # Create grid for sampling
                nx, ny = 50, 50
                x = np.linspace(0, L, nx)
                y = np.linspace(0, W, ny)
                X, Y = np.meshgrid(x, y)
                
                # Sample temperature at top surface
                Z = np.zeros_like(X)
                for i in range(nx):
                    for j in range(ny):
                        try:
                            Z[j, i] = u_final(X[j, i], Y[j, i], H)
                        except:
                            Z[j, i] = np.nan
                
                # Plot contour
                im = ax2.contourf(X*1000, Y*1000, Z, levels=20, cmap='hot')
                cbar = plt.colorbar(im, ax=ax2, label='Temperature (K)')
                
                # Mark beam boundary
                circle = plt.Circle((beam_x*1000, beam_y*1000), beam_r*1000, 
                                  fill=False, color='white', linewidth=2)
                ax2.add_patch(circle)
                
                ax2.set_xlabel('X (mm)')
                ax2.set_ylabel('Y (mm)')
                ax2.set_title('Front Surface Temperature Distribution')
                ax2.set_aspect('equal')
            except Exception as e:
                ax2.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center', 
                        transform=ax2.transAxes)
                ax2.set_title('Front Surface - Error')
        
        # Plot 3: Cross-section temperature distribution (X-Z plane through beam center)
        ax3 = axes[2]
        if ax3 and 'final_temperature_function' in results:
            try:
                u_final = results['final_temperature_function']
                
                # Create grid for X-Z plane at y=beam_y
                nx, nz = 50, 25
                x = np.linspace(0, L, nx)
                z = np.linspace(0, H, nz)
                X, Z = np.meshgrid(x, z)
                
                # Sample temperature field
                temps = np.zeros_like(X)
                for i in range(nz):
                    for j in range(nx):
                        try:
                            temps[i, j] = u_final(X[i, j], beam_y, Z[i, j])
                        except:
                            temps[i, j] = np.nan
                
                # Plot
                im = ax3.contourf(X*1000, Z*1000, temps, levels=20, cmap='hot')
                cbar = plt.colorbar(im, ax=ax3, label='Temperature (K)')
                
                # Mark beam location
                beam_left = (beam_x - beam_r) * 1000
                beam_right = (beam_x + beam_r) * 1000
                ax3.axvline(beam_left, color='white', linestyle='--', alpha=0.7)
                ax3.axvline(beam_right, color='white', linestyle='--', alpha=0.7)
                
                ax3.set_xlabel('X (mm)')
                ax3.set_ylabel('Z (mm)')
                ax3.set_title('Cross-Section Temperature (Y = beam center)')
                ax3.invert_yaxis()  # Top at top
                ax3.set_aspect('equal')
            except Exception as e:
                ax3.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center', 
                        transform=ax3.transAxes)
                ax3.set_title('Cross-Section - Error')
        
        # Plot 4: Temperature History at Multiple Depths
        ax4 = axes[3]
        if ax4 and 'temperature_fields' in results and len(results['temperature_fields']) > 0:
            try:
                # Get mesh coordinates
                if 'V' in results:
                    V = results['V']
                    coords = V.tabulate_dof_coordinates()
                    
                    # Find points at beam center at different depths
                    depths = [0, H/4, H/2, 3*H/4, H]
                    depth_labels = ['Bottom', 'H/4', 'H/2', '3H/4', 'Top']
                    
                    for depth, label in zip(depths, depth_labels):
                        temps_at_depth = []
                        
                        # Find closest DOF to (beam_x, beam_y, depth)
                        target_point = np.array([beam_x, beam_y, depth])
                        distances = np.linalg.norm(coords - target_point, axis=1)
                        closest_idx = np.argmin(distances)
                        
                        # Extract temperature history at this point
                        for field in results['temperature_fields']:
                            temps_at_depth.append(field[closest_idx])
                        
                        ax4.plot(times, temps_at_depth, label=label, linewidth=2)
                    
                    ax4.set_xlabel('Time (s)')
                    ax4.set_ylabel('Temperature (K)')
                    ax4.set_title('Temperature History at Different Depths (Beam Center)')
                    ax4.legend()
                else:
                    # Fallback: plot max/min/avg temperatures
                    ax4.plot(times, results.get('max_temperatures', []), 'r-', label='Max')
                    ax4.plot(times, results.get('avg_temperatures', []), 'b-', label='Avg')
                    ax4.set_xlabel('Time (s)')
                    ax4.set_ylabel('Temperature (K)')
                    ax4.set_title('Temperature Evolution')
                    ax4.legend()
            except Exception as e:
                ax4.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center', 
                        transform=ax4.transAxes)
                ax4.set_title('Temperature History - Error')
        
        # Plot 5: Heat Flux Analysis
        ax5 = axes[4]
        if ax5 and len(times) > 1:
            try:
                # Calculate heating/cooling rates
                dt = np.diff(times)
                
                # Rate of temperature change in beam region
                if 'beam_temperatures' in results and len(results['beam_temperatures']) > 1:
                    dT_beam = np.diff(results['beam_temperatures'])
                    rates_beam = dT_beam / dt
                    time_centers = (times[:-1] + times[1:]) / 2
                    
                    ax5.plot(time_centers, rates_beam, 'g-', linewidth=2, label='Beam Region')
                
                # Rate of max temperature change
                if 'max_temperatures' in results and len(results['max_temperatures']) > 1:
                    dT_max = np.diff(results['max_temperatures'])
                    rates_max = dT_max / dt
                    
                    ax5.plot(time_centers, rates_max, 'r--', linewidth=2, label='Max Temp', alpha=0.7)
                
                ax5.axhline(y=0, color='k', linestyle='--', alpha=0.5)
                ax5.set_xlabel('Time (s)')
                ax5.set_ylabel('Rate (K/s)')
                ax5.set_title('Heating/Cooling Rate')
                ax5.legend()
                
                # Add secondary y-axis for power estimate
                ax5_2 = ax5.twinx()
                # Estimate power based on heating rate (simplified)
                volume = L * W * H
                mass = results['parameters']['rho'] * volume
                cp = results['parameters']['cp']
                power_estimate = rates_beam * mass * cp / 1000  # kW
                ax5_2.plot(time_centers, power_estimate, 'b:', linewidth=1, alpha=0.5)
                ax5_2.set_ylabel('Estimated Power (kW)', color='b')
                ax5_2.tick_params(axis='y', labelcolor='b')
                
            except Exception as e:
                ax5.text(0.5, 0.5, f'Error: {str(e)}', ha='center', va='center', 
                        transform=ax5.transAxes)
                ax5.set_title('Heat Flux Analysis - Error')