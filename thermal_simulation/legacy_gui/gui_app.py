"""
Main GUI application for thermal simulation.
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import threading
import json
import time
from pathlib import Path
import sys

# This legacy GUI lives in a subfolder; add the package directory so its
# historical ``from simulation...`` imports continue to resolve.
SIMULATION_ROOT = Path(__file__).resolve().parents[1]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

try:
    import dolfin as df
    FENICS_AVAILABLE = True
except ImportError:
    FENICS_AVAILABLE = False
    print("Warning: FEniCS not available in GUI")
    df = None  # Set to None to handle gracefully

# Import simulation classes
from simulation.fixed_temp import FixedTempSimulation
from simulation.laser_heating import LaserHeatingSimulation
from simulation import check_dependencies
from simulation.analytical_validation import AnalyticalValidationSimulation
import math

class ThermalSimulationGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Thermal Simulation GUI")
        self.root.geometry("1400x900")
        
        # Check Dependencies
        if not check_dependencies():
            messagebox.showerror("Dependencies Missing",
                "Required dependencies are missing. Please install FEniCS and other requirements.")
            return

        # Simulation state
        self.colorbars = []
        self.current_simulation = None
        self.simulation_running = False
        self.simulation_thread = None
        self.results = None
        self.profile_segments = []  # Initialize profile segments list

        # Add these timer variables:
        self.start_time = None
        self.timer_var = tk.StringVar(value="00:00:00")
        self.timer_job = None  # For scheduling timer updates

        # GUI variables
        self.progress_var = tk.DoubleVar()
        self.status_var = tk.StringVar(value="Ready")
        self.sim_type_var = tk.StringVar(value="fixed_temp")
        
        # Parameter storage
        self.param_vars = {}
        self.sim_defaults = LaserHeatingSimulation().default_parameters

        def d(self, key, fallback=None):
            return self.sim_defaults.get(key, fallback)
        
        self.create_gui()


    def create_gui(self):
        """Create the main GUI layout"""
        # Create main paned window
        main_paned = ttk.PanedWindow(self.root, orient='horizontal')
        main_paned.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Left panel for controls
        left_frame = ttk.Frame(main_paned, width=400)
        main_paned.add(left_frame, weight=1)
        
        # Right panel for plots
        right_frame = ttk.Frame(main_paned)
        main_paned.add(right_frame, weight=2)
        
        # Create control panel
        self.create_control_panel(left_frame)
        
        # Create plot area
        self.create_plot_area(right_frame)

    def create_control_panel(self, parent):
        """Create the control panel with parameters"""
        # Simulation type selection
        type_frame = ttk.LabelFrame(parent, text="Simulation Type")
        type_frame.pack(fill='x', padx=5, pady=5)
        
        ttk.Radiobutton(type_frame, text="Fixed Temperature", 
                    variable=self.sim_type_var, value="fixed_temp",
                    command=self.on_sim_type_change).pack(anchor='w', padx=5, pady=2)
        
        ttk.Radiobutton(type_frame, text="Laser Heating", 
                    variable=self.sim_type_var, value="laser_heating",
                    command=self.on_sim_type_change).pack(anchor='w', padx=5, pady=2)
        
        ttk.Radiobutton(type_frame, text="Beam Temperature BC", 
                variable=self.sim_type_var, value="beam_temp_bc",
                command=self.on_sim_type_change).pack(anchor='w', padx=5, pady=2)
        
        ttk.Radiobutton(type_frame, text="Solver Validation", 
               variable=self.sim_type_var, value="validation",
               command=self.on_sim_type_change).pack(anchor='w', padx=5, pady=2)
        
        # Parameter notebook
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Create parameter tabs - NO NEED TO PASS PARENT, methods use self.notebook
        self.create_material_tab()
        self.create_geometry_tab()  # This now uses self.notebook internally
        self.create_boundary_tab()
        self.create_simulation_tab()
        
        # Control buttons
        self.create_control_buttons(parent)
        
        # Status and progress
        self.create_status_panel(parent)


    def create_material_tab(self):
        """Create material properties tab"""
        frame = ttk.Frame(self.notebook)
        # parent.add(frame, text="Material")

        self.notebook.add(frame, text="Material")
        
        # Basic material properties
        basic_frame = ttk.LabelFrame(frame, text="Base Material Properties")
        basic_frame.pack(fill="x", padx=5, pady=5)
        
        material_params = [
            ("Thermal Conductivity (W/m·K)", "k", 21.9), #120
            ("Density (kg/m³)", "rho", 4506.0),
            ("Specific Heat (J/kg·K)", "cp", 523.0), #750
            ("Melting Temperature (K)", "T_melt", 1941.0),
            ("Ambient Temperature (K)", "T_ambient", 298.0),
            ("Emissivity", "emissivity", 0.35),
            ("Stefan-Boltzmann Constant", "stefan_boltzmann", 5.67e-8),
            # ("Laser X Position (m)", "laser_x", 0.004),  # Default to center
            # ("Laser Y Position (m)", "laser_y", 0.004)
        ]
        
        for i, (label, key, default) in enumerate(material_params):
            ttk.Label(basic_frame, text=label).grid(row=i, column=0, sticky='w', padx=5, pady=2)
            
            if key == "stefan_boltzmann":
                var = tk.DoubleVar(value=default)
                entry = ttk.Entry(basic_frame, textvariable=var, width=15, state='readonly')
                ttk.Label(basic_frame, text="(Physical constant)", font=('TkDefaultFont', 8, 'italic')).grid(
                    row=i, column=2, sticky='w', padx=5)
            else:
                var = tk.DoubleVar(value=default)
                entry = ttk.Entry(basic_frame, textvariable=var, width=15)
            
            entry.grid(row=i, column=1, padx=5, pady=2)
            self.param_vars[key] = var

        # Temperature-dependent properties section
        temp_dep_frame = ttk.LabelFrame(frame, text="Temperature-Dependent Properties")
        temp_dep_frame.pack(fill="x", padx=5, pady=5)

        # Enable checkbox
        self.use_temp_dep_var = tk.BooleanVar(value=False)
        enable_checkbox = ttk.Checkbutton(temp_dep_frame, 
                                        text="Enable temperature-dependent properties", 
                                        variable=self.use_temp_dep_var,
                                        command=self.toggle_temp_dependent_widgets)
        enable_checkbox.pack(anchor="w", padx=5, pady=5)

        # Base values frame (these are used in equations as k_base, rho_base, cp_base)
        # Base values info frame (auto-synced from main material properties)
        self.base_frame = ttk.LabelFrame(temp_dep_frame, text="Base Values (auto-synced)")
        self.base_frame.pack(fill="x", padx=5, pady=5)

        # Info label explaining auto-sync
        info_label = ttk.Label(self.base_frame, 
            text="k_base, rho_base, cp_base are automatically taken from\n"
                "the Base Material Properties above (k, rho, cp).\n"
                "No need to enter them separately!",
            font=('TkDefaultFont', 9, 'italic'), foreground='gray')
        info_label.pack(anchor="w", padx=10, pady=5)

        # Display current values (read-only, for reference)
        self.base_values_label = ttk.Label(self.base_frame, 
            text="Current: k_base=370.0, rho_base=3210.0, cp_base=316.6")
        self.base_values_label.pack(anchor="w", padx=10, pady=2)

        # Update the display when main values change (bind to trace)
        def update_base_display(*args):
            try:
                k = self.param_vars['k'].get()
                rho = self.param_vars['rho'].get()
                cp = self.param_vars['cp'].get()
                self.base_values_label.config(
                    text=f"Current: k_base={k:.1f}, rho_base={rho:.1f}, cp_base={cp:.1f}")
            except:
                pass

        # Trace the main material property variables
        self.param_vars['k'].trace_add('write', update_base_display)
        self.param_vars['rho'].trace_add('write', update_base_display)
        self.param_vars['cp'].trace_add('write', update_base_display)

        # Custom equations frame
        self.equations_frame = ttk.LabelFrame(temp_dep_frame, text="Custom Equations (use T for temperature)")
        self.equations_frame.pack(fill="x", padx=5, pady=5)

        # Equation inputs
        # Set these as your defaults in equation_params:
        equation_params = [
            # Thermal conductivity κ(T) [W/m·K] 
            # Decreases with T (phonon scattering)
            ("κ(T) =", "k_equation", "k_base - 0.001*(T-298) + (1.8 + 0.0065*(T-1160))/(1+exp(-(T-1160)/12))"),
            
            # Density ρ(T) [kg/m³]
            # Decreases slightly with T (thermal expansion)
            ("ρ(T) =", "rho_equation", "rho_base * (1 - 1.2e-5 * (T - 298))"),  
            
            # Specific heat Cp(T) [J/kg·K]
            # Increases with T, Debye-like saturation
            ("Cp(T) =", "cp_equation", "cp_base +0.15*(T-298)"),
        ]

        for i, (label, key, default) in enumerate(equation_params):
            ttk.Label(self.equations_frame, text=label).grid(row=i, column=0, sticky='w', padx=5, pady=2)
            var = tk.StringVar(value=default)
            entry = ttk.Entry(self.equations_frame, textvariable=var, width=50)
            entry.grid(row=i, column=1, padx=5, pady=2, sticky='ew')
            self.param_vars[key] = var

        # Configure column weights for resizing
        self.equations_frame.columnconfigure(1, weight=1)
        # ============================================================
        # TEMPERATURE-DEPENDENT EMISSIVITY SECTION
        # ============================================================
        emissivity_frame = ttk.LabelFrame(temp_dep_frame, text="Temperature-Dependent Emissivity")
        emissivity_frame.pack(fill="x", padx=5, pady=5)

        # Enable checkbox
        self.use_temp_dep_emissivity_var = tk.BooleanVar(value=False)
        emissivity_checkbox = ttk.Checkbutton(emissivity_frame, 
                                            text="Enable temperature-dependent emissivity ε(T)", 
                                            variable=self.use_temp_dep_emissivity_var,
                                            command=self.toggle_temp_dep_emissivity_widgets)
        emissivity_checkbox.pack(anchor="w", padx=5, pady=5)

        # Info about emissivity base value
        emissivity_info = ttk.Label(emissivity_frame,
            text="emissivity_base is taken from the Emissivity field in Base Material Properties above.",
            font=('TkDefaultFont', 8, 'italic'), foreground='gray')
        emissivity_info.pack(anchor="w", padx=10, pady=2)

        # Emissivity equation frame
        self.emissivity_eq_frame = ttk.Frame(emissivity_frame)
        self.emissivity_eq_frame.pack(fill="x", padx=5, pady=5)

        ttk.Label(self.emissivity_eq_frame, text="ε(T) =").grid(row=0, column=0, sticky='w', padx=5, pady=2)

        # Default equation: oxidation-based emissivity increase for titanium
        # Starts at emissivity_base (~0.35 for polished Ti)
        # Increases with temperature due to oxidation (onset ~500K)
        # Saturates at ~0.85 (heavily oxidized)
        default_emissivity_eq = "min(0.85, emissivity_base + 0.35 * (1 - exp(-(T - 500)/400)))"
        self.emissivity_equation_var = tk.StringVar(value=default_emissivity_eq)
        self.emissivity_equation_entry = ttk.Entry(self.emissivity_eq_frame, 
                                                    textvariable=self.emissivity_equation_var, 
                                                    width=60)
        self.emissivity_equation_entry.grid(row=0, column=1, padx=5, pady=2, sticky='ew')
        self.param_vars['emissivity_equation'] = self.emissivity_equation_var

        self.emissivity_eq_frame.columnconfigure(1, weight=1)

        # Help text for emissivity
        emissivity_help = ttk.Label(emissivity_frame,
            text="Titanium emissivity reference:\n"
                "  • Polished Ti at room temp: ε ≈ 0.1-0.2\n"
                "  • Oxidized Ti at 800-1500°C: ε ≈ 0.5-0.7\n"
                "Default equation models oxidation onset at ~500K, saturating at 0.85",
            font=('TkDefaultFont', 8), foreground='gray')
        emissivity_help.pack(anchor="w", padx=10, pady=5)

        # Initially disable emissivity equation widgets
        self.toggle_temp_dep_emissivity_widgets()
        # Test equations button
        self.test_button = ttk.Button(self.equations_frame, text="Test Equations", 
                                    command=self.test_equations)
        self.test_button.grid(row=len(equation_params), column=0, columnspan=2, pady=10)

        # Help text
        help_text = """Available functions: sin, cos, tan, exp, log, log10, sqrt, abs, min, max, pow
    Available constants: pi, e
    Available variables: T (temperature), k_base, rho_base, cp_base

    Examples:
    • k_base * (1 + 0.001 * T)                    # Linear increase
    • rho_base * exp(-0.0001 * (T - 298))         # Exponential decay  
    • cp_base + 0.5 * T + 0.0001 * T**2          # Polynomial
    • k_base * (1 + sin(T/1000)) * exp(-T/5000)  # Complex function"""

        self.help_label = ttk.Label(temp_dep_frame, text=help_text, 
                                font=('TkDefaultFont', 8), foreground='gray')
        self.help_label.pack(anchor="w", padx=5, pady=5)

        # Initially disable temp-dependent widgets
        self.toggle_temp_dependent_widgets()

    def toggle_temp_dependent_widgets(self):
        """Enable/disable temperature-dependent property widgets"""
        state = 'normal' if self.use_temp_dep_var.get() else 'disabled'
        
        # Toggle all widgets in the frames
        for widget in self.base_frame.winfo_children():
            if isinstance(widget, ttk.Entry):
                widget.configure(state=state)
        
        for widget in self.equations_frame.winfo_children():
            if isinstance(widget, (ttk.Entry, ttk.Button)):
                widget.configure(state=state)

    def toggle_temp_dep_emissivity_widgets(self):
        """Enable/disable temperature-dependent emissivity widgets"""
        state = 'normal' if self.use_temp_dep_emissivity_var.get() else 'disabled'
        self.emissivity_equation_entry.config(state=state)

    def test_equations(self):
        """Test custom equations with sample temperatures"""
        try:
            # Auto-sync base values from main material properties
            base_vars = {
                'k_base': self.param_vars['k'].get(),
                'rho_base': self.param_vars['rho'].get(),
                'cp_base': self.param_vars['cp'].get(),
                'emissivity_base': self.param_vars['emissivity'].get(),
            }
            
            equations = {
                'k': self.param_vars['k_equation'].get(),
                'rho': self.param_vars['rho_equation'].get(),
                'cp': self.param_vars['cp_equation'].get(),
            }
            
            # Add emissivity equation if enabled
            include_emissivity = self.use_temp_dep_emissivity_var.get()
            if include_emissivity:
                equations['emissivity'] = self.param_vars['emissivity_equation'].get()
            
            print(f"Base vars: {base_vars}")
            print(f"Equations: {equations}")
            
            # Test temperatures
            test_temps = [298, 500, 1000, 1500, 2000, 3000]
            
            results = []
            for T in test_temps:
                row = [f"{T}K"]
                props_to_test = ['k', 'rho', 'cp']
                if include_emissivity:
                    props_to_test.append('emissivity')
                
                for prop in props_to_test:
                    try:
                        equation = equations[prop]
                        
                        # Create evaluation environment
                        eval_vars = {
                            'T': T,
                            'k_base': base_vars['k_base'],
                            'rho_base': base_vars['rho_base'],
                            'cp_base': base_vars['cp_base'],
                            'emissivity_base': base_vars['emissivity_base'],
                            'exp': math.exp,
                            'sin': math.sin,
                            'cos': math.cos,
                            'tan': math.tan,
                            'log': math.log,
                            'log10': math.log10,
                            'sqrt': math.sqrt,
                            'abs': abs,
                            'min': min,
                            'max': max,
                            'pow': pow,
                            'pi': math.pi,
                            'e': math.e
                        }
                        
                        result = eval(equation, {"__builtins__": {}}, eval_vars)
                        
                        # Format based on property
                        if prop == 'emissivity':
                            row.append(f"{result:.3f}")
                        else:
                            row.append(f"{result:.2f}")
                        
                    except Exception as e:
                        print(f"Error evaluating {prop} equation '{equation}': {e}")
                        row.append(f"ERROR: {str(e)}")
                results.append(row)
            
            # Show results in a popup
            self.show_equation_test_results(results, include_emissivity)
            
        except Exception as e:
            print(f"Overall error: {e}")
            tk.messagebox.showerror("Equation Test Error", f"Error testing equations: {e}")

    def show_equation_test_results(self, results, include_emissivity=False):
        """Show equation test results in a popup window"""
        result_window = tk.Toplevel(self.root)
        result_window.title("Equation Test Results")
        result_window.geometry("700x400" if include_emissivity else "600x400")
        
        # Create table columns
        columns = ['Temperature', 'k(T)', 'ρ(T)', 'cp(T)']
        if include_emissivity:
            columns.append('ε(T)')
        
        tree = ttk.Treeview(result_window, columns=columns, show='headings')
        
        col_widths = [100, 120, 120, 120]
        if include_emissivity:
            col_widths.append(100)
        
        for col, width in zip(columns, col_widths):
            tree.heading(col, text=col)
            tree.column(col, width=width)
        
        for row in results:
            tree.insert('', 'end', values=row)
        
        tree.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Add close button
        ttk.Button(result_window, text="Close", 
                command=result_window.destroy).pack(pady=5)

    def start_timer(self):
        """Start the simulation timer"""
        import time
        self.start_time = time.time()
        self.update_timer()

    def stop_timer(self):
        """Stop the simulation timer"""
        if self.timer_job is not None:
            self.root.after_cancel(self.timer_job)
            self.timer_job = None

    def update_timer(self):
        """Update the timer display"""
        if self.start_time is not None and self.simulation_running:
            import time
            elapsed = time.time() - self.start_time
            hours = int(elapsed // 3600)
            minutes = int((elapsed % 3600) // 60)
            seconds = int(elapsed % 60)
            self.timer_var.set(f"{hours:02d}:{minutes:02d}:{seconds:02d}")
            
            # Schedule next update
            self.timer_job = self.root.after(1000, self.update_timer)

    # In gui_app.py, modify the geometry parameters:
    # def create_geometry_tab(self):  # Remove parent parameter
    #     """Create geometry parameters tab"""
    #     frame = ttk.Frame(self.notebook)
    #     self.notebook.add(frame, text="Geometry")
        
    #     # Geometry parameters (remove mesh_resolution)
    #     geometry_params = [
    #         ("Length (m)", "length", 0.0508),
    #         ("Width (m)", "width", 0.0508),
    #         ("Height (m)", "height", 0.0004),
    #         # ("Beam Radius (m)", "beam_radius", 0.00025),
    #     ]
        
    #     for i, (label, key, default) in enumerate(geometry_params):
    #         ttk.Label(frame, text=label).grid(row=i, column=0, sticky='w', padx=5, pady=5)
    #         var = tk.DoubleVar(value=default)
    #         entry = ttk.Entry(frame, textvariable=var, width=15)
    #         entry.grid(row=i, column=1, padx=5, pady=5)
    #         self.param_vars[key] = var

    #     # Add mesh strategy section
    #     # ttk.Label(frame, text="Mesh Strategy", font=('TkDefaultFont', 10, 'bold')).grid(
    #     #     row=len(geometry_params), column=0, columnspan=2, pady=(10, 5))
        
    #     # # Mesh strategy options
    #     # mesh_params = [
    #     #     ("Cells across beam diameter", "cells_across_beam", 16),
    #     #     ("Z-resolution (μm)", "z_resolution_microns", 25.0),
    #     #     ("Use graded mesh", "use_graded_mesh", True),
    #     #     ("Far-field cell factor", "edge_cell_factor", 10.0),
    #     #     ("Initial refinement passes", "initial_refinement_passes", 8),
    #     #     ("Max cells", "max_cells", 300000),
    #     # ]
        
    #     # row_offset = len(geometry_params) + 1
    #     # for i, (label, key, default) in enumerate(mesh_params):
    #     #     ttk.Label(frame, text=label).grid(row=row_offset+i, column=0, sticky='w', padx=5, pady=5)
    #     #     
    #     #     if isinstance(default, bool):
    #     #         var = tk.BooleanVar(value=default)
    #     #         widget = ttk.Checkbutton(frame, variable=var)
    #     #     else:
    #     #         var = tk.DoubleVar(value=default)
    #     #         widget = ttk.Entry(frame, textvariable=var, width=15)
    #     #     
    #     #     widget.grid(row=row_offset+i, column=1, padx=5, pady=5)
    #     #     self.param_vars[key] = var
        
    #     # Add info label
    #     # info_text = (
    #     #     "Mesh strategy:\n"
    #     #     "• Beam-graded mesh around laser spot\n"
    #     #     "• Cells across beam means beam diameter\n"
    #     #     "• Far-field cell factor controls coarsening away from beam\n"
    #     #     "• AMR can optionally refine high-gradient regions"
    #     # )
        
    #     # info_label = ttk.Label(frame, text=info_text, foreground="gray")
    #     # info_label.grid(row=row_offset+len(mesh_params), column=0, columnspan=2, pady=10)

    #     # Adaptive mesh refinement section
    #     amr_start_row = 1  # Since mesh_params section is commented out, start from row 1

    #     ttk.Separator(frame, orient='horizontal').grid(
    #         row=amr_start_row,
    #         column=0,
    #         columnspan=2,
    #         sticky='ew',
    #         padx=5,
    #         pady=10
    #     )

    #     ttk.Label(
    #         frame,
    #         text="Adaptive Mesh Refinement",
    #         font=('TkDefaultFont', 10, 'bold')
    #     ).grid(
    #         row=amr_start_row + 1,
    #         column=0,
    #         columnspan=2,
    #         pady=(10, 5),
    #         sticky='w'
    #     )

    #     # amr_params = [
    #     #     ("Use adaptive mesh refinement", "use_adaptive_mesh", False),
    #     #     ("AMR interval (steps)", "amr_interval", 25),
    #     #     ("Min AMR time (s)", "min_amr_time", 0.0),
    #     #     ("Min time between AMR (s)", "min_time_between_adaptations", 0.0),
    #     #     ("AMR indicator percentile", "amr_indicator_percentile", 97.0),
    #     #     ("Max AMR marked fraction", "max_amr_marked_fraction", 0.05),
    #     #     ("AMR refine radius factor", "amr_max_refine_radius_factor", 10.0),
    #     #     ("Max cells across beam after AMR", "max_cells_across_beam_after_amr", 32),
    #     #     ("Use conservative interpolation", "use_conservative_interpolation", False),
    #     # ]

    #     # amr_row_offset = amr_start_row + 2

    #     # for i, (label, key, default) in enumerate(amr_params):
    #     #     ttk.Label(frame, text=label).grid(
    #     #         row=amr_row_offset + i,
    #     #         column=0,
    #     #         sticky='w',
    #     #         padx=5,
    #     #         pady=5
    #     #     )

    #         # if isinstance(default, bool):
    #         #     var = tk.BooleanVar(value=default)
    #         #     widget = ttk.Checkbutton(frame, variable=var)
    #         # elif isinstance(default, int):
    #         #     var = tk.IntVar(value=default)
    #         #     widget = ttk.Entry(frame, textvariable=var, width=15)
    #         # else:
    #         #     var = tk.DoubleVar(value=default)
    #         #     widget = ttk.Entry(frame, textvariable=var, width=15)

    #         # widget.grid(row=amr_row_offset + i, column=1, padx=5, pady=5)
    #         # self.param_vars[key] = var

    def create_geometry_tab(self):
        """Create geometry parameters tab."""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Geometry")

        geometry_params = [
            ("Length (m)", "length", 0.0508),
            ("Width (m)", "width", 0.0508),
            ("Height (m)", "height", 0.001),
        ]

        for row, (label, key, default) in enumerate(geometry_params):
            ttk.Label(frame, text=label).grid(
                row=row, column=0, sticky="w", padx=5, pady=5
            )
            var = tk.DoubleVar(value=default)
            ttk.Entry(frame, textvariable=var, width=15).grid(
                row=row, column=1, padx=5, pady=5
            )
            self.param_vars[key] = var
    
    def create_boundary_tab(self):
        """Create boundary conditions tab"""
        self.boundary_frame = ttk.Frame(self.notebook)
        self.notebook.add(self.boundary_frame, text="Boundary")
        self.update_boundary_tab()

    def create_simulation_tab(self):
        """Create simulation parameters tab"""
        frame = ttk.Frame(self.notebook)
        self.notebook.add(frame, text="Simulation")
        
        # Basic simulation parameters
        sim_params = [
            ("Total Time (s)", "total_time", 10.0),
            ("Time Step (s)", "dt", 0.05),
            ("Output Interval", "output_interval", 10),
            ("Time Output Interval (s)", "output_time_interval", 0.5), 
            ("Convection Coefficient (W/m²·K)", "convection_coeff", 0.0),
        ]

        for i, (label, key, default) in enumerate(sim_params):
            ttk.Label(frame, text=label).grid(row=i, column=0, sticky='w', padx=5, pady=5)
            if key == "output_interval":
                var = tk.IntVar(value=default)
            else:
                var = tk.DoubleVar(value=default)
            entry = ttk.Entry(frame, textvariable=var, width=15)
            entry.grid(row=i, column=1, padx=5, pady=5)
            self.param_vars[key] = var

            # Add help text for the new parameter
            if key == "output_time_interval":
                help_text = ttk.Label(frame, text="(How often to save results in real time)", 
                                    font=('TkDefaultFont', 8, 'italic'))
                help_text.grid(row=i, column=2, sticky='w', padx=5)

        # TIME SCALING SECTION
        # row = len(sim_params)
        
        # # Add separator
        # separator = ttk.Separator(frame, orient='horizontal')
        # separator.grid(row=row, column=0, columnspan=3, sticky='ew', padx=5, pady=10)
        
        # row += 1
        # ttk.Label(frame, text="Time Scaling", 
        #         font=('TkDefaultFont', 10, 'bold')).grid(row=row, column=0, columnspan=2, 
        #                                                 sticky='w', padx=5, pady=5)
        
        # time_scaling_params = [
        #     ("Enable Time Scaling", "scale_thermal_properties", False, 'bool'),
        #     ("Time Scale Factor", "time_scale_factor", 1.0, 'float'),
        #     ("Auto-adjust Time Step", "auto_adjust_dt", False, 'bool'),
        # ]
        
        # for i, param_info in enumerate(time_scaling_params):
        #     current_row = row + 1 + i
            
        #     if len(param_info) == 4:
        #         label, key, default, param_type = param_info
        #     else:
        #         label, key, default = param_info
        #         param_type = 'float'
            
        #     ttk.Label(frame, text=label).grid(row=current_row, column=0, sticky='w', padx=5, pady=5)
            
        #     if param_type == 'bool':
        #         var = tk.BooleanVar(value=default)
        #         widget = ttk.Checkbutton(frame, variable=var)
        #     elif param_type == 'int':
        #         var = tk.IntVar(value=default)
        #         widget = ttk.Entry(frame, textvariable=var, width=15)
        #     else:  # float
        #         var = tk.DoubleVar(value=default)
        #         widget = ttk.Entry(frame, textvariable=var, width=15)
            
        #     widget.grid(row=current_row, column=1, padx=5, pady=5)
        #     self.param_vars[key] = var
            
        #     # Add help text for time scale factor
        #     if key == "time_scale_factor":
        #         help_text = ttk.Label(frame, text="(>1.0 = faster, e.g., 1000 for 1000x speed)", 
        #                             font=('TkDefaultFont', 8, 'italic'))
        #         help_text.grid(row=current_row, column=2, sticky='w', padx=5)

        
        # ------------------------------------------------------------
        # Adaptive timestep controls
        # ------------------------------------------------------------
        # row = row + len(time_scaling_params) + 1
        # row = 1
        # separator2 = ttk.Separator(frame, orient='horizontal')
        # separator2.grid(row=row, column=0, columnspan=3, sticky='ew', padx=5, pady=10)

        row = len(sim_params)
        separator2 = ttk.Separator(frame, orient="horizontal")
        separator2.grid(
            row=row, column=0, columnspan=3, sticky="ew", padx=5, pady=10
        )

        row += 1
        ttk.Label(
            frame,
            text="Adaptive Timestep Controls",
            font=("TkDefaultFont", 10, "bold")
        ).grid(row=row, column=0, columnspan=2, sticky="w", padx=5, pady=5)

        row += 1

        row += 1
        ttk.Label(
            frame,
            text="Adaptive Timestep Controls",
            font=('TkDefaultFont', 10, 'bold')
        ).grid(row=row, column=0, columnspan=2, sticky='w', padx=5, pady=5)

        timestep_params = [
            ("Minimum dt (s)", "dt_min", 1e-8),
            ("Maximum dt (s)", "dt_max", 1e-2),
            ("Max dt growth factor", "max_dt_growth_factor", 1.25),
            ("Max dt shrink factor", "max_dt_shrink_factor", 0.2),
            ("Target temp change/step (K)", "target_temp_change_per_step", 10.0),
            ("Large temp change/step (K)", "large_temp_change_per_step", 50.0),
            ("Small temp change/step (K)", "small_temp_change_per_step", 2.0),
            ("Limit dt by diffusion", "limit_dt_by_diffusion", True),
            ("Implicit dt diffusion factor", "implicit_dt_diffusion_factor", 10.0),
        ]

        row += 1

        for i, (label, key, default) in enumerate(timestep_params):
            current_row = row + i

            ttk.Label(frame, text=label).grid(
                row=current_row,
                column=0,
                sticky='w',
                padx=5,
                pady=5
            )

            if isinstance(default, bool):
                var = tk.BooleanVar(value=default)
                widget = ttk.Checkbutton(frame, variable=var)
            else:
                var = tk.DoubleVar(value=default)
                widget = ttk.Entry(frame, textvariable=var, width=15)

            widget.grid(row=current_row, column=1, padx=5, pady=5)
            self.param_vars[key] = var

        # Add time scaling info display at the bottom
        info_frame = ttk.LabelFrame(frame, text="Time Scaling Info")
        info_frame.grid(row=current_row+2, column=0, columnspan=3, sticky='ew', padx=5, pady=10)
        
        self.time_info_label = ttk.Label(info_frame, text="No time scaling", 
                                    font=('TkDefaultFont', 9), foreground="gray")
        self.time_info_label.pack(padx=10, pady=5)
        
        # Bind events to update info
        for key in ['scale_thermal_properties', 'time_scale_factor', 'total_time']:
            if key in self.param_vars:
                if isinstance(self.param_vars[key], tk.BooleanVar):
                    # For checkboxes, we need to trace the variable
                    self.param_vars[key].trace('w', lambda *args: self.update_time_scaling_info())

    def update_time_scaling_info(self):
        """Update time scaling information display"""
        try:
            
            if hasattr(self, 'time_info_label'):
                scale_enabled = self.param_vars.get('scale_thermal_properties', tk.BooleanVar()).get()
                scale_factor = self.param_vars.get('time_scale_factor', tk.DoubleVar(value=1.0)).get()
                total_time = self.param_vars.get('total_time', tk.DoubleVar(value=1.0)).get()
                
                if scale_enabled and scale_factor > 1.0:
                    scaled_time = total_time / scale_factor
                    info_text = (f"Time Scaling Active:\n"
                            f"Real time: {total_time:.3f} s\n"
                            f"Computational time: {scaled_time:.6f} s\n"
                            f"Speedup: {scale_factor}x")
                    self.time_info_label.config(text=info_text, foreground="green")
                else:
                    self.time_info_label.config(text="No time scaling", foreground="gray")
        except:
            pass  # Ignore errors during initialization

    def load_and_analyze_power_file(self, filename):
        """Load power file and extract time parameters"""
        try:
            import pandas as pd
            
            # Read the file
            if filename.lower().endswith('.csv'):
                df = pd.read_csv(filename)
            elif filename.lower().endswith(('.xlsx', '.xls')):
                df = pd.read_excel(filename)
            else:
                df = pd.read_csv(filename)
            
            if df.shape[1] < 2:
                raise ValueError("Power file must have at least 2 columns: time and power percentage")
            
            # Get time data (first column)
            times = df.iloc[:, 0].values
            
            if len(times) < 2:
                raise ValueError("Power file must have at least 2 time points")
            
            # Sort times to ensure proper order
            times = np.sort(times)
            
            # Calculate parameters
            total_time = float(times[-1])  # Last time point
            
            # Calculate average time step
            time_diffs = np.diff(times)
            avg_dt = float(np.mean(time_diffs))
            min_dt = float(np.min(time_diffs))
            
            # Use minimum time step for better accuracy, but cap it for performance
            suggested_dt = max(min_dt, avg_dt / 10.0)  # At least 10x smaller than average
            suggested_dt = min(suggested_dt, 0.001)     # Cap at 0.01s for performance
            
            return {
                'total_time': total_time,
                'dt': suggested_dt,
                'file_points': len(times),
                'time_range': (float(times[0]), float(times[-1]))
            }
            
        except Exception as e:
            raise ValueError(f"Error analyzing power file: {str(e)}")

    def update_boundary_tab(self):
        """Update boundary tab based on simulation type"""
        # Clear existing widgets
        for widget in self.boundary_frame.winfo_children():
            widget.destroy()
            
        sim_type = self.sim_type_var.get()
        
        if sim_type == "fixed_temp":
            # Fixed temperature parameters
            params = [
                ("Fixed Temperature (K)", "fixed_temp", 800.0),
                ("Boundary Location", "boundary_location", "left"),
            ]
            
            for i, (label, key, default) in enumerate(params):
                ttk.Label(self.boundary_frame, text=label).grid(row=i, column=0, sticky='w', padx=5, pady=5)
                if key == "boundary_location":
                    var = tk.StringVar(value=default)
                    combo = ttk.Combobox(self.boundary_frame, textvariable=var,
                                       values=["left", "right", "top", "bottom"], state="readonly")
                    combo.grid(row=i, column=1, padx=5, pady=5)
                else:
                    var = tk.DoubleVar(value=default)
                    entry = ttk.Entry(self.boundary_frame, textvariable=var, width=15)
                    entry.grid(row=i, column=1, padx=5, pady=5)
                self.param_vars[key] = var
        elif sim_type == "beam_temp_bc":
            self.create_beam_temp_bc_params()

        # When creating the validation case dropdown
        elif sim_type == "validation":
            # Get available test cases
            validation_sim = AnalyticalValidationSimulation()
            test_cases = validation_sim.get_test_cases()  # This returns the flattened dict
            
            # First, let user select test case
            row = 0
            ttk.Label(self.boundary_frame, text="Test Case").grid(row=row, column=0, sticky='w', padx=5, pady=5)
            
            # Create list of test case names for display
            test_case_names = list(test_cases.values())
            test_case_ids = list(test_cases.keys())
            
            test_case_var = tk.StringVar(value=test_case_names[0])
            test_case_combo = ttk.Combobox(self.boundary_frame, textvariable=test_case_var,
                                        values=test_case_names, state="readonly", width=30)
            test_case_combo.grid(row=row, column=1, columnspan=2, padx=5, pady=5)
            
            # Store the actual case ID, not the display name
            self.param_vars['validation_case'] = tk.StringVar(value=test_case_ids[0])
            
            # Add description
            desc_label = ttk.Label(self.boundary_frame, text="", font=('TkDefaultFont', 8), wraplength=300)
            desc_label.grid(row=row+1, column=0, columnspan=3, sticky='w', padx=5)
            
            # Function to update parameters based on test case
            def update_validation_params(*args):
                selected_name = test_case_var.get()
                # Find the corresponding case ID
                selected_id = None
                for case_id, case_name in test_cases.items():
                    if case_name == selected_name:
                        selected_id = case_id
                        break
                
                if selected_id:
                    # Update the actual parameter
                    self.param_vars['validation_case'].set(selected_id)
                    
                    # Get case info
                    for dim, cases in validation_sim.test_cases.items():
                        if selected_id in cases:
                            desc_label.config(text=f"Reference: {cases[selected_id]['reference']}")
                            break
                
                # Clear existing parameter widgets (keep test case selector and description)
                for widget in self.boundary_frame.winfo_children():
                    info = widget.grid_info()
                    if info and info.get('row', 0) > 1:  # Keep first two rows
                        widget.destroy()
                
                # Get parameters for this case
                case_params = validation_sim.get_parameters_for_case(selected_id)
                
                # Add parameter inputs based on the case
                row_offset = 2
                for i, param_key in enumerate(case_params):
                    # Get default value from validation_sim
                    default_val = validation_sim.parameters.get(param_key, 0.0)
                    
                    # Create label
                    label_text = param_key.replace('_', ' ').title()
                    ttk.Label(self.boundary_frame, text=label_text).grid(
                        row=row_offset + i, column=0, sticky='w', padx=5, pady=2)
                    
                    # Create entry
                    if isinstance(default_val, (int, float)):
                        var = tk.DoubleVar(value=default_val)
                    else:
                        var = tk.StringVar(value=str(default_val))
                    
                    entry = ttk.Entry(self.boundary_frame, textvariable=var, width=15)
                    entry.grid(row=row_offset + i, column=1, padx=5, pady=2)
                    self.param_vars[param_key] = var
                
                # Add common simulation parameters
                common_params = [
                    ("Total Time (s)", "total_time", 10.0),
                    ("Time Step (s)", "dt", 0.01),
                    ("Output Interval", "output_interval", 10),
                ]
                
                row_offset += len(case_params)
                for i, (label, key, default) in enumerate(common_params):
                    ttk.Label(self.boundary_frame, text=label).grid(
                        row=row_offset + i, column=0, sticky='w', padx=5, pady=2)
                    
                    if key == "output_interval":
                        var = tk.IntVar(value=default)
                    else:
                        var = tk.DoubleVar(value=default)
                    entry = ttk.Entry(self.boundary_frame, textvariable=var, width=15)
                    entry.grid(row=row_offset + i, column=1, padx=5, pady=2)
                    self.param_vars[key] = var
                
                # Add time scaling parameters ONLY for point_source_2d
                if selected_id == 'point_source_2d':
                    # Add separator
                    row_offset += len(common_params)
                    separator = ttk.Separator(self.boundary_frame, orient='horizontal')
                    separator.grid(row=row_offset, column=0, columnspan=2, sticky='ew', padx=5, pady=5)
                    
                    # Add time scaling section
                    row_offset += 1
                    ttk.Label(self.boundary_frame, text="Time Scaling", 
                            font=('TkDefaultFont', 9, 'bold')).grid(
                                row=row_offset, column=0, columnspan=2, sticky='w', padx=5, pady=(5,2))
                    
                    time_scale_params = [
                        ("Enable Time Scaling", "scale_thermal_properties", False, 'bool'),
                        ("Time Scale Factor", "time_scale_factor", 1.0, 'float'),
                    ]
                    
                    row_offset += 1
                    for i, param_info in enumerate(time_scale_params):
                        label, key, default, param_type = param_info
                        ttk.Label(self.boundary_frame, text=label).grid(
                            row=row_offset + i, column=0, sticky='w', padx=5, pady=2)
                        
                        if param_type == 'bool':
                            var = tk.BooleanVar(value=default)
                            widget = ttk.Checkbutton(self.boundary_frame, variable=var)
                        else:
                            var = tk.DoubleVar(value=default)
                            widget = ttk.Entry(self.boundary_frame, textvariable=var, width=15)
                        
                        widget.grid(row=row_offset + i, column=1, padx=5, pady=2)
                        self.param_vars[key] = var
                        
                        # Add help text for time scale factor
                        if key == "time_scale_factor":
                            help_text = ttk.Label(self.boundary_frame, 
                                                text="(e.g., 100 = 100x faster)", 
                                                font=('TkDefaultFont', 8, 'italic'))
                            help_text.grid(row=row_offset + i, column=2, sticky='w', padx=5)
            
            # Bind the update function to test case selection
            test_case_combo.bind('<<ComboboxSelected>>', update_validation_params)
            
            # Initialize with first test case
            update_validation_params()
        
                
        elif sim_type == "laser_heating":
            row = 0

            numeric_params = [
                ("Peak Laser Power (W)", "peak_laser_power", 300.0),
                ("Beam Radius (m)", "beam_radius", 0.001),
                ("Absorptivity", "absorptivity", 0.4),
            ]

            for label, key, default in numeric_params:
                ttk.Label(self.boundary_frame, text=label).grid(
                    row=row, column=0, sticky='w', padx=5, pady=5
                )
                var = tk.DoubleVar(value=default)
                entry = ttk.Entry(self.boundary_frame, textvariable=var, width=15)
                entry.grid(row=row, column=1, padx=5, pady=5)
                self.param_vars[key] = var
                row += 1

            # Laser profile dropdown
            ttk.Label(self.boundary_frame, text="Laser Profile").grid(
                row=row, column=0, sticky='w', padx=5, pady=5
            )
            profile_var = tk.StringVar(value="uniform")
            profile_combo = ttk.Combobox(
                self.boundary_frame,
                textvariable=profile_var,
                values=["uniform", "gaussian"],
                state="readonly",
                width=12
            )
            profile_combo.grid(row=row, column=1, padx=5, pady=5)
            self.param_vars["laser_profile"] = profile_var
            row += 1

            # Laser X position
            ttk.Label(self.boundary_frame, text="Laser X Position (m or center)").grid(
                row=row, column=0, sticky='w', padx=5, pady=5
            )
            laser_x_var = tk.StringVar(value="center")
            laser_x_entry = ttk.Entry(self.boundary_frame, textvariable=laser_x_var, width=15)
            laser_x_entry.grid(row=row, column=1, padx=5, pady=5)
            self.param_vars["laser_x_position"] = laser_x_var

            note = ttk.Label(
                self.boundary_frame,
                text='use "center" for auto-center',
                font=('TkDefaultFont', 8)
            )
            note.grid(row=row, column=2, sticky='w', padx=5)
            row += 1

            # Laser Y position
            ttk.Label(self.boundary_frame, text="Laser Y Position (m or center)").grid(
                row=row, column=0, sticky='w', padx=5, pady=5
            )
            laser_y_var = tk.StringVar(value="center")
            laser_y_entry = ttk.Entry(self.boundary_frame, textvariable=laser_y_var, width=15)
            laser_y_entry.grid(row=row, column=1, padx=5, pady=5)
            self.param_vars["laser_y_position"] = laser_y_var
            row += 1

            # Power profile option
            ttk.Label(self.boundary_frame, text="Power Profile").grid(
                row=row, column=0, sticky='w', padx=5, pady=5
            )
            power_profile_var = tk.StringVar(value="constant")
            power_combo = ttk.Combobox(
                self.boundary_frame,
                textvariable=power_profile_var,
                values=["constant", "from_file"],
                state="readonly",
                width=12
            )
            power_combo.grid(row=row, column=1, padx=5, pady=5)
            self.param_vars["power_profile"] = power_profile_var
            row += 1

            # Power file selection
            ttk.Label(self.boundary_frame, text="Power File").grid(
                row=row, column=0, sticky='w', padx=5, pady=5
            )
            file_frame = ttk.Frame(self.boundary_frame)
            file_frame.grid(row=row, column=1, padx=5, pady=5, sticky='w')

            self.power_file_var = tk.StringVar(value="")
            file_entry = ttk.Entry(
                file_frame,
                textvariable=self.power_file_var,
                width=20,
                state='readonly'
            )
            file_entry.pack(side='left')

            def browse_power_file():
                filename = filedialog.askopenfilename(
                    title="Select Power Profile File",
                    filetypes=[
                        ("CSV files", "*.csv"),
                        ("Excel files", "*.xlsx"),
                        ("All files", "*.*")
                    ]
                )
                if filename:
                    try:
                        file_info = self.load_and_analyze_power_file(filename)
                        self.power_file_var.set(filename)

                        msg = (
                            f"Power file loaded successfully!\n\n"
                            f"File contains {file_info['file_points']} time points\n"
                            f"Time range: {file_info['time_range'][0]:.3f} - "
                            f"{file_info['time_range'][1]:.3f} s\n"
                            f"Suggested total time: {file_info['total_time']:.3f} s\n"
                            f"Suggested time step: {file_info['dt']:.4f} s\n\n"
                            f"Update simulation parameters automatically?"
                        )

                        if messagebox.askyesno("Update Parameters?", msg):
                            if 'total_time' in self.param_vars:
                                self.param_vars['total_time'].set(file_info['total_time'])
                            if 'dt' in self.param_vars:
                                self.param_vars['dt'].set(file_info['dt'])

                            target_outputs = 100
                            suggested_interval = max(
                                1,
                                int(file_info['total_time'] / file_info['dt'] / target_outputs)
                            )

                            if 'output_interval' in self.param_vars:
                                self.param_vars['output_interval'].set(suggested_interval)

                            messagebox.showinfo(
                                "Parameters Updated",
                                f"Simulation parameters updated:\n"
                                f"• Total time: {file_info['total_time']:.3f} s\n"
                                f"• Time step: {file_info['dt']:.4f} s\n"
                                f"• Output interval: {suggested_interval} steps"
                            )

                    except Exception as e:
                        messagebox.showerror(
                            "File Error",
                            f"Error loading power file:\n{str(e)}"
                        )
                        self.power_file_var.set("")

            browse_btn = ttk.Button(file_frame, text="Browse", command=browse_power_file)
            browse_btn.pack(side='left', padx=(5, 0))

            self.param_vars["power_file"] = self.power_file_var

    def create_beam_temp_bc_params(self):
        """Create parameters for beam temperature BC simulation"""
        # Basic beam parameters
        beam_params = [
            ("Beam Radius (m)", "beam_radius", 0.00025),
            ("Beam X Position (m)", "beam_x_position", "center"),
            ("Beam Y Position (m)", "beam_y_position", "center"),
            ("Initial Temperature (K)", "initial_temperature", 298.0),
        ]
        
        for i, (label, key, default) in enumerate(beam_params):
            ttk.Label(self.boundary_frame, text=label).grid(row=i, column=0, sticky='w', padx=5, pady=5)
            
            if "position" in key:
                var = tk.StringVar(value="center" if default == "center" else str(default))
            else:
                var = tk.DoubleVar(value=default)
            
            entry = ttk.Entry(self.boundary_frame, textvariable=var, width=15)
            entry.grid(row=i, column=1, padx=5, pady=5)
            self.param_vars[key] = var
        
        # Profile type selection
        row = len(beam_params)
        ttk.Label(self.boundary_frame, text="Temperature Profile").grid(row=row, column=0, sticky='w', padx=5, pady=5)
        
        self.temp_profile_var = tk.StringVar(value="programmable")
        profile_combo = ttk.Combobox(self.boundary_frame, textvariable=self.temp_profile_var,
                                    values=["constant", "programmable", "from_file"], 
                                    state="readonly", width=15)
        profile_combo.grid(row=row, column=1, padx=5, pady=5)
        profile_combo.bind('<<ComboboxSelected>>', self.on_temp_profile_change)
        
        # Create frame for profile-specific controls
        self.profile_frame = ttk.Frame(self.boundary_frame)
        self.profile_frame.grid(row=row+1, column=0, columnspan=3, sticky='ew', padx=5, pady=5)
        
        # Initialize with programmable profile
        self.create_programmable_profile_ui()

    def create_programmable_profile_ui(self):
        """Create UI for programmable temperature profile"""
        # Clear existing widgets
        for widget in self.profile_frame.winfo_children():
            widget.destroy()
        
        # Create profile builder frame
        builder_frame = ttk.LabelFrame(self.profile_frame, text="Temperature Profile Builder")
        builder_frame.pack(fill='both', expand=True, padx=5, pady=5)
        
        # Headers
        headers = ["Step", "Target Temp (K)", "Ramp Rate (K/s)", "Hold Time (s)", "Actions"]
        for i, header in enumerate(headers):
            ttk.Label(builder_frame, text=header, font=('TkDefaultFont', 9, 'bold')).grid(
                row=0, column=i, padx=5, pady=5, sticky='w')
        
        # Storage for profile segments
        self.profile_segments = []
        self.profile_widgets = []
        
        # Frame for segment rows
        self.segments_frame = ttk.Frame(builder_frame)
        self.segments_frame.grid(row=1, column=0, columnspan=5, sticky='ew', padx=5, pady=5)
        
        # Add initial segment
        self.add_profile_segment()
        
        # Control buttons
        button_frame = ttk.Frame(builder_frame)
        button_frame.grid(row=2, column=0, columnspan=5, pady=10)
        
        ttk.Button(button_frame, text="Add Step", 
                command=self.add_profile_segment).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Remove Last", 
                command=self.remove_last_segment).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Clear All", 
                command=self.clear_all_segments).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Preview Profile", 
                command=self.preview_temperature_profile).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Save Profile", 
                command=self.save_temperature_profile).pack(side='left', padx=5)
        ttk.Button(button_frame, text="Load Profile", 
                command=self.load_temperature_profile).pack(side='left', padx=5)
        
        # Info label
        self.profile_info_label = ttk.Label(builder_frame, text="Total time: 0.0 s", 
                                        font=('TkDefaultFont', 9, 'italic'))
        self.profile_info_label.grid(row=3, column=0, columnspan=5, pady=5)

    def add_profile_segment(self):
        """Add a new temperature profile segment"""
        row = len(self.profile_segments)
        
        # Step number
        ttk.Label(self.segments_frame, text=f"{row + 1}").grid(
            row=row, column=0, padx=5, pady=2)
        
        # Target temperature
        temp_var = tk.DoubleVar(value=500.0 + row * 100)  # Default increments
        temp_entry = ttk.Entry(self.segments_frame, textvariable=temp_var, width=10)
        temp_entry.grid(row=row, column=1, padx=5, pady=2)
        
        # Ramp rate
        ramp_var = tk.DoubleVar(value=10.0)  # Default 10 K/s
        ramp_entry = ttk.Entry(self.segments_frame, textvariable=ramp_var, width=10)
        ramp_entry.grid(row=row, column=2, padx=5, pady=2)
        
        # Hold time
        hold_var = tk.DoubleVar(value=5.0)  # Default 5 s hold
        hold_entry = ttk.Entry(self.segments_frame, textvariable=hold_var, width=10)
        hold_entry.grid(row=row, column=3, padx=5, pady=2)
        
        # Remove button for this row
        remove_btn = ttk.Button(self.segments_frame, text="X", width=3,
                            command=lambda r=row: self.remove_segment(r))
        remove_btn.grid(row=row, column=4, padx=5, pady=2)
        
        # Store references
        segment_data = {
            'temp_var': temp_var,
            'ramp_var': ramp_var,
            'hold_var': hold_var,
            'widgets': [temp_entry, ramp_entry, hold_entry, remove_btn]
        }
        self.profile_segments.append(segment_data)
        
        # Update profile info
        self.update_profile_info()
        
        # Bind changes to update info
        for var in [temp_var, ramp_var, hold_var]:
            var.trace('w', lambda *args: self.update_profile_info())

    def remove_segment(self, index):
        """Remove a specific segment"""
        if index < len(self.profile_segments):
            # Remove widgets
            segment = self.profile_segments[index]
            for widget in segment['widgets']:
                widget.destroy()
            
            # Remove from list
            self.profile_segments.pop(index)
            
            # Rebuild the display
            self.rebuild_segments_display()

    def remove_last_segment(self):
        """Remove the last segment"""
        if self.profile_segments:
            self.remove_segment(len(self.profile_segments) - 1)

    def clear_all_segments(self):
        """Clear all segments"""
        for segment in self.profile_segments:
            for widget in segment['widgets']:
                widget.destroy()
        self.profile_segments.clear()
        self.update_profile_info()

    def rebuild_segments_display(self):
        """Rebuild the segments display after removal"""
        # Store current values
        values = []
        for segment in self.profile_segments:
            values.append({
                'temp': segment['temp_var'].get(),
                'ramp': segment['ramp_var'].get(),
                'hold': segment['hold_var'].get()
            })
        
        # Clear all
        self.clear_all_segments()
        
        # Recreate with stored values
        for val in values:
            self.add_profile_segment()
            # Set values
            segment = self.profile_segments[-1]
            segment['temp_var'].set(val['temp'])
            segment['ramp_var'].set(val['ramp'])
            segment['hold_var'].set(val['hold'])

    def update_profile_info(self):
        """Update profile information display"""
        try:
            # Calculate total time
            total_time = 0
            current_temp = self.param_vars.get('initial_temperature', tk.DoubleVar(value=298.0)).get()
            
            for segment in self.profile_segments:
                target_temp = segment['temp_var'].get()
                ramp_rate = segment['ramp_var'].get()
                hold_time = segment['hold_var'].get()
                
                # Ramp time
                if ramp_rate > 0:
                    ramp_time = abs(target_temp - current_temp) / ramp_rate
                    total_time += ramp_time
                
                # Hold time
                total_time += hold_time
                current_temp = target_temp
            
            self.profile_info_label.config(text=f"Total time: {total_time:.1f} s")
            
            # Update total_time parameter if it exists
            if 'total_time' in self.param_vars:
                self.param_vars['total_time'].set(total_time)
                
        except:
            pass  # Ignore errors during updates

    def preview_temperature_profile(self):
        """Preview the temperature profile"""
        try:
            # Build profile
            from simulation.beam_temp_bc import TemperatureProfileBuilder
            
            initial_temp = self.param_vars.get('initial_temperature', tk.DoubleVar(value=298.0)).get()
            builder = TemperatureProfileBuilder(initial_temp)
            
            for segment in self.profile_segments:
                builder.add_segment(
                    segment['temp_var'].get(),
                    segment['ramp_var'].get(),
                    segment['hold_var'].get()
                )
            
            times, temps = builder.build_profile()
            
            # Create preview window
            preview_window = tk.Toplevel(self.root)
            preview_window.title("Temperature Profile Preview")
            preview_window.geometry("800x600")
            
            # Create matplotlib figure
            import matplotlib.pyplot as plt
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
            
            # Temperature vs time
            ax1.plot(times, temps, 'r-', linewidth=2, marker='o', markersize=4)
            ax1.set_xlabel('Time (s)')
            ax1.set_ylabel('Temperature (K)')
            ax1.set_title('Temperature Profile')
            ax1.grid(True, alpha=0.3)
            
            # Add annotations for segments
            for i, segment in enumerate(self.profile_segments):
                target = segment['temp_var'].get()
                # Find the time when this temperature is reached
                idx = np.where(temps == target)[0]
                if len(idx) > 0:
                    t = times[idx[0]]
                    ax1.annotate(f'Step {i+1}', xy=(t, target), 
                            xytext=(t, target + 50),
                            arrowprops=dict(arrowstyle='->'))
            
            # Heating/cooling rate vs time
            if len(times) > 1:
                rates = np.diff(temps) / np.diff(times)
                time_centers = (times[:-1] + times[1:]) / 2
                ax2.plot(time_centers, rates, 'b-', linewidth=2)
                ax2.axhline(y=0, color='k', linestyle='--', alpha=0.5)
                ax2.set_xlabel('Time (s)')
                ax2.set_ylabel('Rate (K/s)')
                ax2.set_title('Heating/Cooling Rate')
                ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            
            # Embed in tkinter
            canvas = FigureCanvasTkAgg(fig, preview_window)
            canvas.draw()
            canvas.get_tk_widget().pack(fill='both', expand=True)
            
            # Add close button
            ttk.Button(preview_window, text="Close", 
                    command=preview_window.destroy).pack(pady=5)
            
        except Exception as e:
            messagebox.showerror("Preview Error", f"Error creating preview: {e}")

    def save_temperature_profile(self):
        """Save temperature profile to file"""
        try:
            filename = filedialog.asksaveasfilename(
                defaultextension=".json",
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
            )
            
            if filename:
                profile_data = {
                    'initial_temperature': self.param_vars.get('initial_temperature', tk.DoubleVar(value=298.0)).get(),
                    'segments': []
                }
                
                for segment in self.profile_segments:
                    profile_data['segments'].append({
                        'target_temp': segment['temp_var'].get(),
                        'ramp_rate': segment['ramp_var'].get(),
                        'hold_time': segment['hold_var'].get()
                    })
                
                with open(filename, 'w') as f:
                    json.dump(profile_data, f, indent=2)
                
                messagebox.showinfo("Success", "Temperature profile saved successfully")
                
        except Exception as e:
            messagebox.showerror("Save Error", f"Error saving profile: {e}")

    def load_temperature_profile(self):
        """Load temperature profile from file"""
        try:
            filename = filedialog.askopenfilename(
                filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
            )
            
            if filename:
                with open(filename, 'r') as f:
                    profile_data = json.load(f)
                
                # Clear existing segments
                self.clear_all_segments()
                
                # Set initial temperature
                if 'initial_temperature' in profile_data:
                    self.param_vars['initial_temperature'].set(profile_data['initial_temperature'])
                
                # Add segments
                for segment_data in profile_data['segments']:
                    self.add_profile_segment()
                    segment = self.profile_segments[-1]
                    segment['temp_var'].set(segment_data['target_temp'])
                    segment['ramp_var'].set(segment_data['ramp_rate'])
                    segment['hold_var'].set(segment_data['hold_time'])
                
                messagebox.showinfo("Success", "Temperature profile loaded successfully")
                
        except Exception as e:
            messagebox.showerror("Load Error", f"Error loading profile: {e}")

    def on_temp_profile_change(self, event=None):
        """Handle temperature profile type change"""
        profile_type = self.temp_profile_var.get()
        
        # Clear existing widgets in profile frame
        for widget in self.profile_frame.winfo_children():
            widget.destroy()
        
        if profile_type == "constant":
            # Simple constant temperature input
            frame = ttk.Frame(self.profile_frame)
            frame.pack(fill='x', padx=5, pady=5)
            
            ttk.Label(frame, text="Peak Temperature (K):").grid(row=0, column=0, sticky='w', padx=5, pady=5)
            peak_temp_var = tk.DoubleVar(value=1000.0)
            ttk.Entry(frame, textvariable=peak_temp_var, width=15).grid(row=0, column=1, padx=5, pady=5)
            self.param_vars['peak_temperature'] = peak_temp_var
            
            # Info label
            info_label = ttk.Label(frame, text="Constant temperature will be applied to the beam area", 
                                font=('TkDefaultFont', 9, 'italic'), foreground='gray')
            info_label.grid(row=1, column=0, columnspan=2, padx=5, pady=5)
            
        elif profile_type == "programmable":
            # Create the programmable profile UI
            self.create_programmable_profile_ui()
            
        elif profile_type == "from_file":
            # File selection UI
            frame = ttk.Frame(self.profile_frame)
            frame.pack(fill='x', padx=5, pady=5)
            
            ttk.Label(frame, text="Temperature Profile File:").grid(row=0, column=0, sticky='w', padx=5, pady=5)
            
            file_frame = ttk.Frame(frame)
            file_frame.grid(row=0, column=1, padx=5, pady=5, sticky='w')
            
            self.temp_profile_file_var = tk.StringVar(value="")
            file_entry = ttk.Entry(file_frame, textvariable=self.temp_profile_file_var, width=30, state='readonly')
            file_entry.pack(side='left')
            
            def browse_temp_file():
                filename = filedialog.askopenfilename(
                    title="Select Temperature Profile File",
                    filetypes=[("CSV files", "*.csv"), ("Excel files", "*.xlsx"), ("JSON files", "*.json"), ("All files", "*.*")]
                )
                if filename:
                    self.temp_profile_file_var.set(filename)
                    messagebox.showinfo("File Selected", f"Temperature profile file:\n{filename}")
                    
            browse_btn = ttk.Button(file_frame, text="Browse", command=browse_temp_file)
            browse_btn.pack(side='left', padx=(5, 0))
            
            self.param_vars['temp_profile_file'] = self.temp_profile_file_var
            
            # Info about file format
            info_text = """File format (CSV/Excel):
    - Column 1: Time (s)
    - Column 2: Temperature (K)

    The temperature will be interpolated between points."""
            info_label = ttk.Label(frame, text=info_text, font=('TkDefaultFont', 8), foreground='gray')
            info_label.grid(row=1, column=0, columnspan=2, padx=5, pady=10, sticky='w')

    def create_control_buttons(self, parent):
        """Create control buttons"""
        button_frame = ttk.Frame(parent)
        button_frame.pack(fill='x', padx=5, pady=5)
        
        self.run_button = ttk.Button(button_frame, text="Run Simulation", 
                                   command=self.run_simulation)
        self.run_button.pack(side='left', padx=5)
            
        self.stop_button = ttk.Button(button_frame, text="Stop", 
                                    command=self.stop_simulation, state='disabled')
        self.stop_button.pack(side='left', padx=5)
        
        # self.notebook = ttk.Notebook(parent)
        # self.notebook.pack(fill='both', expand=True, padx=5, pady=5)
        
        # # Create parameter tabs - PASS THE NOTEBOOK AS PARENT
        # self.create_material_tab(self.notebook)  # Add parent argument
        # self.create_geometry_tab(self.notebook)  # Add parent argument
        # self.create_boundary_tab()  # This might need parent too
        # self.create_simulation_tab()

        ttk.Button(button_frame, text="Clear Results", 
                  command=self.clear_results).pack(side='left', padx=5)
        
        ttk.Button(button_frame, text="Save Results", 
                  command=self.save_results).pack(side='left', padx=5)
        
        ttk.Button(button_frame, text="Load Config", 
                  command=self.load_config).pack(side='left', padx=5)

    def create_status_panel(self, parent):
        """Create status and progress panel"""
        status_frame = ttk.Frame(parent)
        status_frame.pack(fill='x', padx=5, pady=5)
        
        # Status label
        status_label = ttk.Label(status_frame, textvariable=self.status_var, foreground="blue")
        status_label.pack(anchor='w')
        
         # Timer display
        timer_frame = ttk.Frame(status_frame)
        timer_frame.pack(fill='x', pady=2)
            
        ttk.Label(timer_frame, text="Elapsed Time:").pack(side='left')
        timer_label = ttk.Label(timer_frame, textvariable=self.timer_var, 
                            font=('Courier', 12, 'bold'), foreground="green")
        timer_label.pack(side='left', padx=(10, 0))

        # Progress bar
        self.progress_bar = ttk.Progressbar(status_frame, variable=self.progress_var, 
                                          maximum=100, length=300)
        self.progress_bar.pack(fill='x', pady=2)

    def create_plot_area(self, parent):
        """Create the plotting area"""
        # Create matplotlib figure with 2x3 layout for 5 plots
        self.fig = plt.figure(figsize=(15, 10))
        
        # Create 5 subplots in a 2x3 grid
        self.ax1 = self.fig.add_subplot(2, 3, 1)  # Top-left
        self.ax2 = self.fig.add_subplot(2, 3, 2)  # Top-center
        self.ax3 = self.fig.add_subplot(2, 3, 3)  # Top-right
        self.ax4 = self.fig.add_subplot(2, 3, 4)  # Bottom-left
        self.ax5 = self.fig.add_subplot(2, 3, 5)  # Bottom-center
        self.ax6 = self.fig.add_subplot(2, 3, 6) 

        self.fig.suptitle("Simulation Results")
        
        # Create canvas
        self.canvas = FigureCanvasTkAgg(self.fig, parent)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        
        # Initialize empty plots
        for ax in [self.ax1, self.ax2, self.ax3, self.ax4, self.ax5, self.ax6]:
            ax.set_title("No data")
            ax.grid(True, alpha=0.3)
        
        # Adjust layout to prevent overlap
        self.fig.tight_layout(rect=[0, 0.03, 1, 0.95])


    def on_sim_type_change(self):
        """Handle simulation type change"""
        self.update_boundary_tab()
        self.clear_results()

    def get_parameters(self):
        """Collect all parameters from GUI and sanitize types."""
        params = {}

        # Get all parameters from param_vars
        for key, var in self.param_vars.items():
            try:
                params[key] = var.get()
            except tk.TclError:
                pass

        # ------------------------------------------------------------
        # Laser position handling
        # ------------------------------------------------------------
        for key in ["laser_x_position", "laser_y_position"]:
            if key in params:
                value = params[key]

                if value is None:
                    params.pop(key, None)
                    continue

                if isinstance(value, str):
                    value_str = value.strip().lower()

                    if value_str in ["center", ""]:
                        params.pop(key, None)
                    else:
                        try:
                            params[key] = float(value)
                        except ValueError:
                            messagebox.showerror(
                                "Error",
                                f"Invalid {key}. Use a number or 'center'."
                            )
                            return None
                else:
                    try:
                        params[key] = float(value)
                    except Exception:
                        params.pop(key, None)

        # ------------------------------------------------------------
        # Temperature-dependent property flags
        # ------------------------------------------------------------
        if hasattr(self, "use_temp_dep_var"):
            params["use_temperature_dependent_properties"] = self.use_temp_dep_var.get()
            params["property_variation_type"] = "custom_equation"

        if hasattr(self, "use_temp_dep_emissivity_var"):
            params["use_temperature_dependent_emissivity"] = (
                self.use_temp_dep_emissivity_var.get()
            )
            params["emissivity_base"] = params.get(
                "emissivity",
                self.param_vars.get("emissivity", tk.DoubleVar(value=0.35)).get()
            )
            if "emissivity_equation" not in params:
                params["emissivity_equation"] = "emissivity_base"

        # ------------------------------------------------------------
        # Auto-sync base material properties
        # ------------------------------------------------------------
        if "k" in params:
            params["k_base"] = params["k"]
        if "rho" in params:
            params["rho_base"] = params["rho"]
        if "cp" in params:
            params["cp_base"] = params["cp"]

        # ------------------------------------------------------------
        # Integer parameters
        # ------------------------------------------------------------
        int_keys = [
            "output_interval",
            "cells_across_beam",
            "initial_refinement_passes",
            "max_cells",
            "amr_interval",
            "max_cells_across_beam_after_amr",
        ]

        for key in int_keys:
            if key in params:
                try:
                    params[key] = int(float(params[key]))
                except Exception:
                    pass

        # ------------------------------------------------------------
        # Float parameters
        # ------------------------------------------------------------
        float_keys = [
            "k", "rho", "cp",
            "T_melt", "T_ambient", "emissivity", "stefan_boltzmann",
            "length", "width", "height",
            "peak_laser_power", "beam_radius", "absorptivity",
            "total_time", "dt", "output_time_interval",
            "convection_coeff",
            "z_resolution_microns", "edge_cell_factor",
            "min_amr_time", "min_time_between_adaptations",
            "amr_indicator_percentile", "max_amr_marked_fraction",
            "amr_max_refine_radius_factor",
            "dt_min", "dt_max",
            "max_dt_growth_factor", "max_dt_shrink_factor",
            "target_temp_change_per_step",
            "large_temp_change_per_step",
            "small_temp_change_per_step",
            "implicit_dt_diffusion_factor",
            "time_scale_factor",
        ]

        for key in float_keys:
            if key in params:
                try:
                    params[key] = float(params[key])
                except Exception:
                    pass

        # ------------------------------------------------------------
        # Remove old mesh parameter if present
        # ------------------------------------------------------------
        params.pop("mesh_resolution", None)

        print(f"DEBUG get_parameters: All params = {params}")

        return params
    
    def validate_current_parameters(self):
        """Validate current parameters"""
        params = self.get_parameters()
        errors = []
        
        # Basic validation
        for key, value in params.items():
            if isinstance(value, (int, float)):
                if key in ['k', 'rho', 'cp', 'length', 'width', 'height', 'total_time', 'dt'] and value <= 0:
                    errors.append(f"{key} must be positive")
                elif key == 'mesh_resolution' and value < 4:
                    errors.append("Mesh resolution must be at least 4")
        
        # Simulation-specific validation
        sim_type = self.sim_type_var.get()
        if sim_type == "fixed_temp":
            if 'fixed_temp' not in params or params['fixed_temp'] <= 0:
                errors.append("Fixed temperature must be positive")
        elif sim_type == "laser_heating":
            if 'peak_laser_power' not in params or params['peak_laser_power'] <= 0:
                errors.append("Laser power must be positive")
            # Validate power file if using from_file profile
            if params.get('power_profile') == 'from_file':
                power_file = params.get('power_file', '')
                if not power_file:
                    errors.append("Power file is required when using 'from_file' profile")
                elif not Path(power_file).exists():
                    errors.append("Power file does not exist")

        # Time scaling validation
        if params.get('scale_thermal_properties', False):
            scale_factor = params.get('time_scale_factor', 1.0)
            if scale_factor <= 0:
                errors.append("Time scale factor must be positive")
            elif scale_factor > 10000:
                errors.append("Time scale factor too large (max 10000x recommended)")
            
            # Check if time scaling makes sense
            total_time = params.get('total_time', 1.0)
            dt = params.get('dt', 0.001)
            
            if scale_factor > 1.0:
                scaled_time = total_time / scale_factor
                scaled_dt = dt / scale_factor
                
                if scaled_time < 0.001:
                    errors.append(f"Scaled total time ({scaled_time:.6f}s) too small")
                if scaled_dt < 1e-9:
                    errors.append(f"Scaled time step ({scaled_dt:.2e}s) too small")
        
        # Emissivity validation
        emissivity = params.get('emissivity', 0.8)
        if not (0.0 <= emissivity <= 1.0):
            errors.append("Emissivity must be between 0.0 and 1.0")
            
        return errors

    def run_simulation(self):
        """Main simulation runner - called from GUI thread"""
        if self.simulation_running:
            return
    
        # Validate parameters first
        errors = self.validate_current_parameters()
        if errors:
            messagebox.showerror("Parameter Error", "\n".join(errors))
            return
        
        # Update UI state
        self.simulation_running = True
        self.run_button.config(state='disabled')
        self.stop_button.config(state='normal')
        self.status_var.set("Starting simulation...")
        self.progress_var.set(0)
        
        # Start timer
        self.start_timer()

        # Clear previous results
        self.results = None
        self.clear_plots()
        
        # Start background thread
        self.simulation_thread = threading.Thread(target=self._simulation_worker)
        self.simulation_thread.daemon = True
        self.simulation_thread.start()

    def _simulation_worker(self):
        """Background worker - only communicates via root.after()"""
        try:
            # Get parameters (thread-safe copy)
            params = self.get_parameters()
            
            sim_type = self.sim_type_var.get()
            print(f"DEBUG: Simulation type: {sim_type}")
            print(f"DEBUG: Parameters: {params}")

            # Parameter name mapping for compatibility
            if 'laser_power' in params and 'peak_laser_power' not in params:
                params['peak_laser_power'] = params['laser_power']
            
            sim_type = self.sim_type_var.get()
            
            # Update status
            self.root.after(0, lambda: self.status_var.set("Creating simulation..."))
            
            # Create simulation
            if sim_type == "fixed_temp":
                self.current_simulation = FixedTempSimulation()
            elif sim_type == "laser_heating":
                self.current_simulation = LaserHeatingSimulation()
            elif sim_type == "validation":
                self.current_simulation = AnalyticalValidationSimulation()
                
                # Parse validation times
                if 'validation_times_str' in params:
                    try:
                        times_str = params['validation_times_str']
                        times = [float(t.strip()) for t in times_str.split(',')]
                        params['validation_times'] = times
                        params.pop('validation_times_str')  # Remove the string version
                    except Exception as e:
                        print(f"Error parsing validation times: {e}")
                        print("Using default validation times")
            # In the _simulation_worker method, add handling for beam_temp_bc:
            elif sim_type == "beam_temp_bc":
                from simulation.beam_temp_bc import BeamTempBCSimulation
                self.current_simulation = BeamTempBCSimulation()
                
                # Convert profile segments from GUI to simulation format
                profile_type = params.get('temp_profile_type', 'programmable')
                
                if profile_type == "programmable":
                    segments = []
                    # Check if profile_segments exists as an attribute
                    if hasattr(self, 'profile_segments'):
                        for segment in self.profile_segments:
                            segments.append({
                                'target_temp': segment['temp_var'].get(),
                                'ramp_rate': segment['ramp_var'].get(),
                                'hold_time': segment['hold_var'].get()
                            })
                    params['profile_segments'] = segments
                
                params['temp_profile_type'] = profile_type
            else:
                raise ValueError(f"Unknown simulation type: {sim_type}")
            
            # Set parameters
            print(f"DEBUG: Setting parameters on simulation: {params}")
            self.current_simulation.set_parameters(params)

            # Debug: Check what the simulation thinks its parameters are
            print(f"DEBUG: Simulation parameters after set: {self.current_simulation.parameters}")
            
            # Update status
            self.root.after(0, lambda: self.status_var.set("Running simulation..."))
            
            # Run simulation with progress callback
            self.results = self.current_simulation.run(
                progress_callback=self._thread_safe_progress_update
            )       

            # Success - update UI via main thread
            self.root.after(0, self._simulation_success)
            
        except Exception as e:
            # Error - update UI via main thread
            error_msg = str(e)
            print(f"Simulation error: {error_msg}")  # Debug output
            self.root.after(0, lambda: self._simulation_error(error_msg))

    def _thread_safe_progress_update(self, progress):
        """Thread-safe progress update"""
        self.root.after(0, lambda: self.progress_var.set(progress))

    def _simulation_success(self):
        """Handle successful simulation completion - called from main thread"""
        self.simulation_running = False
        self.run_button.config(state='normal')
        self.stop_button.config(state='disabled')
        
        # Stop timer but keep final time displayed
        self.stop_timer()
        
        # Calculate final time
        if self.start_time is not None:
            import time
            total_time = time.time() - self.start_time
            hours = int(total_time // 3600)
            minutes = int((total_time % 3600) // 60)
            seconds = int(total_time % 60)
            final_time = f"{hours:02d}:{minutes:02d}:{seconds:02d}"
            self.status_var.set(f"Simulation completed in {final_time}")
        else:
            self.status_var.set("Simulation completed")
        
        self.progress_var.set(100)
        
        # Plot results
        if self.results:
            self.update_plots()

    def _simulation_error(self, error_msg):
        """Handle simulation error - called from main thread"""
        self.simulation_running = False
        self.run_button.config(state='normal')
        self.stop_button.config(state='disabled')
        
        # Stop timer and show error
        self.stop_timer()
        if self.start_time is not None:
            import time
            total_time = time.time() - self.start_time
            minutes = int(total_time // 60)
            seconds = int(total_time % 60)
            self.status_var.set(f"Simulation failed after {minutes:02d}:{seconds:02d}")
        else:
            self.status_var.set("Simulation failed")
        
        messagebox.showerror("Simulation Error", f"Simulation failed:\n{error_msg}")

    def stop_simulation(self):
        """Stop the running simulation"""
        if not self.simulation_running:
            return
        
        # Request stop
        if self.current_simulation:
            self.current_simulation.stop()
        
        # Stop timer
        self.stop_timer()
        if self.start_time is not None:
            import time
            total_time = time.time() - self.start_time
            minutes = int(total_time // 60)
            seconds = int(total_time % 60)
            self.status_var.set(f"Simulation stopped after {minutes:02d}:{seconds:02d}")
        else:
            self.status_var.set("Simulation stopped")
        
        # Update UI
        self.simulation_running = False
        self.run_button.config(state='normal')
        self.stop_button.config(state='disabled')

    # ==================== PLOT MANAGEMENT ====================

    def update_plots(self):
        """Update plots with simulation results"""
        if not self.results:
            return
            
        # Clear previous plots
        self.clear_plots()
        
        try:
            # Update plots based on results
            if self.current_simulation:
                self.current_simulation.plot_results(self.results, [self.ax1, self.ax2, self.ax3, self.ax4, self.ax5, self.ax6])
            
            plt.tight_layout()
            self.canvas.draw()
            
        except Exception as e:
            print(f"Error updating plots: {e}")
            messagebox.showerror("Plot Error", f"Error updating plots: {e}")

    def clear_plots(self):
        """Clear all plots"""

        for cbar in self.colorbars:
            try:
                cbar.remove()
            except:
                pass  # Colorbar might already be removed
        self.colorbars.clear()

        for ax in [self.ax1, self.ax2, self.ax3, self.ax4, self.ax5, self.ax6]:
            ax.clear()
            ax.set_title("No data")
            ax.grid(True, alpha=0.3)
        self.canvas.draw()

    def clear_results(self):
        """Clear all results"""
        self.results = None
        self.clear_plots()
        self.status_var.set("Ready")
        self.progress_var.set(0)

    # ==================== FILE OPERATIONS ====================

    def save_results(self):
        """Save simulation results"""
        if not self.results:
            messagebox.showwarning("No Results", "No simulation results to save")
            return
            
        filename = filedialog.asksaveasfilename(
            defaultextension=".json",
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                if self.current_simulation:
                    self.current_simulation.save_results(self.results, filename)
                    messagebox.showinfo("Success", f"Results saved to {filename}")
            except Exception as e:
                messagebox.showerror("Save Error", f"Error saving results: {e}")

    def load_config(self):
        """Load configuration from file"""
        filename = filedialog.askopenfilename(
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")]
        )
        
        if filename:
            try:
                with open(filename, 'r') as f:
                    config = json.load(f)
                
                if 'parameters' in config:
                    # Update GUI parameters
                    for key, value in config['parameters'].items():
                        if key in self.param_vars:
                            self.param_vars[key].set(value)
                    
                    messagebox.showinfo("Success", f"Configuration loaded from {filename}")
                    
            except Exception as e:
                messagebox.showerror("Load Error", f"Error loading configuration: {e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = ThermalSimulationGUI(root)
    root.mainloop()
