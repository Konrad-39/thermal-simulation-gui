import dolfin as df
import numpy as np

def _outward_cell_sizes(D, h0, g):
    """Cell sizes starting near h0, growing by at most g, that exactly fill D."""
    if D <= 1e-12:
        return np.array([])
    if D <= 1.5 * h0:
        return np.array([D])
    n = 1
    while h0 * (g**n - 1.0) / (g - 1.0) < D:
        n += 1
    f = lambda r: h0 * n if abs(r - 1.0) < 1e-12 else h0 * (r**n - 1.0) / (r - 1.0)
    if f(1.0) >= D:
        m = int(np.ceil(D / h0))
        return np.full(m, D / m)
    lo, hi = 1.0, g
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) < D else (lo, mid)
    sizes = h0 * (0.5 * (lo + hi)) ** np.arange(n)
    return sizes * (D / sizes.sum())


def _graded_axis(L, center, half_fine, h_fine, g):
    a = max(0.0, center - half_fine)
    b = min(L, center + half_fine)
    nf = max(1, int(np.ceil((b - a) / h_fine)))
    h0 = (b - a) / nf
    fine = np.linspace(a, b, nf + 1)
    left = a - np.cumsum(_outward_cell_sizes(a, h0, g))
    right = b + np.cumsum(_outward_cell_sizes(L - b, h0, g))
    nodes = np.concatenate([left[::-1], fine, right])
    nodes[0], nodes[-1] = 0.0, L
    return nodes


def _graded_z(H, h_top, g):
    sizes = _outward_cell_sizes(H, h_top, g)         # first cell at laser face
    z = (H - np.concatenate([[0.0], np.cumsum(sizes)]))[::-1]
    z[0], z[-1] = 0.0, H
    return z

class ThermalMesh1D:
    """Simplified version of ThermalMesh for 1D problems"""
    
    def __init__(self, parameters):
        self.parameters = parameters
        
    def create_graded_mesh_periodic(self):
        """Create graded mesh optimized for periodic BC"""
        L = self.parameters['length']
        k = self.parameters['k']
        rho = self.parameters['rho']
        cp = self.parameters['cp']
        omega = self.parameters['omega']
        
        # Calculate key length scales
        alpha = k / (rho * cp)
        penetration_depth = np.sqrt(2 * alpha / omega)
        
        # Determine mesh parameters
        cells_in_boundary_layer = 20  # Minimum cells in penetration depth
        min_cell_size = penetration_depth / cells_in_boundary_layer
        
        # Use exponential stretching
        n_cells = int(self.parameters.get('mesh_resolution', 100))
        stretching_factor = 3.0  # How much to stretch
        
        # Generate points with exponential distribution
        xi = np.linspace(0, 1, n_cells + 1)
        x_points = L * (np.exp(stretching_factor * xi) - 1) / (np.exp(stretching_factor) - 1)
        
        # Ensure minimum resolution near boundary
        # Refine near x=0 if needed
        refined_points = [0.0]
        for i in range(1, len(x_points)):
            if x_points[i] < 3 * penetration_depth:
                # Add intermediate points if spacing is too large
                if x_points[i] - refined_points[-1] > min_cell_size:
                    n_intermediate = int((x_points[i] - refined_points[-1]) / min_cell_size)
                    for j in range(1, n_intermediate):
                        refined_points.append(refined_points[-1] + min_cell_size)
            refined_points.append(x_points[i])
        
        x_points = np.unique(np.array(refined_points))
        
        # Create mesh with custom points using MeshEditor
        mesh = df.Mesh()
        editor = df.MeshEditor()
        editor.open(mesh, "interval", 1, 1)
        
        n_vertices = len(x_points)
        n_cells = n_vertices - 1
        
        editor.init_vertices(n_vertices)
        editor.init_cells(n_cells)
        
        # Add vertices - FIXED: pass as list
        for i in range(n_vertices):
            editor.add_vertex(i, [float(x_points[i])])  # Pass as list with one element
        
        # Add cells (connecting consecutive vertices)
        for i in range(n_cells):
            editor.add_cell(i, [i, i+1])  # Can pass as regular list
        
        editor.close()
        
        # Print mesh info
        print(f"  Created graded mesh with {n_cells} cells")
        print(f"  Penetration depth: {penetration_depth*1000:.1f} mm")
        print(f"  Min cell size: {min_cell_size*1000:.3f} mm")
        
        return mesh


class ThermalMesh:
    """Handles mesh creation and adaptive refinement for thermal simulations"""
    
    def __init__(self, parameters, comm=None):
        self.parameters = parameters
        self.comm = comm
        self.mesh = None
        
    # def create_mesh(self, comm=None):
    #     """
    #     Create initial mesh.

    #     Recommended strategy:
    #     - use_beam_graded_mesh = True for laser simulations
    #     - uniform mesh only for testing/convergence studies
    #     """
    #     if self.parameters.get('use_graded_mesh', True):
    #         self.mesh = self.create_beam_graded_mesh(comm)
    #     else:
    #         self.mesh = self.create_uniform_mesh(comm)

    #     self.print_beam_resolution_report(self.mesh)
        # return self.mesh


    def create_mesh(self, comm=None):
        if self.parameters.get("use_graded_mesh", True):
            self.mesh = self.create_graded_box_mesh(comm)
        else:
            self.mesh = self.create_uniform_mesh(comm)
        self.print_beam_resolution_report(self.mesh)
        return self.mesh

    def create_graded_box_mesh(self, comm=None):
        p = self.parameters
        L, W, H = float(p['length']), float(p['width']), float(p['height'])
        R = float(p['beam_radius'])
        cx, cy = self._get_laser_position()

        N      = int(p.get('cells_across_beam', 12))             # across the DIAMETER
        h_xy   = 2.0 * R / N
        half_f = float(p.get('fine_zone_radius_factor', 2.0)) * R
        g_xy   = float(p.get('far_growth_ratio', 1.3))
        h_top  = float(p.get('z_first_layer_microns', 10.0)) * 1e-6
        g_z    = float(p.get('z_growth_ratio', 1.25))
        max_cells = int(p.get('max_cells', 300000))

        xs = _graded_axis(L, cx, half_f, h_xy, g_xy)
        ys = _graded_axis(W, cy, half_f, h_xy, g_xy)
        zs = _graded_z(H, h_top, g_z)
        nx, ny, nz = len(xs) - 1, len(ys) - 1, len(zs) - 1
        est = 6 * nx * ny * nz

        print(f"Graded mesh: {nx} x {ny} x {nz} boxes, ~{est:,} tets; "
            f"beam h={h_xy*1e6:.0f} um, top layer={h_top*1e6:.0f} um")
        if est > max_cells:
            raise ValueError(
                f"Estimated {est:,} cells > max_cells={max_cells:,}. "
                "Lower cells_across_beam, or raise far_growth_ratio / z_growth_ratio.")

        pts = (df.Point(0, 0, 0), df.Point(L, W, H))
        mesh = (df.BoxMesh(comm, *pts, nx, ny, nz) if comm is not None
                else df.BoxMesh(*pts, nx, ny, nz))
        c = mesh.coordinates()
        c[:, 0] = xs[np.rint(c[:, 0] / L * nx).astype(int)]
        c[:, 1] = ys[np.rint(c[:, 1] / W * ny).astype(int)]
        c[:, 2] = zs[np.rint(c[:, 2] / H * nz).astype(int)]
        self.mesh = mesh
        return mesh

       
    def create_uniform_mesh(self, comm=None):
        """
        Create uniform mesh.

        This is mostly for convergence testing. For normal laser simulations,
        create_beam_graded_mesh() is preferred.
        """
        from dolfin import Point, BoxMesh
        import numpy as np

        L = self.parameters['length']
        W = self.parameters['width']
        H = self.parameters['height']

        beam_radius = float(self.parameters['beam_radius'])
        cells_across_beam = int(self.parameters.get('cells_across_beam', 12))

        # IMPORTANT: cells across beam means diameter
        cell_size_xy = 2.0 * beam_radius / cells_across_beam

        nx = max(2, int(np.ceil(L / cell_size_xy)))
        ny = max(2, int(np.ceil(W / cell_size_xy)))

        z_res_microns = float(self.parameters.get('z_resolution_microns', 25.0))
        z_res = z_res_microns * 1e-6
        nz = max(2, int(np.ceil(H / z_res)))

        estimated_cells = nx * ny * nz * 6

        print("\n" + "=" * 70)
        print("CREATING UNIFORM MESH")
        print("=" * 70)
        print(f"Domain: {L*1000:.2f} x {W*1000:.2f} x {H*1e6:.1f} µm")
        print(f"Beam radius: {beam_radius*1000:.3f} mm")
        print(f"Cells across beam diameter: {cells_across_beam}")
        print(f"XY cell size: {cell_size_xy*1000:.4f} mm")
        print(f"Z resolution: {z_res_microns:.2f} µm")
        print(f"Divisions: {nx} x {ny} x {nz}")
        print(f"Estimated tetra cells: ~{estimated_cells:,}")
        print("=" * 70 + "\n")

        if comm is not None:
            mesh = BoxMesh(comm, Point(0, 0, 0), Point(L, W, H), nx, ny, nz)
        else:
            mesh = BoxMesh(Point(0, 0, 0), Point(L, W, H), nx, ny, nz)

        self.mesh = mesh
        return mesh

    def conservative_interpolation(self, u_old, mesh_old, u_new, mesh_new):
        """Interpolate while conserving total thermal energy"""
        # Calculate total energy on old mesh
        mass_old = df.assemble(u_old * df.dx)
        
        # Standard interpolation
        u_new.interpolate(u_old)
        
        # Calculate total energy on new mesh
        mass_new = df.assemble(u_new * df.dx)
        
        # Correct for conservation
        if mass_new > 0:
            correction_factor = mass_old / mass_new
            u_new.vector()[:] *= correction_factor

    def calculate_stable_time_step(self):
        """Calculate stable time step based on largest cell size"""
        if self.mesh is None:
            raise RuntimeError("Mesh not created yet")
        
        # Material properties (account for temperature dependence if enabled)
        if hasattr(self, 'parameters') and self.parameters.get('use_temperature_dependent_properties', False):
            # Use worst-case (highest diffusivity)
            k_max = self.parameters.get('k', 45.0) * 2  # Assume k could double
            rho_min = self.parameters.get('rho', 7850.0) * 0.8  # Assume rho could decrease
            cp_min = self.parameters.get('cp', 460.0) * 0.8  # Assume cp could decrease
            alpha_max = k_max / (rho_min * cp_min)
        else:
            k = self.parameters.get('thermal_conductivity', 45.0)
            rho = self.parameters.get('density', 7850.0)
            cp = self.parameters.get('specific_heat', 460.0)
            alpha_max = k / (rho * cp)
        
        # Maximum cell size (largest cell in mesh)
        h_max = self.mesh.hmax()
        
        # CFL condition for heat equation: dt < h²/(2*α)
        # Using h_max ensures stability for ALL cells
        safety_factor = 0.25
        dt_stable_max_cell = safety_factor * h_max**2 / (2 * alpha_max)
        
        # Also check minimum cell for accuracy
        h_min = self.mesh.hmin()
        dt_stable_min_cell = safety_factor * h_min**2 / (2 * alpha_max)
        
        print(f"  Mesh cell sizes: min={h_min*1000:.3f}mm, max={h_max*1000:.3f}mm")
        print(f"  Stable dt for largest cell: {dt_stable_max_cell:.2e}s")
        print(f"  Stable dt for smallest cell: {dt_stable_min_cell:.2e}s")
        
        return dt_stable_min_cell

    def check_diffusion_length(self, dt):
        """Check if heat can diffuse across largest cell in one timestep"""
        if self.mesh is None:
            return False, "No mesh"
        
        # Get thermal diffusivity
        k = self.parameters.get('thermal_conductivity', 45.0)
        rho = self.parameters.get('density', 7850.0)
        cp = self.parameters.get('specific_heat', 460.0)
        alpha = k / (rho * cp)
        
        # Diffusion length in time dt
        diffusion_length = np.sqrt(2 * alpha * dt)
        
        # Maximum cell size
        h_max = self.mesh.hmax()
        
        # Check if diffusion length covers the cell
        ratio = diffusion_length / h_max
        
        is_ok = ratio >= 0.5  # Want diffusion to cover at least half the cell
        
        msg = f"Diffusion length: {diffusion_length*1000:.3f}mm, Max cell: {h_max*1000:.3f}mm, Ratio: {ratio:.2f}"
        
        return is_ok, msg

    def calculate_physical_mesh_scales(self):
        """
        Determine mesh targets from material properties, laser dimensions,
        sample dimensions, and the experimental timescale.

        All lengths are returned in meters.
        """

        p = self.parameters

        def get_property(primary, legacy, default=None):
            value = p.get(primary, p.get(legacy, default))
            if value is None:
                raise ValueError(
                    f"Missing material property: {primary} (or {legacy})"
                )
            return float(value)

        # ------------------------------------------------------------
        # Material properties
        # ------------------------------------------------------------
        k = get_property("thermal_conductivity", "k")
        rho = get_property("density", "rho")
        cp = get_property("specific_heat", "cp")

        if k <= 0 or rho <= 0 or cp <= 0:
            raise ValueError("Material properties must be positive.")

        alpha = k / (rho * cp)

        # ------------------------------------------------------------
        # Geometry
        # ------------------------------------------------------------
        R = float(p["beam_radius"])
        L = float(p["length"])
        W = float(p["width"])
        H = float(p["height"])

        if min(R, L, W, H) <= 0:
            raise ValueError("Beam radius and sample dimensions must be positive.")

        # ------------------------------------------------------------
        # Experimental timescales
        # ------------------------------------------------------------
        total_time = float(p["total_time"])

        # Earliest time at which accurate gradients are required.
        # This must be selected based on the experiment.
        t_min = float(p.get("gradient_time_min", 1.0e-3))

        if total_time <= 0 or t_min <= 0:
            raise ValueError("Simulation and gradient times must be positive.")

        if t_min > total_time:
            raise ValueError(
                "gradient_time_min cannot exceed total_time."
            )

        diffusion_min = np.sqrt(2.0 * alpha * t_min)
        diffusion_total = np.sqrt(2.0 * alpha * total_time)

        # ------------------------------------------------------------
        # Lateral resolution
        # ------------------------------------------------------------
        cells_across_beam = int(p.get("cells_across_beam", 24))

        h_xy_beam = 2.0 * R / cells_across_beam

        # Also resolve early lateral thermal diffusion.
        h_xy_diffusion = diffusion_min / 5.0

        h_xy = min(h_xy_beam, h_xy_diffusion)

        # ------------------------------------------------------------
        # Through-thickness resolution
        # ------------------------------------------------------------
        # This is a maximum allowed spacing, not a required spacing.
        h_z_max = float(
            p.get("z_resolution_max_microns", 25.0)
        ) * 1e-6

        h_z_diffusion = diffusion_min / 5.0

        h_z = min(h_z_max, h_z_diffusion)

        # Optional laser deposition / hotspot depth constraint.
        hotspot_depth = p.get("hotspot_depth", None)

        if hotspot_depth is not None:
            hotspot_depth = float(hotspot_depth)
            if hotspot_depth <= 0:
                raise ValueError("hotspot_depth must be positive.")
            h_z = min(h_z, hotspot_depth / 4.0)

        # ------------------------------------------------------------
        # Far-field resolution
        # ------------------------------------------------------------
        edge_factor = float(p.get("edge_cell_factor", 10.0))

        # Do not let the far field become so coarse that it misses
        # the thermal diffusion field over the complete experiment.
        h_far_diffusion = diffusion_total / 8.0

        h_far = min(
            edge_factor * h_xy,
            max(h_xy, h_far_diffusion)
        )

        # ------------------------------------------------------------
        # Estimate mesh dimensions and cell count
        # ------------------------------------------------------------
        nx_est = int(np.ceil(L / h_far))
        ny_est = int(np.ceil(W / h_far))
        nz_est = int(np.ceil(H / h_z))

        # A structured box mesh is divided into approximately six
        # tetrahedra per rectangular box.
        estimated_base_cells = 6 * nx_est * ny_est * nz_est

        return {
            "alpha": alpha,
            "diffusion_length_min": diffusion_min,
            "diffusion_length_total": diffusion_total,
            "h_xy": h_xy,
            "h_xy_beam": h_xy_beam,
            "h_xy_diffusion": h_xy_diffusion,
            "h_z": h_z,
            "h_far": h_far,
            "nx_est": nx_est,
            "ny_est": ny_est,
            "nz_est": nz_est,
            "estimated_base_cells": estimated_base_cells,
            "gradient_time_min": t_min,
        }
    
    def create_physics_based_graded_mesh_legacy(self, comm=None):
        """
        Create mesh with BEAM-FIRST refinement strategy.
        Prioritizes achieving target cell size in beam core before refining outer zones.
        """
        import dolfin as df
        from dolfin import Point, BoxMesh
        import numpy as np
        
        # Domain parameters
        L = self.parameters['length']
        W = self.parameters['width']
        H = self.parameters['height']
        beam_radius = self.parameters['beam_radius']
        
        # Laser position
        laser_x = self.parameters.get('laser_x_position', L/2)
        laser_y = self.parameters.get('laser_y_position', W/2)
        if laser_x is None or str(laser_x).lower() == "center":
            laser_x = L / 2
        if laser_y is None or str(laser_y).lower() == "center":
            laser_y = W / 2
        
        # Material properties for diffusion length calculation
        k = self.parameters['k']
        rho = self.parameters['rho']
        cp = self.parameters['cp']
        alpha = k / (rho * cp)
        t_total = self.parameters['total_time']
        
        # Cell size targets
        cells_across_beam = self.parameters.get('cells_across_beam', 4)
        min_cell_xy = (2.0 * beam_radius) / cells_across_beam  # Target at beam core
        
        # Far field sizing based on thermal diffusion
        diffusion_length = np.sqrt(4 * alpha * t_total)
        max_cell_xy = min(diffusion_length, min(L, W) / 8)
        
        # Z-resolution
        z_res = self.parameters.get('z_resolution_microns', 50.0) * 1e-6
        
        # Cell budget
        max_cells = self.parameters.get('max_cells', 500000)
        
        # ================================================================
        # PRINT CONFIGURATION
        # ================================================================
        print(f"\n{'='*60}")
        print(f"BEAM-FIRST GRADED MESH")
        print(f"{'='*60}")
        print(f"Domain: {L*1000:.1f} × {W*1000:.1f} × {H*1000:.3f} mm")
        print(f"Beam: radius={beam_radius*1000:.2f}mm at ({laser_x*1000:.1f}, {laser_y*1000:.1f})mm")
        print(f"\nTarget cell sizes:")
        print(f"  Beam core:  {min_cell_xy*1000:.3f} mm ({cells_across_beam} cells across beam)")
        print(f"  Far field:  {max_cell_xy*1000:.2f} mm")
        print(f"  Z-res:      {z_res*1e6:.1f} µm")
        print(f"  Max cells:  {max_cells:,}")
        
        # ================================================================
        # CREATE COARSE BASE MESH
        # ================================================================
        # Start very coarse to save budget for beam core refinement
        nx_base = max(4, int(L / max_cell_xy / 2))
        ny_base = max(4, int(W / max_cell_xy / 2))
        nz_base = max(3, int(H / z_res / 4))
        
        print(f"\nBase mesh: {nx_base} × {ny_base} × {nz_base} = ~{nx_base*ny_base*nz_base*6:,} cells")
        
        if comm is not None:
            mesh = BoxMesh(comm, Point(0, 0, 0), Point(L, W, H), nx_base, ny_base, nz_base)
        else:
            mesh = BoxMesh(Point(0, 0, 0), Point(L, W, H), nx_base, ny_base, nz_base)
        
        print(f"  Created: {mesh.num_cells():,} cells")
        
        # ================================================================
        # PHASE 1: BEAM CORE REFINEMENT (80% of budget)
        # ================================================================
        beam_budget = int(max_cells * 0.8)
        print(f"\n--- Phase 1: Beam core refinement (budget: {beam_budget:,} cells) ---")
        
        # Focus tightly on beam region
        beam_region_radius = 2.0 * beam_radius
        
        for pass_num in range(15):  # Up to 15 passes to reach target
            if mesh.num_cells() >= beam_budget:
                print(f"  Pass {pass_num+1}: Budget reached ({mesh.num_cells():,} cells)")
                break
            
            # Analyze current beam region
            cell_markers = df.MeshFunction("bool", mesh, mesh.topology().dim())
            cell_markers.set_all(False)
            
            beam_max_cell = 0.0
            cell_info = []  # (cell_index, distance, cell_size)
            
            for cell in df.cells(mesh):
                midpoint = cell.midpoint()
                dist_xy = np.sqrt((midpoint.x() - laser_x)**2 + (midpoint.y() - laser_y)**2)
                cell_size = cell.h()
                
                # Check if cell overlaps with beam region
                # (cell centroid can be outside if cell is large)
                cell_reaches_beam = dist_xy < (beam_region_radius + cell_size * 0.7)
                
                if cell_reaches_beam:
                    beam_max_cell = max(beam_max_cell, cell_size)
                    
                    # Mark if larger than target (with 30% tolerance)
                    if cell_size > min_cell_xy * 1.3:
                        cell_info.append((cell.index(), dist_xy, cell_size))
            
            # Check if target achieved
            if beam_max_cell <= min_cell_xy * 1.3:
                print(f"  Pass {pass_num+1}: ✓ Target achieved! "
                    f"(max {beam_max_cell*1000:.3f}mm ≤ target {min_cell_xy*1000:.3f}mm)")
                break
            
            if len(cell_info) == 0:
                print(f"  Pass {pass_num+1}: No cells to refine")
                break
            
            # Determine which cells to refine based on budget
            estimated_new = mesh.num_cells() + len(cell_info) * 7
            available_cells = beam_budget - mesh.num_cells()
            
            if estimated_new > beam_budget:
                # Budget-limited: refine only closest cells
                max_to_refine = min(available_cells // 8, len(cell_info), 500)
                
                if max_to_refine < 5:
                    print(f"  Pass {pass_num+1}: Budget exhausted (only {max_to_refine} cells fit)")
                    break
                
                # Sort by distance (closest first), then by size (largest first)
                cell_info.sort(key=lambda x: (x[1], -x[2]))
                indices_to_refine = set(idx for idx, dist, size in cell_info[:max_to_refine])
                
                print(f"  Pass {pass_num+1}: Budget limited - selecting {len(indices_to_refine)} closest cells")
            else:
                # Within budget - refine all identified cells
                indices_to_refine = set(idx for idx, dist, size in cell_info)
            
            # Mark selected cells
            cells_marked = 0
            for cell in df.cells(mesh):
                if cell.index() in indices_to_refine:
                    cell_markers[cell] = True
                    cells_marked += 1
            
            # Perform refinement
            if cells_marked > 0:
                expected_size = beam_max_cell / 2
                print(f"  Pass {pass_num+1}: Refining {cells_marked} cells "
                    f"({beam_max_cell*1000:.3f}mm → ~{expected_size*1000:.3f}mm)")
                mesh = df.refine(mesh, cell_markers)
                print(f"           → {mesh.num_cells():,} cells")
        
        # ================================================================
        # PHASE 2: TRANSITION ZONES (remaining budget)
        # ================================================================
        remaining_budget = max_cells - mesh.num_cells()
        print(f"\n--- Phase 2: Transition zones (budget: {remaining_budget:,} cells) ---")
        
        if remaining_budget < 1000:
            print(f"  Skipping - insufficient budget")
        else:
            # Define transition zones
            transition_zones = [
                {'r_min': 2.0, 'r_max': 5.0, 'target_factor': 2.0, 'name': 'near'},
                {'r_min': 5.0, 'r_max': 15.0, 'target_factor': 4.0, 'name': 'mid'},
            ]
            
            for zone in transition_zones:
                if mesh.num_cells() >= max_cells * 0.95:
                    print(f"  Near budget limit, stopping")
                    break
                
                target_size = min_cell_xy * zone['target_factor']
                r_min = zone['r_min'] * beam_radius
                r_max = zone['r_max'] * beam_radius
                
                cell_markers = df.MeshFunction("bool", mesh, mesh.topology().dim())
                cell_markers.set_all(False)
                cells_marked = 0
                
                for cell in df.cells(mesh):
                    midpoint = cell.midpoint()
                    dist_xy = np.sqrt((midpoint.x() - laser_x)**2 + (midpoint.y() - laser_y)**2)
                    cell_size = cell.h()
                    
                    if r_min <= dist_xy < r_max and cell_size > target_size * 1.5:
                        cell_markers[cell] = True
                        cells_marked += 1
                
                if cells_marked > 0:
                    estimated_new = mesh.num_cells() + cells_marked * 7
                    if estimated_new <= max_cells:
                        print(f"  Zone {zone['name']} (r={zone['r_min']:.0f}-{zone['r_max']:.0f}×beam): "
                            f"refining {cells_marked} cells")
                        mesh = df.refine(mesh, cell_markers)
                        print(f"           → {mesh.num_cells():,} cells")
                    else:
                        print(f"  Zone {zone['name']}: would exceed budget, skipping")
        
        # ================================================================
        # FINAL STATISTICS
        # ================================================================
        print(f"\n{'='*60}")
        print(f"FINAL MESH STATISTICS")
        print(f"{'='*60}")
        print(f"Total cells: {mesh.num_cells():,} / {max_cells:,} ({100*mesh.num_cells()/max_cells:.1f}%)")
        print(f"Global cell size: {mesh.hmin()*1000:.3f} - {mesh.hmax()*1000:.2f} mm")
        
        # Analyze beam core resolution
        beam_cell_sizes = []
        for cell in df.cells(mesh):
            midpoint = cell.midpoint()
            dist_xy = np.sqrt((midpoint.x() - laser_x)**2 + (midpoint.y() - laser_y)**2)
            if dist_xy < 2.0 * beam_radius:
                beam_cell_sizes.append(cell.h())
        
        if beam_cell_sizes:
            min_size = min(beam_cell_sizes) * 1000
            max_size = max(beam_cell_sizes) * 1000
            avg_size = np.mean(beam_cell_sizes) * 1000
            target_mm = min_cell_xy * 1000
            
            print(f"\nBeam core (r < 2×beam_radius):")
            print(f"  Cells: {len(beam_cell_sizes):,}")
            print(f"  Size range: {min_size:.3f} - {max_size:.3f} mm")
            print(f"  Average: {avg_size:.3f} mm")
            print(f"  Target: {target_mm:.3f} mm")
            
            if max_size <= target_mm * 1.3:
                print(f"\n✓ TARGET ACHIEVED")
            else:
                ratio = max_size / target_mm
                passes_needed = int(np.ceil(np.log2(ratio)))
                print(f"\n✗ TARGET NOT ACHIEVED (max/target = {ratio:.1f}×)")
                print(f"  Need ~{passes_needed} more refinement passes")
                print(f"  Solutions:")
                print(f"    1. Increase max_cells beyond {max_cells:,}")
                print(f"    2. Reduce cells_across_beam from {cells_across_beam}")
                print(f"    3. Use smaller domain")
        
        print(f"{'='*60}\n")
        
        return mesh

    def create_beam_graded_mesh(self, comm=None):
        """
        Create an initial graded mesh for laser heating.

        Strategy:
        - Start with a coarse far-field mesh.
        - Refine beam and near-beam cells first.
        - Do not mark the entire domain at once.
        - Respect max_cells.
        """
        import dolfin as df
        from dolfin import Point, BoxMesh
        import numpy as np

        L = float(self.parameters['length'])
        W = float(self.parameters['width'])
        H = float(self.parameters['height'])

        # beam_radius = float(self.parameters['beam_radius'])
        # cells_across_beam = int(self.parameters.get('cells_across_beam', 16))
        # z_resolution_microns = float(self.parameters.get('z_resolution_microns', 25.0))
        # edge_cell_factor = float(self.parameters.get('edge_cell_factor', 10.0))
        # max_cells = int(self.parameters.get('max_cells', 300000))

        # ------------------------------------------------------------
        # PHYSICS-BASED MESH TARGETS
        # ------------------------------------------------------------
        scales = self.calculate_physical_mesh_scales()

        beam_radius = float(self.parameters["beam_radius"])
        max_cells = int(self.parameters.get("max_cells", 300000))

        h_beam = scales["h_xy"]
        h_far = scales["h_far"]
        z_res = scales["h_z"]

        nx0 = max(4, scales["nx_est"])
        ny0 = max(4, scales["ny_est"])
        nz = max(2, scales["nz_est"])

        print("\n" + "=" * 70)
        print("PHYSICS-BASED GRADED MESH")
        print("=" * 70)

        print(f"Thermal diffusivity: {scales['alpha']:.4e} m²/s")
        print(
            f"Diffusion length at gradient time: "
            f"{scales['diffusion_length_min']*1000:.4f} mm"
        )
        print(
            f"Diffusion length at total time: "
            f"{scales['diffusion_length_total']*1000:.4f} mm"
        )

        print(f"Beam target h_xy: {h_beam*1000:.5f} mm")
        print(f"Beam-only target: {scales['h_xy_beam']*1000:.5f} mm")
        print(f"Diffusion target: {scales['h_xy_diffusion']*1000:.5f} mm")
        print(f"Through-thickness target: {z_res*1e6:.3f} µm")
        print(f"Far-field target: {h_far*1000:.4f} mm")

        print(f"Initial divisions: {nx0} x {ny0} x {nz}")
        print(
            f"Estimated initial tetrahedra: "
            f"{scales['estimated_base_cells']:,}"
        )
        print(f"Maximum cells: {max_cells:,}")
        print("=" * 70)

        laser_x, laser_y = self._get_laser_position()

        # Cells across beam means diameter
        # h_beam = 2.0 * beam_radius / cells_across_beam
        # h_far = edge_cell_factor * h_beam

        # z_res = z_resolution_microns * 1e-6
        # nz = max(2, int(np.ceil(H / z_res)))

        # # Coarse base mesh. Do not make this too fine globally.
        # nx0 = max(4, int(np.ceil(L / h_far)))
        # ny0 = max(4, int(np.ceil(W / h_far)))

        print("\n" + "=" * 70)
        print("CREATING BEAM-GRADED INITIAL MESH")
        print("=" * 70)
        print(f"Domain: {L*1000:.2f} x {W*1000:.2f} x {H*1e6:.1f} µm")
        print(f"Laser center: ({laser_x*1000:.3f}, {laser_y*1000:.3f}) mm")
        print(f"Beam radius: {beam_radius*1000:.3f} mm")
        print(f"Cells across beam diameter: {cells_across_beam}")
        print(f"Target beam h_xy: {h_beam*1000:.5f} mm")
        print(f"Far-field h_xy: {h_far*1000:.5f} mm")
        print(f"Z resolution: {z_resolution_microns:.2f} µm")
        print(f"Initial structured divisions: {nx0} x {ny0} x {nz}")
        print(f"Max cells: {max_cells:,}")

        if comm is not None:
            mesh = BoxMesh(comm, Point(0, 0, 0), Point(L, W, H), nx0, ny0, nz)
        else:
            mesh = BoxMesh(Point(0, 0, 0), Point(L, W, H), nx0, ny0, nz)

        print(f"Initial cells: {mesh.num_cells():,}")

        max_passes = int(self.parameters.get('initial_refinement_passes', 8))

        # Refinement zones in priority order.
        # Each zone tries to refine a limited radial region.
        zones = [
            {
                "name": "beam core",
                "radius": 1.5 * beam_radius,
                "target_h": h_beam,
                "budget_fraction": 0.70,
            },
            {
                "name": "near beam",
                "radius": 3.0 * beam_radius,
                "target_h": 2.0 * h_beam,
                "budget_fraction": 0.85,
            },
            {
                "name": "transition",
                "radius": 6.0 * beam_radius,
                "target_h": 4.0 * h_beam,
                "budget_fraction": 0.95,
            },
        ]

        for zone in zones:
            zone_budget = int(max_cells * zone["budget_fraction"])
            zone_name = zone["name"]
            zone_radius = zone["radius"]
            zone_target_h = zone["target_h"]

            print("\n" + "-" * 70)
            print(f"Refining zone: {zone_name}")
            print(f"  radius: {zone_radius*1000:.3f} mm")
            print(f"  target h: {zone_target_h*1000:.5f} mm")
            print(f"  zone budget: {zone_budget:,} cells")
            print("-" * 70)

            for pass_id in range(max_passes):
                if mesh.num_cells() >= zone_budget:
                    print(f"  Zone budget reached: {mesh.num_cells():,} cells")
                    break

                markers = df.MeshFunction("bool", mesh, mesh.topology().dim())
                markers.set_all(False)

                candidates = []
                beam_h = []

                for cell in df.cells(mesh):
                    mp = cell.midpoint()
                    r = np.sqrt((mp.x() - laser_x)**2 + (mp.y() - laser_y)**2)
                    h = cell.h()

                    if r <= beam_radius:
                        beam_h.append(h)

                    # Only consider cells in this zone, with overlap buffer.
                    # The buffer helps catch large cells whose midpoint is just outside.
                    if r <= zone_radius + 0.75 * h:
                        if h > 1.25 * zone_target_h:
                            # Priority: closer to beam first, then larger cells
                            candidates.append((cell.index(), r, h))

                if beam_h:
                    beam_h_avg = np.mean(beam_h)
                    beam_cells_est = 2.0 * beam_radius / beam_h_avg
                    beam_h_max = max(beam_h)
                else:
                    beam_cells_est = 0.0
                    beam_h_max = 0.0

                print(
                    f"  Pass {pass_id + 1}: cells={mesh.num_cells():,}, "
                    f"candidates={len(candidates):,}, "
                    f"beam_h_max={beam_h_max*1000:.5f} mm, "
                    f"est cells across beam={beam_cells_est:.1f}"
                )

                if not candidates:
                    print("  No candidates in this zone.")
                    break

                # Estimate how many cells we can refine without exceeding budget.
                available = zone_budget - mesh.num_cells()

                # Refining one tetra roughly creates about 8 children,
                # net increase approximately +7.
                max_to_refine = max(0, available // 7)

                if max_to_refine <= 0:
                    print("  No remaining budget for this zone.")
                    break

                # Do not refine too much at once.
                max_fraction = float(self.parameters.get('max_initial_marked_fraction', 0.10))
                max_by_fraction = max(1, int(max_fraction * mesh.num_cells()))

                max_to_refine = min(max_to_refine, max_by_fraction, len(candidates))

                # Sort: closest cells first, and larger cells first for same radius.
                candidates.sort(key=lambda item: (item[1], -item[2]))

                selected = set(idx for idx, r, h in candidates[:max_to_refine])

                marked = 0
                for cell in df.cells(mesh):
                    if cell.index() in selected:
                        markers[cell] = True
                        marked += 1

                if marked == 0:
                    print("  No cells marked after selection.")
                    break

                print(f"  Refining {marked:,} cells")
                mesh = df.refine(mesh, markers)
                print(f"  New cell count: {mesh.num_cells():,}")

        self.mesh = mesh

        print("\n" + "=" * 70)
        print("FINAL INITIAL MESH")
        print("=" * 70)
        print(f"Final mesh cells: {mesh.num_cells():,}")
        print(f"hmin: {mesh.hmin()*1000:.6f} mm")
        print(f"hmax: {mesh.hmax()*1000:.6f} mm")
        print("=" * 70 + "\n")

        return mesh

    def _get_laser_position(self):
        L = self.parameters['length']
        W = self.parameters['width']

        laser_x = self.parameters.get('laser_x_position', L / 2)
        laser_y = self.parameters.get('laser_y_position', W / 2)

        if laser_x is None or str(laser_x).lower() == "center":
            laser_x = L / 2

        if laser_y is None or str(laser_y).lower() == "center":
            laser_y = W / 2

        return float(laser_x), float(laser_y)

    def _calculate_gradient_indicators(self, temperature):
        """
        Calculate cell-wise AMR indicator eta_K = h_K * |grad(T)|_K.
        """
        import dolfin as df
        import numpy as np

        mesh = temperature.function_space().mesh()
        DG0 = df.FunctionSpace(mesh, "DG", 0)

        grad_mag = df.project(
            df.sqrt(df.dot(df.grad(temperature), df.grad(temperature))),
            DG0
        )

        grad_values = grad_mag.vector().get_local()

        indicators = np.zeros(mesh.num_cells())

        for cell in df.cells(mesh):
            idx = cell.index()
            indicators[idx] = cell.h() * grad_values[idx]

        return indicators, grad_values

    def _mark_cells_for_gradient_refinement(self, mesh, indicators):
        """
        Mark cells for AMR using percentile threshold of eta = h*|grad(T)|.
        """
        import dolfin as df
        import numpy as np

        markers = df.MeshFunction("bool", mesh, mesh.topology().dim())
        markers.set_all(False)

        beam_radius = float(self.parameters['beam_radius'])
        laser_x, laser_y = self._get_laser_position()

        percentile = float(self.parameters.get('amr_indicator_percentile', 97.0))
        threshold = np.percentile(indicators, percentile)

        max_marked_fraction = float(self.parameters.get('max_amr_marked_fraction', 0.05))
        max_marked = max(1, int(max_marked_fraction * mesh.num_cells()))

        max_refine_radius_factor = float(
            self.parameters.get('amr_max_refine_radius_factor', 10.0)
        )
        max_refine_radius = max_refine_radius_factor * beam_radius

        max_cells_across_beam_after_amr = int(
            self.parameters.get('max_cells_across_beam_after_amr', 32)
        )
        min_h = 2.0 * beam_radius / max_cells_across_beam_after_amr

        candidates = []

        for cell in df.cells(mesh):
            idx = cell.index()
            mp = cell.midpoint()

            r = np.sqrt((mp.x() - laser_x)**2 + (mp.y() - laser_y)**2)
            h = cell.h()

            if r > max_refine_radius:
                continue

            if h <= min_h:
                continue

            eta = indicators[idx]

            if eta >= threshold:
                candidates.append((idx, eta))

        candidates.sort(key=lambda x: x[1], reverse=True)

        selected = set(idx for idx, eta in candidates[:max_marked])

        marked = 0
        for cell in df.cells(mesh):
            if cell.index() in selected:
                markers[cell] = True
                marked += 1

        print(
            f"AMR marking: threshold={threshold:.4e}, "
            f"candidates={len(candidates):,}, marked={marked:,}, "
            f"max_marked={max_marked:,}, min_h={min_h*1000:.5f} mm"
        )

        return markers, marked, threshold

    def transfer_solution_with_projection(self, u_old, V_new):
        """Use projection instead of interpolation"""
        u_new = df.Function(V_new)
        
        # Project preserves weak form better than interpolation
        u_new = df.project(u_old, V_new)
        
        return u_new

    def _calculate_initial_resolution_legacy(self):
        """Calculate coarse initial mesh for AMR"""
        beam_radius = self.parameters['beam_radius']
        L = self.parameters['length']
        W = self.parameters['width']
        H = self.parameters['height']
        
        # Domain to beam size ratio
        domain_size = min(L, W)
        size_ratio = domain_size / (2 * beam_radius)
        
        print(f"\n{'='*60}")
        print(f"ADAPTIVE MESH SETUP")
        print(f"{'='*60}")
        print(f"Domain: {L*1000:.1f} x {W*1000:.1f} x {H*1000:.2f} mm")
        print(f"Beam diameter: {2*beam_radius*1000:.3f} mm")
        print(f"Domain/beam ratio: {size_ratio:.1f}x")
        
        # Start with coarse mesh for AMR
        if size_ratio > 100:
            nx = ny = 20  # Very coarse for large domains
        elif size_ratio > 50:
            nx = ny = 25
        elif size_ratio > 20:
            nx = ny = 30
        else:
            nx = ny = 40  # Finer for smaller domains
        
        # Z resolution
        nz = max(8, int(15 * H / L))
        
        print(f"Initial coarse mesh: {nx} x {ny} x {nz}")
        print(f"Will refine adaptively during simulation")
        print(f"{'='*60}\n")
        
        return nx, ny, nz
    
    def adapt_mesh(self, temperature, time=None, max_cells=None):
        """
        Adapt mesh based on eta_K = h_K * |grad(T)|.

        This assumes should_adapt_mesh() has already approved
        an adaptation attempt.
        """
        import dolfin as df

        mesh = temperature.function_space().mesh()

        if max_cells is None:
            max_cells = int(self.parameters.get('max_cells', 300000))
        else:
            max_cells = int(max_cells)

        if mesh.num_cells() >= max_cells:
            print("AMR skipped: mesh already at max cell count.")
            return mesh, False

        print(f"\nAdapting mesh at t={time if time is not None else -1:.6f}s")
        print(f"Current cells: {mesh.num_cells():,}")

        indicators, grad_values = self._calculate_gradient_indicators(temperature)

        markers, marked, threshold = self._mark_cells_for_gradient_refinement(
            mesh,
            indicators
        )

        if marked == 0:
            print("AMR: no cells marked.")
            return mesh, False

        estimated_new_cells = mesh.num_cells() + 7 * marked

        if estimated_new_cells > max_cells:
            print(
                f"AMR skipped: estimated new cell count {estimated_new_cells:,} "
                f"would exceed max_cells={max_cells:,}"
            )
            return mesh, False

        new_mesh = df.refine(mesh, markers)

        print(f"AMR refined {marked:,} cells.")
        print(f"New mesh cells: {new_mesh.num_cells():,}")

        self.mesh = new_mesh

        if time is not None:
            self.update_adaptation_time(time)

        return new_mesh, True

    def should_adapt_mesh(self, temperature, time, step):
        """
        Centralized AMR decision.

        This decides whether AMR should be attempted.
        The actual marking happens in adapt_mesh().
        """
        if not self.parameters.get('use_adaptive_mesh', False):
            return False

        if step == 0:
            return False

        mesh = temperature.function_space().mesh()

        max_cells = int(self.parameters.get('max_cells', 300000))
        if mesh.num_cells() >= max_cells:
            return False

        amr_interval = int(self.parameters.get('amr_interval', 25))
        if step % amr_interval != 0:
            return False

        min_amr_time = float(self.parameters.get('min_amr_time', 0.0))
        if time < min_amr_time:
            return False

        last_adapt_time = self.parameters.get('last_adapt_time', -1.0)
        min_time_between = float(
            self.parameters.get('min_time_between_adaptations', 0.0)
        )

        if last_adapt_time >= 0 and time - last_adapt_time < min_time_between:
            return False

        return True

    def get_function_space(self):
        """Get function space for current mesh"""
        if self.mesh is None:
            raise RuntimeError("Mesh not created yet")
        return df.FunctionSpace(self.mesh, 'P', 1)
    
    def update_adaptation_time(self, time):
        """Update last adaptation time"""
        self.parameters['last_adapt_time'] = time
    
    def print_beam_resolution_report(self, mesh=None):
        """
        Report mesh resolution in the laser beam region.
        """
        import dolfin as df
        import numpy as np

        if mesh is None:
            mesh = self.mesh

        if mesh is None:
            print("No mesh available for beam resolution report.")
            return

        beam_radius = float(self.parameters['beam_radius'])
        cells_across_beam = int(self.parameters.get('cells_across_beam', 12))
        target_h = 2.0 * beam_radius / cells_across_beam

        laser_x, laser_y = self._get_laser_position()

        beam_h = []
        near_h = []

        for cell in df.cells(mesh):
            mp = cell.midpoint()
            r = np.sqrt((mp.x() - laser_x)**2 + (mp.y() - laser_y)**2)

            if r <= beam_radius:
                beam_h.append(cell.h())

            if r <= 2.0 * beam_radius:
                near_h.append(cell.h())

        print("\n" + "=" * 70)
        print("BEAM MESH RESOLUTION REPORT")
        print("=" * 70)
        print(f"Total cells: {mesh.num_cells():,}")
        print(f"Global hmin/hmax: {mesh.hmin()*1000:.6f} / {mesh.hmax()*1000:.6f} mm")
        print(f"Target beam h: {target_h*1000:.6f} mm")
        print(f"Requested cells across beam diameter: {cells_across_beam}")

        if beam_h:
            print(f"Cells sampled inside r <= R: {len(beam_h):,}")
            print(f"Beam h min: {min(beam_h)*1000:.6f} mm")
            print(f"Beam h max: {max(beam_h)*1000:.6f} mm")
            print(f"Beam h avg: {np.mean(beam_h)*1000:.6f} mm")
            print(f"Estimated cells across beam diameter: {2.0*beam_radius/np.mean(beam_h):.2f}")
        else:
            print("WARNING: no cell midpoints found inside beam radius.")

        if near_h:
            print(f"Near-beam h avg, r <= 2R: {np.mean(near_h)*1000:.6f} mm")

        print("=" * 70 + "\n")

    def print_mesh_statistics(self):
        """Print current mesh statistics"""
        if self.mesh is None:
            return
        
        print(f"\nMesh Statistics:")
        print(f"  Cells: {self.mesh.num_cells():,}")
        print(f"  Vertices: {self.mesh.num_vertices():,}")
        print(f"  Min cell size: {self.mesh.hmin()*1000:.3f} mm")
        print(f"  Max cell size: {self.mesh.hmax()*1000:.3f} mm")
        
        # Memory estimate
        memory_mb = self.mesh.num_cells() * 0.001  # Rough estimate
        print(f"  Estimated memory: ~{memory_mb:.0f} MB")