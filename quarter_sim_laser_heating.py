
#!/usr/bin/env python3
"""
Quarter-symmetry 3D laser heating simulation.

Reuses the project's LaserHeatingSimulation solver, but solves only:
    0 <= x <= L_full/2
    0 <= y <= W_full/2
    0 <= z <= H

The laser is centered at (0, 0) in the reduced domain.
The x=0 and y=0 faces are symmetry planes.

The final quarter-domain temperature field is reflected to reconstruct
the complete original plate for plotting and data export.

Run from the project's FEniCS environment:
    python laser_heating_quarter_symmetry.py
"""

from pathlib import Path
import sys
import json
import types

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# USER SETTINGS
# ============================================================

REPO = Path(
    "/home/kmuly/Thermal-sim-github/thermal-simulation-gui"
)

OUTPUT_DIR = REPO / "quarter_symmetry_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Original full plate dimensions
FULL_LENGTH_M = 50.8e-3
FULL_WIDTH_M = 50.8e-3
PLATE_HEIGHT_M = 1.0e-3

# Laser
BEAM_RADIUS_M = 1.0e-3

# Mesh controls
CELLS_ACROSS_BEAM = 16
FINE_ZONE_RADIUS_FACTOR = 2.0
FAR_GROWTH_RATIO = 1.30

Z_FIRST_LAYER_MICRONS = 10.0
Z_GROWTH_RATIO = 1.25

MAX_CELLS = 200_000

# Simulation settings
TOTAL_TIME_S = 60.0
OUTPUT_INTERVAL_S = 0.5

# Set this to the original processed power CSV if using an
# experimental power history. Format: time_s, power_percent.
POWER_FILE = None

# Example:
# POWER_FILE = Path(
#     "/home/kmuly/.../1mmTi_600_30-30_e0.35_processed.csv"
# )

# Optional overrides for the original LaserHeatingSimulation.
# Only change values here if they differ from your original run.
PARAM_OVERRIDES = {
    "length": FULL_LENGTH_M / 2.0,
    "width": FULL_WIDTH_M / 2.0,
    "height": PLATE_HEIGHT_M,

    "laser_x_position": 0.0,
    "laser_y_position": 0.0,

    "beam_radius": BEAM_RADIUS_M,

    "k": 21.9,
    "rho": 4506.0,
    "cp": 523.0,

    "T_ambient": 298.0,
    "emissivity": 0.35,
    "convection_coeff": 0.0,

    "use_top_radiation": True,
    "use_bottom_radiation": True,

    "total_time": TOTAL_TIME_S,
    "output_time_interval": OUTPUT_INTERVAL_S,

    "use_adaptive_mesh": False,
    "use_graded_mesh": True,

    "cells_across_beam": CELLS_ACROSS_BEAM,
    "max_cells": MAX_CELLS,

    "solver_profile": "balanced",
}


# ============================================================
# IMPORT ORIGINAL PROJECT SIMULATION
# ============================================================

if not REPO.is_dir():
    raise FileNotFoundError(f"Repository not found: {REPO}")

sys.path.insert(0, str(REPO))

import thermal_simulation.simulation.laser_heating as laser_module

from thermal_simulation.simulation.laser_heating import (
    LaserHeatingSimulation,
    FENICS_AVAILABLE,
)

if not FENICS_AVAILABLE:
    raise RuntimeError(
        "FEniCS is unavailable. Run this script in your fenics environment."
    )

df = laser_module.df

# Import the project's original mesh class.
from thermal_simulation.simulation.Mesh import ThermalMesh


# ============================================================
# GRADED MESH GENERATION
# ============================================================

def geometric_partition(total, first_size, growth):
    """
    Generate increasing cell widths that sum exactly to total.

    The first cell is approximately first_size.
    The growth ratio is no greater than growth.
    """

    total = float(total)
    first_size = float(first_size)
    growth = max(float(growth), 1.0)

    if total <= first_size:
        return np.array([total])

    if growth <= 1.0 + 1e-12:
        n = int(np.ceil(total / first_size))
        return np.full(n, total / n)

    n = 1

    while True:
        trial = first_size * np.sum(
            growth ** np.arange(n)
        )

        if trial >= total:
            break

        n += 1

    # Find a ratio <= requested growth that fills the domain.
    lo = 1.0
    hi = growth

    for _ in range(80):
        ratio = 0.5 * (lo + hi)

        trial = first_size * np.sum(
            ratio ** np.arange(n)
        )

        if trial < total:
            lo = ratio
        else:
            hi = ratio

    sizes = first_size * hi ** np.arange(n)
    sizes *= total / np.sum(sizes)

    return sizes


def make_quarter_axis(length, beam_radius, cells_across_beam,
                      fine_factor, growth):
    """
    Fine mesh at the laser symmetry corner, growing outward.
    """

    h = 2.0 * beam_radius / float(cells_across_beam)

    fine_length = min(fine_factor * beam_radius, length)

    n_fine = max(1, int(np.ceil(fine_length / h)))

    fine = np.linspace(
        0.0,
        fine_length,
        n_fine + 1
    )

    remaining = length - fine_length

    if remaining <= 1e-14:
        return fine

    h_fine = fine[1] - fine[0]

    far_sizes = geometric_partition(
        remaining,
        h_fine,
        growth
    )

    far = fine_length + np.cumsum(far_sizes)

    coordinates = np.concatenate([
        fine,
        far
    ])

    coordinates[-1] = length

    return coordinates


def make_quarter_z_axis(height, first_layer, growth):
    """
    Fine vertical resolution at z=H, the laser-facing surface.

    Cell widths grow moving downward into the plate.
    """

    sizes_from_top = geometric_partition(
        height,
        first_layer,
        growth
    )

    # Reverse the widths so that the smallest cell is adjacent to z=H.
    sizes_bottom_to_top = sizes_from_top[::-1]

    z = np.concatenate([
        [0.0],
        np.cumsum(sizes_bottom_to_top)
    ])

    z[-1] = height

    return z


class QuarterThermalMesh(ThermalMesh):
    """
    Replacement mesh class for the original simulation.

    The original solver still handles the variational problem,
    boundary conditions, timestep solver, and thermal physics.
    """

    def create_mesh(self, comm=None):

        p = self.parameters

        L = float(p["length"])
        W = float(p["width"])
        H = float(p["height"])

        R = float(p["beam_radius"])

        xs = make_quarter_axis(
            L,
            R,
            CELLS_ACROSS_BEAM,
            FINE_ZONE_RADIUS_FACTOR,
            FAR_GROWTH_RATIO,
        )

        ys = make_quarter_axis(
            W,
            R,
            CELLS_ACROSS_BEAM,
            FINE_ZONE_RADIUS_FACTOR,
            FAR_GROWTH_RATIO,
        )

        zs = make_quarter_z_axis(
            H,
            Z_FIRST_LAYER_MICRONS * 1e-6,
            Z_GROWTH_RATIO,
        )

        nx = len(xs) - 1
        ny = len(ys) - 1
        nz = len(zs) - 1

        estimated_cells = 6 * nx * ny * nz

        print("\nQUARTER-SYMMETRY MESH")
        print("---------------------")
        print(f"Quarter geometry: {L*1000:.2f} x "
              f"{W*1000:.2f} x {H*1000:.3f} mm")
        print(f"Mesh divisions: {nx} x {ny} x {nz}")
        print(f"Estimated tetrahedra: {estimated_cells:,}")
        print(f"First lateral spacing: "
              f"{(xs[1]-xs[0])*1e6:.1f} um")
        print(f"Top vertical spacing: "
              f"{(zs[-1]-zs[-2])*1e6:.1f} um")

        if estimated_cells > MAX_CELLS:
            raise RuntimeError(
                f"Estimated mesh size {estimated_cells:,} exceeds "
                f"MAX_CELLS={MAX_CELLS:,}. Reduce mesh resolution "
                "or increase MAX_CELLS."
            )

        p0 = df.Point(0.0, 0.0, 0.0)
        p1 = df.Point(L, W, H)

        if comm is not None:
            mesh = df.BoxMesh(
                comm, p0, p1, nx, ny, nz
            )
        else:
            mesh = df.BoxMesh(
                p0, p1, nx, ny, nz
            )

        # Warp the initially uniform BoxMesh coordinates to the
        # desired graded coordinate arrays.
        coordinates = mesh.coordinates()

        ix = np.rint(
            coordinates[:, 0] / L * nx
        ).astype(int)

        iy = np.rint(
            coordinates[:, 1] / W * ny
        ).astype(int)

        iz = np.rint(
            coordinates[:, 2] / H * nz
        ).astype(int)

        ix = np.clip(ix, 0, nx)
        iy = np.clip(iy, 0, ny)
        iz = np.clip(iz, 0, nz)

        coordinates[:, 0] = xs[ix]
        coordinates[:, 1] = ys[iy]
        coordinates[:, 2] = zs[iz]

        self.mesh = mesh

        return mesh


# Replace the mesh class used internally by LaserHeatingSimulation.
# This is done before creating the simulation instance.
laser_module.ThermalMesh = QuarterThermalMesh


# ============================================================
# QUARTER-DOMAIN HEAT BALANCE DIAGNOSTIC
# ============================================================

def quarter_heat_balance(self):
    """
    Report boundary heat rates for the quarter-domain.

    The integrated laser power is naturally one-quarter of the
    full-domain absorbed power. Do not multiply the laser flux by four.
    """

    try:
        eps = self.parameters["emissivity"]

        if hasattr(self, "emissivity_func"):
            eps = self.emissivity_func

        sigma = self.parameters["stefan_boltzmann"]

        q_laser = df.assemble(
            self.laser_flux * self.ds_top
        )

        q_bottom_rad = 0.0
        q_top_rad = 0.0
        q_conv = 0.0

        rad_term = eps * sigma * (
            self.u**4 - self.T_rad_env**4
        )

        if self.parameters.get("use_bottom_radiation", True):
            q_bottom_rad = df.assemble(
                rad_term * self.ds_bottom
            )

        if self.parameters.get("use_top_radiation", True):
            q_top_rad = df.assemble(
                rad_term * self.ds_top
            )

        h = float(self.parameters["convection_coeff"])

        if h > 0.0:
            q_conv = df.assemble(
                h * (self.u - self.parameters["T_ambient"])
                * self.ds_bottom
            )

        print("\nQUARTER-DOMAIN HEAT BALANCE")
        print("---------------------------")
        print(f"Laser input:       {q_laser:.6f} W")
        print(f"Bottom radiation:  {q_bottom_rad:.6f} W")
        print(f"Top radiation:     {q_top_rad:.6f} W")
        print(f"Bottom convection: {q_conv:.6f} W")
        print("Laser input above is for one quarter of the original plate.")

    except Exception as exc:
        print(f"Quarter heat-balance diagnostic failed: {exc}")


# ============================================================
# FULL-DOMAIN RECONSTRUCTION
# ============================================================

def sample_function_grid(function, xq, yq, z):
    """
    Evaluate the quarter-domain temperature function on a grid.

    xq and yq must be coordinates in the quarter-domain.
    """

    result = np.empty(
        (len(yq), len(xq)),
        dtype=float
    )

    for j, y in enumerate(yq):
        for i, x in enumerate(xq):

            try:
                result[j, i] = function(
                    df.Point(
                        float(x),
                        float(y),
                        float(z)
                    )
                )

            except RuntimeError:
                result[j, i] = np.nan

    return result


def sample_xz(function, xq, z):
    """Sample the cross-section through y=0."""

    result = np.empty(
        (len(z), len(xq)),
        dtype=float
    )

    for j, zz in enumerate(z):
        for i, xx in enumerate(xq):

            try:
                result[j, i] = function(
                    df.Point(
                        float(xx),
                        0.0,
                        float(zz)
                    )
                )

            except RuntimeError:
                result[j, i] = np.nan

    return result


def sample_yz(function, yq, z):
    """Sample the cross-section through x=0."""

    result = np.empty(
        (len(z), len(yq)),
        dtype=float
    )

    for j, zz in enumerate(z):
        for i, yy in enumerate(yq):

            try:
                result[j, i] = function(
                    df.Point(
                        0.0,
                        float(yy),
                        float(zz)
                    )
                )

            except RuntimeError:
                result[j, i] = np.nan

    return result


def reconstruct_and_plot(sim, results):

    function = results["final_temperature_function"]

    L = FULL_LENGTH_M
    W = FULL_WIDTH_M
    H = PLATE_HEIGHT_M

    laser_x = L / 2.0
    laser_y = W / 2.0

    # Full original plate coordinates.
    nx = 151
    ny = 151
    nz = 61

    x_full = np.linspace(0.0, L, nx)
    y_full = np.linspace(0.0, W, ny)
    z_full = np.linspace(0.0, H, nz)

    # Map every full-domain point into the quarter-domain.
    # This is the actual symmetry reconstruction.
    x_quarter = np.abs(x_full - laser_x)
    y_quarter = np.abs(y_full - laser_y)

    print("\nReconstructing full top surface...")
    top = sample_function_grid(
        function,
        x_quarter,
        y_quarter,
        H
    )

    print("Reconstructing full bottom surface...")
    bottom = sample_function_grid(
        function,
        x_quarter,
        y_quarter,
        0.0
    )

    print("Reconstructing full X-Z section...")
    xz = sample_xz(
        function,
        np.abs(x_full - laser_x),
        z_full
    )

    print("Reconstructing full Y-Z section...")
    yz = sample_yz(
        function,
        np.abs(y_full - laser_y),
        z_full
    )

    # Zoomed X-Z section around the beam.
    zoom_x_mm = np.linspace(-1.5, 1.5, 151)
    zoom_x_m = np.abs(zoom_x_mm * 1e-3)

    zoom_xz = sample_xz(
        function,
        zoom_x_m,
        z_full
    )

    # --------------------------------------------------------
    # Plot reconstructed full-domain fields
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        3, 2,
        figsize=(15, 15)
    )

    ax1, ax2, ax3, ax4, ax5, ax6 = axes.ravel()

    im1 = ax1.contourf(
        x_full * 1000,
        y_full * 1000,
        top,
        levels=50,
        cmap="hot"
    )

    ax1.set_title("Full Plate - Top Surface")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.set_aspect("equal")
    fig.colorbar(im1, ax=ax1, label="Temperature (K)")

    im2 = ax2.contourf(
        x_full * 1000,
        y_full * 1000,
        bottom,
        levels=50,
        cmap="hot"
    )

    ax2.set_title("Full Plate - Bottom Surface")
    ax2.set_xlabel("X (mm)")
    ax2.set_ylabel("Y (mm)")
    ax2.set_aspect("equal")
    fig.colorbar(im2, ax=ax2, label="Temperature (K)")

    im3 = ax3.contourf(
        x_full * 1000,
        z_full * 1e6,
        xz,
        levels=50,
        cmap="hot"
    )

    ax3.set_title("Full X-Z Cross-Section Through Laser Center")
    ax3.set_xlabel("X (mm)")
    ax3.set_ylabel("Z (um)")
    ax3.invert_yaxis()
    fig.colorbar(im3, ax=ax3, label="Temperature (K)")

    im4 = ax4.contourf(
        y_full * 1000,
        z_full * 1e6,
        yz,
        levels=50,
        cmap="hot"
    )

    ax4.set_title("Full Y-Z Cross-Section Through Laser Center")
    ax4.set_xlabel("Y (mm)")
    ax4.set_ylabel("Z (um)")
    ax4.invert_yaxis()
    fig.colorbar(im4, ax=ax4, label="Temperature (K)")

    times = np.asarray(results.get("times", []))

    if len(times):

        if "laser_spot_max_temperatures" in results:
            ax5.plot(
                times,
                results["laser_spot_max_temperatures"],
                label="Laser spot maximum"
            )

        if "laser_spot_avg_temperatures" in results:
            ax5.plot(
                times,
                results["laser_spot_avg_temperatures"],
                label="Laser spot average"
            )

        if "max_temperatures" in results:
            ax5.plot(
                times,
                results["max_temperatures"],
                "--",
                label="Global maximum"
            )

        ax5.legend()

    ax5.set_title("Temperature Evolution")
    ax5.set_xlabel("Time (s)")
    ax5.set_ylabel("Temperature (K)")
    ax5.grid(True, alpha=0.3)

    im6 = ax6.contourf(
        zoom_x_mm,
        z_full * 1e6,
        zoom_xz,
        levels=50,
        cmap="hot"
    )

    ax6.set_title("Zoomed X-Z Section Around Laser")
    ax6.set_xlabel("X - X_laser (mm)")
    ax6.set_ylabel("Z (um)")
    ax6.invert_yaxis()
    fig.colorbar(im6, ax=ax6, label="Temperature (K)")

    fig.tight_layout()

    plot_path = OUTPUT_DIR / "quarter_symmetry_full_field.png"

    fig.savefig(
        plot_path,
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"\nFull-field plot saved: {plot_path}")

    # --------------------------------------------------------
    # Save reconstructed field data
    # --------------------------------------------------------

    np.savez_compressed(
        OUTPUT_DIR / "quarter_symmetry_full_field.npz",

        x_full_m=x_full,
        y_full_m=y_full,
        z_m=z_full,

        top_surface_K=top,
        bottom_surface_K=bottom,

        xz_cross_section_K=xz,
        yz_cross_section_K=yz,

        zoom_x_mm=zoom_x_mm,
        zoom_xz_K=zoom_xz,

        times_s=np.asarray(results.get("times", [])),
        laser_spot_max_K=np.asarray(
            results.get("laser_spot_max_temperatures", [])
        ),
        laser_spot_avg_K=np.asarray(
            results.get("laser_spot_avg_temperatures", [])
        ),
    )

    print(
        "Reconstructed temperature data saved: "
        f"{OUTPUT_DIR / 'quarter_symmetry_full_field.npz'}"
    )

    return top, bottom, xz, yz


# ============================================================
# MAIN
# ============================================================

def main():

    sim = LaserHeatingSimulation()

    # Preserve original model settings and override only the
    # geometry, laser position, and selected run settings.
    sim.parameters.update(PARAM_OVERRIDES)

    if POWER_FILE is not None:
        power_file = Path(POWER_FILE).expanduser().resolve()

        if not power_file.exists():
            raise FileNotFoundError(power_file)

        sim.parameters["power_profile"] = "from_file"
        sim.parameters["power_file"] = str(power_file)

    # Prevent the original full-domain heat-balance diagnostic
    # from comparing quarter-domain flux with full-domain power.
    sim.diagnose_heat_balance = types.MethodType(
        quarter_heat_balance,
        sim
    )

    print("\n" + "=" * 65)
    print("QUARTER-SYMMETRY LASER HEATING SIMULATION")
    print("=" * 65)

    print(f"Original plate: "
          f"{FULL_LENGTH_M*1000:.2f} x "
          f"{FULL_WIDTH_M*1000:.2f} mm")

    print(f"Reduced plate: "
          f"{FULL_LENGTH_M*500:.2f} x "
          f"{FULL_WIDTH_M*500:.2f} mm")

    print(f"Laser center in reduced domain: (0, 0)")
    print(f"Beam radius: {BEAM_RADIUS_M*1000:.3f} mm")

    print("\nRunning original LaserHeatingSimulation solver...")

    results = sim.run()

    if not results:
        raise RuntimeError("Simulation returned no results.")

    print("\nSimulation finished.")
    print(f"Final time points: {len(results.get('times', []))}")
    print(f"Quarter-domain cells: {sim.mesh.num_cells():,}")

    # Reconstruct the original full plate for plotting.
    reconstruct_and_plot(sim, results)

    # Save a few useful metadata values.
    metadata = {
        "full_length_m": FULL_LENGTH_M,
        "full_width_m": FULL_WIDTH_M,
        "height_m": PLATE_HEIGHT_M,
        "quarter_length_m": FULL_LENGTH_M / 2.0,
        "quarter_width_m": FULL_WIDTH_M / 2.0,
        "beam_radius_m": BEAM_RADIUS_M,
        "laser_center_quarter_domain_m": [0.0, 0.0],
        "quarter_mesh_cells": int(sim.mesh.num_cells()),
        "mesh_divisions": [
            CELLS_ACROSS_BEAM,
            Z_FIRST_LAYER_MICRONS,
        ],
        "total_time_s": TOTAL_TIME_S,
        "power_file": str(POWER_FILE) if POWER_FILE else None,
    }

    with open(
        OUTPUT_DIR / "run_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=2)

    print("\nAll outputs saved to:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
