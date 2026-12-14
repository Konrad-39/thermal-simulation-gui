# profile_optimizer.py
"""
Ramp-rate / hold-time optimizer for circular temperature-BC heating (pre-experiment planning).

Given a target temperature it finds the ramp rate and hold time that

  * keep the through-thickness temperature difference inside the analysis circle
    (default 1.5 mm diameter, centred on the spot) below a limit
    (absolute K or % of target),
  * keep the lateral temperature difference inside the same circle below a limit,
  * keep estimated incident laser power below the available laser limit
    (with configurable headroom).

Thermal-gradient limits are the primary acceptance criteria. An optional
thermoelastic stress check is available, but is disabled by default because
this tool is intended to estimate gradient-acceptable ramp and hold times.

Forward model
-------------
Fast axisymmetric (r, z) finite-volume conduction model of the same problem as
beam_temp_bc.py: uniform temperature on a circle of the top face, radiation +
convection elsewhere. The thermoelastic solve is an axisymmetric Q4 FE model of a
free (unconstrained) plate. Because it is axisymmetric, one evaluation takes
~seconds, which is what makes an optimizer loop practical. The plate is
represented as an equal-area disc.

`verify_with_fenics()` re-runs the optimum through your 3D BeamTempBCSimulation
and applies the same gradient metrics to its snapshots (see its docstring).

Usage
-----
    from ramp_optimizer import *
    mat = MATERIALS["SiC (sintered)"]
    cfg = ProblemConfig(material=mat, target_temp=1200.0)
    res = optimize_profile(cfg)
    print_report(res)
    plot_report(res, "report.png")
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SIGMA_SB = 5.670374419e-8

Prop = Union[float, Callable[[float], float]]


def _eval_prop(p: Prop, T) -> np.ndarray:
    """Evaluate a float-or-callable property on an array of temperatures."""
    if callable(p):
        values = np.asarray(T, dtype=float)
        try:
            result = np.asarray(p(values), dtype=float)
            return np.broadcast_to(result, values.shape).copy()
        except (TypeError, ValueError):
            return np.vectorize(lambda t: float(p(float(t))), otypes=[float])(values)
    return np.full_like(np.asarray(T, dtype=float), float(p))


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Material:
    name: str
    k: Prop                 # W/m/K
    rho: Prop               # kg/m3
    cp: Prop                # J/kg/K
    alpha: Prop             # secant CTE relative to T_ref, 1/K
    E: float                # Pa (constant)
    nu: float
    behavior: str = "brittle"          # "brittle" or "ductile"
    tensile_strength: float = 0.0      # Pa, brittle: flexural/tensile strength
    yield_strength: float = 0.0        # Pa, ductile
    K_Ic: float = 0.0                  # Pa*sqrt(m), optional (brittle)


# Typical room-temperature handbook values. APPROXIMATE: replace with your supplier /
# measured values (strength of ceramics depends strongly on surface finish and
# temperature; k, cp and CTE all change with T).
MATERIALS: Dict[str, Material] = {
    "Ti (CP grade 2)": Material("Ti (CP grade 2)", 21.9, 4506.0, 523.0, 8.6e-6, 105e9, 0.34,
                                "ductile", yield_strength=275e6),
    "SiC (sintered)": Material("SiC (sintered)", 120.0, 3210.0, 750.0, 4.5e-6, 410e9, 0.14,
                               "brittle", tensile_strength=300e6, K_Ic=4.0e6),
    "Al2O3 (99.5%)": Material("Al2O3 (99.5%)", 30.0, 3950.0, 880.0, 8.0e-6, 370e9, 0.22,
                              "brittle", tensile_strength=300e6, K_Ic=4.0e6),
    "Si (single crystal)": Material("Si (single crystal)", 130.0, 2330.0, 700.0, 3.0e-6, 160e9, 0.22,
                                    "brittle", tensile_strength=150e6, K_Ic=0.9e6),
    "Fused silica": Material("Fused silica", 1.4, 2200.0, 740.0, 0.55e-6, 73e9, 0.17,
                             "brittle", tensile_strength=50e6, K_Ic=0.75e6),
    "SS 304": Material("SS 304", 16.2, 8000.0, 500.0, 17.3e-6, 193e9, 0.29,
                       "ductile", yield_strength=215e6),
}


@dataclass
class Limit:
    """Temperature-difference limit: absolute kelvin or percent of target temperature."""
    value: float
    mode: str = "abs_K"        # "abs_K" or "pct_target"

    def kelvin(self, target_temp: float) -> float:
        if self.mode == "abs_K":
            return self.value
        if self.mode == "pct_target":
            return self.value / 100.0 * target_temp
        raise ValueError(f"Unknown temperature-difference limit mode: {self.mode}")


@dataclass
class ProblemConfig:
    material: Material
    target_temp: float                       # K
    T_ambient: float = 298.0
    T_ref_stress: float = 298.0              # stress-free temperature

    # geometry (square plate -> equal-area disc)
    length: float = 0.0508
    width: float = 0.0508
    height: float = 0.001
    beam_radius: float = 0.00075             # heated circle radius (1.5 mm diameter)
    analysis_radius: float = 0.00075         # circle for gradient metrics (1.5 mm diameter)

    # surface heat transfer
    emissivity: float = 0.35
    h_conv: float = 0.0                      # 0 = vacuum
    top_outside: str = "free"                # "free" (rad+conv) or "ambient" (clamped, as beam_temp_bc.py)

    # limits
    through_limit: Limit = field(default_factory=lambda: Limit(2.0, "pct_target"))
    lateral_limit: Limit = field(default_factory=lambda: Limit(2.0, "pct_target"))
    lateral_max_K_per_mm: Optional[float] = None
    vertical_max_K_per_mm: Optional[float] = None
    ramp_through_limit: Optional[Limit] = None   # optional limit during the ramp too
    ramp_lateral_limit: Optional[Limit] = None
    enforce_ramp_limits: bool = True             # by default, limits apply during ramp and hold

    # laser
    laser_max_power: float = 300.0           # W
    power_margin: float = 0.85               # use at most this fraction (PID headroom)
    absorptivity: Prop = 0.4                 # float or callable(T_surface)
    cancel_check: Optional[Callable[[], bool]] = None
    # Optional multi_fit law with an evolving history state: {alpha(T, xi), advance(xi, T, dt)}.
    absorptivity_history_model: Optional[Dict[str, object]] = None

    # stress
    safety_factor: float = 2.0
    check_stress: bool = False          # optional; gradient/power checks are primary
    flaw_size: float = 0.0                   # m, optional K_Ic check (surface flaw)
    check_cooldown: bool = True
    cooldown_rate: float = 5.0               # K/s controlled cool-down (0 = skip)

    # profile
    ramp_bounds: Tuple[float, float] = (1.0, 200.0)   # K/s
    max_hold_time: float = 120.0
    dwell_in_spec: float = 5.0               # s required at spec during hold
    hold_margin_frac: float = 0.10
    objective: str = "min_total_time"        # or "max_ramp"

    # numerics
    nr: int = 0                               # 0 = auto
    nz: int = 20
    dt: float = 0.05
    snapshot_dt: float = 0.5
    n_stress_snapshots: int = 40
    verbose: bool = False


# --------------------------------------------------------------------------- #
# Axisymmetric grid
# --------------------------------------------------------------------------- #
class Grid:
    def __init__(self, cfg: ProblemConfig):
        H = cfg.height
        Rb = cfg.beam_radius
        if min(H, cfg.length, cfg.width, Rb, cfg.analysis_radius) <= 0:
            raise ValueError("Plate dimensions, beam radius, and analysis radius must be positive")
        R_plate = math.sqrt(cfg.length * cfg.width / math.pi)
        if Rb >= R_plate:
            raise ValueError("beam_radius must be smaller than the equal-area plate radius")
        if cfg.nz < 2 or cfg.nr < 0 or cfg.nr == 1:
            raise ValueError("nz must be at least 2; nr must be 0 (auto) or at least 2")
        if cfg.target_temp <= cfg.T_ambient:
            raise ValueError("target_temp must exceed T_ambient for a heating ramp")
        if cfg.analysis_radius > R_plate:
            raise ValueError("analysis_radius must not exceed the equal-area plate radius")
        self.H, self.R_plate = H, R_plate
        dz = H / cfg.nz
        # radial faces: uniform inside the beam, growth outside (aspect ratio capped at 8)
        n_in = int(cfg.nr) if cfg.nr > 0 else 12
        h0 = Rb / n_in
        faces = list(np.linspace(0.0, Rb, n_in + 1))
        h = h0
        r = Rb
        h_max = 8.0 * dz
        while r < R_plate - 1e-12:
            h = min(h * 1.10, max(h_max, h0))
            r = min(r + h, R_plate)
            faces.append(r)
        self.rf = np.array(faces)
        self.zf = np.linspace(0.0, H, cfg.nz + 1)
        self.nr, self.nz = len(self.rf) - 1, cfg.nz
        self.rc = 0.5 * (self.rf[1:] + self.rf[:-1])
        self.zc = 0.5 * (self.zf[1:] + self.zf[:-1])
        if cfg.analysis_radius < self.rc[0]:
            raise ValueError("analysis_radius is smaller than the first radial cell centre")
        self.n_beam = n_in                      # first n_in radial cells are under the beam
        # cell volumes / areas (axisymmetric, per radian * 2pi)
        ring = np.pi * (self.rf[1:] ** 2 - self.rf[:-1] ** 2)           # annulus area
        self.ring = ring
        self.dz = np.diff(self.zf)
        self.vol = ring[:, None] * self.dz[None, :]
        self.R_out_area = 2 * np.pi * self.rf[-1] * self.dz              # outer edge area per z cell

    def idx(self, i, j):
        return i * self.nz + j

    @property
    def n(self):
        return self.nr * self.nz


# --------------------------------------------------------------------------- #
# Thermal model
# --------------------------------------------------------------------------- #
@dataclass
class ThermalHistory:
    t: np.ndarray                  # snapshot times
    T: np.ndarray                  # (nt, nr, nz) cell temperatures
    P_abs: np.ndarray              # absorbed power through the BC circle (W), per snapshot
    P_inc: np.ndarray              # required incident power (W)
    T_bc: np.ndarray               # prescribed BC temperature per snapshot
    t_ramp_end: float
    t_hold_end: float
    grid: Grid
    metric_t: Optional[np.ndarray] = None
    metric_values: Optional[Dict[str, np.ndarray]] = None
    step_P_abs: Optional[np.ndarray] = None
    step_P_inc: Optional[np.ndarray] = None
    step_T_bc: Optional[np.ndarray] = None


def build_profile(cfg: ProblemConfig, ramp_rate: float, hold_time: float,
                  include_cooldown: Optional[bool] = None):
    """Breakpoints (t, T) for ramp -> hold [-> cooldown]."""
    T0, T1 = cfg.T_ambient, cfg.target_temp
    t_ramp = (T1 - T0) / ramp_rate
    pts_t = [0.0, t_ramp, t_ramp + hold_time]
    pts_T = [T0, T1, T1]
    if include_cooldown is None:
        include_cooldown = cfg.check_cooldown
    if include_cooldown and cfg.cooldown_rate > 0:
        pts_t.append(pts_t[-1] + (T1 - T0) / cfg.cooldown_rate)
        pts_T.append(T0)
    return np.array(pts_t), np.array(pts_T)


def simulate_thermal(cfg: ProblemConfig, ramp_rate: float, hold_time: float,
                     grid: Optional[Grid] = None,
                     store_all_fields: bool = False,
                     include_cooldown: Optional[bool] = None) -> ThermalHistory:
    g = grid or Grid(cfg)
    m = cfg.material
    nr, nz = g.nr, g.nz
    n = g.n
    if cfg.top_outside not in ("free", "ambient"):
        raise ValueError("top_outside must be 'free' or 'ambient'")
    if cfg.dt <= 0 or cfg.snapshot_dt <= 0 or hold_time < 0:
        raise ValueError("dt and snapshot_dt must be positive; hold_time cannot be negative")
    pt, pT = build_profile(cfg, ramp_rate, hold_time, include_cooldown)
    t_end = pt[-1]
    dt = cfg.dt
    snap_every = max(1, int(round(cfg.snapshot_dt / dt)))

    T = np.full((nr, nz), cfg.T_ambient)
    Tamb = cfg.T_ambient
    const_props = not (callable(m.k) or callable(m.cp) or callable(m.rho))
    top_free = (cfg.top_outside == "free")

    # geometry-based conductances (areas / distances)
    def conductances(Tf):
        k = _eval_prop(m.k, Tf)                               # (nr,nz)
        if not np.all(np.isfinite(k)) or np.any(k <= 0):
            raise ValueError("Thermal conductivity must remain finite and positive")
        # radial conductance between (i,j)-(i+1,j): harmonic mean k * area / distance
        kr = 2 * k[:-1] * k[1:] / (k[:-1] + k[1:])
        A_r = (2 * np.pi * g.rf[1:-1])[:, None] * g.dz[None, :]
        d_r = (g.rc[1:] - g.rc[:-1])[:, None]
        Gr = kr * A_r / d_r
        kz = 2 * k[:, :-1] * k[:, 1:] / (k[:, :-1] + k[:, 1:])
        A_z = g.ring[:, None]
        d_z = (g.zc[1:] - g.zc[:-1])[None, :]
        Gz = kz * A_z / d_z
        # half-cell conductance cell centre -> top face (for the Dirichlet region)
        Gtop = k[:, -1] * g.ring / (0.5 * g.dz[-1])
        return Gr, Gz, Gtop

    def assemble(Tf, dt_):
        Gr, Gz, Gtop = conductances(Tf)
        rho = _eval_prop(m.rho, Tf)
        cp = _eval_prop(m.cp, Tf)
        if (not np.all(np.isfinite(rho)) or not np.all(np.isfinite(cp))
                or np.any(rho <= 0) or np.any(cp <= 0)):
            raise ValueError("Density and heat capacity must remain finite and positive")
        rho_cp = rho * cp
        C = rho_cp * g.vol
        rows, cols, vals = [], [], []
        diag = C / dt_
        ii, jj = np.meshgrid(np.arange(nr - 1), np.arange(nz), indexing="ij")
        a, b = g.idx(ii, jj).ravel(), g.idx(ii + 1, jj).ravel()
        G = Gr.ravel()
        rows += [a, b, a, b]; cols += [a, b, b, a]; vals += [G, G, -G, -G]
        ii, jj = np.meshgrid(np.arange(nr), np.arange(nz - 1), indexing="ij")
        a, b = g.idx(ii, jj).ravel(), g.idx(ii, jj + 1).ravel()
        G = Gz.ravel()
        rows += [a, b, a, b]; cols += [a, b, b, a]; vals += [G, G, -G, -G]
        dirichlet = np.zeros(nr, dtype=bool)
        dirichlet[: g.n_beam] = True
        if not top_free:
            dirichlet[:] = True
        extra = np.zeros(n)
        itop = g.idx(np.arange(nr), nz - 1)
        extra[itop[dirichlet]] += Gtop[dirichlet]
        K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, n))
        K = K + sp.diags(diag.ravel() + extra)
        return K.tocsc(), C, Gtop, dirichlet, itop

    K, C, Gtop, dirichlet, itop = assemble(T, dt)
    lu = spla.splu(K) if const_props else None
    lu_dt = dt if const_props else None

    # surface areas for radiation / convection
    A_top = g.ring
    A_bot = g.ring
    A_edge = g.R_out_area

    def surface_loss(Tf):
        """Explicit radiation + convection loss (W) per cell; excludes Dirichlet top cells."""
        loss = np.zeros((nr, nz))
        hconv = cfg.h_conv
        eps = _eval_prop(cfg.emissivity, Tf)
        if not np.all(np.isfinite(eps)) or np.any(eps < 0) or np.any(eps > 1):
            raise ValueError("Emissivity must remain finite and between 0 and 1")
        Tb = Tf[:, 0]
        loss[:, 0] += A_bot * (eps[:, 0] * SIGMA_SB * (Tb ** 4 - Tamb ** 4) + hconv * (Tb - Tamb))
        Te = Tf[-1, :]
        loss[-1, :] += A_edge * (eps[-1, :] * SIGMA_SB * (Te ** 4 - Tamb ** 4) + hconv * (Te - Tamb))
        if top_free:
            Tt = Tf[:, -1]
            lt = A_top * (eps[:, -1] * SIGMA_SB * (Tt ** 4 - Tamb ** 4) + hconv * (Tt - Tamb))
            lt[: g.n_beam] = 0.0
            loss[:, -1] += lt
        return loss

    times, fields, Pabs, Tbc_list, Pinc_snap = [0.0], [T.copy()], [0.0], [cfg.T_ambient], [0.0]
    metric_t = [0.0]
    metric_rows = [gradient_metrics(g, T, cfg.analysis_radius)]
    step_Pabs, step_Pinc, step_Tbc = [0.0], [0.0], [cfg.T_ambient]
    alpha_state = 0.0
    Tn = T.copy()
    t = 0.0
    step = 0
    while t < t_end - 1e-12:
        if cfg.cancel_check and cfg.cancel_check():
            raise InterruptedError("Ramp optimization stopped by user.")
        step += 1
        future_events = pt[1:][pt[1:] > t + 1e-12]
        next_event = float(future_events[0]) if len(future_events) else t_end
        t_new = min(t + dt, next_event, t_end)
        h = t_new - t
        if (not const_props) or lu is None or abs(h - lu_dt) > 1e-12:
            K, C, Gtop, dirichlet, itop = assemble(Tn, h)
            lu = spla.splu(K)
            lu_dt = h
        Tbc = float(np.interp(t_new, pt, pT))
        history_model = cfg.absorptivity_history_model
        if history_model is not None:
            # Match multi_fit's explicit update order: advance dose from the
            # pre-step laser-facing surface temperature, then evaluate alpha.
            T_alpha = float(Tn[:g.n_beam, -1].mean())
            alpha_state = float(history_model["advance"](alpha_state, T_alpha, h))
            alpha_step = float(history_model["alpha"](T_alpha, alpha_state))
        rhs = (C * Tn / h) - surface_loss(Tn)
        rhs = rhs.ravel()
        rhs[itop[dirichlet]] += Gtop[dirichlet] * np.where(
            np.arange(nr)[dirichlet] < g.n_beam, Tbc, Tamb)
        Tnew = lu.solve(rhs).reshape(nr, nz)
        # power through BC circle (absorbed), W
        P = float(np.sum(Gtop[: g.n_beam] * (Tbc - Tnew[: g.n_beam, -1])))
        if history_model is None:
            alpha_step = float(_eval_prop(
                cfg.absorptivity, float(Tnew[:g.n_beam, -1].mean())))
        alpha_step = float(np.clip(alpha_step, 1e-3, 1.0))
        step_Pabs.append(P)
        step_Pinc.append(max(P, 0.0) / alpha_step)
        step_Tbc.append(Tbc)
        Tn = Tnew
        t = t_new
        metric_t.append(t)
        metric_rows.append(gradient_metrics(g, Tn, cfg.analysis_radius))
        if store_all_fields or step % snap_every == 0 or t >= t_end - 1e-12:
            times.append(t); fields.append(Tn.copy()); Pabs.append(P); Tbc_list.append(Tbc)
            Pinc_snap.append(step_Pinc[-1])
    Pabs = np.array(Pabs)
    Tsurf = np.array([f[: g.n_beam, -1].mean() for f in fields])
    if cfg.absorptivity_history_model is not None:
        Pinc = np.asarray(Pinc_snap, dtype=float)
    else:
        absr = np.clip(_eval_prop(cfg.absorptivity, Tsurf), 1e-3, 1.0)
        Pinc = np.maximum(Pabs, 0.0) / absr
    metric_keys = metric_rows[0].keys()
    metric_values = {key: np.asarray([row[key] for row in metric_rows], dtype=float)
                     for key in metric_keys}
    return ThermalHistory(np.asarray(times), np.asarray(fields), Pabs, Pinc,
                          np.asarray(Tbc_list), float(pt[1]), float(pt[2]), g,
                          metric_t=np.asarray(metric_t), metric_values=metric_values,
                          step_P_abs=np.asarray(step_Pabs), step_P_inc=np.asarray(step_Pinc),
                          step_T_bc=np.asarray(step_Tbc))


# --------------------------------------------------------------------------- #
# Gradient metrics (work on any (times, cell-centre field) pair)
# --------------------------------------------------------------------------- #
def gradient_metrics(g: Grid, T: np.ndarray, analysis_radius: float) -> Dict[str, float]:
    """T: (nr, nz) cell temperatures. Metrics inside the analysis circle."""
    cols = np.where(g.rc <= analysis_radius)[0]
    Tc = T[cols]                                    # (ncol, nz)
    # through-thickness: top-cell minus bottom-cell centre per column; extrapolate to faces
    top = Tc[:, -1] + 0.5 * (Tc[:, -1] - Tc[:, -2])
    bot = Tc[:, 0] - 0.5 * (Tc[:, 1] - Tc[:, 0])
    dT_through = float(np.max(np.abs(top - bot)))
    grad_z = float(np.max(np.abs(np.diff(Tc, axis=1) / np.diff(g.zc)[None, :]))) / 1e3  # K/mm
    # lateral: spread across the circle at each depth + max radial gradient
    lat = float(np.max(Tc.max(axis=0) - Tc.min(axis=0)))
    grad_r = float(np.max(np.abs(np.diff(Tc, axis=0) / np.diff(g.rc[cols])[:, None]))) / 1e3 if len(cols) > 1 else 0.0
    return dict(through=dT_through, lateral=lat, grad_z_K_per_mm=grad_z, grad_r_K_per_mm=grad_r)


def metric_traces(hist: ThermalHistory, cfg: ProblemConfig):
    if hist.metric_values is not None:
        return hist.metric_values
    out = [gradient_metrics(hist.grid, f, cfg.analysis_radius) for f in hist.T]
    return {k: np.array([o[k] for o in out]) for k in out[0]}


# --------------------------------------------------------------------------- #
# Axisymmetric thermoelasticity (Q4, selective reduced integration for shear)
# --------------------------------------------------------------------------- #
class ThermoElastic:
    """Free (unconstrained) axisymmetric plate. DOFs per node: (u_r, u_z)."""

    def __init__(self, g: Grid, mat: Material):
        self.g, self.m = g, mat
        nr1, nz1 = g.nr + 1, g.nz + 1
        self.nr1, self.nz1 = nr1, nz1
        E, nu = mat.E, mat.nu
        c = E / ((1 + nu) * (1 - 2 * nu))
        # strain order: [err, ett, ezz, grz]
        self.D = c * np.array([[1 - nu, nu, nu, 0],
                               [nu, 1 - nu, nu, 0],
                               [nu, nu, 1 - nu, 0],
                               [0, 0, 0, (1 - 2 * nu) / 2]])
        self.nn = nr1 * nz1
        ndof = 2 * self.nn
        self.ndof = ndof
        gp = 1 / math.sqrt(3)
        self.gauss2 = [(-gp, -gp), (gp, -gp), (gp, gp), (-gp, gp)]
        rows, cols, vals = [], [], []
        Grows, Gcols, Gvals = [], [], []
        self.elem_nodes = np.zeros((g.nr * g.nz, 4), dtype=int)
        # element-wise stress recovery operator is rebuilt on demand
        for i in range(g.nr):
            for j in range(g.nz):
                e = i * g.nz + j
                n1 = i * nz1 + j; n2 = (i + 1) * nz1 + j
                n3 = (i + 1) * nz1 + j + 1; n4 = i * nz1 + j + 1
                nodes = [n1, n2, n3, n4]
                self.elem_nodes[e] = nodes
                r0, r1 = g.rf[i], g.rf[i + 1]
                z0, z1 = g.zf[j], g.zf[j + 1]
                Ke, Ge = self._element(r0, r1, z0, z1)
                dofs = np.array([[2 * n, 2 * n + 1] for n in nodes]).ravel()
                rr, cc = np.meshgrid(dofs, dofs, indexing="ij")
                rows.append(rr.ravel()); cols.append(cc.ravel()); vals.append(Ke.ravel())
                # Ge maps 4 nodal temperature rises -> 8 dof load
                tc = np.array(nodes)
                r2, c2 = np.meshgrid(dofs, tc, indexing="ij")
                Grows.append(r2.ravel()); Gcols.append(c2.ravel()); Gvals.append(Ge.ravel())
        K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(ndof, ndof))
        self.G = sp.csr_matrix((np.concatenate(Gvals), (np.concatenate(Grows), np.concatenate(Gcols))),
                               shape=(ndof, self.nn))
        # constraints: u_r = 0 on the axis, u_z = 0 at the bottom axis node
        fixed = [2 * (0 * nz1 + j) for j in range(nz1)] + [2 * 0 + 1]
        self.free = np.setdiff1d(np.arange(ndof), np.array(fixed))
        self.Kff = K[self.free][:, self.free].tocsc()
        self.lu = spla.splu(self.Kff)
        self.Gf = self.G[self.free]

    @staticmethod
    def _shape(xi, eta):
        N = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                             (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
        dNxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
        dNeta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
        return N, dNxi, dNeta

    def _B(self, r0, r1, z0, z1, xi, eta):
        N, dNxi, dNeta = self._shape(xi, eta)
        a, b = (r1 - r0) / 2, (z1 - z0) / 2        # rectangular element: constant Jacobian
        dNdr, dNdz = dNxi / a, dNeta / b
        r = r0 + (xi + 1) * a
        B = np.zeros((4, 8))
        B[0, 0::2] = dNdr
        B[1, 0::2] = N / r
        B[2, 1::2] = dNdz
        B[3, 0::2] = dNdz
        B[3, 1::2] = dNdr
        return B, N, r, a * b

    def _element(self, r0, r1, z0, z1):
        Ke = np.zeros((8, 8)); Ge = np.zeros((8, 4))
        D = self.D
        Dn = D.copy(); Dn[3, :] = 0; Dn[:, 3] = 0      # normal-strain part: 2x2 Gauss
        Ds = np.zeros((4, 4)); Ds[3, 3] = D[3, 3]      # shear part: 1-pt Gauss
        for xi, eta in self.gauss2:
            B, N, r, jac = self._B(r0, r1, z0, z1, xi, eta)
            w = 2 * np.pi * r * jac
            Ke += w * B.T @ Dn @ B
            # thermal load: B^T D [1,1,1,0] * (alpha-secant * dT) -> store per unit "eps_th" at nodes
            Ge += w * np.outer(B.T @ Dn @ np.array([1.0, 1.0, 1.0, 0.0]), N)
        B, N, r, jac = self._B(r0, r1, z0, z1, 0.0, 0.0)
        Ke += 4 * 2 * np.pi * r * jac * B.T @ Ds @ B
        return Ke, Ge

    def solve(self, T_cells: np.ndarray, cfg: ProblemConfig):
        """Displacements and stresses for one temperature field (cell-centre values)."""
        g, m = self.g, self.m
        Tn = self._cells_to_nodes(T_cells)
        eps_th = _eval_prop(m.alpha, Tn) * (Tn - cfg.T_ref_stress)      # nodal thermal strain
        f = self.Gf @ eps_th
        u = np.zeros(self.ndof)
        u[self.free] = self.lu.solve(f)
        return u, eps_th, Tn

    def _prepare_recovery(self):
        g = self.g
        ne = g.nr * g.nz
        self._Bc = np.zeros((ne, 4, 8))
        self._Nc = np.zeros((ne, 4))
        self._dofs = np.zeros((ne, 8), dtype=int)
        for i in range(g.nr):
            for j in range(g.nz):
                e = i * g.nz + j
                nodes = self.elem_nodes[e]
                self._dofs[e] = np.array([[2 * n, 2 * n + 1] for n in nodes]).ravel()
                B, N, r, _ = self._B(g.rf[i], g.rf[i + 1], g.zf[j], g.zf[j + 1], 0.0, 0.0)
                self._Bc[e], self._Nc[e] = B, N

    def stresses(self, u, eps_th):
        """Stress (srr, stt, szz, srz) at element centres."""
        g = self.g
        if not hasattr(self, "_Bc"):
            self._prepare_recovery()
        strain = np.einsum("eij,ej->ei", self._Bc, u[self._dofs])
        eth = np.einsum("en,en->e", self._Nc, eps_th[self.elem_nodes])
        strain[:, :3] -= eth[:, None]
        S = strain @ self.D.T
        return S.reshape(g.nr, g.nz, 4)

    def _cells_to_nodes(self, Tc):
        """Cell-centre -> node temperature (bilinear extrapolation at boundaries via padding)."""
        g = self.g
        # pad with linear extrapolation, then average the 4 surrounding cells
        P = np.pad(Tc, 1, mode="edge")
        P[0, 1:-1] = 2 * Tc[0] - Tc[1] if g.nr > 1 else Tc[0]
        P[-1, 1:-1] = 2 * Tc[-1] - Tc[-2]
        P[1:-1, 0] = 2 * Tc[:, 0] - Tc[:, 1]
        P[1:-1, -1] = 2 * Tc[:, -1] - Tc[:, -2]
        # node values are the simple average of neighbouring (padded) cell values
        Tn = 0.25 * (P[:-1, :-1] + P[1:, :-1] + P[:-1, 1:] + P[1:, 1:])
        return Tn.ravel()


def principal_stresses(S: np.ndarray):
    """S (...,4)=[srr,stt,szz,srz] -> (s1,s2,s3) sorted descending and von Mises."""
    srr, stt, szz, srz = S[..., 0], S[..., 1], S[..., 2], S[..., 3]
    avg = 0.5 * (srr + szz)
    rad = np.sqrt((0.5 * (srr - szz)) ** 2 + srz ** 2)
    a, b = avg + rad, avg - rad
    stack = np.sort(np.stack([a, b, stt], axis=-1), axis=-1)[..., ::-1]
    vm = np.sqrt(0.5 * ((srr - stt) ** 2 + (stt - szz) ** 2 + (szz - srr) ** 2) + 3 * srz ** 2)
    return stack[..., 0], stack[..., 1], stack[..., 2], vm


# --------------------------------------------------------------------------- #
# One full evaluation of (ramp_rate, hold_time)
# --------------------------------------------------------------------------- #
@dataclass
class Evaluation:
    ramp_rate: float
    hold_time: float
    feasible: bool
    violations: List[str]
    ramp_time: float
    total_time: float
    t_settle: Optional[float]                # absolute time spec is first met (and stays met in hold)
    through_at_hold_end: float
    lateral_at_hold_end: float
    through_max_ramp: float
    lateral_max_ramp: float
    vertical_gradient_max_ramp: float
    radial_gradient_max_ramp: float
    peak_P_abs: float
    peak_P_inc: float
    min_absorptivity_for_laser: float
    stress: Optional[Dict]
    hist: Optional[ThermalHistory] = None
    traces: Optional[Dict] = None
    deformation: Optional[Dict] = None


def _derive_hold(cfg, hist, traces, thr_through, thr_lat, thr_lat_grad, thr_z_grad):
    """Earliest hold time after which both limits stay satisfied for dwell + margin."""
    t = hist.metric_t if hist.metric_t is not None else hist.t
    ok = (traces["through"] <= thr_through) & (traces["lateral"] <= thr_lat)
    if thr_lat_grad is not None:
        ok &= traces["grad_r_K_per_mm"] <= thr_lat_grad
    if thr_z_grad is not None:
        ok &= traces["grad_z_K_per_mm"] <= thr_z_grad
    in_hold = (t >= hist.t_ramp_end - 1e-9) & (t <= hist.t_hold_end + 1e-9)
    idx = np.where(in_hold)[0]
    if len(idx) == 0 or not ok[idx[-1]]:
        return None
    # walk backwards while ok
    k = idx[-1]
    while k - 1 >= idx[0] and ok[k - 1]:
        k -= 1
    return float(t[k])


def evaluate(cfg: ProblemConfig, ramp_rate: float, hold_time: Optional[float] = None,
             grid: Optional[Grid] = None, te: Optional[ThermoElastic] = None,
             keep_history: bool = False, with_deformation: bool = False) -> Evaluation:
    """Evaluate a ramp rate. If hold_time is None the hold is derived from a long trial hold."""
    if not np.isfinite(ramp_rate) or ramp_rate <= 0:
        raise ValueError("ramp_rate must be finite and positive")
    if hold_time is not None and (not np.isfinite(hold_time) or hold_time < 0):
        raise ValueError("hold_time must be finite and non-negative")
    if cfg.dt <= 0 or cfg.snapshot_dt <= 0 or cfg.max_hold_time <= 0:
        raise ValueError("dt, snapshot_dt, and max_hold_time must be positive")
    g = grid or Grid(cfg)
    thr_th = cfg.through_limit.kelvin(cfg.target_temp)
    thr_la = cfg.lateral_limit.kelvin(cfg.target_temp)
    thr_ramp = cfg.ramp_through_limit.kelvin(cfg.target_temp) if cfg.ramp_through_limit else None

    trial_hold = cfg.max_hold_time if hold_time is None else hold_time
    include_cooldown = bool(cfg.check_cooldown and (cfg.check_stress or with_deformation))
    hist = simulate_thermal(cfg, ramp_rate, trial_hold, g,
                            store_all_fields=False,
                            include_cooldown=include_cooldown)
    traces = metric_traces(hist, cfg)
    t_ramp = hist.t_ramp_end

    derived = hold_time is None
    t_settle = _derive_hold(cfg, hist, traces, thr_th, thr_la,
                            cfg.lateral_max_K_per_mm, cfg.vertical_max_K_per_mm)
    violations: List[str] = []
    if derived:
        if t_settle is None:
            hold_time_final = cfg.max_hold_time
            violations.append("gradient limits not reached within max_hold_time (floor set by plate/beam geometry?)")
        else:
            need = (t_settle - t_ramp) + cfg.dwell_in_spec
            need *= (1.0 + cfg.hold_margin_frac)
            hold_time_final = min(max(need, cfg.dwell_in_spec), cfg.max_hold_time)
            if need > cfg.max_hold_time:
                violations.append("required hold exceeds max_hold_time")
        if hold_time_final != trial_hold:
            hist = simulate_thermal(cfg, ramp_rate, hold_time_final, g,
                                    store_all_fields=keep_history,
                                    include_cooldown=include_cooldown)
            traces = metric_traces(hist, cfg)
    else:
        hold_time_final = hold_time
        if t_settle is None:
            violations.append("gradient limits not met at end of given hold")
        elif (hist.t_hold_end - t_settle) < cfg.dwell_in_spec:
            violations.append("less than dwell_in_spec within limits during hold")

    if keep_history and len(hist.t) != len(hist.metric_t):
        hist = simulate_thermal(cfg, ramp_rate, hold_time_final, g,
                                store_all_fields=True,
                                include_cooldown=include_cooldown)
        traces = metric_traces(hist, cfg)

    t = hist.metric_t if hist.metric_t is not None else hist.t
    ramp_mask = t <= t_ramp + 1e-9
    hold_mask = (t >= t_ramp - 1e-9) & (t <= hist.t_hold_end + 1e-9)
    heat_mask = t <= hist.t_hold_end + 1e-9

    if cfg.enforce_ramp_limits:
        ramp_th_limit = thr_ramp if thr_ramp is not None else thr_th
        ramp_la_limit = (cfg.ramp_lateral_limit.kelvin(cfg.target_temp)
                         if cfg.ramp_lateral_limit is not None else thr_la)
        if traces["through"][ramp_mask].max() > ramp_th_limit:
            violations.append("through-thickness ΔT limit exceeded during ramp")
        if traces["lateral"][ramp_mask].max() > ramp_la_limit:
            violations.append("lateral ΔT limit exceeded during ramp")
        if (cfg.vertical_max_K_per_mm is not None
                and traces["grad_z_K_per_mm"][ramp_mask].max() > cfg.vertical_max_K_per_mm):
            violations.append("vertical gradient limit exceeded during ramp")
        if (cfg.lateral_max_K_per_mm is not None
                and traces["grad_r_K_per_mm"][ramp_mask].max() > cfg.lateral_max_K_per_mm):
            violations.append("radial gradient limit exceeded during ramp")

    # Recheck the actual returned profile: the trial-hold estimate is sampled
    # on a longer run and the final rerun can end on a different timestep.
    ok = ((traces["through"] <= thr_th) & (traces["lateral"] <= thr_la))
    if cfg.lateral_max_K_per_mm is not None:
        ok &= traces["grad_r_K_per_mm"] <= cfg.lateral_max_K_per_mm
    if cfg.vertical_max_K_per_mm is not None:
        ok &= traces["grad_z_K_per_mm"] <= cfg.vertical_max_K_per_mm
    dwell_start = hist.t_hold_end - cfg.dwell_in_spec
    dwell_mask = (t >= dwell_start - 1e-9) & (t <= hist.t_hold_end + 1e-9)
    dwell_t = t[dwell_mask]
    if (not np.any(dwell_mask) or not np.all(ok[dwell_mask])
            or hist.t_hold_end - dwell_t[-1] > cfg.dt + 1e-9):
        violations.append("gradient limits were not maintained for the required final dwell")

    # power
    p_abs = hist.step_P_abs if hist.step_P_abs is not None else hist.P_abs
    p_inc = hist.step_P_inc if hist.step_P_inc is not None else hist.P_inc
    power_mask = heat_mask if len(p_abs) == len(heat_mask) else hist.t <= hist.t_hold_end + 1e-9
    peak_abs = float(p_abs[power_mask].max())
    peak_inc = float(p_inc[power_mask].max())
    P_allow = cfg.laser_max_power * cfg.power_margin
    if peak_inc > P_allow:
        violations.append(f"laser power {peak_inc:.0f} W > allowed {P_allow:.0f} W")
    min_abs = peak_abs / cfg.laser_max_power

    # Gradient and power acceptability are primary. Thermoelastic analysis is
    # optional, since it adds substantial work and is not needed to estimate
    # ramp/hold requirements from the temperature limits.
    run_stress = bool(cfg.check_stress or with_deformation)
    if run_stress:
        if te is None:
            te = ThermoElastic(g, cfg.material)
        stress = stress_history(cfg, hist, te)
    else:
        stress = None
    if cfg.check_stress and stress["safety_factor_min"] < cfg.safety_factor:
        violations.append(f"stress safety factor {stress['safety_factor_min']:.2f} < {cfg.safety_factor}")

    ev = Evaluation(
        ramp_rate=ramp_rate, hold_time=hold_time_final, feasible=(len(violations) == 0),
        violations=violations, ramp_time=t_ramp, total_time=t_ramp + hold_time_final,
        t_settle=t_settle,
        through_at_hold_end=float(traces["through"][hold_mask][-1]),
        lateral_at_hold_end=float(traces["lateral"][hold_mask][-1]),
        through_max_ramp=float(traces["through"][ramp_mask].max()),
        lateral_max_ramp=float(traces["lateral"][ramp_mask].max()),
        vertical_gradient_max_ramp=float(traces["grad_z_K_per_mm"][ramp_mask].max()),
        radial_gradient_max_ramp=float(traces["grad_r_K_per_mm"][ramp_mask].max()),
        peak_P_abs=peak_abs, peak_P_inc=peak_inc, min_absorptivity_for_laser=min_abs,
        stress=stress)
    if keep_history or with_deformation:
        ev.hist, ev.traces = hist, traces
    if with_deformation:
        ev.deformation = deformation_maps(cfg, hist, te, stress)
    return ev


def stress_history(cfg: ProblemConfig, hist: ThermalHistory, te: ThermoElastic) -> Dict:
    """Peak stress / safety factor over time using a subsample of snapshots (plus key times)."""
    m = cfg.material
    nt = len(hist.t)
    pick = set(np.linspace(0, nt - 1, min(cfg.n_stress_snapshots, nt)).astype(int).tolist())
    for tk in (hist.t_ramp_end, hist.t_hold_end):
        pick.add(int(np.argmin(np.abs(hist.t - tk))))
    best = dict(s1=-np.inf, vm=-np.inf)
    sf_min, sf_time = np.inf, 0.0
    sf_heat, sf_cool = np.inf, np.inf
    per_time = []
    for k in sorted(pick):
        u, eth, _ = te.solve(hist.T[k], cfg)
        S = te.stresses(u, eth)
        s1, s2, s3, vm = principal_stresses(S)
        if m.behavior == "brittle":
            sf = m.tensile_strength / max(float(s1.max()), 1.0)
        else:
            sf = m.yield_strength / max(float(vm.max()), 1.0)
        per_time.append((hist.t[k], float(s1.max()), float(vm.max()), sf))
        if hist.t[k] <= hist.t_hold_end + 1e-9:
            sf_heat = min(sf_heat, sf)
        else:
            sf_cool = min(sf_cool, sf)
        if sf < sf_min:
            sf_min, sf_time, sf_k = sf, hist.t[k], k
            best = dict(S=S, u=u, k=k)
    t_arr = np.array([p[0] for p in per_time])
    out = dict(times=t_arr, s1_max=np.array([p[1] for p in per_time]),
               vm_max=np.array([p[2] for p in per_time]),
               sf=np.array([p[3] for p in per_time]),
               safety_factor_min=float(sf_min), sf_heating=float(sf_heat), sf_cooling=float(sf_cool),
               worst_phase=("heating/hold" if sf_time <= hist.t_hold_end + 1e-9 else "cool-down"),
               worst_time=float(sf_time), worst_k=int(best["k"]),
               worst_S=best["S"], worst_u=best["u"])
    # cracking assessment
    s1, s2, s3, vm = principal_stresses(best["S"])
    ij = np.unravel_index(np.argmax(s1), s1.shape)
    g = te.g
    S_loc = best["S"][ij]
    out["max_tensile_MPa"] = float(s1[ij] / 1e6)
    out["max_tensile_loc_mm"] = (float(g.rc[ij[0]] * 1e3), float(g.zc[ij[1]] * 1e3))
    out["max_vm_MPa"] = float(vm.max() / 1e6)
    out["max_compressive_MPa"] = float(principal_stresses(best["S"])[2].min() / 1e6)
    # crack orientation: hoop-dominant tension -> radial cracks; in-plane r tension -> ring cracks
    out["crack_orientation"] = ("radial (meridional) cracks" if S_loc[1] >= S_loc[0]
                                else "circumferential (ring) cracks")
    out["location_desc"] = ("bottom face" if ij[1] < g.nz * 0.15 else
                            "top face" if ij[1] > g.nz * 0.85 else "mid-thickness")
    if m.behavior == "brittle":
        R_shock = m.tensile_strength * (1 - m.nu) / (m.E * _eval_prop(m.alpha, 0.5 * (cfg.target_temp + cfg.T_ambient)))
        out["thermal_shock_dT_crit_K"] = float(R_shock)   # sudden-surface-quench critical dT
        if cfg.flaw_size > 0 and m.K_Ic > 0:
            KI = 1.12 * s1[ij] * math.sqrt(math.pi * cfg.flaw_size)
            out["K_I_over_K_Ic"] = float(KI / m.K_Ic)
        out["crack_risk"] = ("HIGH - expect cracking" if sf_min < 1.0 else
                             "MARGINAL - flaw dependent" if sf_min < cfg.safety_factor else "LOW")
    else:
        out["crack_risk"] = ("yield expected" if sf_min < 1.0 else
                             "marginal" if sf_min < cfg.safety_factor else "elastic")
    return out


def deformation_maps(cfg: ProblemConfig, hist: ThermalHistory, te: ThermoElastic, stress: Dict,
                     time_label: str = "worst") -> Dict:
    """Displacement fields at the worst-stress time and at end of hold, plus x-y maps."""
    g = te.g
    out = {}
    for label, k in (("worst", stress["worst_k"]),
                     ("end_ramp", int(np.argmin(np.abs(hist.t - hist.t_ramp_end)))),
                     ("end_hold", int(np.argmin(np.abs(hist.t - hist.t_hold_end))))):
        u, eth, _ = te.solve(hist.T[k], cfg)
        ur = u[0::2].reshape(te.nr1, te.nz1)
        uz = u[1::2].reshape(te.nr1, te.nz1)
        # x-y map of top-surface out-of-plane displacement (revolved), 2R_plate square window
        Rwin = min(g.R_plate, 6e-3 if g.R_plate > 6e-3 else g.R_plate)
        xs = np.linspace(-Rwin, Rwin, 121)
        X, Y = np.meshgrid(xs, xs)
        Rr = np.hypot(X, Y)
        # warp = out-of-plane displacement relative to the outer edge (what a flat support sees);
        # the raw u_z also contains the rigid-body rise from through-thickness expansion.
        uz_top = np.interp(Rr, g.rf, uz[:, -1] - uz[-1, -1], right=np.nan)
        uz_bot = np.interp(Rr, g.rf, uz[:, 0] - uz[-1, 0], right=np.nan)
        out[label] = dict(t=float(hist.t[k]), r=g.rf, z=g.zf, ur=ur, uz=uz,
                          X=X, Y=Y, uz_top_xy=uz_top, uz_bottom_xy=uz_bot,
                          max_uz_um=float(np.nanmax(np.abs(uz)) * 1e6),
                          max_ur_um=float(np.nanmax(np.abs(ur)) * 1e6),
                          top_bow_um=float((uz[0, -1] - uz[-1, -1]) * 1e6),
                          bottom_bow_um=float((uz[0, 0] - uz[-1, 0]) * 1e6),
                          thickness_change_um=float((uz[0, -1] - uz[0, 0]) * 1e6))
    return out


# --------------------------------------------------------------------------- #
# Analytic sanity checks for power
# --------------------------------------------------------------------------- #
def analytic_power_checks(cfg: ProblemConfig) -> Dict[str, float]:
    """Absorbed-power sanity numbers at the hold temperature (steady, mean k).
    half_space: 4 k a dT (valid when plate is much thicker than the spot)
    thin_plate: 2 pi k H dT / ln(R/a) (valid when plate is thin vs the spot radius)
    radiation: loss from the spot area only (tiny)."""
    m, a, H = cfg.material, cfg.beam_radius, cfg.height
    Rp = math.sqrt(cfg.length * cfg.width / math.pi)
    dT = cfg.target_temp - cfg.T_ambient
    k = float(_eval_prop(m.k, 0.5 * (cfg.target_temp + cfg.T_ambient)))
    eps = float(_eval_prop(cfg.emissivity, 0.5 * (cfg.target_temp + cfg.T_ambient)))
    return dict(half_space_W=4 * k * a * dT,
                thin_plate_W=2 * math.pi * k * H * dT / math.log(Rp / a),
                spot_radiation_W=math.pi * a * a * eps * SIGMA_SB *
                (cfg.target_temp ** 4 - cfg.T_ambient ** 4))


# --------------------------------------------------------------------------- #
# Optimizer
# --------------------------------------------------------------------------- #
@dataclass
class OptimizationResult:
    cfg: ProblemConfig
    best: Optional[Evaluation]
    scan: List[Evaluation]
    status: str
    analytic: Dict[str, float]
    floor: Dict[str, float]          # smallest through/lateral dT at hold end seen in the scan


def _score(ev: Evaluation, cfg: ProblemConfig) -> float:
    pen = 0.0 if ev.feasible else 1e6
    base = ev.total_time if cfg.objective == "min_total_time" else -ev.ramp_rate
    return base + pen + 1e3 * len(ev.violations) * (0 if ev.feasible else 1)


def optimize_profile(cfg: ProblemConfig, n_scan: int = 10, refine: bool = True) -> OptimizationResult:
    """Find a short ramp/hold profile that meets gradient and power limits."""
    if int(n_scan) < 2:
        raise ValueError("n_scan must be at least 2")
    if (len(cfg.ramp_bounds) != 2 or cfg.ramp_bounds[0] <= 0
            or cfg.ramp_bounds[1] <= cfg.ramp_bounds[0]):
        raise ValueError("ramp_bounds must contain increasing positive rates")
    if cfg.dwell_in_spec <= 0 or cfg.hold_margin_frac < 0:
        raise ValueError("dwell_in_spec must be positive and hold_margin_frac cannot be negative")
    if cfg.objective not in ("min_total_time", "max_ramp"):
        raise ValueError("objective must be 'min_total_time' or 'max_ramp'")
    if cfg.laser_max_power <= 0 or not 0 < cfg.power_margin <= 1:
        raise ValueError("laser_max_power must be positive and power_margin must be in (0, 1]")
    g = Grid(cfg)
    te = ThermoElastic(g, cfg.material) if cfg.check_stress else None
    lo, hi = cfg.ramp_bounds
    rates = np.geomspace(lo, hi, n_scan)
    scan: List[Evaluation] = []
    for r in rates:
        if cfg.cancel_check and cfg.cancel_check():
            raise InterruptedError("Ramp optimization stopped by user.")
        ev = evaluate(cfg, float(r), None, g, te)
        scan.append(ev)
        if cfg.verbose:
            stress_text = (f" SF {ev.stress['safety_factor_min']:.2f}"
                           if ev.stress is not None else "")
            print(f"  ramp {r:7.2f} K/s -> hold {ev.hold_time:6.1f}s total {ev.total_time:6.1f}s "
                  f"P_inc {ev.peak_P_inc:6.1f}W{stress_text} "
                  f"{'OK' if ev.feasible else 'x ' + '; '.join(ev.violations)}")

    feas = [e for e in scan if e.feasible]
    status = "ok"
    if refine and feas:
        i_best = int(np.argmin([_score(e, cfg) for e in scan]))
        a = scan[max(i_best - 1, 0)].ramp_rate
        b = scan[min(i_best + 1, len(scan) - 1)].ramp_rate
        from scipy.optimize import minimize_scalar
        cache: Dict[float, Evaluation] = {}

        def f(lr):
            if cfg.cancel_check and cfg.cancel_check():
                raise InterruptedError("Ramp optimization stopped by user.")
            r = float(np.exp(lr))
            ev = evaluate(cfg, r, None, g, te)
            cache[r] = ev
            return _score(ev, cfg)
        res = minimize_scalar(f, bounds=(np.log(a), np.log(b)), method="bounded",
                              options=dict(xatol=0.02, maxiter=12))
        scan.extend(cache.values())
        feas = [e for e in scan if e.feasible]
    if not feas:
        status = "infeasible"
        # Return the candidate with the smallest normalized gradient excess;
        # it is explicitly reported as infeasible and is never presented as an
        # acceptable recommendation.
        def excess(e):
            th = max(cfg.through_limit.kelvin(cfg.target_temp), 1e-12)
            la = max(cfg.lateral_limit.kelvin(cfg.target_temp), 1e-12)
            values = [e.through_at_hold_end / th, e.lateral_at_hold_end / la]
            if cfg.enforce_ramp_limits:
                rth = (cfg.ramp_through_limit.kelvin(cfg.target_temp)
                       if cfg.ramp_through_limit else th)
                rla = (cfg.ramp_lateral_limit.kelvin(cfg.target_temp)
                       if cfg.ramp_lateral_limit else la)
                values.extend((e.through_max_ramp / max(rth, 1e-12),
                               e.lateral_max_ramp / max(rla, 1e-12)))
                if cfg.vertical_max_K_per_mm is not None:
                    values.append(e.vertical_gradient_max_ramp
                                  / max(cfg.vertical_max_K_per_mm, 1e-12))
                if cfg.lateral_max_K_per_mm is not None:
                    values.append(e.radial_gradient_max_ramp
                                  / max(cfg.lateral_max_K_per_mm, 1e-12))
            return max(values)
        best = min(scan, key=lambda e: (excess(e), e.total_time))
    else:
        best = min(feas, key=lambda e: _score(e, cfg))
    scan.sort(key=lambda e: e.ramp_rate)
    # rerun best with full history + deformation for reporting
    best = evaluate(cfg, best.ramp_rate, None, g, te, keep_history=True,
                    with_deformation=bool(cfg.check_stress))
    status = "ok" if best.feasible else "infeasible"
    floor = dict(through_K=min(e.through_at_hold_end for e in scan),
                 lateral_K=min(e.lateral_at_hold_end for e in scan))
    return OptimizationResult(cfg, best, scan, status, analytic_power_checks(cfg), floor)


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def print_report(res: OptimizationResult):
    cfg, b = res.cfg, res.best
    m = cfg.material
    print("=" * 70)
    print(f"Material: {m.name} ({m.behavior})   target {cfg.target_temp:.0f} K "
          f"(from {cfg.T_ambient:.0f} K)")
    print(f"Status: {res.status.upper()}")
    print("-" * 70)
    print(f"Ramp rate        : {b.ramp_rate:8.2f} K/s   (ramp {b.ramp_time:.1f} s)")
    print(f"Hold time        : {b.hold_time:8.1f} s")
    print(f"Total time       : {b.total_time:8.1f} s")
    print(f"Through-thickness dT in {2*cfg.analysis_radius*1e3:.1f} mm circle: "
          f"hold end {b.through_at_hold_end:.2f} K (limit {cfg.through_limit.kelvin(cfg.target_temp):.2f} K), "
          f"worst during ramp {b.through_max_ramp:.1f} K")
    print(f"Lateral dT in circle      : hold end {b.lateral_at_hold_end:.2f} K "
          f"(limit {cfg.lateral_limit.kelvin(cfg.target_temp):.2f} K), worst during ramp {b.lateral_max_ramp:.1f} K")
    if b.traces is not None:
        trace_t = b.hist.metric_t if b.hist.metric_t is not None else b.hist.t
        heating = trace_t <= b.hist.t_hold_end + 1e-9
        print(f"Peak gradients while heating: vertical {b.traces['grad_z_K_per_mm'][heating].max():.2f} K/mm; "
              f"radial {b.traces['grad_r_K_per_mm'][heating].max():.2f} K/mm")
    print(f"Peak absorbed power       : {b.peak_P_abs:.1f} W")
    print(f"Peak laser power needed   : {b.peak_P_inc:.1f} W   "
          f"(allowed {cfg.laser_max_power*cfg.power_margin:.0f} W of {cfg.laser_max_power:.0f} W)")
    print(f"Laser OK if absorptivity >= {b.min_absorptivity_for_laser:.2f} (full {cfg.laser_max_power:.0f} W)")
    an = res.analytic
    print(f"Analytic steady-state check (absorbed): half-space {an['half_space_W']:.1f} W, "
          f"thin-plate {an['thin_plate_W']:.1f} W")
    if b.stress is not None:
        s = b.stress
        print("-" * 70)
        print(f"Optional stress check: worst safety factor {s['safety_factor_min']:.2f} "
              f"at t={s['worst_time']:.1f}s ({s['worst_phase']})")
        print(f"Max tensile {s['max_tensile_MPa']:.1f} MPa; max von Mises {s['max_vm_MPa']:.1f} MPa; "
              f"crack/yield screening: {s['crack_risk']}")
        if "K_I_over_K_Ic" in s:
            print(f"K_I/K_Ic for {cfg.flaw_size*1e6:.0f} µm flaw: {s['K_I_over_K_Ic']:.2f}")
    if b.deformation:
        d = b.deformation["end_hold"]
        print(f"Deformation @ end of hold: top-surface dome {d['top_bow_um']:.2f} um, bottom {d['bottom_bow_um']:.2f} um "
              f"(centre vs edge); thickness change at centre {d['thickness_change_um']:.2f} um; "
              f"max |u_r| {d['max_ur_um']:.1f} um")
    if b.violations:
        print("-" * 70)
        for v in b.violations:
            print("VIOLATION:", v)
    if res.status == "infeasible":
        f = res.floor
        print(f"Smallest hold-end dT found across the scan: through {f['through_K']:.1f} K "
              f"({100*f['through_K']/cfg.target_temp:.1f}% of target), lateral {f['lateral_K']:.1f} K "
              f"({100*f['lateral_K']/cfg.target_temp:.1f}%).")
        print("No scanned ramp met every configured limit. Treat the reported candidate as diagnostic, not acceptable.")
    print("-" * 70)
    print("Scan (ramp K/s | hold s | total s | laser W | ramp through ΔT | ramp lateral ΔT | ok):")
    for e in res.scan:
        print(f"  {e.ramp_rate:8.2f} | {e.hold_time:6.1f} | {e.total_time:7.1f} | {e.peak_P_inc:7.1f} | "
              f"{e.through_max_ramp:9.1f} | {e.lateral_max_ramp:9.1f} | {'yes' if e.feasible else 'no'}")
    print("=" * 70)


def plot_report(res: OptimizationResult, path: Optional[str] = None):
    import matplotlib
    if path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cfg, b = res.cfg, res.best
    g, hist = b.hist.grid, b.hist
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    ax = ax.ravel()
    # 1 profile + power
    ax[0].plot(hist.t, hist.T_bc, "r-", label="Set temperature")
    ax[0].plot(hist.t, hist.T[:, 0, 0], "b--", label="Bottom centre")
    ax[0].set_xlabel("t (s)"); ax[0].set_ylabel("T (K)"); ax[0].legend(loc="center right")
    a2 = ax[0].twinx()
    a2.plot(hist.t, hist.P_inc, "g-", alpha=0.7)
    a2.axhline(cfg.laser_max_power, color="g", ls=":")
    a2.set_ylabel("Laser power needed (W)", color="g")
    ax[0].set_title(f"Profile: {b.ramp_rate:.1f} K/s, hold {b.hold_time:.1f} s")
    # 2 gradients
    ax[1].semilogy(hist.t, np.maximum(b.traces["through"], 1e-3), label="through-thickness dT")
    ax[1].semilogy(hist.t, np.maximum(b.traces["lateral"], 1e-3), label="lateral dT")
    ax[1].axhline(cfg.through_limit.kelvin(cfg.target_temp), color="C0", ls=":")
    ax[1].axhline(cfg.lateral_limit.kelvin(cfg.target_temp), color="C1", ls=":")
    ax[1].axvspan(hist.t_ramp_end, hist.t_hold_end, color="k", alpha=0.06)
    ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("K in analysis circle"); ax[1].legend()
    ax[1].set_title("Gradients (shaded = hold)")
    # 3 trade-off scan
    ok = [e for e in res.scan if e.feasible]
    bad = [e for e in res.scan if not e.feasible]
    ax[2].semilogx([e.ramp_rate for e in ok], [e.total_time for e in ok], "go-", label="feasible")
    ax[2].semilogx([e.ramp_rate for e in bad], [e.total_time for e in bad], "rx", label="violates")
    ax[2].axvline(b.ramp_rate, color="k", ls="--")
    ax[2].set_xlabel("ramp rate (K/s)"); ax[2].set_ylabel("total time (s)"); ax[2].legend()
    ax[2].set_title("Ramp-rate trade-off")
    # 4 temperature map at end of hold
    k = int(np.argmin(np.abs(hist.t - hist.t_hold_end)))
    R, Z = np.meshgrid(g.rc * 1e3, g.zc * 1e3, indexing="ij")
    rmax = 4.0
    im = ax[3].contourf(R, Z, hist.T[k], 30, cmap="hot")
    ax[3].set_xlim(0, rmax); plt.colorbar(im, ax=ax[3], label="T (K)")
    ax[3].set_xlabel("r (mm)"); ax[3].set_ylabel("z (mm)"); ax[3].set_title("Temperature, end of hold")
    # 5 worst and best vertical temperature profiles within the analysis ROI.
    roi = np.where(g.rc <= cfg.analysis_radius)[0]
    active_ids = np.where(hist.t <= hist.t_hold_end + 1e-9)[0]
    active_fields = hist.T[active_ids]
    z_gradient = (np.abs(np.diff(active_fields[:, roi, :], axis=2)
                         / np.diff(g.zc)[None, None, :]) / 1e3)
    z_peaks = z_gradient.max(axis=(1, 2))
    z_worst_i, z_best_i = int(np.argmax(z_peaks)), int(np.argmin(z_peaks))
    z_worst_t, z_best_t = active_ids[z_worst_i], active_ids[z_best_i]
    z_worst_r = roi[int(np.unravel_index(np.argmax(z_gradient[z_worst_i]),
                                         z_gradient[z_worst_i].shape)[0])]
    z_best_r = roi[int(np.argmin(np.max(z_gradient[z_best_i], axis=1)))]
    ax[4].plot(g.zc * 1e3, hist.T[z_worst_t, z_worst_r] - 273.15,
               label=f"Worst {z_peaks[z_worst_i]:.1f} K/mm at {hist.t[z_worst_t]:.1f} s")
    ax[4].plot(g.zc * 1e3, hist.T[z_best_t, z_best_r] - 273.15,
               label=f"Best {z_peaks[z_best_i]:.1f} K/mm at {hist.t[z_best_t]:.1f} s")
    ax[4].set_xlabel("Depth (mm)"); ax[4].set_ylabel("Temperature (°C)")
    ax[4].set_title("Vertical profiles in analysis region"); ax[4].legend(fontsize=8)
    # 6 worst and best radial profiles within the analysis ROI.
    if len(roi) > 1:
        r_gradient = (np.abs(np.diff(active_fields[:, roi, :], axis=1)
                             / np.diff(g.rc[roi])[None, :, None]) / 1e3)
        r_peaks = r_gradient.max(axis=(1, 2))
        r_worst_i, r_best_i = int(np.argmax(r_peaks)), int(np.argmin(r_peaks))
        r_worst_t, r_best_t = active_ids[r_worst_i], active_ids[r_best_i]
        z_worst = int(np.unravel_index(np.argmax(r_gradient[r_worst_i]),
                                       r_gradient[r_worst_i].shape)[1])
        z_best = int(np.argmin(np.max(r_gradient[r_best_i], axis=0)))
        ax[5].plot(g.rc[roi] * 1e3, hist.T[r_worst_t, roi, z_worst] - 273.15,
                   label=f"Worst {r_peaks[r_worst_i]:.1f} K/mm at {hist.t[r_worst_t]:.1f} s")
        ax[5].plot(g.rc[roi] * 1e3, hist.T[r_best_t, roi, z_best] - 273.15,
                   label=f"Best {r_peaks[r_best_i]:.1f} K/mm at {hist.t[r_best_t]:.1f} s")
        ax[5].legend(fontsize=8)
    else:
        ax[5].text(0.5, 0.5, "Increase radial cells in the ROI\nto resolve lateral gradients",
                   ha="center", va="center", transform=ax[5].transAxes)
    ax[5].set_xlabel("Radius from spot (mm)"); ax[5].set_ylabel("Temperature (°C)")
    ax[5].set_title("Horizontal profiles in analysis region")
    plt.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


# --------------------------------------------------------------------------- #
# Cross-check against the 3D FEniCS simulation (NOT run in the authoring sandbox)
# --------------------------------------------------------------------------- #
def verify_with_fenics(cfg: ProblemConfig, ramp_rate: float, hold_time: float,
                       sim_class=None, output_time_interval: float = 0.5, dt: float = 0.02):
    """Run the chosen profile through BeamTempBCSimulation and apply the same metrics.

    Pass your class, e.g.
        from simulations.beam_temp_bc import BeamTempBCSimulation
        verify_with_fenics(cfg, 20.0, 15.0, BeamTempBCSimulation)

    Notes
    -----
    * Uses fixed dt (adaptive stepping can skip output times in beam_temp_bc.run()).
    * beam_temp_bc.py clamps the top face outside the beam to ambient, which drains heat
      and exaggerates lateral gradients/power. Compare with cfg.top_outside="ambient"
      to separate that effect from mesh/3D effects.
    * Power here is an energy balance on the snapshots: d/dt(rho*cp*int T dV) + losses
      is not separable from that clamped-top sink, so only gradients are compared.
    * Gradients use scipy interpolation on the DOF coordinates (columns at r<=analysis_radius).
    """
    if sim_class is None:
        raise ValueError("Pass a compatible 3D simulation class as sim_class")
    if dt <= 0 or output_time_interval <= 0:
        raise ValueError("dt and output_time_interval must be positive")
    from scipy.spatial import Delaunay
    m = cfg.material
    sim = sim_class()
    seg = [dict(target_temp=cfg.target_temp, ramp_rate=ramp_rate, hold_time=hold_time)]
    total = (cfg.target_temp - cfg.T_ambient) / ramp_rate + hold_time + 1.0
    representative_temperature = 0.5 * (cfg.target_temp + cfg.T_ambient)
    kk = float(_eval_prop(m.k, representative_temperature))
    rho = float(_eval_prop(m.rho, representative_temperature))
    cpm = float(_eval_prop(m.cp, representative_temperature))
    eps = float(_eval_prop(cfg.emissivity, representative_temperature))
    sim.parameters.update(dict(
        k=kk, rho=rho, cp=cpm, T_ambient=cfg.T_ambient, initial_temperature=cfg.T_ambient,
        length=cfg.length, width=cfg.width, height=cfg.height,
        beam_radius=cfg.beam_radius, temp_profile_type="programmable", profile_segments=seg,
        emissivity=eps, convection_coeff=cfg.h_conv,
        total_time=total, dt=dt, output_time_interval=output_time_interval,
        use_adaptive_timestep=False))
    results = sim.run()
    V = results["V"]
    coords = V.tabulate_dof_coordinates()
    bx, by = cfg.length / 2, cfg.width / 2
    H = cfg.height
    # sample columns inside the analysis circle
    rs = np.linspace(0, cfg.analysis_radius, 6)
    ang = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    pts_xy = [(bx, by)] + [(bx + r * np.cos(a), by + r * np.sin(a)) for r in rs[1:] for a in ang]
    zs = np.linspace(0.02 * H, 0.98 * H, 9)
    tri = Delaunay(coords)
    pts = np.array([(x, y, z) for (x, y) in pts_xy for z in zs])
    simp = tri.find_simplex(pts)
    bad = simp < 0
    X = tri.transform[simp, :3]
    b = np.einsum("ijk,ik->ij", X, pts - tri.transform[simp, 3])
    bary = np.c_[b, 1 - b.sum(axis=1)]
    verts = tri.simplices[simp]
    out = []
    for f in results["temperature_fields"]:
        vals = np.einsum("ij,ij->i", bary, f[verts])
        vals[bad] = np.nan
        v = vals.reshape(len(pts_xy), len(zs))
        through = np.nanmax(np.abs(v[:, -1] - v[:, 0]))
        lateral = np.nanmax(np.nanmax(v, axis=0) - np.nanmin(v, axis=0))
        out.append((through, lateral))
    out = np.array(out)
    return dict(times=results["times"], through=out[:, 0], lateral=out[:, 1], raw=results)


# --------------------------------------------------------------------------- #
# Example
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    cfg = ProblemConfig(
        material=MATERIALS["SiC (sintered)"],      # or build your own Material(...)
        target_temp=843.15,                        # K
        through_limit=Limit(5.0, "pct_target"),   # or Limit(150.0, "abs_K")
        lateral_limit=Limit(3.0, "pct_target"),
        absorptivity=0.4,                          # or lambda T: ...
        laser_max_power=300.0,
        safety_factor=2.0,
    )
    result = optimize_profile(cfg)
    print_report(result)
    plot_report(result, "profile_report.png")
    # PID inputs:  result.best.ramp_rate (K/s), result.best.hold_time (s)
    # Deformation arrays: result.best.deformation["end_hold"]  (r, z, ur, uz, X, Y, uz_top_xy)
