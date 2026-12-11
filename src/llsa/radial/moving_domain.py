"""Unified moving-domain full BVP and bordered pseudo-arclength continuation.

Consolidates the exact 1/R polynomial template assembly, double smooth sponge,
matrix-free bordered Jacobian/Schur-complement preconditioner, and independent
physical-grid residual verification previously duplicated across campaign scripts.
"""
from __future__ import annotations

import gc
import json
import resource
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.interpolate import BarycentricInterpolator, interp1d
from scipy.sparse.linalg import LinearOperator, gmres, splu

from ..linalg.factors import RowScaledSuperLU
from ..secondary.global_radial import GlobalRadial, OutletSponge, radial_differences
from ..secondary.radial import RadialConfig, radial_matrices


class BudgetExpired(RuntimeError):
    """Raised when a per-point runtime budget expires."""


def atomic_write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def norm(x) -> float:
    return float(np.linalg.norm(x))


def smooth_step_and_derivative(x):
    """Overflow-safe C-infinity unit transition on (0, 1) and its derivative."""
    x = np.asarray(x, float)
    value = np.zeros_like(x)
    derivative = np.zeros_like(x)
    value[x >= 1] = 1.0
    inside = (x > 0) & (x < 1)
    z = x[inside]
    with np.errstate(over="ignore", divide="ignore"):
        exponent = 1.0 / (z - 1.0) + 1.0 / z
    # Log-domain product avoids cancellation near S=1 and overflow at endpoints.
    log_s = -np.logaddexp(0.0, exponent)
    log_one_minus_s = -np.logaddexp(0.0, -exponent)
    value[inside] = np.exp(log_s)
    log_factor = np.logaddexp(-2.0 * np.log(z), -2.0 * np.log1p(-z))
    derivative[inside] = np.exp(log_s + log_one_minus_s + log_factor)
    return value, derivative


@dataclass(frozen=True)
class DoubleSponge(OutletSponge):
    """Smooth outer outlet sponge plus optional inner inlet damping buffer."""
    inner_end: float = 420.0
    inner_width: float = 10.0
    inner_strength: float = 0.8

    def profile(self, radii):
        r = np.asarray(radii, float)
        outer = self.strength * smooth_step_and_derivative((r - self.start) / self.width)[0]
        if self.inner_strength > 0 and self.inner_width > 0:
            inner = (
                self.inner_strength
                * smooth_step_and_derivative((self.inner_end - r) / self.inner_width)[0]
            )
            return outer + inner
        return outer

    def start_derivative(self, radii):
        r = np.asarray(radii, float)
        return -self.strength / self.width * smooth_step_and_derivative((r - self.start) / self.width)[1]


# Compatibility alias matching appelquist2015_hopf_common.HopfSponge
HopfSponge = DoubleSponge


def radial_weights(r):
    w = np.gradient(r)
    w[[0, -1]] *= 0.5
    return w


def mass_inner(problem, q, v):
    m = problem.ops[0].m
    nr = len(problem.radii)
    u = np.asarray(q).reshape(nr, 4, m)[:, :3]
    w = np.asarray(v).reshape(nr, 4, m)[:, :3]
    return np.einsum(
        "rvi,ij,rvj,r->",
        u.conj(),
        problem.ops[0].grid.mass,
        w,
        radial_weights(problem.radii),
        optimize=True,
    )


def mass_norm(problem, q) -> float:
    return float(np.sqrt(max(mass_inner(problem, q, q).real, 0.0)))


def mass_correlation(problem, q, v) -> float:
    return float(abs(mass_inner(problem, q, v)) / (mass_norm(problem, q) * mass_norm(problem, v)))


def mass_row(problem, q):
    z = np.asarray(q).reshape(len(problem.radii), 4, problem.ops[0].m)
    row = np.zeros_like(z)
    row[:, :3] = (z[:, :3].conj() @ problem.ops[0].grid.mass) * radial_weights(problem.radii)[
        :, None, None
    ]
    return row.ravel()


def pack_harmonics(q):
    """Vectorized real packing: mean, Re1, Im1, ..., ReH, ImH per radius."""
    h = (q.shape[1] - 1) // 2
    values = [q[:, h].real]
    for j in range(1, h + 1):
        values.extend([q[:, h + j].real, q[:, h + j].imag])
    return np.stack(values, axis=1).ravel()


def unpack_harmonics(x, nr, h, s):
    a = np.asarray(x).reshape(nr, 2 * h + 1, s)
    q = np.empty_like(a, dtype=complex)
    q[:, h] = a[:, 0]
    for j in range(1, h + 1):
        q[:, h + j] = a[:, 2 * j - 1] + 1j * a[:, 2 * j]
        q[:, h - j] = q[:, h + j].conj()
    return q


def constraints_row(problem, row, imaginary=False):
    z = np.zeros((len(problem.radii), 2 * problem.H + 1, problem.s))
    v = row.reshape(len(problem.radii), problem.s)
    z[:, 1] = v.imag if imaginary else v.real
    z[:, 2] = v.real if imaginary else -v.imag
    return z.ravel()


def linear_action(blocks, q, H):
    out = np.zeros_like(q)
    for j, A in enumerate(blocks):
        out[:, H + j] = (A @ q[:, H + j].ravel()).reshape(q.shape[0], q.shape[2])
        if j:
            out[:, H - j] = out[:, H + j].conj()
    return out


def convection_action(problem, q):
    qr = (problem.D @ q.reshape(len(q), -1)).reshape(q.shape)
    return problem._convection_field(q, qr)


def harmonic_energies(problem, q):
    return np.array(
        [mass_inner(problem, q[:, problem.H + j], q[:, problem.H + j]).real for j in range(problem.H + 1)]
    )


class RadialTemplate:
    """Exact polynomial decomposition of radial_matrices in powers of t = R_ref / R.

    Because the frozen cylindrical operators are exact polynomials in 1/R:
        A(R) = A_0 + t A_1 + t^3 A_3,
        B(R) = B_0 + t^2 B_2,
        C(R) = t C_1,
    three local evaluations recover the exact operators at all radii via
    sparse Kronecker assembly.
    """

    def __init__(self, config: RadialConfig, *, r_ref: float = 500.0):
        self.config = config
        self.r_ref = float(r_ref)
        self.op = config.operators(self.r_ref)
        self.s = self.op.size
        self.m = self.op.m
        ts = np.array([0.8, 1.0, 1.2])
        va = np.stack([ts * 0 + 1.0, ts, ts**3], axis=1)
        vb = np.stack([ts * 0 + 1.0, ts**2], axis=1)
        self.harmonics = []
        for j in range(config.harmonics + 1):
            abc = [radial_matrices(self.op.with_radius(self.r_ref / t), j, 0.0) for t in ts]
            aa = np.linalg.solve(va, np.stack([x[0] for x in abc]).reshape(3, -1)).reshape(
                3, self.s, self.s
            )
            bb = np.linalg.lstsq(
                vb, np.stack([x[1] for x in abc]).reshape(3, -1), rcond=None
            )[0].reshape(2, self.s, self.s)
            cc = abc[1][2]
            # Zero fitting roundoff so sparse blocks stay cleanly structured.
            for arr in (aa, bb):
                arr[np.abs(arr) < 2e-14 * np.maximum(1.0, np.max(np.abs(arr), axis=0))[None]] = 0.0
            self.harmonics.append(tuple(sparse.csr_matrix(a) for a in (*aa, *bb, cc)))


class MovingDomainMapping:
    """Moving computational domain R = Rin + (Rout - Rin) * xi with exact Rout derivatives."""

    def __init__(
        self,
        n=32,
        H=3,
        intervals=800,
        ro=-1.0,
        beta=68.0,
        *,
        scale=1.0,
        Rin=None,
        reference_R=None,
        reference_omega=53.0,
        outer_distance=None,
        outer_width=None,
        outer_strength=28.0,
        inner_end=None,
        inner_width=None,
        inner_strength=0.8,
        damp_mean=False,
        rout_bounds=None,
    ):
        self.scale = float(scale)
        self.Rin = 400.0 * self.scale if Rin is None else float(Rin)
        self.reference_R = (
            720.0 * self.scale if reference_R is None else float(reference_R)
        )
        self.reference_omega = float(reference_omega)
        self.distance = 100.0 * self.scale if outer_distance is None else float(outer_distance)
        self.width = 40.0 * self.scale if outer_width is None else float(outer_width)
        self.outer_strength = float(outer_strength)
        self.inner_end = 420.0 * self.scale if inner_end is None else float(inner_end)
        self.inner_width = 10.0 * self.scale if inner_width is None else float(inner_width)
        self.inner_strength = float(inner_strength)
        self.damp_mean = bool(damp_mean)
        self.rout_bounds = (
            (self.Rin + 1.0, self.reference_R + 200.0 * self.scale)
            if rout_bounds is None
            else (float(rout_bounds[0]), float(rout_bounds[1]))
        )

        self.n = int(n)
        self.H = int(H)
        self.intervals = int(intervals)
        self.xi = np.linspace(0.0, 1.0, self.intervals + 1)
        self.nr = len(self.xi)
        self.config = RadialConfig(ro=ro, beta=beta, n=self.n, harmonics=self.H, omega=0.0, nonlinear=True)
        self.template = RadialTemplate(self.config, r_ref=500.0)
        self.op = self.template.op
        self.s = self.template.s
        self.m = self.template.m
        self.templates = self.template.harmonics

        self.Dx, self.Dxx = radial_differences(self.Rin + 320.0 * self.xi)
        self.Dx *= 320.0
        self.Dxx *= 320.0**2
        self.rows = np.concatenate([v * self.m + np.arange(1, self.m - 1) for v in range(3)])

        mask = np.ones((self.nr, self.s))
        mask[0, self.rows] = 0.0
        mask[-1, self.rows] = 0.0
        self.mask = sparse.diags(mask.ravel(), format="csr")
        bc = np.zeros_like(mask)
        bc[0, self.rows] = 1.0
        self.inlet = sparse.diags(bc.ravel(), format="csr")
        bc *= 0.0
        bc[-1, self.rows] = 1.0
        self.outlet = sparse.diags(bc.ravel(), format="csr")
        mass = np.zeros(self.s)
        mass[self.rows] = 1.0
        self.mass = sparse.diags(mass, format="csr")

    def at(self, Rout, omega, derivative=False):
        L = Rout - self.Rin
        r = self.Rin + L * self.xi
        t = self.template.r_ref / r
        td = -t * self.xi / r
        D = self.Dx / L
        D2 = self.Dxx / L**2
        K = sparse.kron(D, sparse.eye(self.s), format="csr")
        K2 = sparse.kron(D2, sparse.eye(self.s), format="csr")
        outer, ds = smooth_step_and_derivative((r - Rout + self.distance) / self.width)
        if self.inner_strength > 0 and self.inner_width > 0:
            inner, di = smooth_step_and_derivative((self.inner_end - r) / self.inner_width)
            damping = self.outer_strength * outer + self.inner_strength * inner
            dd = (
                (self.outer_strength / self.width) * ds * (self.xi - 1.0)
                - (self.inner_strength / self.inner_width) * di * self.xi
            )
        else:
            damping = self.outer_strength * outer
            dd = (self.outer_strength / self.width) * ds * (self.xi - 1.0)

        bdiag = np.zeros((self.nr, self.s))
        bdiag[1:-1, self.rows] = 1.0 / r[1:-1, None]
        blocks = []
        derivatives = []

        def kron(v, a):
            return sparse.kron(sparse.diags(v), a, format="csr")

        for j, (a0, a1, a3, b0, b2, c1) in enumerate(self.templates):
            A = kron(t * 0 + 1.0, a0) + kron(t, a1) + kron(t**3, a3)
            B = kron(t * 0 + 1.0, b0) + kron(t * t, b2)
            C = kron(t, c1)
            if j or self.damp_mean:
                A += kron((damping - 1j * j * omega) / r, self.mass)
            mat = (self.mask @ (A + B @ K + C @ K2) + self.inlet + self.outlet @ K).tocsc()
            mat.eliminate_zeros()
            # Contiguous real copy prevents SuperLU failures on strided views of complex arrays.
            blocks.append(sparse.csc_matrix(mat.real.copy()) if j == 0 else mat)
            if derivative:
                Ad = kron(td, a1) + kron(3.0 * t * t * td, a3)
                if j or self.damp_mean:
                    Ad += kron(dd / r - (damping - 1j * j * omega) * self.xi / r**2, self.mass)
                Bd = kron(2.0 * t * td, b2)
                Cd = kron(td, c1)
                der = (
                    self.mask @ (Ad + (Bd - B / L) @ K + (Cd - 2.0 * C / L) @ K2)
                    - self.outlet @ K / L
                ).tocsc()
                derivatives.append(sparse.csc_matrix(der.real.copy()) if j == 0 else der)

        cfg = RadialConfig(
            ro=self.config.ro,
            beta=self.config.beta,
            n=self.n,
            harmonics=self.H,
            omega=float(omega),
            nonlinear=True,
        )
        ops = [self.op.with_radius(float(R)) for R in r]
        sponge = DoubleSponge(
            start=float(Rout - self.distance),
            width=self.width,
            strength=self.outer_strength,
            damp_mean=self.damp_mean,
            inner_end=self.inner_end,
            inner_width=self.inner_width,
            inner_strength=self.inner_strength,
        )
        problem = GlobalRadial.from_precomputed(
            r,
            cfg,
            ops=ops,
            D=D,
            D2=D2,
            velocity_rows=self.rows,
            outlet_sponge=sponge,
            sponge_strength=damping,
        )
        return problem, blocks, bdiag, derivatives

    def convection_R(self, problem, q):
        """Exact derivative of nonlinear convection wrt Rout at fixed xi-nodal q."""
        H, m = self.H, self.m
        L = problem.radii[-1] - self.Rin
        qq = q.reshape(self.nr, 2 * H + 1, 4, m)
        qr = -(problem.D @ q.reshape(self.nr, -1)).reshape(qq.shape) / L
        drinv = (-self.xi / problem.radii**2)[:, None, None]
        out = np.zeros_like(qq)
        for j in range(-H, H + 1):
            for k in range(max(-H, j - H), min(H, j + H) + 1):
                a, b = qq[:, j - k + H], qq[:, k + H]
                out[:, j + H, :3] += (
                    a[:, 0, None] * (qr[:, k + H, :3] + b[:, :3] * drinv)
                    + 1j * k * self.config.beta * drinv * a[:, 1, None] * b[:, :3]
                )
                out[:, j + H, 0] -= a[:, 1] * b[:, 1] * drinv[:, 0]
                out[:, j + H, 1] += a[:, 0] * b[:, 1] * drinv[:, 0]
        out = out.reshape(q.shape)
        out[:, :, self.op.boundary_rows] = 0
        out[0][:, self.rows] = 0
        out[-1][:, self.rows] = 0
        return out


class BranchMetric:
    """Weighted inner product in (packed field, omega, Rout) space for pseudo-arclength."""

    def __init__(
        self,
        mapping: MovingDomainMapping,
        reference_R=None,
        field_scale=0.1,
        omega_scale=1.0,
        R_scale=10.0,
    ):
        ref_R = mapping.reference_R if reference_R is None else float(reference_R)
        p, *_ = mapping.at(ref_R, mapping.reference_omega)
        self.p = p
        self.H = p.H
        self.nr = len(p.radii)
        self.s = p.s
        self.fs, self.ws, self.rs = float(field_scale), float(omega_scale), float(R_scale)

    def row(self, v):
        q = unpack_harmonics(v[:-2], self.nr, self.H, self.s)
        out = np.zeros((self.nr, 2 * self.H + 1, self.s))
        for j in range(self.H + 1):
            a = mass_row(self.p, q[:, self.H + j]).reshape(self.nr, self.s) / self.fs**2
            if j == 0:
                out[:, 0] = a.real
            else:
                out[:, 2 * j - 1] = 2.0 * a.real
                out[:, 2 * j] = -2.0 * a.imag
        return np.r_[out.ravel(), v[-2] / self.ws**2, v[-1] / self.rs**2]

    def dot(self, u, v) -> float:
        return float(self.row(u) @ v)

    def tangent(self, old, new, previous=None):
        t = new - old
        t /= np.sqrt(self.dot(t, t))
        if previous is not None and self.dot(t, previous) < 0:
            t = -t
        return t


class MovingDomainCorrector:
    """Matrix-free bordered Newton/GMRES corrector for homogeneous rotating waves."""

    def __init__(self, mapping: MovingDomainMapping, qref, y, mode, target, budget=1200.0, metric=None, tangent=None):
        if mode not in ("energy", "Rout", "arc"):
            raise ValueError("mode must be 'energy', 'Rout', or 'arc'")
        self.map = mapping
        self.h = mapping.H
        self.nr = mapping.nr
        self.s = mapping.s
        self.mode = mode
        self.target = target
        self.deadline = time.monotonic() + float(budget)
        self.metric = metric
        self.tangent = tangent
        self.center = y.copy()
        self.jv_calls = 0
        self.p, self.blocks, self.bdiag, _ = mapping.at(y[-1], y[-2])
        self.R, self.w = y[-1], y[-2]
        self.amplitude = max(np.sqrt(harmonic_energies(self.p, unpack_harmonics(y[:-2], self.nr, self.h, self.s))[1]), 1e-5)
        self.ell = mass_row(self.p, qref) / mass_inner(self.p, qref, qref).real
        self.phase_row = constraints_row(self.p, self.ell, True) / self.amplitude
        scales = [
            np.maximum(np.asarray(abs(A).max(axis=1).toarray()).ravel(), 1e-20).reshape(self.nr, self.s)
            for A in self.blocks
        ]
        self.fscale = self.amplitude * np.stack(
            [scales[0]] + [a for a in scales[1:] for _ in range(2)], axis=1
        ).ravel()
        self.arcrow = metric.row(tangent) if mode == "arc" else None

    def check(self):
        if time.monotonic() > self.deadline:
            raise BudgetExpired("per-point runtime budget")

    def update(self, y, derivative=False):
        self.check()
        if derivative or y[-1] != self.R or y[-2] != self.w:
            self.p, self.blocks, self.bdiag, self.dblocks = self.map.at(y[-1], y[-2], derivative)
            self.R, self.w = y[-1], y[-2]

    def residual(self, y, scaled=True):
        self.update(y)
        q = unpack_harmonics(y[:-2], self.nr, self.h, self.s)
        raw = pack_harmonics(linear_action(self.blocks, q, self.h) + convection_action(self.p, q))
        phase = float(self.phase_row @ y[:-2])
        if self.mode == "energy":
            con = harmonic_energies(self.p, q)[1] / self.target**2 - 1.0
        elif self.mode == "Rout":
            con = (y[-1] - self.target) / 10.0
        else:
            con = self.arcrow @ (y - self.center)
        return np.r_[raw / self.fscale if scaled else raw, phase, con]

    def jacobian(self, y):
        self.update(y, True)
        p, blocks = self.p, self.blocks
        q = unpack_harmonics(y[:-2], self.nr, self.h, self.s)
        qn = norm(q)
        fw = np.zeros_like(q)
        for j in range(1, self.h + 1):
            fw[:, self.h + j] = -1j * j * self.bdiag * q[:, self.h + j]
            fw[:, self.h - j] = fw[:, self.h + j].conj()
        fr = linear_action(self.dblocks, q, self.h) + self.map.convection_R(p, q)
        cols = np.stack([pack_harmonics(fw), pack_harmonics(fr)], axis=1)
        rows = np.zeros((2, len(y)))
        rows[0, :-2] = self.phase_row
        if self.mode == "energy":
            rows[1, :-2] = constraints_row(p, 2.0 * mass_row(p, q[:, self.h + 1]) / self.target**2)
            rows[1, -1] = harmonic_energies(p, q)[1] / self.target**2 / (y[-1] - self.map.Rin)
        elif self.mode == "Rout":
            rows[1, -1] = 0.1
        else:
            rows[1] = self.arcrow

        def mv(v):
            self.check()
            self.jv_calls += 1
            dq = unpack_harmonics(v[:-2], self.nr, self.h, self.s)
            vn = norm(dq)
            if vn:
                step = max(qn, 1e-30) / vn
                dn = (convection_action(p, q + step * dq) - convection_action(p, q - step * dq)) / (2.0 * step)
            else:
                dn = np.zeros_like(q)
            return np.r_[
                (pack_harmonics(linear_action(blocks, dq, self.h) + dn) + cols @ v[-2:]) / self.fscale,
                rows @ v,
            ]

        return LinearOperator((len(y), len(y)), matvec=mv, dtype=float), cols, rows

    def preconditioner(self, cols, rows):
        self.check()
        factors = []
        for j, A in enumerate(self.blocks):
            shift = 0.02 * sparse.diags(self.bdiag.ravel()) if j == 1 else 0
            factors.append(RowScaledSuperLU(A + shift, label=f"H{j}"))
            self.check()

        def solve_fields(rhs):
            q = unpack_harmonics(rhs, self.nr, self.h, self.s)
            v = np.zeros_like(q)
            for j, f in enumerate(factors):
                z = q[:, self.h + j].ravel()
                v[:, self.h + j] = f.solve(z.real if j == 0 else z).reshape(self.nr, self.s)
                if j:
                    v[:, self.h - j] = v[:, self.h + j].conj()
            return pack_harmonics(v)

        Z = np.stack([solve_fields(cols[:, k]) for k in range(2)], axis=1)
        schur = rows[:, -2:] - rows[:, :-2] @ Z

        def mv(rhs):
            self.check()
            x = solve_fields(rhs[:-2] * self.fscale)
            c = np.linalg.solve(schur, rhs[-2:] - rows[:, :-2] @ x)
            return np.r_[x - Z @ c, c]

        return (
            LinearOperator((len(self.center), len(self.center)), matvec=mv, dtype=float),
            dict(
                factors=[f.info for f in factors],
                schur=schur.tolist(),
                condition=float(np.linalg.cond(schur)),
            ),
        )

    def metrics(self, y):
        f = self.residual(y, False)
        q = unpack_harmonics(y[:-2], self.nr, self.h, self.s)
        nn = convection_action(self.p, q)
        e = harmonic_energies(self.p, q)
        rel = float(np.max(abs(f[:-2])) / max(np.max(abs(y[:-2])), 1e-30))
        feedback = max(norm(nn[:, self.h + 1]), 1e-30)
        ratio = norm(f[:-2]) / feedback
        cons = float(max(abs(f[-2:])))
        return dict(
            Rout=float(y[-1]),
            a=float(y[-1] - self.map.distance),
            omega=float(y[-2]),
            A1=float(np.sqrt(e[1])),
            energies=e.tolist(),
            highest_to_fundamental=float(e[-1] / e[1]),
            residual_inf=float(max(abs(f[:-2]))),
            residual_l2=norm(f[:-2]),
            relative_field_inf=rel,
            residual_over_fundamental_feedback=ratio,
            phase=float(f[-2]),
            branch_constraint=float(f[-1]),
            accepted=bool(rel < 1e-7 and ratio < 1e-3 and cons < 1e-8),
        )


def verify_independent_physical(mapping: MovingDomainMapping, y):
    """Independently reassemble the unforced physical equations without templates."""
    p, blocks, _, _ = mapping.at(y[-1], y[-2])
    q = unpack_harmonics(y[:-2], mapping.nr, mapping.H, mapping.s)
    D, D2 = radial_differences(p.radii)
    qr = (D @ q.reshape(mapping.nr, -1)).reshape(q.shape)
    qrr = (D2 @ q.reshape(mapping.nr, -1)).reshape(q.shape)
    out = np.zeros_like(q)
    for i, R in enumerate(p.radii):
        op = mapping.op.with_radius(R)
        for j in range(mapping.H + 1):
            A, B, C = radial_matrices(op, j, y[-2])
            v = A @ q[i, mapping.H + j] + B @ qr[i, mapping.H + j] + C @ qrr[i, mapping.H + j]
            if j or mapping.damp_mean:
                v[mapping.rows] += p.sponge_strength[i] / R * q[i, mapping.H + j, mapping.rows]
            if i == 0:
                v[mapping.rows] = q[i, mapping.H + j, mapping.rows]
            elif i == mapping.nr - 1:
                v[mapping.rows] = qr[i, mapping.H + j, mapping.rows]
            out[i, mapping.H + j] = v
            if j:
                out[i, mapping.H - j] = v.conj()
    out += p._convection_field(q, qr)
    raw = pack_harmonics(out)
    ours = pack_harmonics(linear_action(blocks, q, mapping.H) + convection_action(p, q))
    values = out.reshape(mapping.nr, 2 * mapping.H + 1, 4, mapping.m)
    return dict(
        residual_inf=float(max(abs(raw))),
        relative_field_inf=float(max(abs(raw)) / max(abs(y[:-2]))),
        template_difference_relative=norm(raw - ours)
        / max(norm(pack_harmonics(linear_action(blocks, q, mapping.H))), norm(pack_harmonics(convection_action(p, q))), 1e-30),
        velocity_inf=float(np.max(abs(values[:, :, :3, 1:-1]))),
        continuity_inf=float(np.max(abs(values[1:-1, :, 3, 1:-1]))),
        wall_far_boundary_inf=float(np.max(abs(out[:, :, mapping.op.boundary_rows]))),
        radial_boundary_inf=float(np.max(abs(out[[0, -1]][:, :, mapping.rows]))),
        forcing=False,
        physical_grid_reassembled=True,
    )


def correct_moving_domain(
    mapping: MovingDomainMapping,
    qref,
    y,
    mode,
    target,
    out,
    budget=1200.0,
    metric=None,
    tangent=None,
    max_newton=9,
    rout_bounds=None,
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    bounds = mapping.rout_bounds if rout_bounds is None else (float(rout_bounds[0]), float(rout_bounds[1]))
    record = dict(
        accepted=False,
        mode=mode,
        target=float(target) if np.isscalar(target) else None,
        budget_seconds=budget,
        iterations=[],
    )
    s = None
    try:
        s = MovingDomainCorrector(mapping, qref, y, mode, target, budget, metric, tangent)
        for k in range(max_newton + 1):
            row = s.metrics(y)
            row["iteration"] = k
            record["iterations"].append(row)
            atomic_write_json(out / "progress.json", record)
            if row["accepted"]:
                record.update(row)
                break
            if k == max_newton:
                record["failure"] = "Newton iteration limit"
                break
            f = s.residual(y)
            J, cols, rows = s.jacobian(y)
            P, pre = s.preconditioner(cols, rows)
            row["preconditioner"] = pre
            history = []
            op = LinearOperator(J.shape, matvec=lambda v: J @ (P @ v), dtype=float)
            z, info = gmres(
                op,
                -f,
                rtol=2e-7,
                atol=0,
                restart=45,
                maxiter=4,
                callback=lambda r: history.append(float(r)),
                callback_type="pr_norm",
            )
            step = P @ z
            lin = norm(J @ step + f) / norm(f)
            row["linear"] = dict(info=int(info), history=history, relative_original=lin)
            if lin > 0.1:
                record["failure"] = "Krylov original linear residual"
                break
            success = False
            for back in range(9):
                trial = y + 2.0 ** (-back) * step
                if not np.isfinite(trial).all() or not bounds[0] < trial[-1] < bounds[1]:
                    continue
                if norm(s.residual(trial)) < (1.0 - 1e-4 * 2.0 ** (-back)) * norm(f):
                    y = trial
                    success = True
                    row["step_length"] = 2.0 ** (-back)
                    break
            if not success:
                record["failure"] = "Newton line search"
                break
            del J, P, op, cols, rows
            gc.collect()
        if record["accepted"]:
            check = verify_independent_physical(mapping, y)
            record["independent"] = check
            if check["relative_field_inf"] >= 1e-7 or check["template_difference_relative"] > 1e-10:
                record.update(accepted=False, failure="Independent unforced physical equations")
    except Exception as exc:
        record.update(failure=f"{type(exc).__name__}: {exc}", budget_stop=isinstance(exc, BudgetExpired))

    record.update(
        seconds=time.monotonic() - start,
        Rout=float(y[-1]),
        omega=float(y[-2]),
        n=mapping.n,
        H=mapping.H,
        intervals=mapping.intervals,
        jv_calls=0 if s is None else s.jv_calls,
    )
    p, *_ = mapping.at(y[-1], y[-2])
    q = unpack_harmonics(y[:-2], mapping.nr, mapping.H, mapping.s)
    np.savez_compressed(
        out / ("fields.npz" if record["accepted"] else "checkpoint.npz"),
        field=q,
        radii=p.radii,
        xi=p.ops[0].grid.xi,
        z=p.ops[0].grid.z,
        mass=p.ops[0].grid.mass,
        H=mapping.H,
        n=mapping.n,
        omega=y[-2],
        Rout=y[-1],
        a=y[-1] - mapping.distance,
        accepted=record["accepted"],
        ro=mapping.config.ro,
        beta=mapping.config.beta,
        qref=qref,
        tangent=np.array([]) if tangent is None else tangent,
    )
    atomic_write_json(out / "summary.json", record)
    return y, record


def transfer_field(path, mapping: MovingDomainMapping, Rout=None, *, verify_ro_beta=True):
    d = np.load(path)
    if verify_ro_beta and "ro" in d and "beta" in d:
        if float(d["ro"]) != mapping.config.ro or float(d["beta"]) != mapping.config.beta:
            raise ValueError("Restart Ro/beta mismatch")
    q = d["field"]
    oldh = int(d["H"])
    r = d["radii"]
    Rout = float(r[-1]) if Rout is None else float(Rout)
    pp, *_ = mapping.at(Rout, float(d["omega"]))
    q = q.reshape(len(r), 2 * oldh + 1, 4, len(d["xi"]))
    if len(d["xi"]) != mapping.m:
        q = BarycentricInterpolator(d["xi"], q, axis=-1)(mapping.op.grid.xi)
    q = interp1d(r, q, axis=0, kind="cubic", bounds_error=False, fill_value="extrapolate")(
        pp.radii
    ).reshape(mapping.nr, 2 * oldh + 1, mapping.s)
    new = np.zeros((mapping.nr, 2 * mapping.H + 1, mapping.s), complex)
    h = min(oldh, mapping.H)
    new[:, mapping.H - h : mapping.H + h + 1] = q[:, oldh - h : oldh + h + 1]
    return np.r_[pack_harmonics(new), float(d["omega"]), Rout]


def run_mapping_checks(mapping: MovingDomainMapping, *, R=None, omega=None, out=None, seed=20261030):
    """Independent algebraic oracle for template assembly, Rout derivatives, and bordered JV."""
    rng = np.random.default_rng(seed)
    R = mapping.reference_R if R is None else float(R)
    omega = mapping.reference_omega if omega is None else float(omega)
    p, blocks, _, dblocks = mapping.at(R, omega, True)
    q = unpack_harmonics(
        rng.normal(size=mapping.nr * (2 * mapping.H + 1) * mapping.s) * 1e-3,
        mapping.nr,
        mapping.H,
        mapping.s,
    )
    y = np.r_[pack_harmonics(q), omega, R]
    sponge = DoubleSponge(
        start=R - mapping.distance,
        width=mapping.width,
        strength=mapping.outer_strength,
        damp_mean=mapping.damp_mean,
        inner_end=mapping.inner_end,
        inner_width=mapping.inner_width,
        inner_strength=mapping.inner_strength,
    )
    original = GlobalRadial(
        p.radii,
        RadialConfig(ro=mapping.config.ro, beta=mapping.config.beta, n=mapping.n, harmonics=mapping.H, omega=omega, nonlinear=True),
        outlet_alpha=0j,
        outlet_sponge=sponge,
    )
    raw = pack_harmonics(linear_action(blocks, q, mapping.H) + convection_action(p, q))
    reference = original.evaluate(pack_harmonics(q), np.zeros_like(q[0]))
    derivative = pack_harmonics(linear_action(dblocks, q, mapping.H) + mapping.convection_R(p, q))
    fd = []
    for h in (0.01, 0.005):
        pp, bb, *_ = mapping.at(R + h, omega)
        pm, bm, *_ = mapping.at(R - h, omega)
        df = (
            pack_harmonics(linear_action(bb, q, mapping.H) + convection_action(pp, q))
            - pack_harmonics(linear_action(bm, q, mapping.H) + convection_action(pm, q))
        ) / (2.0 * h)
        fd.append(norm(df - derivative) / norm(derivative))
    qref = q[:, mapping.H + 1] / mass_norm(p, q[:, mapping.H + 1])
    metric = BranchMetric(mapping, reference_R=R)
    t = rng.normal(size=len(y))
    t /= np.sqrt(metric.dot(t, t))
    cs = MovingDomainCorrector(mapping, qref, y, "energy", np.sqrt(harmonic_energies(p, q)[1]), metric=metric)
    J, *_ = cs.jacobian(y)
    v = rng.normal(size=len(y))
    v[:-2] *= 1e-3
    h = 1e-5
    jrel = norm((cs.residual(y + h * v) - cs.residual(y - h * v)) / (2.0 * h) - J @ v) / norm(J @ v)
    cs2 = MovingDomainCorrector(mapping, qref, y, "arc", 0.0, metric=metric, tangent=t)
    J2, *_ = cs2.jacobian(y)
    j2rel = norm((cs2.residual(y + h * v) - cs2.residual(y - h * v)) / (2.0 * h) - J2 @ v) / norm(J2 @ v)
    result = dict(
        ro=mapping.config.ro,
        beta=mapping.config.beta,
        original_residual_relative=norm(raw - reference) / norm(reference),
        Rout_derivative_relative=fd,
        energy_bordered_jv_relative=jrel,
        arclength_bordered_jv_relative=j2rel,
        metric_tangent_norm=metric.dot(t, t),
        derivative_scaling_D=float(abs((p.D - original.D).data).max()),
        physical_measure=float(radial_weights(p.radii).sum()),
        expected_measure=R - mapping.Rin,
    )
    result["passed"] = bool(
        result["original_residual_relative"] < 1e-11 and max(fd) < 1e-6 and max(jrel, j2rel) < 1e-7
    )
    if out is not None:
        atomic_write_json(Path(out) / "mapping_checks.json", result)
    if not result["passed"]:
        raise RuntimeError(result)
    return result


def run_request_worker(path, *, mapping_cls=MovingDomainMapping, metric_cls=BranchMetric, memory_limit_bytes=200_000_000_000):
    """Execute one isolated moving-domain corrector request JSON."""
    request = json.loads(Path(path).read_text())
    if memory_limit_bytes is not None:
        resource.setrlimit(resource.RLIMIT_AS, (memory_limit_bytes, memory_limit_bytes))
    mapping = mapping_cls(**request["mapping"])
    with np.load(request["input"]) as data:
        y, qref = data["y"].copy(), data["qref"].copy()
        tangent = data["tangent"].copy() if data["tangent"].size else None
    p, blocks, *_ = mapping.at(y[-1], y[-2])
    q = unpack_harmonics(y[:-2], mapping.nr, mapping.H, mapping.s)
    if request.get("rescale_energy"):
        scale = request["target"] / np.sqrt(harmonic_energies(p, q)[1])
        for j in range(mapping.H + 1):
            q[:, mapping.H + j] *= scale ** (2 if j == 0 else j)
            if j:
                q[:, mapping.H - j] = q[:, mapping.H + j].conj()
    if request.get("weak_predictor"):
        quadratic = convection_action(p, q)
        for j in (0, 2):
            rhs = -quadratic[:, mapping.H + j].ravel()
            factor = splu(blocks[j])
            q[:, mapping.H + j] = factor.solve(rhs.real if j == 0 else rhs).reshape(mapping.nr, mapping.s)
            if j:
                q[:, mapping.H - j] = q[:, mapping.H + j].conj()
        if mapping.H >= 3:
            rhs = -convection_action(p, q)[:, mapping.H + 3].ravel()
            q[:, mapping.H + 3] = splu(blocks[3]).solve(rhs).reshape(mapping.nr, mapping.s)
            q[:, mapping.H - 3] = q[:, mapping.H + 3].conj()
    y[:-2] = pack_harmonics(q)
    metric = metric_cls(mapping) if request["mode"] == "arc" else None
    y, result = correct_moving_domain(
        mapping, qref, y, request["mode"], request["target"], request["output"], request["budget"], metric, tangent
    )
    result.update(
        ro=mapping.config.ro,
        beta=mapping.config.beta,
        request_sha256=request["request_sha256"],
        peak_RSS_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        AS_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
        numerical_threads=1,
    )
    atomic_write_json(Path(request["output"]) / "summary.json", result)
    return y, result
