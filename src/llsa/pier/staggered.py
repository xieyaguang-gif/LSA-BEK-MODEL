"""Staggered P_N - P_{N-2} Chebyshev-Lobatto/Gauss collocation for Pier (2003).

Velocities (u, v, w) live on the N+1 Gauss-Lobatto nodes (mapped to [0, inf]),
while pressure p lives on the N-1 interior Chebyshev-Gauss nodes (degree N-2).
Continuity is collocated on the N-1 Gauss pressure nodes, eliminating all
spurious equal-order pressure modes and artificial wall pressure/continuity
boundary rows for every nonzero Fourier harmonic.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import linalg, sparse
from scipy.interpolate import BarycentricInterpolator

from ..secondary.discretization import PierGrid, inertial_base, pier_grid, rotation_rates
from ..secondary.primary import pack, unpack


@dataclass(frozen=True)
class StaggeredGrid:
    """Staggered velocity (GL, N+1) and pressure (Gauss, N-1) semi-infinite grids."""
    velocity: PierGrid
    eta: np.ndarray
    z_p: np.ndarray
    I_v2p: np.ndarray
    D_v2p: np.ndarray
    I_p2v: np.ndarray
    D_p2v: np.ndarray

    @property
    def m(self) -> int:
        return self.velocity.size

    @property
    def mp(self) -> int:
        return len(self.eta)


def _map_coordinate(x, a, b, c):
    t = b * x + (1.0 - b) * (x**3 + c * (1.0 - x * x))
    tp = b + (1.0 - b) * (3.0 * x * x - 2.0 * c * x)
    xp = (1.0 - t) ** 2 / (2.0 * a * tp)
    return t, tp, xp


@lru_cache(maxsize=16)
def staggered_grid(n=40, a=2.0, b=0.6, c=0.5) -> StaggeredGrid:
    """Build exact barycentric transfer and differentiation matrices for P_N - P_{N-2}."""
    vgrid = pier_grid(n, a, b, c)
    n = vgrid.size - 1
    m = n + 1
    mp = n - 1
    # Interior Chebyshev-Gauss nodes of degree N-1 (strictly in (-1, 1)).
    eta = -np.cos(np.pi * (2 * np.arange(mp) + 1) / (2 * mp))
    tp_val, _, xp_p = _map_coordinate(eta, a, b, c)
    z_p = a * (1.0 + tp_val) / (1.0 - tp_val)

    # Exact GL -> Gauss interpolation and physical z-derivative.
    v_interp = BarycentricInterpolator(vgrid.xi, np.eye(m), axis=0)
    I_v2p = v_interp(eta)
    D_v2p = xp_p[:, None] * v_interp.derivative(eta)

    # Exact Gauss -> GL interpolation and physical z-derivative.
    p_interp = BarycentricInterpolator(eta, np.eye(mp), axis=0)
    I_p2v = p_interp(vgrid.xi)
    _, _, xp_v = _map_coordinate(vgrid.xi, a, b, c)
    xp_v = xp_v.copy()
    xp_v[-1] = 0.0  # Exact limit at z = infinity (t = 1).
    D_p2v = xp_v[:, None] * p_interp.derivative(vgrid.xi)

    for arr in (eta, z_p, I_v2p, D_v2p, I_p2v, D_p2v):
        arr.setflags(write=False)
    return StaggeredGrid(vgrid, eta, z_p, I_v2p, D_v2p, I_p2v, D_p2v)


class StaggeredPierOperators:
    """Frozen-radius cylindrical operators in P_N - P_{N-2} staggered collocation.

    Per-harmonic state ordering: [u(GL), v(GL), w(GL), p(Gauss)], total length 3*m + mp.
    Mean closures:
      - 'cylindrical': pure P_N-P_{N-2} mean with free w_0(inf) and p_0(inf)=0.
      - 'cylindrical_exact': w_0 satisfies continuity at all N points (Gauss + wall)
        with w_0(0)=0 and free w_0(inf); passive p_0 is zeroed during coupled solves
        and reconstructed post-hoc from z-momentum.
      - 'parallel': w_0=0 everywhere and passive p_0=0 (comparable to Pier Table 2).
    """

    def __init__(
        self,
        radius=510.0,
        beta=68.0,
        n=40,
        a=2.0,
        b=0.6,
        c=0.5,
        mean_mode="cylindrical",
        ro=-1.0,
    ):
        if not np.isfinite(radius) or radius <= 0 or not np.isfinite(beta):
            raise ValueError("Positive finite radius and real finite beta required")
        if mean_mode not in ("parallel", "cylindrical", "cylindrical_exact"):
            raise ValueError("mean_mode must be parallel, cylindrical, or cylindrical_exact")
        self.radius = float(radius)
        self.beta = float(beta)
        self.ro = float(ro)
        self.disk_rotation, self.external_rotation = rotation_rates(self.ro)
        self.re = abs(self.ro) * self.radius
        self.mean_mode = mean_mode
        self.sgrid = staggered_grid(n, a, b, c)
        self.grid = self.sgrid.velocity
        self.base = inertial_base(n, a, b, c, self.ro)
        self.m = m = self.sgrid.m
        self.mp = mp = self.sgrid.mp
        self.size = 3 * m + mp
        self.I = np.eye(m)
        self.velocity_bc_rows = np.array([v * m + j for v in range(3) for j in (0, m - 1)])
        self.M = np.diag(np.r_[np.ones(3 * m), np.zeros(mp)])
        self.M[self.velocity_bc_rows] = 0

    def linear(self, k, ell, mean_closure=True):
        """Assemble A such that A q = i*(omega/R)*M q with zero artificial pressure BCs."""
        R, m, mp = self.radius, self.m, self.mp
        D, D2 = self.grid.D, self.grid.D2
        I_v2p, D_v2p = self.sgrid.I_v2p, self.sgrid.D_v2p
        I_p2v, D_p2v = self.sgrid.I_p2v, self.sgrid.D_p2v
        U, V, W, dU, dV, dW = self.base

        scalar = np.diag(1j * k * U + 1j * ell * V / R + (k * k + ell * ell / R**2 - 1j * k / R) / R)
        scalar += W[:, None] * D / R - D2 / R

        A = np.zeros((self.size, self.size), complex)
        for v in range(3):
            correction = dW / R if v == 2 else U / R + 1 / R**3
            A[v * m : (v + 1) * m, v * m : (v + 1) * m] = scalar + np.diag(correction)
        A[:m, m : 2 * m] = np.diag(-2 * V / R + 2j * ell / R**3)
        A[m : 2 * m, :m] = np.diag(2 * V / R - 2j * ell / R**3)
        A[:m, 2 * m : 3 * m] = np.diag(dU)
        A[m : 2 * m, 2 * m : 3 * m] = np.diag(dV)

        # Pressure gradient evaluated at interior velocity GL nodes.
        A[1 : m - 1, 3 * m :] = 1j * k * I_p2v[1:-1]
        A[m + 1 : 2 * m - 1, 3 * m :] = (1j * ell / R) * I_p2v[1:-1]
        A[2 * m + 1 : 3 * m - 1, 3 * m :] = D_p2v[1:-1]

        # Continuity collocated on all N-1 Gauss pressure nodes.
        A[3 * m :, :m] = (1j * k + 1 / R) * I_v2p
        A[3 * m :, m : 2 * m] = (1j * ell / R) * I_v2p
        A[3 * m :, 2 * m : 3 * m] = D_v2p

        # Homogeneous Dirichlet velocity BCs at wall and infinity.
        A[self.velocity_bc_rows] = 0
        for row in self.velocity_bc_rows:
            A[row, row] = 1.0

        if mean_closure and k == 0 and ell == 0:
            if self.mean_mode == "parallel":
                # w_0 = 0 everywhere; passive p_0 = 0 (reconstructable post-hoc).
                A[2 * m : 3 * m] = 0
                A[2 * m : 3 * m, 2 * m : 3 * m] = self.I
                A[3 * m :] = 0
                A[3 * m :, 3 * m :] = np.eye(mp)
            elif self.mean_mode == "cylindrical":
                # Free w_0(inf); use row 3*m-1 to pin the unique pressure constant p_0(inf) = 0.
                A[3 * m - 1] = 0
                A[3 * m - 1, 3 * m :] = I_p2v[-1]
            else:
                # cylindrical_exact: w_0 determined by continuity at all N points
                # (wall + N-1 Gauss nodes) and w_0(0)=0; passive p_0 zeroed in solve.
                A[2 * m + 1 : 3 * m] = 0
                A[2 * m + 1 : 3 * m - 1, 3 * m :] = np.eye(mp)
                A[3 * m - 1, 2 * m : 3 * m] = D[0]
        return A

    def _zero_mean_passive_rows(self, arr, H):
        if self.mean_mode == "parallel":
            arr[H, 2 * self.m : 3 * self.m] = 0
        elif self.mean_mode == "cylindrical_exact":
            arr[H, 2 * self.m + 1 : 3 * self.m - 1] = 0

    def coupling(self, base_mode, base_number, alpha, k, ell):
        R, m, D = self.radius, self.m, self.grid.D
        u = np.asarray(base_mode)[: 3 * m].reshape(3, m)
        du = u @ D.T
        C = np.zeros((self.size, self.size), complex)
        adv = np.diag(1j * k * u[0] + 1j * ell / R * u[1]) + u[2, :, None] * D
        for v in range(3):
            row = slice(v * m, (v + 1) * m)
            C[row, row] += adv
            C[row, :m] += np.diag(1j * base_number * alpha * u[v])
            C[row, m : 2 * m] += np.diag(1j * base_number * self.beta / R * u[v])
            C[row, 2 * m : 3 * m] += np.diag(du[v])
        C[:m, m : 2 * m] -= np.diag(2 * u[1] / R)
        C[m : 2 * m, :m] += np.diag(u[1] / R)
        C[m : 2 * m, m : 2 * m] += np.diag(u[0] / R)
        C[self.velocity_bc_rows] = 0
        return C

    def nonlinear(self, modes, alpha):
        H = (len(modes) - 1) // 2
        m, R = self.m, self.radius
        vel = np.asarray(modes)[:, : 3 * m].reshape(2 * H + 1, 3, m)
        dvel = vel @ self.grid.D.T
        out = np.zeros((2 * H + 1, self.size), complex)
        out_v = out[:, : 3 * m].reshape(2 * H + 1, 3, m)
        for out_n in range(-H, H + 1):
            for j in range(-H, H + 1):
                k = out_n - j
                if abs(k) > H:
                    continue
                v, w = vel[j + H], vel[k + H]
                adv = 1j * k * (alpha * v[0] + self.beta / R * v[1])
                out_v[out_n + H] += adv[None, :] * w + v[2][None, :] * dvel[k + H]
                out_v[out_n + H, 0] -= v[1] * w[1] / R
                out_v[out_n + H, 1] += v[0] * w[1] / R
        out[:, self.velocity_bc_rows] = 0
        self._zero_mean_passive_rows(out, H)
        return out


@dataclass
class StaggeredPrimaryWave:
    operators: StaggeredPierOperators
    alpha: float
    omega: float
    modes: np.ndarray
    residual: float
    history: list

    @property
    def harmonics(self) -> int:
        return (len(self.modes) - 1) // 2

    def energies(self) -> np.ndarray:
        op = self.operators
        v = self.modes[self.harmonics + 1 :, : 3 * op.m].reshape(self.harmonics, 3, op.m)
        return op.radius**2 * np.einsum("hvi,ij,hvj->h", v.conj(), op.grid.mass, v).real

    def velocity_modes(self) -> np.ndarray:
        return self.modes[:, : 3 * self.operators.m].reshape(2 * self.harmonics + 1, 3, self.operators.m)

    def pressure_on_velocity_grid(self) -> np.ndarray:
        op = self.operators
        p_gauss = self.modes[:, 3 * op.m :]
        return p_gauss @ op.sgrid.I_p2v.T


class StaggeredWaveSolver:
    """Constrained Newton solver for P_N - P_{N-2} finite-amplitude primary waves."""

    def __init__(self, operators: StaggeredPierOperators, harmonics=3):
        if int(harmonics) != harmonics or harmonics < 1:
            raise ValueError("harmonics must be a positive integer")
        self.op = operators
        self.H = int(harmonics)
        self.dimension = (2 * self.H + 1) * self.op.size

    def residual(self, modes, alpha, omega):
        out = self.op.nonlinear(modes, alpha)
        for j in range(-self.H, self.H + 1):
            A = self.op.linear(j * alpha, j * self.op.beta) - 1j * j * omega / self.op.radius * self.op.M
            out[j + self.H] += A @ modes[j + self.H]
        return pack(out)

    def alpha_derivative(self, modes, alpha):
        op, H, m, R = self.op, self.H, self.op.m, self.op.radius
        vel = np.asarray(modes)[:, : 3 * m].reshape(2 * H + 1, 3, m)
        pres = np.asarray(modes)[:, 3 * m :]
        U = op.base[0]
        I_p2v, I_v2p = op.sgrid.I_p2v, op.sgrid.I_v2p
        out = np.zeros((2 * H + 1, op.size), complex)
        out_v = out[:, : 3 * m].reshape(2 * H + 1, 3, m)
        for out_n in range(-H, H + 1):
            for j in range(-H, H + 1):
                k = out_n - j
                if abs(k) > H or k == 0:
                    continue
                out_v[out_n + H] += (1j * k * vel[j + H, 0])[None, :] * vel[k + H]
            if out_n != 0:
                scalar = out_n * (1j * U + (2 * out_n * alpha - 1j / R) / R)
                out_v[out_n + H] += scalar[None, :] * vel[out_n + H]
                out_v[out_n + H, 0, 1:-1] += 1j * out_n * (I_p2v[1:-1] @ pres[out_n + H])
                out[out_n + H, 3 * m :] += 1j * out_n * (I_v2p @ vel[out_n + H, 0])
        out[:, op.velocity_bc_rows] = 0
        op._zero_mean_passive_rows(out, H)
        return pack(out)

    def jacobian(self, modes, alpha, omega):
        op, H, s = self.op, self.H, self.op.size
        J = np.zeros((self.dimension, self.dimension))
        for j in range(H + 1):
            row = slice(0, s) if j == 0 else slice((2 * j - 1) * s, (2 * j + 1) * s)
            for k in range(H + 1):
                blocks = []
                for kk in ([0] if k == 0 else [k, -k]):
                    base_n = j - kk
                    C = (
                        op.coupling(modes[base_n + H], base_n, alpha, kk * alpha, kk * op.beta)
                        if abs(base_n) <= H
                        else np.zeros((s, s), complex)
                    )
                    if j == 0:
                        if op.mean_mode == "parallel":
                            C[2 * op.m : 3 * op.m] = 0
                        elif op.mean_mode == "cylindrical_exact":
                            C[2 * op.m + 1 : 3 * op.m - 1] = 0
                    if j == kk:
                        C = C + op.linear(j * alpha, j * op.beta) - 1j * j * omega / op.radius * op.M
                    blocks.append(C)
                if k == 0:
                    J[row, :s] = blocks[0].real if j == 0 else np.vstack((blocks[0].real, blocks[0].imag))
                else:
                    real, imag = blocks[0] + blocks[1], 1j * (blocks[0] - blocks[1])
                    J[row, (2 * k - 1) * s : (2 * k + 1) * s] = (
                        np.hstack((real.real, imag.real))
                        if j == 0
                        else np.block([[real.real, imag.real], [real.imag, imag.imag]])
                    )
        return J

    def _constraints(self, modes, energy):
        op, s = self.op, self.op.size
        # Phase condition matching Pier: Im(p_1(z=0)) = 0 evaluated via exact P_{N-2} wall weights.
        w_wall = op.sgrid.I_p2v[0]
        phase = float((w_wall @ modes[self.H + 1, 3 * op.m :]).imag)
        phase_row = np.zeros(self.dimension)
        phase_row[2 * s + 3 * op.m : 3 * s] = w_wall
        if energy is None:
            return [phase], [phase_row]
        v = modes[self.H + 1, : 3 * op.m].reshape(3, op.m)
        amp = float(np.einsum("vi,ij,vj->", v.conj(), op.grid.mass, v).real - energy / op.radius**2)
        amp_row = np.zeros(self.dimension)
        grad = 2 * v @ op.grid.mass
        amp_row[s : s + 3 * op.m] = grad.real.ravel()
        amp_row[2 * s : 2 * s + 3 * op.m] = grad.imag.ravel()
        return [phase, amp], [phase_row, amp_row]

    def seed_from_equal_order(self, equal_wave) -> StaggeredPrimaryWave:
        """Project an equal-order PrimaryWave onto the staggered P_N - P_{N-2} grid."""
        op = self.op
        old_op = equal_wave.operators
        oldH = equal_wave.harmonics
        old_vals = equal_wave.modes.reshape(2 * oldH + 1, 4, old_op.m)
        if old_op.m != op.m:
            old_vals = BarycentricInterpolator(old_op.grid.xi, old_vals, axis=2)(op.grid.xi)
        modes = np.zeros((2 * self.H + 1, op.size), complex)
        common = min(oldH, self.H)
        for h in range(-common, common + 1):
            modes[self.H + h, : 3 * op.m] = old_vals[oldH + h, :3].ravel()
            modes[self.H + h, 3 * op.m :] = op.sgrid.I_v2p @ old_vals[oldH + h, 3]
        if op.mean_mode == "parallel":
            modes[self.H, 2 * op.m :] = 0
        elif op.mean_mode == "cylindrical_exact":
            modes[self.H, 3 * op.m :] = 0
        return StaggeredPrimaryWave(op, float(equal_wave.alpha), float(equal_wave.omega), modes, np.inf, [])

    def solve(self, seed, *, energy=None, frequency=None, wavenumber=None, tol=1e-10, max_iter=30):
        if sum(v is not None for v in (energy, frequency, wavenumber)) != 1:
            raise ValueError("Specify exactly one of energy, frequency, or wavenumber")
        if not isinstance(seed, StaggeredPrimaryWave):
            seed = self.seed_from_equal_order(seed)
        modes = np.zeros((2 * self.H + 1, self.op.size), complex)
        oldH = seed.harmonics
        common = min(oldH, self.H)
        if seed.operators.m == self.op.m:
            modes[self.H - common : self.H + common + 1] = seed.modes[oldH - common : oldH + common + 1]
        else:
            old_op = seed.operators
            vel = seed.modes[:, : 3 * old_op.m].reshape(2 * oldH + 1, 3, old_op.m)
            pres = seed.modes[:, 3 * old_op.m :]
            vel = BarycentricInterpolator(old_op.grid.xi, vel, axis=2)(self.op.grid.xi)
            pres = BarycentricInterpolator(old_op.sgrid.eta, pres, axis=1)(self.op.sgrid.eta)
            for h in range(-common, common + 1):
                modes[self.H + h, : 3 * self.op.m] = vel[oldH + h].ravel()
                modes[self.H + h, 3 * self.op.m :] = pres[oldH + h]

        x = (
            np.r_[pack(modes), seed.alpha, seed.omega]
            if energy is not None
            else np.r_[pack(modes), seed.alpha if frequency is not None else seed.omega]
        )
        history = []

        def evaluate(xx):
            q = unpack(xx[: self.dimension], self.H, self.op.size)
            alpha = xx[self.dimension] if wavenumber is None else wavenumber
            omega = xx[-1] if frequency is None else frequency
            F = self.residual(q, alpha, omega)
            cons, _ = self._constraints(q, energy)
            return np.r_[F, cons], q, alpha, omega

        for iteration in range(max_iter):
            F, modes, alpha, omega = evaluate(x)
            norm = float(np.linalg.norm(F, np.inf))
            history.append(dict(iteration=iteration, residual=norm, alpha=float(alpha), omega=float(omega)))
            if norm < tol:
                wave = StaggeredPrimaryWave(self.op, float(alpha), float(omega), modes, norm, history)
                if wave.energies().sum() < 1e-6:
                    raise RuntimeError("Staggered Newton converged to trivial laminar branch")
                return wave
            Jq = self.jacobian(modes, alpha, omega)
            Ja = self.alpha_derivative(modes, alpha)
            Jw = pack(
                np.array(
                    [-1j * j / self.op.radius * self.op.M @ modes[j + self.H] for j in range(-self.H, self.H + 1)]
                )
            )
            columns = [Jq, (Jw if wavenumber is not None else Ja)[:, None]]
            if energy is not None:
                columns.append(Jw[:, None])
            upper = np.hstack(columns)
            _, cons_jac = self._constraints(modes, energy)
            lower = np.pad(np.asarray(cons_jac), ((0, 0), (0, len(x) - self.dimension)))
            J = np.vstack((upper, lower))
            step = linalg.solve(J, -F, check_finite=False)
            scale = 1.0
            while scale >= 1 / 128:
                trial = x + scale * step
                ftrial, *_ = evaluate(trial)
                if np.linalg.norm(ftrial, np.inf) < norm:
                    x = trial
                    break
                scale *= 0.5
            else:
                raise RuntimeError(f"Staggered wave Newton line search failed at residual {norm:.3e}")
        raise RuntimeError(f"Staggered wave Newton did not converge after {max_iter} iterations")


class StaggeredFloquetProblem:
    """Sparse P_N - P_{N-2} Fourier-Floquet pencil compatible with secondary_spectrum/saddle."""

    def __init__(self, wave: StaggeredPrimaryWave, beta_hat=20.0, harmonics=3):
        if int(harmonics) != harmonics or harmonics < 1 or not np.isfinite(beta_hat):
            raise ValueError("Require secondary harmonics>=1 and finite beta_hat")
        if not np.isfinite(wave.residual) or wave.residual > 1e-7:
            raise ValueError("A converged staggered primary wave is required")
        self.wave = wave
        self.beta_hat = float(beta_hat)
        self.K = int(harmonics)
        self.radius = wave.operators.radius
        self.wall_condition = "staggered_PN_PNm2"
        nblocks = 2 * self.K + 1
        op, H, m = wave.operators, wave.harmonics, wave.operators.m
        self.B = sparse.block_diag([1j * op.M] * nblocks, format="csc")
        self.A0 = self._matrix(0)

        U = op.base[0]
        I_p2v, I_v2p = op.sgrid.I_p2v, op.sgrid.I_v2p
        rows = []
        for j in range(-self.K, self.K + 1):
            row = []
            for k in range(-self.K, self.K + 1):
                l = j - k
                if abs(l) > H and j != k:
                    row.append(None)
                    continue
                C = np.zeros((op.size, op.size), complex)
                if abs(l) <= H:
                    ur = wave.modes[l + H, :m]
                    for v in range(3):
                        C[v * m : (v + 1) * m, v * m : (v + 1) * m] = np.diag(1j * ur)
                if j == k:
                    scalar = np.diag(1j * U + (2 * k * wave.alpha - 1j / op.radius) / op.radius)
                    for v in range(3):
                        C[v * m : (v + 1) * m, v * m : (v + 1) * m] += scalar
                    C[1 : m - 1, 3 * m :] = 1j * I_p2v[1:-1]
                    C[3 * m :, :m] = 1j * I_v2p
                C[op.velocity_bc_rows] = 0
                row.append(sparse.csc_matrix(C))
            rows.append(row)
        self.A1 = sparse.bmat(rows, format="csc")
        self.A2 = sparse.block_diag([op.M / op.radius] * nblocks, format="csc")

    def _matrix(self, alpha_hat):
        wave, K = self.wave, self.K
        op, H = wave.operators, wave.harmonics
        blocks = []
        for j in range(-K, K + 1):
            row = []
            for k in range(-K, K + 1):
                l = j - k
                if abs(l) > H and j != k:
                    row.append(None)
                    continue
                kr, kt = alpha_hat + k * wave.alpha, self.beta_hat + k * op.beta
                C = (
                    op.coupling(wave.modes[l + H], l, wave.alpha, kr, kt)
                    if abs(l) <= H
                    else np.zeros((op.size, op.size), complex)
                )
                if j == k:
                    C += op.linear(kr, kt, mean_closure=False) - 1j * k * wave.omega / op.radius * op.M
                row.append(sparse.csc_matrix(C))
            blocks.append(row)
        return sparse.bmat(blocks, format="csc")

    def matrix(self, alpha_hat):
        if not np.isfinite(alpha_hat):
            raise ValueError("alpha_hat must be finite")
        return (self.A0 + alpha_hat * self.A1 + alpha_hat**2 * self.A2).tocsc()


def staggered_primary_defects(wave: StaggeredPrimaryWave) -> dict:
    """Audit continuity (Gauss, GL, wall, off-node), wall momentum, and far-field entrainment."""
    op, H, R = wave.operators, wave.harmonics, wave.operators.radius
    m = op.m
    ns = np.arange(-H, H + 1)
    vel = wave.velocity_modes() * R
    pres_g = wave.modes[:, 3 * m :] * R**2
    div_gl = (1j * ns[:, None] * wave.alpha + 1.0 / R) * vel[:, 0] + (1j * ns[:, None] * op.beta / R) * vel[:, 1] + vel[:, 2] @ op.grid.D.T
    div_gauss = (1j * ns[:, None] * wave.alpha + 1.0 / R) * (vel[:, 0] @ op.sgrid.I_v2p.T) + (1j * ns[:, None] * op.beta / R) * (vel[:, 1] @ op.sgrid.I_v2p.T) + (vel[:, 2] @ op.sgrid.D_v2p.T)

    # Off-node continuity midway between GL nodes.
    xi_mid = 0.5 * (op.grid.xi[:-1] + op.grid.xi[1:])
    interp = BarycentricInterpolator(op.grid.xi, vel, axis=2)
    off = interp(xi_mid)
    _, _, xp_mid = _map_coordinate(xi_mid, op.grid.a, op.grid.b, op.grid.c)
    dw_mid = interp.derivative(xi_mid)[:, 2] * xp_mid
    div_off = (1j * ns[:, None] * wave.alpha + 1.0 / R) * off[:, 0] + (1j * ns[:, None] * op.beta / R) * off[:, 1] + dw_mid

    # Wall pressure-momentum compatibility: Dp(0) - D^2 w(0) = 0 (unimposed in P_N - P_{N-2}!).
    dp_wall = pres_g @ op.sgrid.D_p2v[0]
    d2w_wall = vel[:, 2] @ op.grid.D2[0]
    nonzero = ns != 0
    peak = max(float(np.max(abs(vel))), 1e-30)

    # Exact integral entrainment check: w_0(inf) should equal -(1/R) * int_0^inf u_0 dz.
    # Use the positive quadrature measure on GL nodes (u_0 vanishes at z=inf).
    int_u0 = float(np.sum(op.grid.mass @ vel[H, 0].real))
    expected_w0_inf = -int_u0 / R

    return dict(
        discretization="staggered_PN_PNm2",
        mean_mode=op.mean_mode,
        n=m - 1,
        H=H,
        alpha=wave.alpha,
        omega=wave.omega,
        energies=wave.energies().tolist(),
        nonzero_gauss_continuity=float(np.max(abs(div_gauss[nonzero]))),
        nonzero_gl_interior_continuity=float(np.max(abs(div_gl[nonzero, 1:-1]))),
        nonzero_wall_continuity=float(np.max(abs(div_gl[nonzero, 0]))),
        nonzero_wall_continuity_over_peak=float(np.max(abs(div_gl[nonzero, 0])) / peak),
        nonzero_off_node_continuity=float(np.max(abs(div_off[nonzero]))),
        nonzero_wall_pressure_momentum=float(np.max(abs(dp_wall[nonzero] - d2w_wall[nonzero]))),
        mean_gauss_continuity=float(np.max(abs(div_gauss[H]))),
        mean_gl_interior_continuity=float(np.max(abs(div_gl[H, 1:-1]))),
        mean_wall_continuity=float(abs(div_gl[H, 0])),
        mean_off_node_continuity=float(np.max(abs(div_off[H]))),
        mean_w0_infinity=float(vel[H, 2, -1].real),
        expected_w0_infinity_from_integral=expected_w0_inf,
        w0_infinity_integral_defect=float(abs(vel[H, 2, -1].real - expected_w0_inf)),
    )


def staggered_secondary_defects(problem: StaggeredFloquetProblem, alpha_hat, vector) -> dict:
    """Audit secondary eigenfunction wall/interior/off-node continuity and wall momentum."""
    op, K = problem.wave.operators, problem.K
    m, R = op.m, op.radius
    raw = np.asarray(vector).reshape(2 * K + 1, op.size)
    vel = raw[:, : 3 * m].reshape(2 * K + 1, 3, m).copy()
    pres = raw[:, 3 * m :].copy()
    scale = float(np.max(abs(vel)))
    vel /= scale
    pres /= scale
    ns = np.arange(-K, K + 1)
    kr = alpha_hat + ns * problem.wave.alpha
    kt = problem.beta_hat + ns * op.beta
    div_gl = (1j * kr[:, None] + 1.0 / R) * vel[:, 0] + (1j * kt[:, None] / R) * vel[:, 1] + vel[:, 2] @ op.grid.D.T
    div_gauss = (1j * kr[:, None] + 1.0 / R) * (vel[:, 0] @ op.sgrid.I_v2p.T) + (1j * kt[:, None] / R) * (vel[:, 1] @ op.sgrid.I_v2p.T) + (vel[:, 2] @ op.sgrid.D_v2p.T)
    xi_mid = 0.5 * (op.grid.xi[:-1] + op.grid.xi[1:])
    interp = BarycentricInterpolator(op.grid.xi, vel, axis=2)
    off = interp(xi_mid)
    _, _, xp_mid = _map_coordinate(xi_mid, op.grid.a, op.grid.b, op.grid.c)
    dw_mid = interp.derivative(xi_mid)[:, 2] * xp_mid
    div_off = (1j * kr[:, None] + 1.0 / R) * off[:, 0] + (1j * kt[:, None] / R) * off[:, 1] + dw_mid
    dp_wall = pres @ op.sgrid.D_p2v[0]
    d2w_wall = vel[:, 2] @ op.grid.D2[0] / R
    return dict(
        wall_velocity=float(np.max(abs(vel[:, :, 0]))),
        gauss_continuity=float(np.max(abs(div_gauss))),
        gl_interior_continuity=float(np.max(abs(div_gl[:, 1:-1]))),
        wall_continuity=float(np.max(abs(div_gl[:, 0]))),
        off_node_continuity=float(np.max(abs(div_off))),
        wall_pressure_momentum=float(np.max(abs(dp_wall - d2w_wall))),
    )
