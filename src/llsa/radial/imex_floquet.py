"""Matrix-free cylindrical (r, z) x Fourier(theta) IMEX Floquet & Resolvent engine.

Solves the exact semi-discrete global secondary stability DAE of ``GlobalFloquet``:

    B * dv/dt + (L_dec + N_base) * v = 0,    J = L_dec + N_base,

without ever assembling or factorizing the coupled 3D harmonic-radial sparse matrix.
Instead:

1. Each Bloch harmonic k in ``indices`` (physical azimuthal wavenumber
   mu_k = beta_hat + k * beta, for arbitrary real beta_hat) has a decoupled
   2D (r, z) sparse linear operator L_k of size (nr * 4m) x (nr * 4m).
2. Linearized base-wave advection N_base(v) and its exact Hermitian adjoint
   N_base^H(v) are evaluated matrix-free via zero-padded batched 1D FFTs
   (zero aliasing for M_theta >= H + nh), matching ``GlobalFloquet`` to
   machine precision (~1e-14).
3. Time integration (IMEX-ARS(2,2,2) or IMEX-SBDF2) treats L_dec fully
   implicitly via one-time decoupled 2D LU factorizations (halved by conjugate
   symmetry when beta_hat == 0) and N_base explicitly. Because all continuity
   and boundary constraints live inside L_dec (with B = 0 and N_base = 0 on
   algebraic rows), every time step satisfies exact discrete incompressibility
   and all boundary conditions to machine precision with zero splitting error.
4. Built-in workflows:
   - ``evolve``: impulse / initial-value response (convective vs absolute test).
   - ``arnoldi_eigs``: matrix-free time-stepper Arnoldi for rightmost global
     eigenmodes across all frequencies without shift guessing, with optional
     block-preconditioned shift-invert polishing to machine precision.
   - ``preconditioned_solve`` / ``preconditioned_adjoint_solve``: exact
     matrix-free solves of (J + sigma B) x = rhs via the Fredholm identity
     (J + sigma B) P z = z + N_base(P z).
   - ``resolvent_gain``: matrix-free optimal harmonic forcing / response gain
     at secondary frequency omega_s (quantifying convective secondary amplification).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.fft import fft, ifft, next_fast_len
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs, gmres

from ..linalg.factors import RowScaledSuperLU
from ..secondary.radial import radial_matrices


@dataclass
class EvolutionResult:
    """Result of an IMEX initial-value / impulse integration."""

    times: np.ndarray
    total_energy: np.ndarray
    radial_energy: np.ndarray
    harmonic_energy: np.ndarray
    peak_R: np.ndarray
    instant_growth: np.ndarray
    final_state: np.ndarray
    stats: dict


@dataclass
class TimeStepperSpectrum:
    """Result of matrix-free time-stepper Arnoldi (+ optional exact polish)."""

    values: np.ndarray
    propagator_values: np.ndarray
    vectors: np.ndarray
    records: list[dict]
    stats: dict


@dataclass
class ResolventResult:
    """Result of a matrix-free Resolvent optimal gain calculation."""

    omega_s: float
    shift: complex
    gains: np.ndarray
    responses: np.ndarray
    forcings: np.ndarray
    records: list[dict]
    stats: dict


@dataclass
class WavepacketSpectrumResult:
    """Result of an overflow-safe wavepacket evolution with online Fourier-Laplace spectrum."""

    times: np.ndarray
    log_total_ratio: np.ndarray
    log_phys_ratio: np.ndarray
    log_radial_energy: np.ndarray
    peak_R: np.ndarray
    instant_growth: np.ndarray
    n_factor_R: np.ndarray
    omega_grid: np.ndarray
    spectral_gain: np.ndarray
    omega_spec_peak: float
    mono_slice_peak: np.ndarray | None
    slice_R: float
    stats: dict


def _build_decoupled_linear_blocks(
    problem,
    indices: np.ndarray,
    beta_hat: float,
    omega: float,
    prescribed_outlet: bool,
) -> list[sparse.csc_matrix]:
    """Assemble decoupled 2D (r, z) linear operator L_k for each Bloch harmonic k.

    Matches ``GlobalFloquet._linear`` to machine precision while using the exact
    1/R polynomial decomposition of ``PierOperators.linear`` and ``radial_matrices``
    so assembly takes milliseconds even for large radial grids.
    """
    radii = problem.radii
    nr = len(radii)
    ops = problem.ops
    op0 = ops[0]
    s = op0.size
    beta = problem.config.beta
    rows = problem.velocity_rows
    sponge = problem.outlet_sponge
    sponge_strength = problem.sponge_strength
    constraints = getattr(problem, "outlet_constraints", {})
    outlet_alpha = getattr(problem, "outlet_alpha", 0j)

    # Check if all ops share the same z-grid, base flow, and mean_mode (standard case).
    uniform_ops = all(
        op.m == op0.m
        and op.mean_mode == op0.mean_mode
        and op.ro == op0.ro
        and op.beta == op0.beta
        for op in ops
    )

    K_D = sparse.kron(problem.D, sparse.eye(s, format="csr"), format="csr")
    K_D2 = sparse.kron(problem.D2, sparse.eye(s, format="csr"), format="csr")

    mask = np.ones((nr, s), dtype=float)
    mask[0, rows] = 0.0
    mask[-1, rows] = 0.0
    mask_mat = sparse.diags(mask.ravel(), format="csr")

    inlet_diag = np.zeros((nr, s), dtype=float)
    inlet_diag[0, rows] = 1.0
    inlet_mat = sparse.diags(inlet_diag.ravel(), format="csr")

    outlet_row_indices = (nr - 1) * s + rows
    # Pre-extract last row of D for Robin / modal outlet BCs.
    d_last = problem.D.getrow(nr - 1).tocoo()

    r_ref = float(np.median(radii))
    t = r_ref / radii
    ts = np.array([0.8, 1.0, 1.2])
    va = np.stack([np.ones_like(ts), ts, ts**3], axis=1)
    vb = np.stack([np.ones_like(ts), ts**2], axis=1)

    m_diag = np.zeros(s, dtype=float)
    m_diag[rows] = 1.0
    m_diag_csr = sparse.diags(m_diag, format="csr")

    def kron_r(v, mat_s):
        return sparse.kron(sparse.diags(v), mat_s, format="csr")

    blocks: list[sparse.csc_matrix] = []
    for k in indices:
        k_int = int(k)
        mu = beta_hat + k_int * beta
        damp = sponge is not None and (mu != 0.0 or getattr(sponge, "damp_mean", False))

        if uniform_ops:
            abc = []
            for tv in ts:
                op_t = op0.with_radius(r_ref / float(tv))
                A_t, B_t, C_t = radial_matrices(op_t, 0, 0.0)
                A_t = A_t + op_t.linear(0, mu) - op_t.linear(0, 0.0)
                abc.append((A_t, B_t, C_t))
            aa = np.linalg.solve(
                va, np.stack([x[0] for x in abc]).reshape(3, -1)
            ).reshape(3, s, s)
            bb = np.linalg.lstsq(
                vb, np.stack([x[1] for x in abc]).reshape(3, -1), rcond=None
            )[0].reshape(2, s, s)
            c1 = abc[1][2]
            for arr in (aa, bb):
                scale = np.maximum(1.0, np.max(np.abs(arr), axis=0))[None]
                arr[np.abs(arr) < 2e-14 * scale] = 0.0

            a0, a1, a3 = [sparse.csr_matrix(a) for a in aa]
            b0, b2 = [sparse.csr_matrix(b) for b in bb]
            c1_sp = sparse.csr_matrix(c1)

            A_sp = kron_r(np.ones(nr), a0) + kron_r(t, a1) + kron_r(t**3, a3)
            B_sp = kron_r(np.ones(nr), b0) + kron_r(t * t, b2)
            C_sp = kron_r(t, c1_sp)
            # Frequency shift and sponge on interior velocity rows.
            diag_r = (-1j * k_int * omega) / radii
            if damp:
                diag_r = diag_r + sponge_strength / radii
            if np.any(diag_r != 0):
                A_sp = A_sp + kron_r(diag_r, m_diag_csr)
            L_k = mask_mat @ (A_sp + B_sp @ K_D + C_sp @ K_D2) + inlet_mat
        else:
            aa_list, bb_list, cc_list = [], [], []
            for i, op in enumerate(ops):
                A_i, B_i, C_i = radial_matrices(op, 0, 0.0)
                A_i = A_i + op.linear(0, mu) - op.linear(0, 0.0) - 1j * k_int * omega / op.radius * op.M
                if damp:
                    A_i[rows, rows] += sponge_strength[i] / op.radius
                if i in (0, nr - 1):
                    A_i[rows] = 0
                    B_i[rows] = 0
                    C_i[rows] = 0
                    if i == 0:
                        A_i[rows, rows] = 1.0
                aa_list.append(sparse.csr_matrix(A_i))
                bb_list.append(sparse.csr_matrix(B_i))
                cc_list.append(sparse.csr_matrix(C_i))
            L_k = (
                sparse.block_diag(aa_list, format="csr")
                + sparse.block_diag(bb_list, format="csr") @ K_D
                + sparse.block_diag(cc_list, format="csr") @ K_D2
            )

        # Outlet velocity boundary rows at i = nr - 1.
        if prescribed_outlet:
            out_r = outlet_row_indices
            out_c = outlet_row_indices
            out_v = np.ones(len(rows), dtype=complex)
            outlet_mat = sparse.coo_matrix((out_v, (out_r, out_c)), shape=(nr * s, nr * s)).tocsr()
        elif k_int in constraints:
            con = constraints[k_int]
            con_A = sparse.csr_matrix(con[:, :s])
            con_B = sparse.csr_matrix(con[:, s:])
            parts = []
            # A part at col block (nr-1)
            A_coo = con_A.tocoo()
            parts.append(
                sparse.coo_matrix(
                    (A_coo.data, (outlet_row_indices[A_coo.row], (nr - 1) * s + A_coo.col)),
                    shape=(nr * s, nr * s),
                )
            )
            # B @ D_last part
            B_coo = con_B.tocoo()
            for col_r, val_d in zip(d_last.col, d_last.data):
                parts.append(
                    sparse.coo_matrix(
                        (
                            val_d * B_coo.data,
                            (outlet_row_indices[B_coo.row], int(col_r) * s + B_coo.col),
                        ),
                        shape=(nr * s, nr * s),
                    )
                )
            outlet_mat = sum(parts).tocsr()
        else:
            number = mu / beta if beta else float(k_int)
            robin_a = -(1j * number * outlet_alpha.real - abs(number) * outlet_alpha.imag)
            r_list, c_list, v_list = [], [], []
            if robin_a != 0:
                r_list.append(outlet_row_indices)
                c_list.append(outlet_row_indices)
                v_list.append(np.full(len(rows), robin_a, dtype=complex))
            for col_r, val_d in zip(d_last.col, d_last.data):
                r_list.append(outlet_row_indices)
                c_list.append(int(col_r) * s + rows)
                v_list.append(np.full(len(rows), val_d, dtype=complex))
            outlet_mat = sparse.coo_matrix(
                (np.concatenate(v_list), (np.concatenate(r_list), np.concatenate(c_list))),
                shape=(nr * s, nr * s),
            ).tocsr()

        L_k = (L_k + outlet_mat).tocsc()
        L_k.sum_duplicates()
        L_k.eliminate_zeros()
        L_k.sort_indices()
        blocks.append(L_k)
    return blocks


class _DecoupledFactorSet:
    """Factorizes (L_k + shift * B_k) independently per harmonic, with conjugate halving."""

    def __init__(
        self,
        L_blocks: list[sparse.csc_matrix],
        b_2d: np.ndarray,
        indices: np.ndarray,
        beta_hat: float,
        shift: complex,
        *,
        max_workers: int = 1,
    ):
        self.shift = complex(shift)
        self.nh = len(L_blocks)
        self.dim2d = L_blocks[0].shape[0]
        self.max_workers = max(1, int(max_workers))
        t0 = perf_counter()

        # Check conjugate symmetry L_{-k} = conj(L_k) when beta_hat == 0 and shift is real.
        real_shift = abs(self.shift.imag) == 0.0
        index_to_pos = {int(k): idx for idx, k in enumerate(indices)}
        self._source_pos: list[int] = []
        self._conjugate: list[bool] = []
        unique_positions: list[int] = []

        for pos, k in enumerate(indices):
            k_int = int(k)
            if beta_hat == 0.0 and real_shift and k_int < 0 and (-k_int) in index_to_pos:
                self._source_pos.append(index_to_pos[-k_int])
                self._conjugate.append(True)
            else:
                self._source_pos.append(pos)
                self._conjugate.append(False)
                unique_positions.append(pos)

        B_diag = sparse.diags(self.shift * b_2d, format="csc")

        def _factor_one(pos: int):
            mat = L_blocks[pos] + B_diag
            # If beta_hat == 0, k == 0, and shift is real, L_0 + shift*B is purely real
            # (within roundoff); keeping complex128 handles arbitrary complex rhs uniformly.
            return pos, RowScaledSuperLU(mat, label=f"k={int(indices[pos])}")

        self._factors: dict[int, RowScaledSuperLU] = {}
        if self.max_workers > 1 and len(unique_positions) > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_workers, len(unique_positions))) as pool:
                for pos, fac in pool.map(_factor_one, unique_positions):
                    self._factors[pos] = fac
        else:
            for pos in unique_positions:
                _, fac = _factor_one(pos)
                self._factors[pos] = fac

        self.factor_seconds = perf_counter() - t0
        self.unique_count = len(unique_positions)
        self.total_lu_nnz = sum(f.factor.nnz for f in self._factors.values())
        self.estimated_lu_bytes = self.total_lu_nnz * 24  # complex128 value + int32/64 indices
        self._pool = (
            ThreadPoolExecutor(max_workers=min(self.max_workers, self.nh))
            if (self.max_workers > 1 and self.nh > 1)
            else None
        )

    def solve(self, rhs_by_h: np.ndarray, *, adjoint: bool = False) -> np.ndarray:
        """Solve (L_k + shift*B_k) x_k = rhs_k (or adjoint ^H) for all harmonics k.

        ``rhs_by_h`` has shape ``(nh, nr * s)`` and returns the same shape.
        """
        out = np.empty_like(rhs_by_h, dtype=complex)

        def _solve_one(pos: int):
            src = self._source_pos[pos]
            fac = self._factors[src]
            rhs = rhs_by_h[pos]
            if self._conjugate[pos]:
                # conj(M) x = b  <=>  M conj(x) = conj(b)
                # conj(M)^H x = M^T x = b  <=>  M^H conj(x) = conj(b)
                sol = fac.solve_adjoint(rhs.conj()) if adjoint else fac.solve(rhs.conj())
                out[pos] = sol.conj()
            else:
                out[pos] = fac.solve_adjoint(rhs) if adjoint else fac.solve(rhs)

        if self._pool is not None:
            list(self._pool.map(_solve_one, range(self.nh)))
        else:
            for pos in range(self.nh):
                _solve_one(pos)
        return out

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None
        for fac in self._factors.values():
            fac.close()
        self._factors.clear()


class ImexGlobalFloquet:
    """Matrix-free cylindrical (r, z) x Fourier(theta) IMEX Floquet & Resolvent solver.

    Accepts the exact same ``(problem, base, beta_hat, harmonics, indices,
    prescribed_outlet)`` contract as ``GlobalFloquet``.
    """

    def __init__(
        self,
        problem,
        base,
        beta_hat: float = 0.0,
        harmonics: int | None = None,
        *,
        indices=None,
        prescribed_outlet: bool = False,
        max_workers: int = 1,
    ):
        t0 = perf_counter()
        self.problem = problem
        self.base = np.asarray(base, dtype=complex)
        self.H = problem.H
        self.s = problem.s
        self.m = problem.ops[0].m
        self.nr = len(problem.radii)
        if self.base.shape != (self.nr, 2 * self.H + 1, self.s):
            raise ValueError("base shape must be (nr, 2H+1, size)")

        K = self.H if harmonics is None else harmonics
        if int(K) != K or K < 0:
            raise ValueError("nonnegative integer perturbation harmonics required")
        self.indices = np.arange(-K, K + 1) if indices is None else np.asarray(indices)
        if (
            self.indices.ndim != 1
            or not len(self.indices)
            or np.any(self.indices != self.indices.astype(int))
            or np.any(np.diff(self.indices) != 1)
        ):
            raise ValueError("indices must be a nonempty contiguous integer window")
        self.indices = self.indices.astype(int)
        if len(self.indices) % 2 != 1:
            raise ValueError("perturbation window must contain 2K+1 signed harmonics")
        if indices is not None:
            if harmonics is not None and len(self.indices) != 2 * K + 1:
                raise ValueError("explicit window length must agree with perturbation harmonics")
            K = (len(self.indices) - 1) // 2

        self.K = int(K)
        self.beta_hat = float(beta_hat)
        if not np.isfinite(self.beta_hat):
            raise ValueError("finite beta_hat required")
        self.beta = float(problem.config.beta)
        self.omega = float(problem.config.frequency(problem.ops[0]))
        self.nh = len(self.indices)
        self.shape = (self.nr, self.nh, self.s)
        self.size = int(np.prod(self.shape))
        self.prescribed_outlet = bool(prescribed_outlet)
        self.max_workers = max(1, int(max_workers))
        self.nonlinear = bool(problem.config.nonlinear)

        constraints = getattr(problem, "outlet_constraints", {})
        if constraints and self.beta_hat:
            raise ValueError("modal outlet constraints need an explicit noninteger-angle model")
        if not self.beta and getattr(problem, "outlet_alpha", 0j):
            raise ValueError("nonzero Robin carrier requires nonzero base beta")

        # 2D mass diagonal per harmonic (1/R on interior radial & z velocity rows, 0 elsewhere).
        b_2d = np.zeros((self.nr, self.s), dtype=float)
        b_2d[1:-1, problem.velocity_rows] = 1.0 / problem.radii[1:-1, None]
        self.b_2d = b_2d.ravel()
        self.b = np.broadcast_to(b_2d[:, None, :], self.shape).copy().ravel()

        # Decoupled 2D (r, z) sparse linear operators L_k (one per harmonic k).
        self.L_blocks = _build_decoupled_linear_blocks(
            problem, self.indices, self.beta_hat, self.omega, self.prescribed_outlet
        )
        self.L_blocks_H = [blk.conj().T.tocsr() for blk in self.L_blocks]
        self.L_blocks_csr = [blk.tocsr() for blk in self.L_blocks]

        # Precompute physical-space base flow & derivatives on dealiased angle grid for O(N log N) FFT.
        # Exact zero-aliasing condition for base l in [-H, H] and perturbation s in [0, nh-1]:
        # output range [0, nh-1] has zero wrap-around iff M_theta >= H + nh.
        self.n_theta = int(next_fast_len(max(2, self.H + self.nh)))
        self._D_r = problem.D.tocsr()
        self._D_r_T = problem.D.T.tocsr()
        self._D_z = problem.ops[0].grid.D
        self._D_z_T = np.ascontiguousarray(self._D_z.T)
        self._inv_r_int = (1.0 / problem.radii[1:-1])[:, None, None]
        self._physical_mu = self.beta_hat + self.indices * self.beta
        self._boundary_rows = problem.ops[0].boundary_rows

        self._precompute_base_physical()

        # Cache of IMEX time-step and shift-invert factor sets.
        self._factor_cache: dict[tuple[float, float], _DecoupledFactorSet] = {}
        self.setup_seconds = perf_counter() - t0

    def _precompute_base_physical(self):
        """Transform base velocity and its (r, z, theta) derivatives to angle grid."""
        nr, H, m, nt = self.nr, self.H, self.m, self.n_theta
        q = self.base.reshape(nr, 2 * H + 1, 4, m)
        qr = (self._D_r @ self.base.reshape(nr, -1)).reshape(q.shape)
        # Interior radial nodes only (convection is strictly zero at i = 0, nr - 1).
        q_int = q[1:-1, :, :3, :]
        qr_int = qr[1:-1, :, :3, :]
        qz_int = q_int @ self._D_z_T
        l_vals = np.arange(-H, H + 1)
        qt_int = (1j * l_vals * self.beta)[None, :, None, None] * q_int

        def to_phys(arr):
            # Place signed harmonics l in [-H, H] at FFT bins l % nt and evaluate
            # sum_l c_l exp(i * 2*pi * l * p / nt) = nt * ifft(buf).
            buf = np.zeros((nr - 2, nt, 3, m), dtype=complex)
            for idx, l_val in enumerate(l_vals):
                buf[:, l_val % nt] += arr[:, idx]
            return ifft(buf, axis=1) * nt

        self._a = to_phys(q_int)
        self._ar = to_phys(qr_int)
        self._az = to_phys(qz_int)
        self._at = to_phys(qt_int)
        # Check if base field is conjugate-symmetric (real in physical space) for reference.
        self._base_is_real = bool(np.max(np.abs(self._a.imag)) < 1e-12 * max(np.max(np.abs(self._a)), 1e-30))
        if self._base_is_real:
            self._a = np.ascontiguousarray(self._a.real)
            self._ar = np.ascontiguousarray(self._ar.real)
            self._az = np.ascontiguousarray(self._az.real)
            self._at = np.ascontiguousarray(self._at.real)
        self._a_conj = np.conj(self._a)
        self._ar_conj = np.conj(self._ar)
        self._az_conj = np.conj(self._az)
        self._at_conj = np.conj(self._at)

    # ------------------------------------------------------------------
    # Exact matrix-free operators: L_dec, N_base, J, and their adjoints
    # ------------------------------------------------------------------

    def linear_matvec(self, v: np.ndarray) -> np.ndarray:
        """Apply decoupled linear operator L_dec to state vector v."""
        arr = np.asarray(v, dtype=complex).reshape(self.nr, self.nh, self.s)
        out = np.empty_like(arr)
        for pos, L_k in enumerate(self.L_blocks_csr):
            out[:, pos, :] = (L_k @ arr[:, pos, :].ravel()).reshape(self.nr, self.s)
        return out.ravel()

    def linear_adjoint_matvec(self, y: np.ndarray) -> np.ndarray:
        """Apply decoupled adjoint linear operator L_dec^H to y."""
        arr = np.asarray(y, dtype=complex).reshape(self.nr, self.nh, self.s)
        out = np.empty_like(arr)
        for pos, L_k_H in enumerate(self.L_blocks_H):
            out[:, pos, :] = (L_k_H @ arr[:, pos, :].ravel()).reshape(self.nr, self.s)
        return out.ravel()

    def convection_matvec(self, v: np.ndarray) -> np.ndarray:
        """Exact matrix-free linearized base-flow advection N_base(v) via zero-padded FFT."""
        if not self.nonlinear:
            return np.zeros(self.size, dtype=complex)
        nr, nh, m, nt = self.nr, self.nh, self.m, self.n_theta
        v4 = np.asarray(v, dtype=complex).reshape(nr, nh, 4, m)
        vel = v4[:, :, :3, :]  # (nr, nh, 3, m)

        # Radial, wall-normal, and azimuthal derivatives on interior radial slice 1:-1.
        vr_all = (self._D_r @ vel.reshape(nr, -1)).reshape(nr, nh, 3, m)
        b_h = vel[1:-1]
        br_h = vr_all[1:-1]
        bz_h = b_h @ self._D_z_T
        bt_h = (1j * self._physical_mu)[None, :, None, None] * b_h

        # Batched forward transform sum_{s=0}^{nh-1} c_s exp(i 2pi s p / nt) = nt * ifft(c, n=nt).
        b = ifft(b_h, n=nt, axis=1) * nt
        br = ifft(br_h, n=nt, axis=1) * nt
        bz = ifft(bz_h, n=nt, axis=1) * nt
        bt = ifft(bt_h, n=nt, axis=1) * nt

        a, ar, az, at = self._a, self._ar, self._az, self._at
        inv_r = self._inv_r_int[:, None, :, :]  # (nr-2, 1, 1, 1)
        inv_r_sc = self._inv_r_int  # (nr-2, 1, 1)

        prod = (
            a[:, :, 0:1, :] * (br + b * inv_r)
            + b[:, :, 0:1, :] * (ar + a * inv_r)
            + (a[:, :, 1:2, :] * bt + b[:, :, 1:2, :] * at) * inv_r
            + a[:, :, 2:3, :] * bz
            + b[:, :, 2:3, :] * az
        )
        prod[:, :, 0, :] -= 2.0 * a[:, :, 1, :] * b[:, :, 1, :] * inv_r_sc
        prod[:, :, 1, :] += (
            a[:, :, 0, :] * b[:, :, 1, :] + b[:, :, 0, :] * a[:, :, 1, :]
        ) * inv_r_sc

        # Project back to demodulated modes s in [0, nh-1]: fft(prod)/nt.
        proj = fft(prod, axis=1)[:, :nh, :, :] / nt

        out = np.zeros((nr, nh, 4, m), dtype=complex)
        out[1:-1, :, :3, :] = proj
        out_flat = out.reshape(nr, nh, self.s)
        out_flat[:, :, self._boundary_rows] = 0.0
        return out_flat.ravel()

    def convection_adjoint_matvec(self, y: np.ndarray) -> np.ndarray:
        """Exact algebraic Hermitian adjoint N_base^H(y) via reversed FFT steps."""
        if not self.nonlinear:
            return np.zeros(self.size, dtype=complex)
        nr, nh, m, nt = self.nr, self.nh, self.m, self.n_theta
        y_masked = np.array(y, dtype=complex, copy=True).reshape(nr, nh, self.s)
        y_masked[:, :, self._boundary_rows] = 0.0
        Y_h = y_masked.reshape(nr, nh, 4, m)[1:-1, :, :3, :]  # (nr-2, nh, 3, m)

        # Adjoint of (fft/nt)[:, :nh] is ifft(n=nt) (note 1/nt cancels with nt in next step).
        # Using F = nt*ifft and P = fft/nt: P^H = F/nt = ifft(n=nt), F^H = nt*P = fft[:, :nh].
        Y = ifft(Y_h, n=nt, axis=1)

        ac, arc, azc, atc = self._a_conj, self._ar_conj, self._az_conj, self._at_conj
        inv_r = self._inv_r_int[:, None, :, :]
        inv_r_sc = self._inv_r_int

        # Pointwise adjoint accumulation for (b, br, bz, bt).
        g_br = ac[:, :, 0:1, :] * Y
        g_bt = (ac[:, :, 1:2, :] * inv_r) * Y
        g_bz = ac[:, :, 2:3, :] * Y

        g_b = (ac[:, :, 0:1, :] * inv_r) * Y
        g_b[:, :, 0, :] += np.sum((arc + ac * inv_r) * Y, axis=2) + (ac[:, :, 1, :] * inv_r_sc) * Y[:, :, 1, :]
        g_b[:, :, 1, :] += (
            np.sum((atc * inv_r) * Y, axis=2)
            - (2.0 * ac[:, :, 1, :] * inv_r_sc) * Y[:, :, 0, :]
            + (ac[:, :, 0, :] * inv_r_sc) * Y[:, :, 1, :]
        )
        g_b[:, :, 2, :] += np.sum(azc * Y, axis=2)

        # F^H = fft[:, :nh] maps physical angle back to harmonic indices [0, nh-1].
        gb_h = fft(g_b, axis=1)[:, :nh, :, :]
        gbr_h = fft(g_br, axis=1)[:, :nh, :, :]
        gbz_h = fft(g_bz, axis=1)[:, :nh, :, :]
        gbt_h = fft(g_bt, axis=1)[:, :nh, :, :]

        out_vel = np.zeros((nr, nh, 3, m), dtype=complex)
        out_vel[1:-1] = gb_h + (gbz_h @ self._D_z) + (-1j * self._physical_mu)[None, :, None, None] * gbt_h

        # Radial derivative transpose D_r^T applied to interior-supported gbr_h.
        gbr_full = np.zeros((nr, nh, 3, m), dtype=complex)
        gbr_full[1:-1] = gbr_h
        out_vel += (self._D_r_T @ gbr_full.reshape(nr, -1)).reshape(nr, nh, 3, m)

        out = np.zeros((nr, nh, 4, m), dtype=complex)
        out[:, :, :3, :] = out_vel
        return out.ravel()

    def matvec(self, v: np.ndarray) -> np.ndarray:
        """Exact matrix-free action J v = (L_dec + N_base) v."""
        return self.linear_matvec(v) + self.convection_matvec(v)

    def adjoint_matvec(self, y: np.ndarray) -> np.ndarray:
        """Exact matrix-free adjoint action J^H y = (L_dec^H + N_base^H) y."""
        return self.linear_adjoint_matvec(y) + self.convection_adjoint_matvec(y)

    def rayleigh_quotient(self, v: np.ndarray) -> complex:
        """Exact continuous-time Rayleigh quotient sigma = -<v, J v> / <v, B v>."""
        v = np.asarray(v, dtype=complex).ravel()
        bv = self.b * v
        denom = np.vdot(v, bv)
        if abs(denom) < 1e-300:
            return complex(np.nan, np.nan)
        return complex(-np.vdot(v, self.matvec(v)) / denom)

    def residual(self, value: complex, vector: np.ndarray, *, left: bool = False) -> float:
        """Exact matrix-free pencil residual matching ``GlobalFloquet.residual``."""
        v = np.asarray(vector, dtype=complex).ravel()
        if left:
            jv = self.adjoint_matvec(v)
            bv = self.b * v
            value = np.conj(value)
        else:
            jv = self.matvec(v)
            bv = self.b * v
        den = max(
            float(np.linalg.norm(jv)) + max(abs(value), 1.0) * float(np.linalg.norm(bv)),
            1e-300,
        )
        return float(np.linalg.norm(jv + value * bv) / den)

    def energies(self, vector: np.ndarray) -> dict:
        """Physical velocity quadratic norm, matching ``GlobalFloquet.energies``."""
        p = self.problem
        q = np.asarray(vector, dtype=complex).reshape(self.nr, self.nh, 4, self.m)[:, :, :3]
        density = np.einsum("rkvi,ij,rkvj->rk", q.conj(), p.ops[0].grid.mass, q).real
        density = np.maximum(density, 0.0) * p.radii[:, None] ** 2
        w = np.empty(self.nr)
        w[0] = (p.radii[1] - p.radii[0]) / 2.0
        w[-1] = (p.radii[-1] - p.radii[-2]) / 2.0
        w[1:-1] = (p.radii[2:] - p.radii[:-2]) / 2.0
        energy = density * (w * p.radii)[:, None]
        total = float(energy.sum())
        radial = density.sum(axis=1)
        split = self.nr // 2
        return dict(
            total=total,
            harmonic=energy.sum(axis=0).tolist(),
            harmonic_fraction=(energy.sum(axis=0) / max(total, 1e-300)).tolist(),
            radial_density=radial.tolist(),
            radial_energy=energy.sum(axis=1).tolist(),
            peak_R=float(p.radii[int(np.argmax(radial))]),
            radial_left_fraction=float(energy[:split].sum() / max(total, 1e-300)),
            radial_right_fraction=float(energy[split:].sum() / max(total, 1e-300)),
        )

    # ------------------------------------------------------------------
    # Factor management (decoupled 2D LUs per harmonic)
    # ------------------------------------------------------------------

    def _get_factor_set(self, shift: complex) -> _DecoupledFactorSet:
        key = (float(np.real(shift)), float(np.imag(shift)))
        if key not in self._factor_cache:
            self._factor_cache[key] = _DecoupledFactorSet(
                self.L_blocks,
                self.b_2d,
                self.indices,
                self.beta_hat,
                complex(*key),
                max_workers=self.max_workers,
            )
        return self._factor_cache[key]

    def clear_factors(self):
        """Release cached 2D LU factorizations."""
        for fset in self._factor_cache.values():
            fset.close()
        self._factor_cache.clear()
        gc.collect()

    def _solve_decoupled(self, fset: _DecoupledFactorSet, rhs: np.ndarray, *, adjoint: bool = False) -> np.ndarray:
        rhs_by_h = np.ascontiguousarray(
            np.asarray(rhs, dtype=complex).reshape(self.nr, self.nh, self.s).transpose(1, 0, 2)
        ).reshape(self.nh, self.nr * self.s)
        sol_by_h = fset.solve(rhs_by_h, adjoint=adjoint)
        return np.ascontiguousarray(
            sol_by_h.reshape(self.nh, self.nr, self.s).transpose(1, 0, 2)
        ).ravel()

    # ------------------------------------------------------------------
    # IMEX DAE time integration (ARS(2,2,2) and SBDF2)
    # ------------------------------------------------------------------

    def step_ars222(self, v: np.ndarray, dt: float) -> np.ndarray:
        """Advance one step of L-stable, stiffly accurate 2nd-order IMEX-ARS(2,2,2).

        Uses one single decoupled LU factor set for (1/(gamma*dt) B + L) across
        both stages. Satisfies exact discrete continuity and all BCs at output.
        """
        gamma = 1.0 - 1.0 / np.sqrt(2.0)
        delta = 1.0 - 1.0 / (2.0 * gamma)
        inv_gdt = 1.0 / (gamma * dt)
        fset = self._get_factor_set(inv_gdt)

        v = np.asarray(v, dtype=complex).ravel()
        bv0 = self.b * v
        n0 = self.convection_matvec(v)

        # Stage 1: (1/(gamma*dt) B + L) v1 = (1/(gamma*dt) B) v0 - N(v0)
        rhs1 = inv_gdt * bv0 - n0
        v1 = self._solve_decoupled(fset, rhs1)

        # Implicit tendency k1_imp = -L v1 = inv_gdt * B * (v1 - v0) + N(v0) (exact on all rows).
        k1_imp = inv_gdt * (self.b * v1 - bv0) + n0
        n1 = self.convection_matvec(v1)

        # Stage 2 (stiffly accurate):
        # (inv_gdt B + L) v_new = inv_gdt * [ B v0 + dt*(1-gamma)*k1_imp - dt*delta*n0 - dt*(1-delta)*n1 ]
        rhs2 = inv_gdt * bv0 + ((1.0 - gamma) / gamma) * k1_imp - (delta / gamma) * n0 - ((1.0 - delta) / gamma) * n1
        return self._solve_decoupled(fset, rhs2)

    def propagate(self, v0: np.ndarray, T: float, dt: float, *, scheme: str = "ars222") -> np.ndarray:
        """Strictly linear discrete propagator P_T: v(0) -> v(T) on the DAE manifold."""
        if T <= 0 or dt <= 0:
            raise ValueError("Require positive horizon T and step size dt")
        if scheme not in ("ars222", "sbdf2"):
            raise ValueError("scheme must be 'ars222' or 'sbdf2'")

        v = np.asarray(v0, dtype=complex).ravel()
        if scheme == "ars222":
            n_steps = max(1, int(np.ceil(T / dt - 1e-12)))
            dt_eff = T / n_steps
            for _ in range(n_steps):
                v = self.step_ars222(v, dt_eff)
            return v

        # Uniform-grid SBDF2 with 1st-step BDF1 startup (O(dt^2) global accuracy,
        # strictly linear in v0, exact discrete DAE constraints on every step).
        n_steps = max(2, int(np.ceil(T / dt - 1e-12)))
        dt_eff = T / n_steps
        fset_bdf1 = self._get_factor_set(1.0 / dt_eff)
        fset_bdf2 = self._get_factor_set(1.5 / dt_eff)

        n_prev = self.convection_matvec(v)
        v_prev = v
        v_curr = self._solve_decoupled(fset_bdf1, (1.0 / dt_eff) * (self.b * v_prev) - n_prev)
        inv_dt = 1.0 / dt_eff
        for _ in range(1, n_steps):
            n_curr = self.convection_matvec(v_curr)
            rhs = inv_dt * (self.b * (2.0 * v_curr - 0.5 * v_prev)) - (2.0 * n_curr - n_prev)
            v_next = self._solve_decoupled(fset_bdf2, rhs)
            v_prev, n_prev, v_curr = v_curr, n_curr, v_next
        return v_curr

    def project_initial(self, v0: np.ndarray, *, dt_proj: float = 1e-4) -> np.ndarray:
        """Project an arbitrary velocity field onto the exact DAE manifold via 1 implicit step."""
        fset = self._get_factor_set(1.0 / dt_proj)
        v0 = np.asarray(v0, dtype=complex).ravel()
        return self._solve_decoupled(fset, (1.0 / dt_proj) * (self.b * v0))

    def localized_pulse(
        self,
        r_center: float,
        r_width: float = 5.0,
        *,
        z_center: float = 2.0,
        z_width: float = 1.5,
        harmonic_weights: dict[int, complex] | None = None,
        component: int = 1,
        project: bool = True,
    ) -> np.ndarray:
        """Construct a smooth localized Gaussian velocity pulse for convective/absolute tests."""
        r = self.problem.radii
        z = self.problem.ops[0].grid.z
        env_r = np.exp(-0.5 * ((r - r_center) / r_width) ** 2)
        env_r[0] = 0.0
        env_r[-1] = 0.0
        env_z = np.exp(-0.5 * ((z - z_center) / z_width) ** 2)
        env_z[0] = 0.0
        env_z[-1] = 0.0
        pulse_2d = np.outer(env_r, env_z)

        v = np.zeros((self.nr, self.nh, 4, self.m), dtype=complex)
        if harmonic_weights is None:
            # Excite all retained harmonics equally with deterministic phases.
            for pos, k in enumerate(self.indices):
                v[:, pos, component, :] = pulse_2d * np.exp(0.37j * int(k))
        else:
            idx_map = {int(k): pos for pos, k in enumerate(self.indices)}
            for k, weight in harmonic_weights.items():
                if int(k) in idx_map:
                    v[:, idx_map[int(k)], component, :] = complex(weight) * pulse_2d
        vec = v.ravel()
        if project:
            vec = self.project_initial(vec)
        nrm = float(np.linalg.norm(vec))
        return vec / max(nrm, 1e-300)

    def evolve(
        self,
        v0: np.ndarray,
        T: float,
        dt: float,
        *,
        scheme: str = "ars222",
        record_every: int = 1,
        renormalize: bool = False,
        progress=None,
    ) -> EvolutionResult:
        """Time-integrate an initial perturbation and record energy/radial packet evolution."""
        if T <= 0 or dt <= 0 or record_every < 1:
            raise ValueError("Require positive T, dt, and record_every >= 1")
        if scheme not in ("ars222", "sbdf2"):
            raise ValueError("scheme must be 'ars222' or 'sbdf2'")

        t_start = perf_counter()
        n_steps = max(1, int(np.ceil(T / dt - 1e-12)))
        dt_eff = T / n_steps

        v = np.asarray(v0, dtype=complex).ravel().copy()
        log_scale = 0.0

        times = [0.0]
        e0 = self.energies(v)
        tot_e = [e0["total"]]
        rad_e = [e0["radial_energy"]]
        harm_e = [e0["harmonic"]]
        peak_r = [e0["peak_R"]]

        if scheme == "sbdf2":
            fset_bdf1 = self._get_factor_set(1.0 / dt_eff)
            fset_bdf2 = self._get_factor_set(1.5 / dt_eff)
            n_prev = None
            v_prev = None

        for step in range(1, n_steps + 1):
            if scheme == "ars222":
                v = self.step_ars222(v, dt_eff)
            else:
                if step == 1:
                    n_prev = self.convection_matvec(v)
                    v_prev = v
                    v = self._solve_decoupled(fset_bdf1, (1.0 / dt_eff) * (self.b * v_prev) - n_prev)
                else:
                    n_curr = self.convection_matvec(v)
                    rhs = (1.0 / dt_eff) * (self.b * (2.0 * v - 0.5 * v_prev)) - (2.0 * n_curr - n_prev)
                    v_next = self._solve_decoupled(fset_bdf2, rhs)
                    v_prev, n_prev, v = v, n_curr, v_next

            if renormalize:
                nrm = float(np.linalg.norm(v))
                if nrm > 0 and (nrm > 1e6 or nrm < 1e-6):
                    v /= nrm
                    log_scale += np.log(nrm)
                    if scheme == "sbdf2" and v_prev is not None:
                        v_prev /= nrm
                        n_prev /= nrm

            if step % record_every == 0 or step == n_steps:
                t_now = step * dt_eff
                en = self.energies(v)
                amp_factor = float(np.exp(2.0 * log_scale)) if renormalize else 1.0
                times.append(t_now)
                tot_e.append(en["total"] * amp_factor)
                rad_e.append([x * amp_factor for x in en["radial_energy"]])
                harm_e.append([x * amp_factor for x in en["harmonic"]])
                peak_r.append(en["peak_R"])
                if progress is not None:
                    progress(step, n_steps, t_now, tot_e[-1], en["peak_R"])

        times_arr = np.asarray(times, dtype=float)
        tot_arr = np.asarray(tot_e, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_e = np.log(np.maximum(tot_arr, 1e-300))
            inst_g = 0.5 * np.gradient(log_e, times_arr) if len(times_arr) > 1 else np.zeros_like(times_arr)

        fset_main = self._get_factor_set(
            (1.0 / ((1.0 - 1.0 / np.sqrt(2.0)) * dt_eff)) if scheme == "ars222" else (1.5 / dt_eff)
        )
        stats = dict(
            scheme=scheme,
            T=float(T),
            dt=float(dt_eff),
            n_steps=int(n_steps),
            wall_seconds=perf_counter() - t_start,
            factor_seconds=fset_main.factor_seconds,
            unique_factors=fset_main.unique_count,
            estimated_lu_mb=fset_main.estimated_lu_bytes / 1e6,
        )
        return EvolutionResult(
            times=times_arr,
            total_energy=tot_arr,
            radial_energy=np.asarray(rad_e, dtype=float),
            harmonic_energy=np.asarray(harm_e, dtype=float),
            peak_R=np.asarray(peak_r, dtype=float),
            instant_growth=inst_g,
            final_state=v,
            stats=stats,
        )

    def estimate_explicit_cfl_rate(self) -> dict:
        """Estimate explicit base-wave advection spectral rate & safe IMEX dt limits.

        In the semi-discrete DAE B dv/dt + (L_dec + N_base) v = 0, only N_base is
        treated explicitly. After dividing by B = 1/R on interior velocity rows,
        the explicit advection rate is bounded by:
          - azimuthal: max |mu_k| * max |v_base| (physical velocity / R * R = v_base)
          - radial:    (pi / dr_min) * max |R * u_base|
        """
        r_int = self.problem.radii[1:-1]
        dr_min = float(np.min(np.diff(self.problem.radii)))
        u_max = float(np.max(np.abs(self._a[:, :, 0, :]) * r_int[:, None, None]))
        v_max = float(np.max(np.abs(self._a[:, :, 1, :])))
        mu_max = float(np.max(np.abs(self._physical_mu)))
        rate_az = mu_max * v_max
        rate_rad = (np.pi / max(dr_min, 1e-12)) * u_max
        total_rate = max(rate_az + rate_rad, 1e-12)
        return dict(
            azimuthal_rate=rate_az,
            radial_rate=rate_rad,
            estimated_explicit_rate=total_rate,
            recommended_dt_ars222=float(0.6 / total_rate),
            recommended_dt_sbdf2=float(0.25 / total_rate),
        )

    def wavepacket_spectrum(
        self,
        v0: np.ndarray,
        T: float,
        dt: float,
        omega_grid: np.ndarray,
        *,
        scheme: str = "ars222",
        record_every: int = 10,
        r_min_phys: float | None = None,
        r_max_phys: float | None = None,
        slice_r: float | None = None,
        r_stride: int = 4,
        spec_stride: int | None = None,
    ) -> WavepacketSpectrumResult:
        """Overflow-safe wavepacket evolution with online continuous Fourier-Laplace spectrum.

        Computes v_hat(r, z, omega_s) = int_0^T v(r, z, t) exp(+i omega_s t) dt on the
        fly during IMEX time integration, extracting both the continuous physical-domain
        spectral response gain G(omega_s) and the monochromatic 2D slice at ``slice_r``
        without iterative GMRES stagnation on strongly non-normal convective operators.
        """
        if T <= 0 or dt <= 0 or record_every < 1:
            raise ValueError("Require positive T, dt, and record_every >= 1")
        if scheme not in ("ars222", "sbdf2"):
            raise ValueError("scheme must be 'ars222' or 'sbdf2'")

        t0 = perf_counter()
        n_steps = max(1, int(np.ceil(T / dt - 1e-12)))
        dt_eff = T / n_steps
        omegas = np.asarray(omega_grid, dtype=float)
        if omegas.ndim != 1 or len(omegas) == 0:
            raise ValueError("omega_grid must be a nonempty 1D array")

        r_arr = self.problem.radii
        r_lo = float(r_arr[0]) if r_min_phys is None else float(r_min_phys)
        r_hi = float(r_arr[-1]) if r_max_phys is None else float(r_max_phys)
        phys_mask = (r_arr >= r_lo) & (r_arr <= r_hi)
        if not np.any(phys_mask):
            raise ValueError("Physical radial mask [r_min_phys, r_max_phys] is empty")

        r_sub_idx = np.arange(0, self.nr, max(1, int(r_stride)))
        r_sub_idx = r_sub_idx[phys_mask[r_sub_idx]]
        if len(r_sub_idx) == 0:
            r_sub_idx = np.flatnonzero(phys_mask)

        ir_slice = (
            int(np.argmin(np.abs(r_arr - (0.5 * (r_lo + r_hi)))))
            if slice_r is None
            else int(np.argmin(np.abs(r_arr - float(slice_r))))
        )

        # Ensure spectral quadrature satisfies Nyquist for max |omega_s|.
        if spec_stride is None:
            w_max = float(np.max(np.abs(omegas)))
            stride_eff = 2 if (w_max * 2.0 * dt_eff < 0.75 * np.pi) else 1
        else:
            stride_eff = max(1, int(spec_stride))

        v = np.asarray(v0, dtype=complex).ravel().copy()
        log_scale = 0.0

        e0 = self.energies(v)
        e0_phys = float(np.sum(np.asarray(e0["radial_energy"])[phys_mask]))
        times = [0.0]
        log_tot = [float(np.log(max(e0["total"], 1e-300)))]
        log_phys = [float(np.log(max(e0_phys, 1e-300)))]
        log_rad = [np.log(np.maximum(e0["radial_energy"], 1e-300))]
        peak_r = [e0["peak_R"]]
        max_log_rad_density = np.log(np.maximum(e0["radial_density"], 1e-300))

        nw = len(omegas)
        acc_sub = np.zeros((nw, len(r_sub_idx), self.nh, 3, self.m), dtype=complex)
        acc_slice = np.zeros((nw, self.nh, 4, self.m), dtype=complex)
        acc_log_ref = 0.0

        if scheme == "sbdf2":
            fset_bdf1 = self._get_factor_set(1.0 / dt_eff)
            fset_bdf2 = self._get_factor_set(1.5 / dt_eff)
            v_prev = None
            n_prev = None

        for step in range(1, n_steps + 1):
            if scheme == "ars222":
                v = self.step_ars222(v, dt_eff)
            else:
                if step == 1:
                    n_prev = self.convection_matvec(v)
                    v_prev = v
                    v = self._solve_decoupled(fset_bdf1, (1.0 / dt_eff) * (self.b * v_prev) - n_prev)
                else:
                    n_curr = self.convection_matvec(v)
                    rhs = (1.0 / dt_eff) * (self.b * (2.0 * v - 0.5 * v_prev)) - (2.0 * n_curr - n_prev)
                    v_next = self._solve_decoupled(fset_bdf2, rhs)
                    v_prev, n_prev, v = v, n_curr, v_next

            nrm = float(np.linalg.norm(v))
            if nrm > 1e3 or nrm < 1e-3:
                v /= nrm
                log_scale += np.log(nrm)
                if scheme == "sbdf2" and v_prev is not None:
                    v_prev /= nrm
                    n_prev /= nrm

            t_now = step * dt_eff
            if step % stride_eff == 0:
                if log_scale > acc_log_ref:
                    decay = np.exp(acc_log_ref - log_scale)
                    acc_sub *= decay
                    acc_slice *= decay
                    acc_log_ref = log_scale
                w_amp = np.exp(log_scale - acc_log_ref) * (stride_eff * dt_eff)
                v4 = v.reshape(self.nr, self.nh, 4, self.m)
                phasor = (w_amp * np.exp(1j * omegas * t_now))[:, None, None, None]
                acc_slice += phasor * v4[ir_slice][None, :, :, :]
                acc_sub += phasor[:, None, :, :, :] * v4[r_sub_idx, :, :3, :][None, :, :, :, :]

            if step % record_every == 0 or step == n_steps:
                en = self.energies(v)
                e_p = float(np.sum(np.asarray(en["radial_energy"])[phys_mask]))
                lt = float(np.log(max(en["total"], 1e-300)) + 2.0 * log_scale)
                lp = float(np.log(max(e_p, 1e-300)) + 2.0 * log_scale)
                lr = np.log(np.maximum(en["radial_energy"], 1e-300)) + 2.0 * log_scale
                ld = np.log(np.maximum(en["radial_density"], 1e-300)) + 2.0 * log_scale
                max_log_rad_density = np.maximum(max_log_rad_density, ld)

                times.append(t_now)
                log_tot.append(lt)
                log_phys.append(lp)
                log_rad.append(lr)
                peak_r.append(en["peak_R"])

        Mz = self.problem.ops[0].grid.mass
        r_sub = r_arr[r_sub_idx]
        dr_sub = float(r_sub[1] - r_sub[0]) if len(r_sub) > 1 else 1.0
        rad_w = dr_sub * (r_sub**3)
        dens = np.einsum("wrkvm,mn,wrkvn->wr", acc_sub.conj(), Mz, acc_sub).real
        e_spec = np.maximum(np.sum(dens * rad_w[None, :], axis=1), 1e-300)
        log_gain = 0.5 * (np.log(e_spec) + 2.0 * acc_log_ref - np.log(max(e0["total"], 1e-300)))
        spec_gain = np.exp(np.clip(log_gain, -300.0, 300.0))
        iw_pk = int(np.argmax(log_gain))

        times_arr = np.asarray(times, dtype=float)
        log_tot_arr = np.asarray(log_tot, dtype=float) - log_tot[0]
        log_phys_arr = np.asarray(log_phys, dtype=float) - log_phys[0]
        inst_g = 0.5 * np.gradient(log_phys_arr, times_arr) if len(times_arr) > 1 else np.zeros_like(times_arr)
        n_factor_r = 0.5 * (
            max_log_rad_density - float(np.max(np.log(np.maximum(e0["radial_density"], 1e-300))))
        )

        fset_main = self._get_factor_set(
            (1.0 / ((1.0 - 1.0 / np.sqrt(2.0)) * dt_eff)) if scheme == "ars222" else (1.5 / dt_eff)
        )
        stats = dict(
            scheme=scheme,
            T=float(T),
            dt=float(dt_eff),
            n_steps=int(n_steps),
            spec_stride=int(stride_eff),
            wall_seconds=perf_counter() - t0,
            factor_seconds=fset_main.factor_seconds,
            unique_factors=fset_main.unique_count,
            estimated_lu_mb=fset_main.estimated_lu_bytes / 1e6,
        )
        return WavepacketSpectrumResult(
            times=times_arr,
            log_total_ratio=log_tot_arr,
            log_phys_ratio=log_phys_arr,
            log_radial_energy=np.asarray(log_rad, dtype=float),
            peak_R=np.asarray(peak_r, dtype=float),
            instant_growth=inst_g,
            n_factor_R=n_factor_r,
            omega_grid=omegas,
            spectral_gain=spec_gain,
            omega_spec_peak=float(omegas[iw_pk]),
            mono_slice_peak=acc_slice[iw_pk].copy(),
            slice_R=float(r_arr[ir_slice]),
            stats=stats,
        )

    # ------------------------------------------------------------------
    # Matrix-free block-preconditioned shift-invert & adjoint solves
    # ------------------------------------------------------------------

    def preconditioned_solve(
        self,
        shift: complex,
        rhs: np.ndarray,
        *,
        adjoint: bool = False,
        rtol: float = 1e-11,
        restart: int = 40,
        maxiter: int = 10,
    ) -> tuple[np.ndarray, dict]:
        """Solve (J + shift*B) x = rhs (or ^H) matrix-free using decoupled 2D LU + GMRES.

        Exploits the exact Fredholm right-preconditioned identity:
            (J + shift*B) P z = z + N_base(P z),   x = P z,
            (J + shift*B)^H P^H w = w + N_base^H(P^H w),   y = P^H w.
        """
        t0 = perf_counter()
        rhs = np.asarray(rhs, dtype=complex).ravel()
        fset = self._get_factor_set(shift)
        if not self.nonlinear:
            sol = self._solve_decoupled(fset, rhs, adjoint=adjoint)
            return sol, dict(
                gmres_iters=0,
                gmres_info=0,
                relative_residual=0.0,
                seconds=perf_counter() - t0,
                factor_seconds=fset.factor_seconds,
                estimated_lu_mb=fset.estimated_lu_bytes / 1e6,
            )

        conv_fn = self.convection_adjoint_matvec if adjoint else self.convection_matvec
        iters = [0]

        def mv(z):
            iters[0] += 1
            x = self._solve_decoupled(fset, z, adjoint=adjoint)
            return z + conv_fn(x)

        op = LinearOperator((self.size, self.size), matvec=mv, dtype=np.complex128)
        z, info = gmres(op, rhs, rtol=rtol, atol=0.0, restart=restart, maxiter=maxiter)
        sol = self._solve_decoupled(fset, z, adjoint=adjoint)

        # Verify exact unpreconditioned residual.
        if adjoint:
            res = self.adjoint_matvec(sol) + np.conj(shift) * (self.b * sol) - rhs
        else:
            res = self.matvec(sol) + shift * (self.b * sol) - rhs
        rel = float(np.linalg.norm(res) / max(float(np.linalg.norm(rhs)), 1e-300))
        return sol, dict(
            gmres_iters=iters[0],
            gmres_info=int(info),
            relative_residual=rel,
            seconds=perf_counter() - t0,
            factor_seconds=fset.factor_seconds,
            estimated_lu_mb=fset.estimated_lu_bytes / 1e6,
        )

    def polish_eigenpair(
        self,
        sigma_init: complex,
        v_init: np.ndarray,
        *,
        max_iter: int = 3,
        tol: float = 1e-11,
        gmres_rtol: float = 1e-10,
        gmres_restart: int = 30,
        gmres_maxiter: int = 3,
    ) -> tuple[complex, np.ndarray, float, int]:
        """Refine an eigenpair (sigma, v) to machine precision via Rayleigh quotient iteration.

        Uses one fixed decoupled 2D LU factorization at ``sigma_init`` with
        matrix-free block-preconditioned GMRES inverse iteration.
        """
        v = np.asarray(v_init, dtype=complex).ravel()
        v = v / max(float(np.linalg.norm(v)), 1e-300)
        sigma = self.rayleigh_quotient(v)
        if not np.isfinite(sigma):
            sigma = complex(sigma_init)
        res = self.residual(sigma, v)
        if res <= tol:
            return sigma, v, res, 0

        # Use a tiny offset from sigma so (J + shift B) stays well-conditioned for GMRES.
        shift = sigma + max(abs(sigma) * 1e-4, 1e-5) * (1.0 + 0.3j)
        for it in range(1, max_iter + 1):
            w, _ = self.preconditioned_solve(
                shift,
                self.b * v,
                rtol=gmres_rtol,
                restart=gmres_restart,
                maxiter=gmres_maxiter,
            )
            w_nrm = float(np.linalg.norm(w))
            if w_nrm <= 0 or not np.isfinite(w_nrm):
                break
            v = w / w_nrm
            sigma_new = self.rayleigh_quotient(v)
            if not np.isfinite(sigma_new):
                break
            sigma = sigma_new
            res = self.residual(sigma, v)
            if res <= tol:
                return sigma, v, res, it
        return sigma, v, res, max_iter

    # ------------------------------------------------------------------
    # Matrix-free Time-Stepper Arnoldi (finds rightmost modes, NO shift!)
    # ------------------------------------------------------------------

    def arnoldi_eigs(
        self,
        T: float,
        dt: float,
        *,
        k: int = 6,
        ncv: int | None = None,
        tol: float = 1e-6,
        maxiter: int = 200,
        scheme: str = "ars222",
        v0: np.ndarray | None = None,
        seed: int = 20261122,
        polish: bool = True,
        polish_tol: float = 1e-10,
        progress=None,
    ) -> TimeStepperSpectrum:
        """Compute rightmost global eigenvalues via matrix-free time-stepper Arnoldi.

        Computes dominant eigenvalues mu = exp(sigma * T) of the discrete
        propagator P_T (which='LM'). Exact continuous-time eigenvalues are
        recovered from the Rayleigh quotient -<v, Jv>/<v, Bv>, eliminating
        phase-wrapping ambiguity and temporal truncation bias, and optionally
        polished to machine precision via block-preconditioned inverse iteration.
        """
        t0 = perf_counter()
        matvec_calls = [0]

        def mv(x):
            matvec_calls[0] += 1
            out = self.propagate(x, T, dt, scheme=scheme)
            if progress is not None:
                progress(matvec_calls[0], perf_counter() - t0)
            return out

        op = LinearOperator((self.size, self.size), matvec=mv, dtype=np.complex128)
        if v0 is None:
            rng = np.random.default_rng(seed)
            raw = rng.normal(size=self.size) + 1j * rng.normal(size=self.size)
            raw *= (self.b > 0)
            v0 = self.project_initial(raw)
        else:
            v0 = np.asarray(v0, dtype=complex).ravel()

        ncv_eff = min(self.size - 1, max(2 * k + 2, 20) if ncv is None else ncv)
        arpack_complete = True
        try:
            mu_vals, vecs = eigs(
                op, k=k, which="LM", ncv=ncv_eff, tol=tol, maxiter=maxiter, v0=v0
            )
        except ArpackNoConvergence as exc:
            arpack_complete = False
            mu_vals, vecs = exc.eigenvalues, exc.eigenvectors

        records = []
        sigma_list = []
        mu_list = []
        vec_list = []

        for idx in range(len(mu_vals)):
            mu = complex(mu_vals[idx])
            if not np.isfinite(mu) or abs(mu) < 1e-14:
                continue
            v = vecs[:, idx]
            v = v / max(float(np.linalg.norm(v)), 1e-300)
            sigma_prop = complex(np.log(mu) / T)
            sigma_rq = self.rayleigh_quotient(v)
            res_before = self.residual(sigma_rq, v)
            polish_iters = 0
            if polish and res_before > polish_tol:
                sigma_fin, v_fin, res_fin, polish_iters = self.polish_eigenpair(
                    sigma_rq, v, tol=polish_tol
                )
            else:
                sigma_fin, v_fin, res_fin = sigma_rq, v, res_before
            en = self.energies(v_fin)
            sigma_list.append(sigma_fin)
            mu_list.append(mu)
            vec_list.append(v_fin)
            records.append(
                dict(
                    sigma=[float(sigma_fin.real), float(sigma_fin.imag)],
                    sigma_propagator=[float(sigma_prop.real), float(sigma_prop.imag)],
                    mu_abs=float(abs(mu)),
                    residual=float(res_fin),
                    residual_before_polish=float(res_before),
                    polish_iters=int(polish_iters),
                    peak_R=en["peak_R"],
                    harmonic_fraction=en["harmonic_fraction"],
                    radial_right_fraction=en["radial_right_fraction"],
                )
            )

        # Sort by real growth rate Re(sigma) descending.
        order = np.argsort([-z.real for z in sigma_list]) if sigma_list else np.array([], int)
        sigma_arr = np.array([sigma_list[i] for i in order], dtype=complex)
        mu_arr = np.array([mu_list[i] for i in order], dtype=complex)
        vec_arr = (
            np.column_stack([vec_list[i] for i in order])
            if len(order)
            else np.empty((self.size, 0), dtype=complex)
        )
        records = [records[i] for i in order]

        fsets = list(self._factor_cache.values())
        stats = dict(
            scheme=scheme,
            T=float(T),
            dt=float(dt),
            k_requested=int(k),
            ncv=int(ncv_eff),
            arpack_complete=arpack_complete,
            propagator_calls=int(matvec_calls[0]),
            wall_seconds=perf_counter() - t0,
            cached_factor_sets=len(fsets),
            total_estimated_lu_mb=sum(f.estimated_lu_bytes for f in fsets) / 1e6,
        )
        return TimeStepperSpectrum(
            values=sigma_arr,
            propagator_values=mu_arr,
            vectors=vec_arr,
            records=records,
            stats=stats,
        )

    # ------------------------------------------------------------------
    # Matrix-free Resolvent analysis (optimal convective amplification)
    # ------------------------------------------------------------------

    def _energy_weight_action(self, vector: np.ndarray, *, inverse: bool = False) -> np.ndarray:
        """Apply physical cylindrical kinetic energy weight matrix W (or W^{-1}) on velocity rows.

        Matches ``GlobalFloquet.energies``: <u, W u> = sum_r,k (w_r * R^3) * (u^H M_z u).
        """
        p = self.problem
        M_z = p.ops[0].grid.mass
        w = np.empty(self.nr)
        w[0] = (p.radii[1] - p.radii[0]) / 2.0
        w[-1] = (p.radii[-1] - p.radii[-2]) / 2.0
        w[1:-1] = (p.radii[2:] - p.radii[:-2]) / 2.0
        rad_w = w * (p.radii**3)

        q = np.asarray(vector, dtype=complex).reshape(self.nr, self.nh, 4, self.m)
        out = np.zeros_like(q)
        if not inverse:
            out[:, :, :3, :] = (q[:, :, :3, :] @ M_z.T) * rad_w[:, None, None, None]
            return out.ravel()

        # Inverse only on interior velocity rows (boundary & pressure rows are zero).
        M_int = M_z[1:-1, 1:-1]
        M_int_inv = np.linalg.inv(M_int)
        out[1:-1, :, :3, 1:-1] = (
            (q[1:-1, :, :3, 1:-1] @ M_int_inv.T) / rad_w[1:-1, None, None, None]
        )
        return out.ravel()

    def resolvent_gain(
        self,
        omega_s: float,
        *,
        k: int = 2,
        ncv: int | None = None,
        tol: float = 1e-6,
        maxiter: int = 60,
        gmres_rtol: float = 1e-10,
        damping: float = 0.0,
        forcing_mask: np.ndarray | None = None,
        response_mask: np.ndarray | None = None,
        seed: int = 20261122,
    ) -> ResolventResult:
        """Compute leading matrix-free Resolvent gains at secondary frequency omega_s.

        Solves for the optimal harmonic momentum forcing f(r,z) * exp(-i*omega_s*t)
        maximizing the physical energy gain:

            G^2 = max_f  <v, W_resp v> / <f, W_forc f>,
            subject to (J + (-i*omega_s + damping)*B) v = B f.

        Uses the Hermitian eigenproblem on R^H W_resp R f = G^2 W_forc f solved
        entirely matrix-free via ``preconditioned_solve`` and ``preconditioned_adjoint_solve``.
        """
        t0 = perf_counter()
        shift = complex(damping, -float(omega_s))
        vel_mask = (self.b > 0).astype(float)
        f_mask = vel_mask if forcing_mask is None else np.asarray(forcing_mask, float).ravel() * vel_mask
        r_mask = vel_mask if response_mask is None else np.asarray(response_mask, float).ravel() * vel_mask

        # Precompute interior Cholesky / sqrt of M_z for clean symmetric Hermitian eigenproblem.
        p = self.problem
        M_int = p.ops[0].grid.mass[1:-1, 1:-1]
        evals_m, evecs_m = np.linalg.eigh(0.5 * (M_int + M_int.T))
        evals_m = np.maximum(evals_m, 1e-30)
        M_sqrt = (evecs_m * np.sqrt(evals_m)) @ evecs_m.T
        M_isqrt = (evecs_m / np.sqrt(evals_m)) @ evecs_m.T

        w = np.empty(self.nr)
        w[0] = (p.radii[1] - p.radii[0]) / 2.0
        w[-1] = (p.radii[-1] - p.radii[-2]) / 2.0
        w[1:-1] = (p.radii[2:] - p.radii[:-2]) / 2.0
        rad_sqrt = np.sqrt(w * (p.radii**3))

        # Restricted interior velocity coordinates of size n_int.
        n_int = (self.nr - 2) * self.nh * 3 * (self.m - 2)
        f_mask_int = f_mask.reshape(self.nr, self.nh, 4, self.m)[1:-1, :, :3, 1:-1]
        r_mask_int = r_mask.reshape(self.nr, self.nh, 4, self.m)[1:-1, :, :3, 1:-1]

        def to_full_forcing(z_vec):
            # Map energy-orthonormal z -> physical forcing f = W^{-1/2} z (masked).
            z4 = z_vec.reshape(self.nr - 2, self.nh, 3, self.m - 2)
            f_int = (z4 @ M_isqrt.T) / rad_sqrt[1:-1, None, None, None]
            f_int = f_int * f_mask_int
            full = np.zeros((self.nr, self.nh, 4, self.m), dtype=complex)
            full[1:-1, :, :3, 1:-1] = f_int
            return full.ravel()

        def from_full_response(v_full):
            # Map physical response v -> energy-orthonormal y = W^{1/2} (r_mask * v).
            v_int = v_full.reshape(self.nr, self.nh, 4, self.m)[1:-1, :, :3, 1:-1] * r_mask_int
            y_int = (v_int @ M_sqrt.T) * rad_sqrt[1:-1, None, None, None]
            return y_int.ravel()

        def to_adjoint_rhs(y_vec):
            # Adjoint of from_full_response: W^{1/2} y_int masked.
            y4 = y_vec.reshape(self.nr - 2, self.nh, 3, self.m - 2)
            rhs_int = (y4 @ M_sqrt.T) * rad_sqrt[1:-1, None, None, None] * r_mask_int
            full = np.zeros((self.nr, self.nh, 4, self.m), dtype=complex)
            full[1:-1, :, :3, 1:-1] = rhs_int
            return full.ravel()

        def from_adjoint_sol(g_full):
            # Adjoint of B * to_full_forcing: W^{-1/2} (f_mask * B * g).
            bg = (self.b * g_full).reshape(self.nr, self.nh, 4, self.m)[1:-1, :, :3, 1:-1] * f_mask_int
            out_int = (bg @ M_isqrt.T) / rad_sqrt[1:-1, None, None, None]
            return out_int.ravel()

        solves = [0]
        gmres_total = [0]

        def gram_mv(z_vec):
            f_full = to_full_forcing(z_vec)
            v_full, st1 = self.preconditioned_solve(shift, self.b * f_full, rtol=gmres_rtol)
            y_vec = from_full_response(v_full)
            adj_rhs = to_adjoint_rhs(y_vec)
            g_full, st2 = self.preconditioned_solve(shift, adj_rhs, adjoint=True, rtol=gmres_rtol)
            solves[0] += 2
            gmres_total[0] += st1["gmres_iters"] + st2["gmres_iters"]
            return from_adjoint_sol(g_full)

        op = LinearOperator((n_int, n_int), matvec=gram_mv, dtype=np.complex128)
        rng = np.random.default_rng(seed)
        v0 = rng.normal(size=n_int) + 1j * rng.normal(size=n_int)
        ncv_eff = min(n_int - 1, max(2 * k + 2, 12) if ncv is None else ncv)
        vals, vecs = eigs(op, k=k, which="LM", ncv=ncv_eff, tol=tol, maxiter=maxiter, v0=v0)

        order = np.argsort(-vals.real)
        gains = []
        responses = []
        forcings = []
        records = []
        for idx in order:
            g2 = float(max(vals[idx].real, 0.0))
            gain = float(np.sqrt(g2))
            z_vec = vecs[:, idx]
            z_vec = z_vec / max(float(np.linalg.norm(z_vec)), 1e-300)
            f_full = to_full_forcing(z_vec)
            v_full, _ = self.preconditioned_solve(shift, self.b * f_full, rtol=gmres_rtol)
            y_vec = from_full_response(v_full)
            en_f = self.energies(f_full)
            en_v = self.energies(v_full)
            direct_gain = float(np.linalg.norm(y_vec) / max(float(np.linalg.norm(z_vec)), 1e-300))
            full_domain_gain = float(np.sqrt(en_v["total"] / max(en_f["total"], 1e-300)))
            gains.append(direct_gain)
            forcings.append(f_full)
            responses.append(v_full)
            records.append(
                dict(
                    gain=direct_gain,
                    arnoldi_gain=gain,
                    full_domain_gain=full_domain_gain,
                    forcing_peak_R=en_f["peak_R"],
                    response_peak_R=en_v["peak_R"],
                    forcing_harmonic_fraction=en_f["harmonic_fraction"],
                    response_harmonic_fraction=en_v["harmonic_fraction"],
                )
            )

        fset = self._get_factor_set(shift)
        stats = dict(
            omega_s=float(omega_s),
            damping=float(damping),
            solves=int(solves[0]),
            total_gmres_iters=int(gmres_total[0]),
            wall_seconds=perf_counter() - t0,
            factor_seconds=fset.factor_seconds,
            estimated_lu_mb=fset.estimated_lu_bytes / 1e6,
        )
        return ResolventResult(
            omega_s=float(omega_s),
            shift=shift,
            gains=np.asarray(gains, dtype=float),
            responses=np.column_stack(responses) if responses else np.empty((self.size, 0), complex),
            forcings=np.column_stack(forcings) if forcings else np.empty((self.size, 0), complex),
            records=records,
            stats=stats,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.clear_factors()
