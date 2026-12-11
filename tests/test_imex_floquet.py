"""Verification suite for the matrix-free cylindrical IMEX Floquet & Resolvent engine.

Tests exact algebraic equivalence with ``GlobalFloquet`` (forward and adjoint),
DAE algebraic constraint preservation and 2nd-order temporal accuracy for
IMEX-ARS(2,2,2) and IMEX-SBDF2, shift-free rightmost eigenvalue discovery via
time-stepper Arnoldi, block-preconditioned shift-invert GMRES, and Resolvent gain.
"""
import os
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_var] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy.linalg import eigvals

from llsa.radial.imex_floquet import ImexGlobalFloquet
from llsa.radial.moving_domain import DoubleSponge
from llsa.secondary.global_floquet import GlobalFloquet
from llsa.secondary.global_radial import GlobalRadial, OutletSponge
from llsa.secondary.radial import RadialConfig


def _fixture(H=2, nr=6, n=8, omega=2.3, amp=5e-4, sponge_cls=OutletSponge):
    if sponge_cls is DoubleSponge:
        sponge = DoubleSponge(
            start=408.0, width=8.0, strength=0.7, inner_end=404.0, inner_width=3.0, inner_strength=0.3
        )
    else:
        sponge = OutletSponge(405.0, 10.0, 0.7)
    p = GlobalRadial(
        np.linspace(400.0, 420.0, nr),
        RadialConfig(ro=-1.0, beta=68.0, n=n, harmonics=H, omega=omega),
        outlet_sponge=sponge,
    )
    rng = np.random.default_rng(20261122)
    q = (rng.normal(size=(nr, 2 * H + 1, p.s)) + 1j * rng.normal(size=(nr, 2 * H + 1, p.s))) * amp
    q[:, H] = q[:, H].real
    for k in range(1, H + 1):
        q[:, H - k] = q[:, H + k].conj()
    return p, q


def _rel(a, b):
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-300))


class TestImexGlobalFloquet(unittest.TestCase):
    def test_exact_matvec_and_adjoint_vs_global_floquet(self):
        """Matrix-free J and J^H must match assembled GlobalFloquet.J to ~1e-13."""
        cases = [
            dict(H=2, K=2, beta_hat=0.0, indices=None, outlet_alpha=0.0, prescribed=False, sponge=OutletSponge),
            dict(H=2, K=3, beta_hat=17.3, indices=None, outlet_alpha=0.02 + 0.003j, prescribed=False, sponge=DoubleSponge),
            dict(H=1, K=2, beta_hat=6.8, indices=np.array([-1, 0, 1, 2, 3]), outlet_alpha=0.0, prescribed=True, sponge=OutletSponge),
        ]
        rng = np.random.default_rng(101)
        for cfg in cases:
            p, q = _fixture(H=cfg["H"], nr=6, n=8, sponge_cls=cfg["sponge"])
            p.outlet_alpha = cfg["outlet_alpha"]
            ref = GlobalFloquet(
                p, q, cfg["beta_hat"], harmonics=cfg["K"],
                indices=cfg["indices"], prescribed_outlet=cfg["prescribed"],
            )
            with ImexGlobalFloquet(
                p, q, cfg["beta_hat"], harmonics=cfg["K"],
                indices=cfg["indices"], prescribed_outlet=cfg["prescribed"],
            ) as imex:
                x = rng.normal(size=ref.size) + 1j * rng.normal(size=ref.size)
                y = rng.normal(size=ref.size) + 1j * rng.normal(size=ref.size)

                jx_ref = ref.J @ x
                jx_mf = imex.matvec(x)
                self.assertLess(_rel(jx_mf, jx_ref), 1e-12)

                jhy_ref = ref.J.conj().T @ y
                jhy_mf = imex.adjoint_matvec(y)
                self.assertLess(_rel(jhy_mf, jhy_ref), 1e-12)

                # Explicit inner-product adjoint identity <y, J x> == <J^H y, x>.
                lhs = np.vdot(y, jx_mf)
                rhs = np.vdot(jhy_mf, x)
                self.assertLess(abs(lhs - rhs) / max(abs(lhs), 1e-300), 1e-12)

    def test_conjugate_halving_and_preconditioned_solve(self):
        """Preconditioned GMRES solve and adjoint solve match direct solve to <1e-10."""
        for beta_hat, shift in ((0.0, 0.25), (0.0, 0.05 + 1.3j), (17.0, 0.05 - 0.8j)):
            p, q = _fixture(H=1, nr=5, n=8, amp=1e-3)
            ref = GlobalFloquet(p, q, beta_hat)
            with ImexGlobalFloquet(p, q, beta_hat, max_workers=2) as imex:
                rng = np.random.default_rng(202)
                rhs = rng.normal(size=ref.size) + 1j * rng.normal(size=ref.size)

                # Check conjugate symmetry halving when beta_hat == 0 and shift is real.
                fset = imex._get_factor_set(shift)
                if beta_hat == 0.0 and abs(complex(shift).imag) == 0.0:
                    self.assertEqual(fset.unique_count, imex.K + 1)
                else:
                    self.assertEqual(fset.unique_count, imex.nh)

                sol, info = imex.preconditioned_solve(shift, rhs, rtol=1e-12)
                A = (ref.J + shift * ref.B).toarray()
                sol_ref = np.linalg.solve(A, rhs)
                self.assertLess(info["relative_residual"], 1e-10)
                self.assertLess(_rel(sol, sol_ref), 1e-10)

                adj, adj_info = imex.preconditioned_solve(shift, rhs, adjoint=True, rtol=1e-12)
                adj_ref = np.linalg.solve(A.conj().T, rhs)
                self.assertLess(adj_info["relative_residual"], 1e-10)
                self.assertLess(_rel(adj, adj_ref), 1e-10)

    def test_dae_constraints_and_second_order_temporal_convergence(self):
        """Both ARS(2,2,2) and SBDF2 preserve exact DAE constraints and converge at O(dt^2)."""
        p, q = _fixture(H=1, nr=5, n=8, amp=1e-3)
        ref = GlobalFloquet(p, q, beta_hat=11.0)
        with ImexGlobalFloquet(p, q, beta_hat=11.0) as imex:
            v0 = imex.localized_pulse(410.0, r_width=4.0, project=True)
            # Advance past ultra-stiff initial projection transient so asymptotic order is clean.
            v_init = imex.propagate(v0, 0.05, 0.0025, scheme="ars222")
            T = 0.08
            vel_rows = imex.b > 0.0
            alg_rows = ~vel_rows

            # Exact reference via tiny ARS steps (dt = T/256).
            v_exact = imex.propagate(v_init, T, T / 256.0, scheme="ars222")

            for scheme in ("ars222", "sbdf2"):
                errs_vel = []
                for n_steps in (8, 16, 32):
                    v = imex.propagate(v_init, T, T / n_steps, scheme=scheme)
                    # Exact discrete algebraic constraints (continuity + all BCs) at output.
                    res_alg = (ref.J @ v)[alg_rows]
                    self.assertLess(float(np.max(np.abs(res_alg))) / float(np.linalg.norm(ref.J @ v)), 1e-12)
                    errs_vel.append(_rel(v[vel_rows], v_exact[vel_rows]))
                # Velocity convergence rate between n=16 and n=32 must be ~2.0.
                rate = np.log2(errs_vel[1] / max(errs_vel[2], 1e-16))
                self.assertGreater(rate, 1.9, f"{scheme} velocity convergence rate too low: {rate:.2f}, errs={errs_vel}")

    def test_arnoldi_discovers_rightmost_eigenvalues_without_shift(self):
        """Time-stepper Arnoldi recovers exact rightmost dense QZ eigenvalues for beta_hat=0 and !=0."""
        for beta_hat in (0.0, 17.0):
            p, q = _fixture(H=1, nr=5, n=8, omega=1.2, amp=8e-4)
            ref = GlobalFloquet(p, q, beta_hat)
            # Dense QZ oracle: (J + sigma B) v = 0 => eigvals(J, B) returns z = -sigma.
            z = eigvals(ref.J.toarray(), ref.B.toarray())
            sigmas = -z[np.isfinite(z) & (np.abs(z) < 500.0)]
            rightmost_ref = sigmas[np.argsort(-sigmas.real)][:3]

            with ImexGlobalFloquet(p, q, beta_hat, max_workers=2) as imex:
                spec = imex.arnoldi_eigs(T=0.25, dt=0.0125, k=4, ncv=20, tol=1e-7, polish=True)
                self.assertGreaterEqual(len(spec.values), 3)
                # Leading mode must match dense rightmost mode and achieve tight PDE residual.
                lead_dist = float(np.min(np.abs(spec.values - rightmost_ref[0])))
                self.assertLess(lead_dist, 1e-8)
                self.assertLess(spec.records[0]["residual"], 1e-9)

    def test_evolve_and_resolvent_match_dense_oracle(self):
        """Impulse evolution runs cleanly and matrix-free Resolvent matches dense SVD."""
        p, q = _fixture(H=1, nr=5, n=8, omega=1.5, amp=8e-4)
        ref = GlobalFloquet(p, q, beta_hat=9.0)
        with ImexGlobalFloquet(p, q, beta_hat=9.0) as imex:
            v0 = imex.localized_pulse(410.0, r_width=3.5)
            ev = imex.evolve(v0, T=0.1, dt=0.01, scheme="sbdf2", record_every=2)
            self.assertEqual(len(ev.times), 6)
            self.assertTrue(np.all(np.isfinite(ev.total_energy)))
            self.assertGreater(ev.total_energy[0], 0.0)

            omega_s = 2.0
            res = imex.resolvent_gain(omega_s, k=2, tol=1e-7, gmres_rtol=1e-11)
            self.assertGreater(res.gains[0], 0.0)

            # Verify leading Resolvent gain against independent dense matrix SVD.
            shift = complex(0.0, -omega_s)
            A_inv = np.linalg.inv((ref.J + shift * ref.B).toarray())
            M_int = p.ops[0].grid.mass[1:-1, 1:-1]
            evals_m, evecs_m = np.linalg.eigh(0.5 * (M_int + M_int.T))
            M_sqrt = (evecs_m * np.sqrt(evals_m)) @ evecs_m.T
            M_isqrt = (evecs_m / np.sqrt(evals_m)) @ evecs_m.T
            w = np.empty(imex.nr)
            w[0] = (p.radii[1] - p.radii[0]) / 2.0
            w[-1] = (p.radii[-1] - p.radii[-2]) / 2.0
            w[1:-1] = (p.radii[2:] - p.radii[:-2]) / 2.0
            rad_sqrt = np.sqrt(w * (p.radii**3))

            # Build dense W^{1/2} and W^{-1/2} on interior velocity indices.
            vel_idx = np.flatnonzero(imex.b > 0)
            n_int = len(vel_idx)
            # Apply W^{1/2} and W^{-1/2} to columns to form exact weighted resolvent matrix.
            R_mat = np.zeros((n_int, n_int), dtype=complex)
            sub = A_inv[np.ix_(vel_idx, vel_idx)] * imex.b[vel_idx][None, :]
            # Convert sub from physical velocity to energy-orthonormal coordinates.
            block_sqrt = np.kron(np.eye(3), M_sqrt)
            block_isqrt = np.kron(np.eye(3), M_isqrt)
            W_s = np.zeros((n_int, n_int))
            W_is = np.zeros((n_int, n_int))
            bs = 3 * (imex.m - 2)
            pos = 0
            for i in range(1, imex.nr - 1):
                for _ in range(imex.nh):
                    W_s[pos : pos + bs, pos : pos + bs] = rad_sqrt[i] * block_sqrt
                    W_is[pos : pos + bs, pos : pos + bs] = block_isqrt / rad_sqrt[i]
                    pos += bs
            R_mat = W_s @ sub @ W_is
            svals = np.linalg.svd(R_mat, compute_uv=False)
            self.assertLess(abs(res.gains[0] - svals[0]) / svals[0], 1e-6)
            self.assertLess(abs(res.gains[1] - svals[1]) / svals[1], 1e-6)

    def test_cfl_estimator_and_wavepacket_spectrum(self):
        """Explicit CFL estimator returns positive finite bounds and wavepacket_spectrum matches evolve."""
        p, q = _fixture(H=1, nr=5, n=8, omega=1.5, amp=8e-4)
        with ImexGlobalFloquet(p, q, beta_hat=9.0) as imex:
            cfl = imex.estimate_explicit_cfl_rate()
            self.assertGreater(cfl["estimated_explicit_rate"], 0.0)
            self.assertGreater(cfl["recommended_dt_ars222"], cfl["recommended_dt_sbdf2"])

            v0 = imex.localized_pulse(410.0, r_width=3.5)
            omega_grid = np.linspace(-5.0, 5.0, 21)
            ws = imex.wavepacket_spectrum(v0, T=0.1, dt=0.01, omega_grid=omega_grid, scheme="ars222", record_every=2)
            ev = imex.evolve(v0, T=0.1, dt=0.01, scheme="ars222", record_every=2)
            self.assertEqual(len(ws.times), len(ev.times))
            self.assertTrue(np.all(np.isfinite(ws.spectral_gain)))
            self.assertTrue(np.all(ws.spectral_gain > 0.0))
            self.assertIsNotNone(ws.mono_slice_peak)
            # Energy history in wavepacket_spectrum must match evolve identically.
            ev_log = np.log(ev.total_energy / ev.total_energy[0])
            self.assertLess(float(np.max(np.abs(ws.log_total_ratio - ev_log))), 1e-10)


if __name__ == "__main__":
    unittest.main()
