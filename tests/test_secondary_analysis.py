"""Unit tests for the Staggered P_N-P_{N-2} vortex-aligned secondary analysis toolkit."""
import os
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from llsa.pier.secondary_analysis import (
    VortexSlice,
    build_staggered_pencil,
    classify_mode_production,
    find_secondary_pinch,
    solve_pencil_near,
    track_vortex_aligned_branch,
    verify_briggs_bers_causality,
    vortex_aligned_wavevector,
)
from llsa.pier.staggered import StaggeredPierOperators


class TestSecondaryAnalysis(unittest.TestCase):
    def _laminar_slice(self, R=450.0, beta=32.0, n=28):
        sop = StaggeredPierOperators(radius=R, beta=beta, n=n, ro=-1.0)
        modes = np.zeros((3, sop.size), dtype=complex)
        return VortexSlice(
            radius=R,
            ro=-1.0,
            beta=beta,
            omega=beta * sop.disk_rotation,
            alpha1=0.42,
            growth_g1=0.0,
            n=n,
            harmonics=1,
            modes_stag=modes,
            disk_rotation=sop.disk_rotation,
            a1_rms_disk=0.0,
        )

    def test_vortex_aligned_wavevector_orthogonality(self):
        v = self._laminar_slice()
        ah, bh = vortex_aligned_wavevector(v, k_s=0.5, gamma=0.0)
        # (ah, bh/R) must be orthogonal to primary wavevector (alpha1, beta/R) and have norm k_s.
        dot = ah * v.alpha1 + (bh / v.radius) * (v.beta / v.radius)
        self.assertLess(abs(dot), 1e-12)
        self.assertAlmostEqual(np.hypot(ah, bh / v.radius), 0.5, places=12)

    def test_staggered_pencil_branch_tracking_and_classification(self):
        v = self._laminar_slice(R=480.0, beta=32.0, n=24)
        ah, bh = vortex_aligned_wavevector(v, k_s=0.30, gamma=0.0)
        A, B, _ = build_staggered_pencil(v, ah, bh, K=1, amp_scale=0.0)
        oms, vecs, res = solve_pencil_near(A, B, complex(bh * 0.5, 0.5), count=6)
        self.assertGreater(len(oms), 0)
        self.assertLess(res[0], 1e-9)

        # Classify mode production (finite, normalized shares).
        cls = classify_mode_production(v, vecs[:, 0], K=1, omega_inertial=oms[0], beta_hat=bh)
        self.assertIn("Type", cls["mode_type"])
        self.assertTrue(np.isfinite(cls["P_lat_fraction"]))
        self.assertTrue(np.isfinite(cls["P_norm_fraction"]))

        # Smooth branch continuation over 5 k_s points should stay on the same mode with high overlap.
        ks_grid = np.linspace(0.24, 0.36, 5)
        branch = track_vortex_aligned_branch(v, 0.30, oms[0], vecs[:, 0], ks_grid, K=1, amp_scale=0.0)
        self.assertGreaterEqual(len(branch), 3)
        for pt in branch:
            self.assertLess(pt["residual"], 1e-8)
            self.assertGreater(pt["overlap"], 0.45)

    def test_secondary_pinch_converges_on_laminar_absolute_mode(self):
        # At R=515 (> R_ca=507.4), laminar Ro=-1 has a known primary absolute pinch near beta=68, alpha~0.22+0.12j.
        v = self._laminar_slice(R=515.0, beta=68.0, n=28)
        pinch = find_secondary_pinch(
            v,
            alpha_init=0.22 + 0.12j,
            beta_hat=68.0,
            omega_init=50.5 + 0.2j,
            K=0,
            amp_scale=0.0,
            max_iter=12,
            tol=1e-4,
        )
        self.assertTrue(pinch["converged"])
        self.assertGreater(pinch["growth_disk"], 0.0)
        self.assertLess(pinch["abs_group_vel"], 1e-4)

        caus = verify_briggs_bers_causality(
            v,
            complex(*pinch["alpha_hat"]),
            68.0,
            complex(*pinch["omega"]),
            complex(*pinch["d2w_da2"]),
            K=0,
            amp_scale=0.0,
            lift_max=5.0,
            n_steps=6,
            eps0=0.05,
        )
        self.assertTrue(caus["causal"])


if __name__ == "__main__":
    unittest.main()
