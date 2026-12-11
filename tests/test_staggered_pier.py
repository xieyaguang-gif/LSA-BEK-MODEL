"""Tests for P_N - P_{N-2} staggered Chebyshev-Lobatto/Gauss Pier solver."""
import numpy as np
import pytest

from llsa.pier import PierOperators, WaveSolver, FloquetProblem, secondary_saddle, secondary_spectrum
from llsa.pier.staggered import (
    StaggeredFloquetProblem,
    StaggeredPierOperators,
    StaggeredWaveSolver,
    staggered_grid,
    staggered_primary_defects,
    staggered_secondary_defects,
)
from llsa.secondary.primary import pack, unpack


def test_staggered_grid_polynomial_and_exponential_exactness():
    sg = staggered_grid(32)
    assert sg.m == 33 and sg.mp == 31
    assert sg.velocity.z[0] == 0.0 and np.isposinf(sg.velocity.z[-1])
    assert np.all(np.isfinite(sg.z_p)) and np.all(sg.z_p > 0)

    # Exact transfer on polynomials up to degree N-2.
    p_fn = lambda x: 1.0 + 0.5 * x - 0.3 * x**2 + 0.7 * x**5
    np.testing.assert_allclose(sg.I_p2v @ p_fn(sg.eta), p_fn(sg.velocity.xi), atol=1e-13)
    np.testing.assert_allclose(sg.I_v2p @ p_fn(sg.velocity.xi), p_fn(sg.eta), atol=1e-13)

    # Exponential physical derivative accuracy on semi-infinite mapped domain.
    fv = np.exp(-sg.velocity.z)
    fp = np.exp(-sg.z_p)
    np.testing.assert_allclose(sg.D_v2p @ fv, -fp, atol=2e-6)
    np.testing.assert_allclose((sg.D_p2v @ fp)[:-1], -fv[:-1], atol=2e-6)


@pytest.mark.parametrize("mean_mode", ["parallel", "cylindrical", "cylindrical_exact"])
def test_staggered_jacobian_and_alpha_derivative(mean_mode):
    op = StaggeredPierOperators(radius=510.0, beta=68.0, n=14, mean_mode=mean_mode, ro=-1.0)
    solver = StaggeredWaveSolver(op, harmonics=2)
    rng = np.random.default_rng(77)
    x = rng.normal(size=solver.dimension) * 1e-3
    modes = unpack(x, 2, op.size)
    alpha, omega = 0.346, 50.5

    # Check state Jacobian against centered finite differences.
    v = rng.normal(size=solver.dimension)
    h = 1e-6
    fd_x = (
        solver.residual(unpack(x + h * v, 2, op.size), alpha, omega)
        - solver.residual(unpack(x - h * v, 2, op.size), alpha, omega)
    ) / (2 * h)
    np.testing.assert_allclose(solver.jacobian(modes, alpha, omega) @ v, fd_x, rtol=1e-7, atol=1e-9)

    # Check exact alpha derivative against centered finite differences.
    da = 1e-5
    fd_a = (solver.residual(modes, alpha + da, omega) - solver.residual(modes, alpha - da, omega)) / (2 * da)
    np.testing.assert_allclose(solver.alpha_derivative(modes, alpha), fd_a, rtol=1e-7, atol=1e-9)


def test_staggered_primary_and_floquet_agree_and_eliminate_wall_defect():
    # Equal-order reference wave at N=30, H=1.
    eq_solver = WaveSolver(PierOperators(n=30, mean_mode="parallel"), 1)
    eq_wave = eq_solver.solve(eq_solver.bootstrap(), frequency=50.5)

    # Staggered P_N - P_{N-2} wave with parallel mean.
    st_op = StaggeredPierOperators(n=30, mean_mode="parallel")
    st_wave = StaggeredWaveSolver(st_op, 1).solve(eq_wave, frequency=50.5)
    assert st_wave.residual < 1e-10
    assert abs(st_wave.alpha - eq_wave.alpha) < 5e-5
    assert abs(st_wave.energies()[0] - eq_wave.energies()[0]) < 0.2

    defects = staggered_primary_defects(st_wave)
    # Physical Pier units scale internal residuals by R=510.
    assert defects["nonzero_gauss_continuity"] < 1e-7
    assert defects["nonzero_wall_continuity_over_peak"] < 1e-4

    # Verify spectral convergence of unimposed wall continuity & pressure-momentum from N=30 -> N=40.
    st_wave40 = StaggeredWaveSolver(StaggeredPierOperators(n=40, mean_mode="parallel"), 1).solve(st_wave, frequency=50.5)
    defects40 = staggered_primary_defects(st_wave40)
    assert defects40["nonzero_wall_continuity_over_peak"] < defects["nonzero_wall_continuity_over_peak"] / 5
    assert defects40["nonzero_wall_pressure_momentum"] < defects["nonzero_wall_pressure_momentum"] / 5

    # Staggered cylindrical_exact satisfies mean continuity everywhere AND matches integral entrainment.
    cyl_op = StaggeredPierOperators(n=40, mean_mode="cylindrical_exact")
    cyl_wave = StaggeredWaveSolver(cyl_op, 1).solve(st_wave40, frequency=50.5)
    cyl_defects = staggered_primary_defects(cyl_wave)
    assert cyl_defects["mean_gauss_continuity"] < 1e-7
    assert cyl_defects["mean_wall_continuity"] < 1e-7
    assert cyl_defects["mean_off_node_continuity"] < 1e-4
    assert cyl_defects["w0_infinity_integral_defect"] < 5e-5

    # Staggered Floquet pencil consistency: matrix(a) == _matrix(a), saddle converges cleanly.
    fp = StaggeredFloquetProblem(st_wave, beta_hat=20.0, harmonics=1)
    ah = 0.005 - 0.03j
    diff = fp.matrix(ah) - fp._matrix(ah)
    assert np.max(abs(diff.data), initial=0.0) < 1e-10

    st_sad = secondary_saddle(fp)
    eq_sad = secondary_saddle(FloquetProblem(eq_wave, harmonics=1, wall_condition="continuity"))
    assert st_sad.converged
    assert abs(st_sad.omega_hat - eq_sad.omega_hat) < 1e-2
    assert abs(st_sad.omega_hat.imag - eq_sad.omega_hat.imag) < 1e-3
    sec_defects = staggered_secondary_defects(fp, st_sad.alpha_hat, st_sad.vector)
    assert sec_defects["gauss_continuity"] < 1e-8
    fp40 = StaggeredFloquetProblem(st_wave40, beta_hat=20.0, harmonics=1)
    st_sad40 = secondary_saddle(fp40)
    assert st_sad40.converged
    sec_defects40 = staggered_secondary_defects(fp40, st_sad40.alpha_hat, st_sad40.vector)
    assert sec_defects40["gauss_continuity"] < 1e-8
    assert sec_defects40["wall_continuity"] < sec_defects["wall_continuity"]
