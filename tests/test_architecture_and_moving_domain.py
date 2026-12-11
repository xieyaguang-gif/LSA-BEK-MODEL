"""Tests for unified scaling, layered subpackages, moving-domain BVP, and CLI."""
import math
import subprocess
import sys

import numpy as np
import pytest

from llsa import Scaling
from llsa.local import LocalProblem, Parameters, solve_bek
from llsa.pier import PierOperators, PrimaryWave, Vorticity, WaveSolver, finite_op
from llsa.radial import MovingDomainMapping, RadialTemplate, run_mapping_checks


def test_scaling_conversions_and_handoff_reference():
    s1 = Scaling(-1.0)
    assert s1.disk_rotation == pytest.approx(1.0)
    assert s1.external_rotation == pytest.approx(0.0)
    assert s1.radius_to_re(510.0) == pytest.approx(510.0)
    assert s1.bek_to_disk_length(510.0) == pytest.approx(510.0)
    assert s1.bek_to_disk_frequency(50.5) == pytest.approx(50.5)

    s = Scaling(-0.751)
    assert s.disk_rotation == pytest.approx(1.0934995)
    assert s.external_rotation == pytest.approx(0.3424995)
    assert s.bek_to_disk_frequency(1.0) == pytest.approx(1.0 / 1.0934995)
    assert s.disk_to_bek_length(1.0) == pytest.approx(1.0 / math.sqrt(1.0934995))
    assert s.disk_to_bek_frequency(s.bek_to_disk_frequency(79.7)) == pytest.approx(79.7)
    assert s.bek_to_disk_length(s.disk_to_bek_length(570.3)) == pytest.approx(570.3)
    assert s.re_to_radius(s.radius_to_re(640.0)) == pytest.approx(640.0)
    assert s.re_to_disk_radius(s.disk_radius_to_re(570.3)) == pytest.approx(570.3)
    assert s.local_azimuthal_wavenumber(85.0, s.radius_to_re(600.0)) == pytest.approx(85.0 / 600.0)

    with pytest.raises(ValueError):
        Scaling(0.0).re_to_radius(500.0)
    with pytest.raises(ValueError):
        Scaling(1.0).bek_to_disk_frequency(10.0)
    with pytest.raises(ValueError):
        Scaling(1.5)


def test_pier_operators_with_radius_matches_fresh_operator():
    base = PierOperators(radius=500.0, beta=85.0, n=16, ro=-0.751)
    cloned = base.with_radius(623.5)
    fresh = PierOperators(radius=623.5, beta=85.0, n=16, ro=-0.751)
    assert cloned.radius == 623.5
    assert cloned.re == pytest.approx(0.751 * 623.5)
    assert cloned.grid is base.grid
    assert cloned.base is base.base
    np.testing.assert_allclose(cloned.linear(0.3 - 0.02j, 85.0), fresh.linear(0.3 - 0.02j, 85.0), atol=1e-14)


def test_wave_solver_analytic_alpha_derivative_matches_fd():
    op = PierOperators(radius=510.0, beta=68.0, n=16, ro=-1.0, mean_mode="parallel")
    solver = WaveSolver(op, harmonics=2)
    rng = np.random.default_rng(123)
    from llsa.secondary.primary import unpack
    modes = unpack(rng.normal(size=solver.dimension) * 1e-2, 2, op.size)
    alpha, omega = 0.346, 50.5
    analytic = solver.alpha_derivative(modes, alpha)
    errors = []
    for h in (1e-4, 1e-5):
        fd = (solver.residual(modes, alpha + h, omega) - solver.residual(modes, alpha - h, omega)) / (2 * h)
        errors.append(np.max(abs(analytic - fd)))
    assert errors[1] < 1e-9
    assert errors[0] < 1e-7


@pytest.mark.parametrize(
    "kwargs,R,omega",
    [
        (dict(n=8, H=2, intervals=40, ro=-1.0, beta=68.0, reference_R=720.0, reference_omega=53.0), 720.0, 53.0),
        (dict(n=8, H=2, intervals=40, ro=-0.751, beta=85.0, reference_R=764.76, reference_omega=80.31), 764.76, 80.31),
        (dict(n=8, H=2, intervals=40, ro=-0.9, beta=72.0, scale=1.05, reference_R=780.0, reference_omega=60.0), 780.0, 60.0),
    ],
)
def test_moving_domain_mapping_and_bordered_corrector_checks(kwargs, R, omega):
    mapping = MovingDomainMapping(**kwargs)
    result = run_mapping_checks(mapping, R=R, omega=omega)
    assert result["passed"]
    p, blocks, _, _ = mapping.at(R, omega)
    assert p.ops[0].re == pytest.approx(abs(kwargs["ro"]) * p.radii[0])
    assert p.ops[-1].re == pytest.approx(abs(kwargs["ro"]) * p.radii[-1])
    # Mean harmonic block must be real contiguous CSC for SuperLU stability.
    assert not np.iscomplexobj(blocks[0].data)
    assert blocks[0].data.flags["C_CONTIGUOUS"]


def test_pressure_elimination_respects_custom_beta_hat():
    op = finite_op(16, 120.0, ro=-1.0, radius=510.0, beta=68.0)
    zero_modes = np.zeros((3, op.size), complex)
    wave = PrimaryWave(op, 0.34, 50.5, zero_modes, 0.0, [])
    v20 = Vorticity(wave, K=1, beta_hat=20.0).matrices(0.01 - 0.02j)[0]
    v35 = Vorticity(wave, K=1, beta_hat=35.0).matrices(0.01 - 0.02j)[0]
    assert np.max(abs((v20 - v35).toarray())) > 1e-3


def test_unified_cli_help_lists_all_subcommands():
    import os
    from pathlib import Path
    src_dir = Path(__file__).resolve().parents[1] / "src"
    env = dict(os.environ, PYTHONPATH=str(src_dir))
    proc = subprocess.run(
        [sys.executable, "-m", "llsa", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    for cmd in ("temporal", "spatial", "saddle", "pier-primary", "pier-time", "beta42-spatial", "radial-nonlinear", "radial-continue", "radial-release", "radial-arc"):
        assert cmd in proc.stdout
