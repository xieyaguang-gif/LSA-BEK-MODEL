#!/usr/bin/env python3
"""Compatibility wrapper for the Ro=-0.751, beta=85 moving-domain full BVP solver.

Canonical implementation lives in ``llsa.radial.moving_domain``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llsa.radial import moving_domain as common  # noqa: E402
from llsa.radial.moving_domain import (  # noqa: E402
    BranchMetric,
    BudgetExpired,
    MovingDomainCorrector as Corrector,
    MovingDomainMapping,
    atomic_write_json as write,
    convection_action as convection,
    correct_moving_domain,
    harmonic_energies as energies,
    linear_action as linear,
    norm,
    pack_harmonics as pack,
    run_mapping_checks,
    run_request_worker,
    transfer_field as transfer,
    unpack_harmonics as unpack,
    verify_independent_physical as independent,
)

REFERENCE_R = 764.7635065091705
REFERENCE_OMEGA = 80.31112435889007


class Mapping(MovingDomainMapping):
    """Ro=-0.751, beta=85 moving-domain mapping defaults."""

    def __init__(self, n=32, H=3, intervals=730, ro=-0.751, beta=85.0):
        super().__init__(
            n=n,
            H=H,
            intervals=intervals,
            ro=ro,
            beta=beta,
            Rin=400.0,
            reference_R=REFERENCE_R,
            reference_omega=REFERENCE_OMEGA,
            rout_bounds=(600.0, 880.0),
        )


class Metric(BranchMetric):
    def __init__(self, mapping, reference_R=REFERENCE_R, field_scale=0.1, omega_scale=1.0, R_scale=10.0):
        super().__init__(
            mapping,
            reference_R=reference_R,
            field_scale=field_scale,
            omega_scale=omega_scale,
            R_scale=R_scale,
        )


def correct(mapping, qref, y, mode, target, out, budget=1200.0, metric=None, tangent=None, max_newton=9):
    return correct_moving_domain(
        mapping, qref, y, mode, target, out, budget=budget, metric=metric,
        tangent=tangent, max_newton=max_newton, rout_bounds=(600.0, 880.0),
    )


def checks(out):
    return run_mapping_checks(Mapping(8, 3, 80), R=REFERENCE_R, omega=REFERENCE_OMEGA, out=out)


def request_worker(path):
    return run_request_worker(path, mapping_cls=Mapping, metric_cls=Metric, memory_limit_bytes=200 * 1024**3)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check")
    group.add_argument("--request")
    args = parser.parse_args()
    if args.check:
        print(json.dumps(checks(args.check)))
    else:
        request_worker(args.request)
