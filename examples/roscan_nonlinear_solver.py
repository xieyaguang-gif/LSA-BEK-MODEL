#!/usr/bin/env python3
"""Compatibility wrapper for the parameterized Ro-scan moving-domain BVP solver.

Canonical implementation lives in ``llsa.radial.moving_domain``.
"""
from __future__ import annotations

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
    BranchMetric as Metric,
    BudgetExpired,
    MovingDomainCorrector as Corrector,
    MovingDomainMapping,
    atomic_write_json as write,
    convection_action as convection,
    correct_moving_domain as correct,
    harmonic_energies as energies,
    linear_action as linear,
    norm,
    pack_harmonics as pack,
    run_request_worker,
    transfer_field as transfer,
    unpack_harmonics as unpack,
    verify_independent_physical as independent,
)


class Mapping(MovingDomainMapping):
    """Parameterized Ro-scan moving-domain mapping."""

    def __init__(self, n=32, H=4, intervals=730, ro=-0.751, beta=85.0, scale=1.0, Rin=None, reference_R=None):
        ref_R = 764.7635065091705 * float(scale) if reference_R is None else float(reference_R)
        super().__init__(
            n=n,
            H=H,
            intervals=intervals,
            ro=ro,
            beta=beta,
            scale=scale,
            Rin=Rin,
            reference_R=ref_R,
            reference_omega=80.31112435889007,
        )


def request_worker(path):
    return run_request_worker(path, mapping_cls=Mapping, metric_cls=Metric, memory_limit_bytes=200_000_000_000)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check")
    group.add_argument("--request")
    args = parser.parse_args()
    if args.check:
        raise SystemExit("Use roscan_nonlinear_checks.py for independent parameterized checks")
    request_worker(args.request)
