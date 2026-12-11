#!/usr/bin/env python3
"""Phase 1 (Quiet Single-Thread) CAF Manuscript Benchmarks.

Runs timing-sensitive single-thread benchmarks sequentially with zero competing jobs:
  1. Fine-mesh (N=40, Nr=1452, H=4, 2.14e6 DOFs) genuine pseudo-arclength
     (mode='arc') continuation step across the Ro=-0.5 turning point.
  2. Systematic preconditioner ablation (regularizing shift mu and 2x2 bordered
     Schur complement vs unbordered block-diagonal variants) on both a turning-point
     pseudo-arclength system and a near-neutral weak-amplitude system at Ro=-0.5.
"""
from __future__ import annotations

import os

for _k in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OMP_THREAD_LIMIT",
):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import gc
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llsa.linalg.factors import RowScaledSuperLU  # noqa: E402
from llsa.radial.moving_domain import (  # noqa: E402
    BranchMetric,
    MovingDomainCorrector,
    MovingDomainMapping,
    atomic_write_json,
    correct_moving_domain,
    mass_inner,
    norm,
    pack_harmonics,
    transfer_field,
    unpack_harmonics,
)

OUT_ROOT = ROOT / "results/caf_supplements_20261125/phase1_serial"
SCALE_M05 = 1.2316871309586535
RIN_M05 = 400.0 * SCALE_M05
REF_R_M05 = 853.7908829703481
REF_OMEGA = 80.31112435889007


def phase_align_packed(mapping: MovingDomainMapping, y_target: np.ndarray, y_other: np.ndarray) -> np.ndarray:
    """Rotate y_other in azimuth so its j=1 mode has zero quadrature phase wrt y_target."""
    p, *_ = mapping.at(y_target[-1], y_target[-2])
    qt = unpack_harmonics(y_target[:-2], mapping.nr, mapping.H, mapping.s)
    qo = unpack_harmonics(y_other[:-2], mapping.nr, mapping.H, mapping.s)
    ip = mass_inner(p, qt[:, mapping.H + 1], qo[:, mapping.H + 1])
    phi = np.angle(ip)
    if abs(phi) > 0.0:
        for j in range(1, mapping.H + 1):
            rot = np.exp(-1j * j * phi)
            qo[:, mapping.H + j] *= rot
            qo[:, mapping.H - j] = qo[:, mapping.H + j].conj()
    return np.r_[pack_harmonics(qo), y_other[-2], y_other[-1]]


def install_strict_metrics():
    orig = MovingDomainCorrector.metrics

    def strict_metrics(self, y):
        vals = orig(self, y)
        vals["historical_acceptance"] = vals["accepted"]
        vals["accepted"] = bool(
            vals["accepted"]
            and vals["relative_field_inf"] < 1e-9
            and vals["residual_over_fundamental_feedback"] < 1e-5
            and abs(vals["phase"]) < 1e-10
            and abs(vals["branch_constraint"]) < 1e-10
        )
        return vals

    MovingDomainCorrector.metrics = strict_metrics


def run_arc_n40_worker():
    """Child process for isolated peak-RSS measurement of N=40 mode='arc' fold traversal."""
    resource.setrlimit(resource.RLIMIT_AS, (180_000_000_000, 180_000_000_000))
    install_strict_metrics()

    out_dir = OUT_ROOT / "01_ro_m0p500_fold_arc_N40"
    mapping = MovingDomainMapping(
        n=40,
        H=4,
        intervals=1452,
        ro=-0.5,
        beta=109.0,
        scale=SCALE_M05,
        Rin=RIN_M05,
        reference_R=REF_R_M05,
        reference_omega=REF_OMEGA,
    )
    metric = BranchMetric(mapping)

    prev_path = ROOT / "results/prf_validation_recovery_20261111/05_ro_m0p500_fold_inner_left/result/fields.npz"
    curr_path = ROOT / "results/prf_validation_recovery_20261111/02_ro_m0p500_fold_02/result/fields.npz"

    y_curr = transfer_field(curr_path, mapping)
    y_prev_raw = transfer_field(prev_path, mapping)
    y_prev = phase_align_packed(mapping, y_curr, y_prev_raw)

    ds_secant = float(np.sqrt(metric.dot(y_curr - y_prev, y_curr - y_prev)))
    tangent = metric.tangent(y_prev, y_curr)
    # Step across the turning point onto the upper branch (~ +0.004 in A1)
    step_ds = 2.0 * ds_secant
    y_pred = y_curr + step_ds * tangent

    q_curr = unpack_harmonics(y_curr[:-2], mapping.nr, mapping.H, mapping.s)
    qref = q_curr[:, mapping.H + 1].copy()

    t0 = time.monotonic()
    y_sol, rec = correct_moving_domain(
        mapping,
        qref,
        y_pred,
        "arc",
        0.0,
        out_dir / "result",
        budget=7200.0,
        metric=metric,
        tangent=tangent,
        max_newton=10,
    )
    wall = time.monotonic() - t0
    peak_rss_bytes = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    if not rec.get("accepted"):
        raise RuntimeError(f"N=40 mode='arc' solve failed acceptance: {rec.get('failure')}")

    it0 = rec["iterations"][0]
    pre0 = it0["preconditioner"]
    factors0 = pre0["factors"]
    summary_entry = dict(
        ro=-0.5,
        beta=109,
        N=40,
        Nr=1452,
        H=4,
        mode="arc",
        dof=int(len(y_sol) - 2),
        augmented_dof=int(len(y_sol)),
        block_size=int(factors0[0]["size"]),
        num_blocks=int(len(factors0)),
        sum_matrix_nnz=int(sum(f["matrix_nnz"] for f in factors0)),
        sum_factor_nnz=int(sum(f["factor_nnz"] for f in factors0)),
        factor_seconds=float(sum(f["seconds"] for f in factors0)),
        total_newton_seconds=float(rec["seconds"]),
        wrapper_wall_seconds=float(wall),
        peak_rss_gib=float(peak_rss_bytes / (1024.0**3)),
        schur_cond=float(pre0["condition"]),
        jv_calls=int(rec["jv_calls"]),
        gmres_iters=[len(it["linear"]["history"]) for it in rec["iterations"] if "linear" in it],
        gmres_hist_iter0=it0["linear"]["history"],
        newton_res_inf=[it["residual_inf"] for it in rec["iterations"]],
        newton_rel_inf=[it["relative_field_inf"] for it in rec["iterations"]],
        independent=rec["independent"],
        continuation_geometry=dict(
            A1_prev=0.13035742890769442,
            Rout_prev=float(y_prev[-1]),
            omega_prev=float(y_prev[-2]),
            A1_curr=0.13235742890769442,
            Rout_curr=float(y_curr[-1]),
            omega_curr=float(y_curr[-2]),
            ds_secant=ds_secant,
            step_ds=step_ds,
            Rout_pred=float(y_pred[-1]),
            omega_pred=float(y_pred[-2]),
            A1_sol=float(rec["A1"]),
            Rout_sol=float(rec["Rout"]),
            omega_sol=float(rec["omega"]),
        ),
    )
    atomic_write_json(out_dir / "BENCHMARK_SUMMARY.json", summary_entry)
    print(
        f"[Phase1-1 DONE] N=40 mode='arc': Rout {y_prev[-1]:.4f} -> {y_curr[-1]:.4f} -> {rec['Rout']:.4f}, "
        f"A1={rec['A1']:.5f}, GMRES={summary_entry['gmres_iters']}, "
        f"t_fac={summary_entry['factor_seconds']:.1f}s, t_tot={summary_entry['total_newton_seconds']:.1f}s, "
        f"RSS={summary_entry['peak_rss_gib']:.2f} GiB, phys_res={rec['independent']['residual_inf']:.2e}",
        flush=True,
    )


def evaluate_preconditioner_variant(
    corrector: MovingDomainCorrector,
    J: LinearOperator,
    cols: np.ndarray,
    rows: np.ndarray,
    f: np.ndarray,
    *,
    mu: float,
    border_mode: str,
):
    """Run right-preconditioned GMRES on J * step = -f for a given (mu, border_mode)."""
    t_fac0 = time.monotonic()
    factors = []
    for j, A in enumerate(corrector.blocks):
        shift = (mu * sparse.diags(corrector.bdiag.ravel())) if (j == 1 and mu != 0.0) else 0
        factors.append(RowScaledSuperLU(A + shift, label=f"H{j}"))
    t_fac = time.monotonic() - t_fac0

    def solve_fields(rhs):
        q = unpack_harmonics(rhs, corrector.nr, corrector.h, corrector.s)
        v = np.zeros_like(q)
        for j, fac in enumerate(factors):
            z = q[:, corrector.h + j].ravel()
            v[:, corrector.h + j] = fac.solve(z.real if j == 0 else z).reshape(corrector.nr, corrector.s)
            if j:
                v[:, corrector.h - j] = v[:, corrector.h + j].conj()
        return pack_harmonics(v)

    t_setup0 = time.monotonic()
    if border_mode == "exact_schur":
        Z = np.stack([solve_fields(cols[:, k]) for k in range(2)], axis=1)
        schur = rows[:, -2:] - rows[:, :-2] @ Z
        schur_cond = float(np.linalg.cond(schur))

        def p_mv(rhs):
            x = solve_fields(rhs[:-2] * corrector.fscale)
            c = np.linalg.solve(schur, rhs[-2:] - rows[:, :-2] @ x)
            return np.r_[x - Z @ c, c]

    elif border_mode == "identity_border":
        schur_cond = None

        def p_mv(rhs):
            x = solve_fields(rhs[:-2] * corrector.fscale)
            return np.r_[x, rhs[-2:]]

    elif border_mode == "one_way_upper":
        Z = np.stack([solve_fields(cols[:, k]) for k in range(2)], axis=1)
        schur_cond = None

        def p_mv(rhs):
            x = solve_fields(rhs[:-2] * corrector.fscale)
            c = rhs[-2:]
            return np.r_[x - Z @ c, c]

    else:
        raise ValueError(f"Unknown border_mode: {border_mode}")
    t_setup = time.monotonic() - t_setup0

    P = LinearOperator((len(f), len(f)), matvec=p_mv, dtype=float)
    history = []
    corrector.jv_calls = 0
    t_gmres0 = time.monotonic()
    z, info = gmres(
        LinearOperator(J.shape, matvec=lambda v: J @ (P @ v), dtype=float),
        -f,
        rtol=2e-7,
        atol=0.0,
        restart=45,
        maxiter=4,
        callback=lambda r: history.append(float(r)),
        callback_type="pr_norm",
    )
    t_gmres = time.monotonic() - t_gmres0
    step = P @ z
    rel_orig = float(norm(J @ step + f) / norm(f))

    for fac in factors:
        fac.close()
    del factors, P
    gc.collect()

    return dict(
        mu=float(mu),
        border_mode=border_mode,
        factor_seconds=float(t_fac),
        border_setup_seconds=float(t_setup),
        gmres_seconds=float(t_gmres),
        total_step_seconds=float(t_fac + t_setup + t_gmres),
        gmres_info=int(info),
        converged=bool(info == 0 and rel_orig <= 0.1),
        gmres_iters=int(len(history)),
        jv_calls=int(corrector.jv_calls),
        schur_cond=schur_cond,
        relative_original_residual=rel_orig,
        final_pr_norm=float(history[-1]) if history else None,
        gmres_history=history,
    )


def run_preconditioner_ablation():
    out_dir = OUT_ROOT / "02_preconditioner_ablation"
    out_dir.mkdir(parents=True, exist_ok=True)

    mapping = MovingDomainMapping(
        n=32,
        H=4,
        intervals=862,
        ro=-0.5,
        beta=109.0,
        scale=SCALE_M05,
        Rin=RIN_M05,
        reference_R=REF_R_M05,
        reference_omega=REF_OMEGA,
    )
    metric = BranchMetric(mapping)

    # Case A: Turning-point pseudo-arclength step (N=32, Nr=862, H=4, 924,066 DOFs)
    p1 = ROOT / "results/ro_scan_20261101/S2/ro_m0p500/attempts/fold_H4_01/result/fields.npz"
    p2 = ROOT / "results/ro_scan_20261101/S2/ro_m0p500/attempts/fold_H4_02/result/fields.npz"
    y2 = transfer_field(p2, mapping)
    y1 = phase_align_packed(mapping, y2, transfer_field(p1, mapping))
    ds = float(np.sqrt(metric.dot(y2 - y1, y2 - y1)))
    tangent = metric.tangent(y1, y2)
    y_arc_pred = y2 + 2.0 * ds * tangent
    q2 = unpack_harmonics(y2[:-2], mapping.nr, mapping.H, mapping.s)
    qref_arc = q2[:, mapping.H + 1].copy()

    corr_arc = MovingDomainCorrector(mapping, qref_arc, y_arc_pred, "arc", 0.0, budget=7200.0, metric=metric, tangent=tangent)
    f_arc = corr_arc.residual(y_arc_pred)
    J_arc, cols_arc, rows_arc = corr_arc.jacobian(y_arc_pred)

    # Case B: Near-neutral weak-amplitude step (seed_0 at A1=0.0064 -> target A1=0.0090, Rout=853.758 vs Rout_c=853.791)
    p_seed = ROOT / "results/ro_scan_20261101/S2/ro_m0p500/attempts/seed_0/result/fields.npz"
    y_seed = transfer_field(p_seed, mapping)
    q_seed = unpack_harmonics(y_seed[:-2], mapping.nr, mapping.H, mapping.s)
    qref_seed = q_seed[:, mapping.H + 1].copy()
    p_phys, *_ = mapping.at(y_seed[-1], y_seed[-2])
    target_a1 = 0.0090
    scale_fac = target_a1 / np.sqrt(
        float(mass_inner(p_phys, q_seed[:, mapping.H + 1], q_seed[:, mapping.H + 1]).real)
    )
    q_weak = q_seed.copy()
    for j in range(mapping.H + 1):
        q_weak[:, mapping.H + j] *= scale_fac ** (2 if j == 0 else j)
        if j:
            q_weak[:, mapping.H - j] = q_weak[:, mapping.H + j].conj()
    y_weak_pred = np.r_[pack_harmonics(q_weak), y_seed[-2], y_seed[-1]]

    corr_weak = MovingDomainCorrector(mapping, qref_seed, y_weak_pred, "energy", target_a1, budget=7200.0)
    f_weak = corr_weak.residual(y_weak_pred)
    J_weak, cols_weak, rows_weak = corr_weak.jacobian(y_weak_pred)

    mu_values = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20, 0.50]
    results = {
        "dof": int(len(y_arc_pred) - 2),
        "augmented_dof": int(len(y_arc_pred)),
        "ro": -0.5,
        "beta": 109,
        "N": 32,
        "Nr": 862,
        "H": 4,
        "fold_arc_mu_sweep": [],
        "near_neutral_mu_sweep": [],
        "fold_arc_border_ablation_mu0p02": [],
        "near_neutral_border_ablation_mu0p02": [],
    }

    for mu in mu_values:
        r_a = evaluate_preconditioner_variant(corr_arc, J_arc, cols_arc, rows_arc, f_arc, mu=mu, border_mode="exact_schur")
        results["fold_arc_mu_sweep"].append(r_a)
        print(
            f"[Fold arc mu={mu:g}] iters={r_a['gmres_iters']}, cond(S_B)={r_a['schur_cond']:.2f}, "
            f"rel_orig={r_a['relative_original_residual']:.2e}, t_tot={r_a['total_step_seconds']:.2f}s",
            flush=True,
        )

        r_w = evaluate_preconditioner_variant(corr_weak, J_weak, cols_weak, rows_weak, f_weak, mu=mu, border_mode="exact_schur")
        results["near_neutral_mu_sweep"].append(r_w)
        print(
            f"[Near-neutral mu={mu:g}] iters={r_w['gmres_iters']}, cond(S_B)={r_w['schur_cond']:.2f}, "
            f"rel_orig={r_w['relative_original_residual']:.2e}, t_tot={r_w['total_step_seconds']:.2f}s",
            flush=True,
        )

    for bmode in ("exact_schur", "one_way_upper", "identity_border"):
        r_a = evaluate_preconditioner_variant(corr_arc, J_arc, cols_arc, rows_arc, f_arc, mu=0.02, border_mode=bmode)
        results["fold_arc_border_ablation_mu0p02"].append(r_a)
        print(
            f"[Fold arc border={bmode}] info={r_a['gmres_info']}, iters={r_a['gmres_iters']}, "
            f"rel_orig={r_a['relative_original_residual']:.2e}",
            flush=True,
        )

        r_w = evaluate_preconditioner_variant(corr_weak, J_weak, cols_weak, rows_weak, f_weak, mu=0.02, border_mode=bmode)
        results["near_neutral_border_ablation_mu0p02"].append(r_w)
        print(
            f"[Near-neutral border={bmode}] info={r_w['gmres_info']}, iters={r_w['gmres_iters']}, "
            f"rel_orig={r_w['relative_original_residual']:.2e}",
            flush=True,
        )

    atomic_write_json(out_dir / "ABLA_SUMMARY.json", results)
    print("[Phase1-2 DONE] Preconditioner ablation saved.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arc-worker", action="store_true")
    args = parser.parse_args()
    if args.arc_worker:
        run_arc_n40_worker()
        return

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # 1. Run isolated N=40 mode='arc' benchmark subprocess first
    arc_summary = OUT_ROOT / "01_ro_m0p500_fold_arc_N40/BENCHMARK_SUMMARY.json"
    if not arc_summary.exists():
        subprocess.run([sys.executable, "-B", __file__, "--arc-worker"], check=True)
    else:
        print("[Phase1-1 SKIP] Already completed:", arc_summary, flush=True)

    # 2. Run preconditioner mu + Schur-complement ablation sequentially
    abla_summary = OUT_ROOT / "02_preconditioner_ablation/ABLA_SUMMARY.json"
    if not abla_summary.exists():
        run_preconditioner_ablation()
    else:
        print("[Phase1-2 SKIP] Already completed:", abla_summary, flush=True)


if __name__ == "__main__":
    main()
