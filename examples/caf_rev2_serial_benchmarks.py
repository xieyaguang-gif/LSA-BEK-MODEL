#!/usr/bin/env python3
"""Controlled Serial Solver Benchmarks for CAF Major Revision (Phase 1).

Runs strictly single-threaded BLAS/SuperLU benchmarks with no competing jobs:
  1A. Controlled Nr scaling (Nr in {600, 862, 1200, 1600}) at fixed physical state
      (Ro=-0.5, beta=109, Rout=849.57336, N=32, H=4), recording template setup,
      Kronecker assembly, SuperLU factorization, Schur setup, GMRES solve, total
      wall time, fill ratio, GMRES counts, and pressure checkerboard diagnostics (V10).
  1B. Controlled harmonic truncation sweep (H in {3, 4, 5}) at the identical state
      (N=32, Nr=862).
  1C. Algorithmic baselines:
      - Analytical vs central finite-difference dR/dRout (cost & iterations).
      - Unpreconditioned GMRES (60-iter stagnation check).
      - Exact Hopf-point test (Rout = Rout_c, omega = omega_L, A1 = 1e-6) for mu=0 vs 0.02.
      - Border preconditioning (exact_schur, one_way_upper, identity_border) recording
        BOTH SciPy pr_norm AND true relative residual ||J step_k + f|| / ||f|| at every iter.
  1D. Genuine multi-step pseudo-arclength (mode='arc') fold traversal starting strictly
      on the lower branch (below the fold vertex):
      - 7 consecutive mode='arc' steps at N=32, Nr=862, H=4.
      - 3 consecutive mode='arc' steps at N=40, Nr=1452, H=4 starting from A1=0.1284, 0.1304.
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

import gc
import json
import shutil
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
    convection_action,
    correct_moving_domain,
    harmonic_energies,
    linear_action,
    mass_inner,
    mass_norm,
    norm,
    pack_harmonics,
    transfer_field,
    unpack_harmonics,
)

OUT_ROOT = ROOT / "results/caf_rev2_20261206/serial_benchmarks"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

SCALE_M05 = 1.2316871309586535
RIN_M05 = 400.0 * SCALE_M05
REF_R_M05 = 853.7908829703481
REF_OMEGA_M05 = 80.31112435889007
ROUT_INTERIOR = 849.5733626621944


def phase_align(mapping: MovingDomainMapping, y_ref: np.ndarray, y_other: np.ndarray) -> np.ndarray:
    p, *_ = mapping.at(y_ref[-1], y_ref[-2])
    qr = unpack_harmonics(y_ref[:-2], mapping.nr, mapping.H, mapping.s)
    qo = unpack_harmonics(y_other[:-2], mapping.nr, mapping.H, mapping.s)
    phi = float(np.angle(mass_inner(p, qr[:, mapping.H + 1], qo[:, mapping.H + 1])))
    if abs(phi) > 0.0:
        for j in range(1, mapping.H + 1):
            rot = np.exp(-1j * j * phi)
            qo[:, mapping.H + j] *= rot
            qo[:, mapping.H - j] = qo[:, mapping.H + j].conj()
    return np.r_[pack_harmonics(qo), y_other[-2], y_other[-1]]


def pressure_checkerboard_metrics(mapping: MovingDomainMapping, y: np.ndarray) -> dict:
    """Quantify radial checkerboard energy and smoothness of pressure harmonics (V10)."""
    q = unpack_harmonics(y[:-2], mapping.nr, mapping.H, mapping.s)
    m = mapping.m  # N+1 wall-normal nodes
    # Layout per radius: 4 blocks of length m -> u, v, w, pi
    alt = (-1.0) ** np.arange(mapping.nr)
    alt = alt / np.linalg.norm(alt)
    out = {}
    for j in (0, 1):
        pi = q[:, mapping.H + j, 3 * m : 4 * m]  # shape (nr, m)
        # Interior radial slice excluding first/last 5 nodes
        pi_int = pi[5:-5, :-1]  # exclude z=inf
        alt_int = (-1.0) ** np.arange(pi_int.shape[0])
        alt_int = alt_int / np.linalg.norm(alt_int)
        proj = np.linalg.norm(alt_int @ pi_int)
        total = float(np.linalg.norm(pi_int))
        # Also second-difference roughness normalized by L2 norm
        d2 = np.diff(pi_int, n=2, axis=0)
        rough = float(np.linalg.norm(d2) / max(total, 1e-30))
        out[f"j{j}"] = dict(
            checkerboard_ratio=float(proj / max(total, 1e-30)),
            d2_over_norm=rough,
            max_abs_pi=float(np.max(np.abs(pi_int))),
        )
    return out


def timed_fixed_rout_solve(mapping: MovingDomainMapping, y_init: np.ndarray, target_rout: float, label: str) -> dict:
    """Time template setup, assembly, LU, Schur, and GMRES on a fixed-Rout solve."""
    # Separate single-step breakdown on y_init
    q0 = unpack_harmonics(y_init[:-2], mapping.nr, mapping.H, mapping.s)
    qref = q0[:, mapping.H + 1].copy()
    p_init, *_ = mapping.at(y_init[-1], y_init[-2])
    qref = qref / mass_norm(p_init, qref)

    t_asm0 = time.monotonic()
    p_chk, blocks, bdiag, _ = mapping.at(y_init[-1], y_init[-2])
    t_asm = time.monotonic() - t_asm0

    nnz_a = int(sum(A.nnz for A in blocks))
    t_fac0 = time.monotonic()
    factors = []
    for j, A in enumerate(blocks):
        shift = (0.02 * sparse.diags(bdiag.ravel())) if j == 1 else 0
        factors.append(RowScaledSuperLU(A + shift, label=f"H{j}"))
    t_fac = time.monotonic() - t_fac0
    nnz_lu = int(sum(f.info["factor_nnz"] for f in factors))
    for f in factors:
        f.close()
    del factors, blocks
    gc.collect()

    # Now full Newton solve with deterministic 1e-3 amplitude perturbation on y_init
    q_pert = q0.copy()
    for j in range(mapping.H + 1):
        q_pert[:, mapping.H + j] *= 1.0 + 1e-3 * (2 if j == 0 else j)
        if j:
            q_pert[:, mapping.H - j] = q_pert[:, mapping.H + j].conj()
    y_start = np.r_[pack_harmonics(q_pert), y_init[-2] * (1.0 + 2e-5), target_rout]

    run_dir = OUT_ROOT / "runs" / label
    if run_dir.exists():
        shutil.rmtree(run_dir)
    t0 = time.monotonic()
    y_sol, rec_sol = correct_moving_domain(
        mapping,
        qref,
        y_start,
        "Rout",
        target_rout,
        run_dir,
        budget=1800.0,
    )
    if not rec_sol.get("accepted"):
        raise RuntimeError(f"{label} not accepted: {rec_sol.get('failure')}")
    t_tot = time.monotonic() - t0
    iters = rec_sol["iterations"]
    p_end, *_ = mapping.at(y_sol[-1], y_sol[-2])
    q_end = unpack_harmonics(y_sol[:-2], mapping.nr, mapping.H, mapping.s)
    e_end = harmonic_energies(p_end, q_end)

    rec = dict(
        label=label,
        N=mapping.n,
        Nr=mapping.intervals,
        H=mapping.H,
        ndof=int(len(y_sol) - 2),
        nnz_A=nnz_a,
        nnz_LU=nnz_lu,
        fill_ratio=float(nnz_lu / nnz_a),
        t_asm_one=float(t_asm),
        t_fac_one=float(t_fac),
        t_tot=float(t_tot),
        accepted=bool(rec_sol["accepted"]),
        newton_steps=int(len(iters)),
        gmres_iters=[int(len(h["linear"]["history"])) for h in iters if "linear" in h],
        factor_seconds=[float(sum(f["seconds"] for f in h["preconditioner"]["factors"])) for h in iters if "preconditioner" in h],
        final_rel_inf=float(rec_sol.get("relative_field_inf", np.nan)),
        final_A1=float(np.sqrt(e_end[1])),
        final_omega=float(y_sol[-2]),
        pressure_checkerboard=pressure_checkerboard_metrics(mapping, y_sol),
    )
    print(
        f"[{label}] ndof={rec['ndof']:,} t_asm={t_asm:.3f}s t_fac={t_fac:.2f}s "
        f"t_tot={t_tot:.2f}s fill={rec['fill_ratio']:.2f} gmres={rec['gmres_iters']} "
        f"pi_cb_j0={rec['pressure_checkerboard']['j0']['checkerboard_ratio']:.2e}",
        flush=True,
    )
    return rec


def run_1a_1b_controlled_scaling() -> dict:
    done_1ab = OUT_ROOT / "1a_1b_controlled_scaling.json"
    if done_1ab.exists():
        print("[1A/1B] Reusing completed 1a_1b_controlled_scaling.json", flush=True)
        return json.loads(done_1ab.read_text())
    seed_npz = ROOT / "results/caf_supplements_20261125/phase2_parallel/conv_radial_N32_H4_Nr1200/result/fields.npz"
    out = {"controlled_Nr": [], "controlled_H": []}

    # 1A: fixed N=32, H=4, Nr in {600, 862, 1200, 1600}
    for nr in (600, 862, 1200, 1600):
        t_tpl0 = time.monotonic()
        mp = MovingDomainMapping(
            n=32, H=4, intervals=nr, ro=-0.5, beta=109.0,
            scale=SCALE_M05, Rin=RIN_M05, reference_R=REF_R_M05, reference_omega=REF_OMEGA_M05,
        )
        t_tpl = time.monotonic() - t_tpl0
        y0 = transfer_field(seed_npz, mp)
        rec = timed_fixed_rout_solve(mp, y0, ROUT_INTERIOR, f"Nr_{nr}_H4")
        rec["t_template_init"] = float(t_tpl)
        out["controlled_Nr"].append(rec)
        gc.collect()

    # 1B: fixed N=32, Nr=862, H in {3, 4, 5}
    seed_h5 = ROOT / "results/prf_validation_recovery_20261111/01_ro_m0p500_interior/result/fields.npz"
    for h_ord in (3, 4, 5):
        t_tpl0 = time.monotonic()
        mp = MovingDomainMapping(
            n=32, H=h_ord, intervals=862, ro=-0.5, beta=109.0,
            scale=SCALE_M05, Rin=RIN_M05, reference_R=REF_R_M05, reference_omega=REF_OMEGA_M05,
        )
        t_tpl = time.monotonic() - t_tpl0
        y0 = transfer_field(seed_h5, mp)
        rec = timed_fixed_rout_solve(mp, y0, ROUT_INTERIOR, f"Nr_862_H{h_ord}")
        rec["t_template_init"] = float(t_tpl)
        out["controlled_H"].append(rec)
        gc.collect()

    atomic_write_json(OUT_ROOT / "1a_1b_controlled_scaling.json", out)
    return out


def eval_gmres_with_true_residual(
    corr: MovingDomainCorrector,
    J: LinearOperator,
    cols: np.ndarray,
    rows: np.ndarray,
    f: np.ndarray,
    *,
    mu: float,
    border_mode: str,
    restart: int = 45,
    maxiter: int = 4,
    preconditioned: bool = True,
) -> dict:
    """Run GMRES recording BOTH pr_norm and exact true residual ||J step_k + f|| / ||f||."""
    t_fac0 = time.monotonic()
    factors = []
    if preconditioned:
        for j, A in enumerate(corr.blocks):
            shift = (mu * sparse.diags(corr.bdiag.ravel())) if (j == 1 and mu != 0.0) else 0
            factors.append(RowScaledSuperLU(A + shift, label=f"H{j}"))
    t_fac = time.monotonic() - t_fac0

    def solve_fields(rhs):
        q = unpack_harmonics(rhs, corr.nr, corr.h, corr.s)
        v = np.zeros_like(q)
        for j, fac in enumerate(factors):
            z = q[:, corr.h + j].ravel()
            v[:, corr.h + j] = fac.solve(z.real if j == 0 else z).reshape(corr.nr, corr.s)
            if j:
                v[:, corr.h - j] = v[:, corr.h + j].conj()
        return pack_harmonics(v)

    t_setup0 = time.monotonic()
    schur_cond = None
    if not preconditioned:
        def p_mv(rhs):
            return rhs
    elif border_mode == "exact_schur":
        Z = np.stack([solve_fields(cols[:, k]) for k in range(2)], axis=1)
        schur = rows[:, -2:] - rows[:, :-2] @ Z
        schur_cond = float(np.linalg.cond(schur))
        def p_mv(rhs):
            x = solve_fields(rhs[:-2] * corr.fscale)
            c = np.linalg.solve(schur, rhs[-2:] - rows[:, :-2] @ x)
            return np.r_[x - Z @ c, c]
    elif border_mode == "one_way_upper":
        Z = np.stack([solve_fields(cols[:, k]) for k in range(2)], axis=1)
        def p_mv(rhs):
            x = solve_fields(rhs[:-2] * corr.fscale)
            c = rhs[-2:]
            return np.r_[x - Z @ c, c]
    elif border_mode == "identity_border":
        def p_mv(rhs):
            x = solve_fields(rhs[:-2] * corr.fscale)
            return np.r_[x, rhs[-2:]]
    else:
        raise ValueError(border_mode)
    t_setup = time.monotonic() - t_setup0

    P = LinearOperator((len(f), len(f)), matvec=p_mv, dtype=float)
    Aop = LinearOperator(J.shape, matvec=lambda v: J @ (P @ v), dtype=float)
    nf = float(norm(f))

    # First run with callback_type='pr_norm' to measure clean wall time and pr_norm
    pr_hist = []
    t_g0 = time.monotonic()
    z_sol, info = gmres(
        Aop, -f, rtol=2e-7, atol=0.0, restart=restart, maxiter=maxiter,
        callback=lambda r: pr_hist.append(float(r)), callback_type="pr_norm",
    )
    t_gmres = time.monotonic() - t_g0
    step = P @ z_sol
    final_true_rel = float(norm(J @ step + f) / nf)

    # Also capture true residual history using callback_type='x' (only when <= 45 iters)
    true_hist = []
    if preconditioned and len(pr_hist) <= 45:
        def cb_x(xk):
            s = P @ xk
            true_hist.append(float(norm(J @ s + f) / nf))
        gmres(Aop, -f, rtol=2e-7, atol=0.0, restart=restart, maxiter=maxiter, callback=cb_x, callback_type="x")

    for fac in factors:
        fac.close()
    del factors, P, Aop
    gc.collect()

    return dict(
        mu=float(mu),
        border_mode=border_mode if preconditioned else "unpreconditioned",
        factor_seconds=float(t_fac),
        border_setup_seconds=float(t_setup),
        gmres_seconds=float(t_gmres),
        gmres_info=int(info),
        gmres_iters=int(len(pr_hist)),
        schur_cond=schur_cond,
        rhs_norm=nf,
        final_true_rel_res=final_true_rel,
        pr_norm_history=pr_hist,
        true_rel_history=true_hist,
    )


def run_1c_baselines() -> dict:
    mp = MovingDomainMapping(
        n=32, H=4, intervals=862, ro=-0.5, beta=109.0,
        scale=SCALE_M05, Rin=RIN_M05, reference_R=REF_R_M05, reference_omega=REF_OMEGA_M05,
    )
    metric = BranchMetric(mp)
    out = {}

    # 1. Analytical vs FD dR/dRout timing on fold state
    p1 = ROOT / "results/ro_scan_20261101/S2/ro_m0p500/attempts/fold_H4_01/result/fields.npz"
    p2 = ROOT / "results/ro_scan_20261101/S2/ro_m0p500/attempts/fold_H4_02/result/fields.npz"
    y2 = transfer_field(p2, mp)
    y1 = phase_align(mp, y2, transfer_field(p1, mp))
    ds = float(np.sqrt(metric.dot(y2 - y1, y2 - y1)))
    tan = metric.tangent(y1, y2)
    y_pred = y2 + 2.0 * ds * tan
    q2 = unpack_harmonics(y2[:-2], mp.nr, mp.H, mp.s)
    p2_phys, *_ = mp.at(y2[-1], y2[-2])
    qref = q2[:, mp.H + 1] / mass_norm(p2_phys, q2[:, mp.H + 1])

    # Analytical dR/dRout time
    t0 = time.monotonic()
    p_a, blocks_a, _, dblocks_a = mp.at(y_pred[-1], y_pred[-2], derivative=True)
    q_pred = unpack_harmonics(y_pred[:-2], mp.nr, mp.H, mp.s)
    c_ana = pack_harmonics(linear_action(dblocks_a, q_pred, mp.H) + mp.convection_R(p_a, q_pred))
    t_ana = time.monotonic() - t0

    # Central FD dR/dRout time
    h_fd = 1e-2
    t0 = time.monotonic()
    pp, bp, *_ = mp.at(y_pred[-1] + h_fd, y_pred[-2])
    pm, bm, *_ = mp.at(y_pred[-1] - h_fd, y_pred[-2])
    rp = pack_harmonics(linear_action(bp, q_pred, mp.H) + convection_action(pp, q_pred))
    rm = pack_harmonics(linear_action(bm, q_pred, mp.H) + convection_action(pm, q_pred))
    c_fd = (rp - rm) / (2.0 * h_fd)
    t_fd = time.monotonic() - t0
    rel_diff_fd = float(norm(c_ana - c_fd) / norm(c_ana))
    out["dR_dRout_cost"] = dict(
        t_analytical_s=float(t_ana),
        t_central_fd_s=float(t_fd),
        speedup=float(t_fd / max(t_ana, 1e-9)),
        rel_diff_at_h0p01=rel_diff_fd,
    )
    print(f"[1C dR/dRout] t_ana={t_ana:.3f}s vs t_fd={t_fd:.3f}s (diff={rel_diff_fd:.2e})", flush=True)

    # 2. Unpreconditioned GMRES vs Preconditioned on fold step
    corr_arc = MovingDomainCorrector(mp, qref, y_pred, "arc", 0.0, budget=1800.0, metric=metric, tangent=tan)
    f_arc = corr_arc.residual(y_pred)
    J_arc, cols_arc, rows_arc = corr_arc.jacobian(y_pred)
    unprec = eval_gmres_with_true_residual(
        corr_arc, J_arc, cols_arc, rows_arc, f_arc, mu=0.0, border_mode="none",
        restart=60, maxiter=1, preconditioned=False,
    )
    out["unpreconditioned_fold_60"] = unprec
    print(f"[1C unprec] iters={unprec['gmres_iters']} final_rel={unprec['final_true_rel_res']:.3e}", flush=True)

    # 2b. Border ablation with TRUE residual history on fold step
    out["fold_arc_true_residual_border"] = []
    for bm_name in ("exact_schur", "one_way_upper", "identity_border"):
        res = eval_gmres_with_true_residual(corr_arc, J_arc, cols_arc, rows_arc, f_arc, mu=0.02, border_mode=bm_name)
        out["fold_arc_true_residual_border"].append(res)
        print(
            f"[1C fold border {bm_name}] iters={res['gmres_iters']} final_pr={res['pr_norm_history'][-1]:.2e} "
            f"final_true={res['final_true_rel_res']:.2e}",
            flush=True,
        )

    # 3. Border ablation with TRUE residual history on near-neutral step (V7)
    p_seed = ROOT / "results/ro_scan_20261101/S2/ro_m0p500/attempts/seed_0/result/fields.npz"
    y_seed = transfer_field(p_seed, mp)
    q_seed = unpack_harmonics(y_seed[:-2], mp.nr, mp.H, mp.s)
    p_s, *_ = mp.at(y_seed[-1], y_seed[-2])
    qref_s = q_seed[:, mp.H + 1] / mass_norm(p_s, q_seed[:, mp.H + 1])
    target_a1 = 0.0090
    s_fac = target_a1 / mass_norm(p_s, q_seed[:, mp.H + 1])
    q_w = q_seed.copy()
    for j in range(mp.H + 1):
        q_w[:, mp.H + j] *= s_fac ** (2 if j == 0 else j)
        if j:
            q_w[:, mp.H - j] = q_w[:, mp.H + j].conj()
    y_w = np.r_[pack_harmonics(q_w), y_seed[-2], y_seed[-1]]
    corr_w = MovingDomainCorrector(mp, qref_s, y_w, "energy", target_a1, budget=1800.0)
    f_w = corr_w.residual(y_w)
    J_w, cols_w, rows_w = corr_w.jacobian(y_w)

    out["near_neutral_true_residual_border"] = []
    for bm_name in ("exact_schur", "one_way_upper", "identity_border"):
        res = eval_gmres_with_true_residual(corr_w, J_w, cols_w, rows_w, f_w, mu=0.02, border_mode=bm_name)
        out["near_neutral_true_residual_border"].append(res)
        print(
            f"[1C border {bm_name}] iters={res['gmres_iters']} final_pr={res['pr_norm_history'][-1]:.2e} "
            f"final_true={res['final_true_rel_res']:.2e} true_at_10={res['true_rel_history'][9] if len(res['true_rel_history'])>=10 else None}",
            flush=True,
        )

    # 4. Exact Hopf-point test (Rout = Rout_c, omega = omega_L, A1 = 1e-6) for mu=0 vs 0.02 (V6)
    neut_npz = ROOT / "results/caf_supplements_20261125/phase2_parallel/sponge_fold_S14_W40s"
    # Use neutral state at S=28, N=32 from ro_scan_20261101/S1/ro_m0p500/N32/neutral_state.npz
    neut_path = ROOT / "results/ro_scan_20261101/S1/ro_m0p500/N32/neutral_state.npz"
    if neut_path.exists():
        nd = np.load(neut_path, allow_pickle=False)
        rout_c = float(nd["radii"][-1])
        omega_c = float(nd["omega_c"])
        v_raw = nd["q"] if "q" in nd else nd["q1"]
        nr_old = len(nd["radii"])
        v_old = v_raw.reshape(nr_old, mp.s)
        xi_old = np.linspace(0.0, 1.0, nr_old)
        v_new = np.empty((mp.nr, mp.s), dtype=complex)
        for col in range(mp.s):
            v_new[:, col] = np.interp(mp.xi, xi_old, v_old[:, col].real) + 1j * np.interp(mp.xi, xi_old, v_old[:, col].imag)
        p_c, blocks_c, bdiag_c, _ = mp.at(rout_c, omega_c)
        v_new = v_new / mass_norm(p_c, v_new)
        q_hopf = np.zeros((mp.nr, 2 * mp.H + 1, mp.s), dtype=complex)
        a1_hopf = 1e-6
        q_hopf[:, mp.H + 1] = a1_hopf * v_new
        q_hopf[:, mp.H - 1] = q_hopf[:, mp.H + 1].conj()
        y_hopf = np.r_[pack_harmonics(q_hopf), omega_c, rout_c]
        corr_h = MovingDomainCorrector(mp, v_new, y_hopf, "energy", 2.0 * a1_hopf, budget=1800.0)
        f_h = corr_h.residual(y_hopf)
        J_h, cols_h, rows_h = corr_h.jacobian(y_hopf)

        out["exact_hopf_mu_test"] = []
        for mu_val in (0.0, 1e-4, 0.02):
            try:
                res = eval_gmres_with_true_residual(corr_h, J_h, cols_h, rows_h, f_h, mu=mu_val, border_mode="exact_schur")
                # Also test sensitivity of P1 solve norm on eigenmode
                shift = (mu_val * sparse.diags(bdiag_c.ravel())) if mu_val != 0.0 else 0
                fac1 = RowScaledSuperLU(blocks_c[1] + shift, label="H1_hopf")
                sol_eig = fac1.solve(v_new.ravel())
                p1_inv_norm = float(norm(sol_eig) / norm(v_new.ravel()))
                fac1.close()
                res["p1_inv_eig_gain"] = p1_inv_norm
                res["status"] = "ok"
            except Exception as exc:
                res = dict(mu=float(mu_val), status=f"failed: {exc}")
            out["exact_hopf_mu_test"].append(res)
            print(f"[1C Hopf mu={mu_val}] {res.get('status')} iters={res.get('gmres_iters')} gain={res.get('p1_inv_eig_gain')} true={res.get('final_true_rel_res')}", flush=True)
    else:
        out["exact_hopf_mu_test"] = "neutral_state.npz not found"

    atomic_write_json(OUT_ROOT / "1c_baselines.json", out)
    return out


def run_1d_multistep_arclength() -> dict:
    out = {"N32_multistep": [], "N40_multistep": []}

    # --- N=32: 7 consecutive mode='arc' steps starting strictly on lower branch (A1=0.118, 0.122) ---
    mp32 = MovingDomainMapping(
        n=32, H=4, intervals=862, ro=-0.5, beta=109.0,
        scale=SCALE_M05, Rin=RIN_M05, reference_R=REF_R_M05, reference_omega=REF_OMEGA_M05,
    )
    met32 = BranchMetric(mp32)
    seed32 = ROOT / "results/ro_scan_20261101/S2/ro_m0p500/attempts/fold_H4_01/result/fields.npz"
    y_base = transfer_field(seed32, mp32)
    q_base = unpack_harmonics(y_base[:-2], mp32.nr, mp32.H, mp32.s)
    p_base, *_ = mp32.at(y_base[-1], y_base[-2])
    qref32 = q_base[:, mp32.H + 1] / mass_norm(p_base, q_base[:, mp32.H + 1])

    def clean_dir(p: Path) -> Path:
        if p.exists():
            shutil.rmtree(p)
        return p

    # Converge two strict lower-branch anchors at A1 = 0.118 and 0.122
    y_prev, rec_a = correct_moving_domain(mp32, qref32, y_base, "energy", 0.118, clean_dir(OUT_ROOT / "runs/n32_anchor_0"), budget=1800.0)
    y_curr, rec_b = correct_moving_domain(mp32, qref32, y_prev, "energy", 0.122, clean_dir(OUT_ROOT / "runs/n32_anchor_1"), budget=1800.0)

    def summarize_state(mp, y, tag, rec_obj=None):
        p, *_ = mp.at(y[-1], y[-2])
        q = unpack_harmonics(y[:-2], mp.nr, mp.H, mp.s)
        a1 = float(np.sqrt(harmonic_energies(p, q)[1]))
        rec = dict(tag=tag, A1=a1, Rout=float(y[-1]), omega=float(y[-2]))
        if rec_obj is not None:
            iters = rec_obj["iterations"]
            rec.update(
                accepted=bool(rec_obj["accepted"]),
                newton_steps=len(iters),
                gmres_iters=[int(len(h["linear"]["history"])) for h in iters if "linear" in h],
                rel_inf=float(rec_obj.get("relative_field_inf", np.nan)),
            )
        return rec

    out["N32_multistep"].append(summarize_state(mp32, y_prev, "anchor_lower_0", rec_a))
    out["N32_multistep"].append(summarize_state(mp32, y_curr, "anchor_lower_1", rec_b))
    print(f"[1D N32 anchors] A1={out['N32_multistep'][0]['A1']:.5f}, Rout={out['N32_multistep'][0]['Rout']:.4f} -> A1={out['N32_multistep'][1]['A1']:.5f}, Rout={out['N32_multistep'][1]['Rout']:.4f}", flush=True)

    step_ds = float(np.sqrt(met32.dot(y_curr - y_prev, y_curr - y_prev))) * 1.15
    for k in range(1, 8):
        y_prev_al = phase_align(mp32, y_curr, y_prev)
        tan = met32.tangent(y_prev_al, y_curr)
        y_pred = y_curr + step_ds * tan
        q_c = unpack_harmonics(y_curr[:-2], mp32.nr, mp32.H, mp32.s)
        p_c, *_ = mp32.at(y_curr[-1], y_curr[-2])
        qr = q_c[:, mp32.H + 1] / mass_norm(p_c, q_c[:, mp32.H + 1])
        t0 = time.monotonic()
        y_next, rec_k = correct_moving_domain(
            mp32, qr, y_pred, "arc", 0.0, clean_dir(OUT_ROOT / f"runs/n32_arc_{k}"), budget=1800.0, metric=met32, tangent=tan
        )
        dt = time.monotonic() - t0
        rec = summarize_state(mp32, y_next, f"arc_step_{k}", rec_k)
        rec["wall_seconds"] = float(dt)
        rec["Rout_pred"] = float(y_pred[-1])
        out["N32_multistep"].append(rec)
        print(f"[1D N32 arc {k}] A1={rec['A1']:.5f} Rout={rec['Rout']:.4f} (pred={y_pred[-1]:.4f}) iters={rec['gmres_iters']} t={dt:.1f}s", flush=True)
        y_prev, y_curr = y_curr, y_next

    # --- N=40: 3 consecutive mode='arc' steps starting strictly on lower branch (A1=0.12836, 0.13036) ---
    mp40 = MovingDomainMapping(
        n=40, H=4, intervals=1452, ro=-0.5, beta=109.0,
        scale=SCALE_M05, Rin=RIN_M05, reference_R=REF_R_M05, reference_omega=REF_OMEGA_M05,
    )
    met40 = BranchMetric(mp40)
    f40_0 = ROOT / "results/prf_validation_recovery_20261111/03_ro_m0p500_fold_01/result/fields.npz"
    f40_1 = ROOT / "results/prf_validation_recovery_20261111/05_ro_m0p500_fold_inner_left/result/fields.npz"
    y40_prev = transfer_field(f40_0, mp40)
    y40_curr = transfer_field(f40_1, mp40)
    out["N40_multistep"].append(summarize_state(mp40, y40_prev, "lower_anchor_0"))
    out["N40_multistep"].append(summarize_state(mp40, y40_curr, "lower_anchor_1"))
    print(f"[1D N40 anchors] A1={out['N40_multistep'][0]['A1']:.5f} Rout={out['N40_multistep'][0]['Rout']:.4f} -> A1={out['N40_multistep'][1]['A1']:.5f} Rout={out['N40_multistep'][1]['Rout']:.4f}", flush=True)

    ds40 = float(np.sqrt(met40.dot(y40_curr - y40_prev, y40_curr - y40_prev))) * 1.4
    for k in range(1, 4):
        y40_prev_al = phase_align(mp40, y40_curr, y40_prev)
        tan = met40.tangent(y40_prev_al, y40_curr)
        y_pred = y40_curr + ds40 * tan
        q_c = unpack_harmonics(y40_curr[:-2], mp40.nr, mp40.H, mp40.s)
        p_c, *_ = mp40.at(y40_curr[-1], y40_curr[-2])
        qr = q_c[:, mp40.H + 1] / mass_norm(p_c, q_c[:, mp40.H + 1])
        t0 = time.monotonic()
        y40_next, rec_k = correct_moving_domain(
            mp40, qr, y_pred, "arc", 0.0, clean_dir(OUT_ROOT / f"runs/n40_arc_{k}"), budget=3600.0, metric=met40, tangent=tan
        )
        dt = time.monotonic() - t0
        rec = summarize_state(mp40, y40_next, f"arc_step_{k}", rec_k)
        rec["wall_seconds"] = float(dt)
        rec["Rout_pred"] = float(y_pred[-1])
        out["N40_multistep"].append(rec)
        print(f"[1D N40 arc {k}] A1={rec['A1']:.5f} Rout={rec['Rout']:.4f} (pred={y_pred[-1]:.4f}) iters={rec['gmres_iters']} t={dt:.1f}s", flush=True)
        y40_prev, y40_curr = y40_curr, y40_next
        gc.collect()

    atomic_write_json(OUT_ROOT / "1d_multistep_arclength.json", out)
    return out


def main():
    t_all = time.monotonic()
    r1 = run_1a_1b_controlled_scaling()
    r2 = run_1c_baselines()
    r3 = run_1d_multistep_arclength()
    atomic_write_json(
        OUT_ROOT / "SERIAL_MASTER_SUMMARY.json",
        dict(
            total_wall_seconds=float(time.monotonic() - t_all),
            scaling=r1,
            baselines=r2,
            multistep_arclength=r3,
        ),
    )
    print(f"ALL SERIAL BENCHMARKS COMPLETE in {time.monotonic() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
