#!/usr/bin/env python3
"""Phase 2 (Parallel Single-Thread Worker Pool) CAF Manuscript Supplements.

Executes independent single-threaded BLAS workers concurrently across:
  1. Ro=-1, beta=68 unification to N=40, Nr=1400:
     - Upper-branch H=5 state at Rout=725.0 (for Table 4 and Fig. 4).
     - Five-point H=4 fold bracket around A1 ~ 0.1665 (for joint spatial fold check).
  2. Ro=-0.5, beta=109, N=32, Nr=862, H=4 downstream sponge sensitivity of the
     saddle-node fold Rout_fold and subcritical width Rout_c - Rout_fold across:
     - S=14, W_d=40s
     - S=56, W_d=40s
     - S=28, W_d=20s
     Plus exact N=32 linear neutral eigenfunctions at a_c for R_{f,L}(S).
  3. Standalone radial finite-difference convergence sweep (Nr in 400..2400 at fixed N=32, H=4)
     on the Ro=-0.5 subcritical state at Rout=849.5733626621944.
  4. Standalone wall-normal Chebyshev spectral convergence sweep (N in 20..48 at fixed Nr=1200, H=4)
     on the same Ro=-0.5 subcritical state at Rout=849.5733626621944.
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

import concurrent.futures as cf
import gc
import json
import resource
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from scipy import linalg
from scipy.sparse.linalg import LinearOperator, eigs, splu

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "examples"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from llsa.radial.moving_domain import (  # noqa: E402
    MovingDomainCorrector,
    MovingDomainMapping,
    atomic_write_json,
    correct_moving_domain,
    harmonic_energies,
    pack_harmonics,
    transfer_field,
    unpack_harmonics,
)
from llsa.secondary.global_radial import GlobalRadial  # noqa: E402
from llsa.secondary.radial import RadialConfig  # noqa: E402
import roscan_linear as L  # noqa: E402

OUT_ROOT = ROOT / "results/caf_supplements_20261125/phase2_parallel"
SCALE_M05 = 1.2316871309586535
RIN_M05 = 400.0 * SCALE_M05
REF_R_M05 = 853.7908829703481
REF_OMEGA_M05 = 80.31112435889007


def install_machine_metrics(rel_tol: float = 1e-12, fb_tol: float = 1e-6, con_tol: float = 1e-11):
    orig = MovingDomainCorrector.metrics

    def strict_metrics(self, y):
        vals = orig(self, y)
        vals["historical_acceptance"] = vals["accepted"]
        vals["accepted"] = bool(
            vals["accepted"]
            and vals["relative_field_inf"] < rel_tol
            and vals["residual_over_fundamental_feedback"] < fb_tol
            and abs(vals["phase"]) < con_tol
            and abs(vals["branch_constraint"]) < con_tol
        )
        return vals

    MovingDomainCorrector.metrics = strict_metrics


def quadratic_fold_fit(points: list[dict]) -> dict:
    pts = sorted(points, key=lambda p: p["A1"])
    aa = np.array([p["A1"] for p in pts], dtype=float)
    rr = np.array([p["Rout"] for p in pts], dtype=float)
    ww = np.array([p["omega"] for p in pts], dtype=float)
    center = float(aa[len(aa) // 2])
    cc = np.polyfit(aa - center, rr, 2)
    wc = np.polyfit(aa - center, ww, 2)
    vertex = float(center - cc[1] / (2.0 * cc[0]))
    rout_v = float(np.polyval(cc, vertex - center))
    omega_v = float(np.polyval(wc, vertex - center))
    min_idx = int(np.argmin(rr))
    return dict(
        A1=vertex,
        Rout=rout_v,
        omega=omega_v,
        curvature=float(2.0 * cc[0]),
        fit_rms=float(np.sqrt(np.mean((np.polyval(cc, aa - center) - rr) ** 2))),
        vertex_inside=bool(aa[0] < vertex < aa[-1]),
        sampled_bracket=bool(0 < min_idx < len(rr) - 1),
        min_index=min_idx,
        amplitude_interval=[float(aa[0]), float(aa[-1])],
        sampled_minimum_Rout=float(rr[min_idx]),
        num_points=len(pts),
    )


def solve_single_point(spec: dict) -> dict:
    """Generic isolated worker for fixed-Rout or fixed-energy refinement."""
    resource.setrlimit(resource.RLIMIT_AS, (180_000_000_000, 180_000_000_000))
    out_dir = OUT_ROOT / spec["name"]
    done_file = out_dir / "DONE.json"
    if done_file.exists():
        return json.loads(done_file.read_text())

    if out_dir.exists():
        shutil.rmtree(out_dir)

    install_machine_metrics(
        rel_tol=spec.get("rel_tol", 1e-12),
        fb_tol=spec.get("fb_tol", 1e-6),
        con_tol=spec.get("con_tol", 1e-11),
    )

    mapping = MovingDomainMapping(**spec["mapping"])
    y0 = transfer_field(spec["source_fields"], mapping, Rout=spec.get("init_Rout"))
    q0 = unpack_harmonics(y0[:-2], mapping.nr, mapping.H, mapping.s)
    qref = q0[:, mapping.H + 1].copy()

    if spec["mode"] == "energy" and spec.get("rescale_energy", True):
        p_phys, *_ = mapping.at(y0[-1], y0[-2])
        a1_now = float(np.sqrt(harmonic_energies(p_phys, q0)[1]))
        fac = float(spec["target"]) / a1_now
        for j in range(mapping.H + 1):
            q0[:, mapping.H + j] *= fac ** (2 if j == 0 else j)
            if j:
                q0[:, mapping.H - j] = q0[:, mapping.H + j].conj()
        y0[:-2] = pack_harmonics(q0)

    _, rec = correct_moving_domain(
        mapping,
        qref,
        y0,
        spec["mode"],
        float(spec["target"]),
        out_dir / "result",
        budget=spec.get("budget", 7200.0),
        max_newton=spec.get("max_newton", 12),
    )
    if not rec.get("accepted"):
        raise RuntimeError(f"Task {spec['name']} failed acceptance: {rec.get('failure')}")

    summary = dict(
        name=spec["name"],
        group=spec["group"],
        mapping=spec["mapping"],
        mode=spec["mode"],
        target=float(spec["target"]),
        Rout=float(rec["Rout"]),
        a=float(rec["a"]),
        omega=float(rec["omega"]),
        A1=float(rec["A1"]),
        energies=rec["energies"],
        highest_to_fundamental=float(rec["highest_to_fundamental"]),
        relative_field_inf=float(rec["relative_field_inf"]),
        independent=rec["independent"],
        seconds=float(rec["seconds"]),
        jv_calls=int(rec["jv_calls"]),
        fields=str((out_dir / "result/fields.npz").relative_to(ROOT)),
    )
    atomic_write_json(done_file, summary)
    print(
        f"[DONE] {spec['name']}: Rout={summary['Rout']:.6f}, omega={summary['omega']:.8f}, "
        f"A1={summary['A1']:.8f}, phys_res={summary['independent']['residual_inf']:.2e} ({summary['seconds']:.1f}s)",
        flush=True,
    )
    return summary


def solve_sponge_fold_chain(chain_spec: dict) -> dict:
    """Adaptive 5-point fold bracket + finer inner check for a given downstream sponge setting."""
    resource.setrlimit(resource.RLIMIT_AS, (180_000_000_000, 180_000_000_000))
    label = chain_spec["label"]
    strength = float(chain_spec["outer_strength"])
    width_factor = float(chain_spec["width_factor"])
    out_dir = OUT_ROOT / f"sponge_fold_{label}"
    done_file = out_dir / "FOLD_SUMMARY.json"
    if done_file.exists():
        return json.loads(done_file.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    install_machine_metrics(rel_tol=1e-11, fb_tol=1e-6, con_tol=1e-10)

    def make_map(s_val: float, w_fac: float) -> MovingDomainMapping:
        return MovingDomainMapping(
            n=32,
            H=4,
            intervals=862,
            ro=-0.5,
            beta=109.0,
            scale=SCALE_M05,
            Rin=RIN_M05,
            reference_R=REF_R_M05,
            reference_omega=REF_OMEGA_M05,
            outer_distance=100.0 * SCALE_M05,
            outer_width=w_fac * SCALE_M05,
            outer_strength=s_val,
        )

    base_field = ROOT / "results/ro_scan_20261101/S2/ro_m0p500/attempts/fold_H4_02/result/fields.npz"
    a0 = 0.13235742890769442
    da = 0.004

    # Step 1: Homotopy in sponge parameters at fixed A1 = a0 so branch identity is unambiguous
    cur_path = base_field
    for step_idx, frac in enumerate((0.5, 1.0)):
        s_now = 28.0 + frac * (strength - 28.0)
        w_now = 40.0 + frac * (width_factor - 40.0)
        m_now = make_map(s_now, w_now)
        sub = out_dir / f"homotopy_{step_idx}"
        if not (sub / "summary.json").exists():
            if sub.exists():
                shutil.rmtree(sub)
            y0 = transfer_field(cur_path, m_now)
            q0 = unpack_harmonics(y0[:-2], m_now.nr, m_now.H, m_now.s)
            qref = q0[:, m_now.H + 1].copy()
            p_phys, *_ = m_now.at(y0[-1], y0[-2])
            fac = a0 / float(np.sqrt(harmonic_energies(p_phys, q0)[1]))
            for j in range(m_now.H + 1):
                q0[:, m_now.H + j] *= fac ** (2 if j == 0 else j)
                if j:
                    q0[:, m_now.H - j] = q0[:, m_now.H + j].conj()
            y0[:-2] = pack_harmonics(q0)
            _, rec = correct_moving_domain(m_now, qref, y0, "energy", a0, sub, budget=3600.0, max_newton=12)
            if not rec.get("accepted"):
                raise RuntimeError(f"Sponge homotopy {label} step {step_idx} failed: {rec.get('failure')}")
        cur_path = sub / "fields.npz"

    mapping = make_map(strength, width_factor)
    solved: dict[int, dict] = {}

    def get_point(k_offset: int, seed_path: Path) -> dict:
        if k_offset in solved:
            return solved[k_offset]
        target_a = a0 + k_offset * da
        tag = f"pt_k{k_offset:+03d}"
        sub = out_dir / tag
        if (sub / "summary.json").exists():
            rec = json.loads((sub / "summary.json").read_text())
            if rec.get("accepted"):
                entry = dict(
                    k=k_offset,
                    A1=float(rec["A1"]),
                    Rout=float(rec["Rout"]),
                    omega=float(rec["omega"]),
                    a=float(rec["a"]),
                    independent=rec["independent"],
                    fields=str((sub / "fields.npz").relative_to(ROOT)),
                )
                solved[k_offset] = entry
                return entry
            shutil.rmtree(sub)
        y0 = transfer_field(seed_path, mapping)
        q0 = unpack_harmonics(y0[:-2], mapping.nr, mapping.H, mapping.s)
        qref = q0[:, mapping.H + 1].copy()
        p_phys, *_ = mapping.at(y0[-1], y0[-2])
        fac = target_a / float(np.sqrt(harmonic_energies(p_phys, q0)[1]))
        for j in range(mapping.H + 1):
            q0[:, mapping.H + j] *= fac ** (2 if j == 0 else j)
            if j:
                q0[:, mapping.H - j] = q0[:, mapping.H + j].conj()
        y0[:-2] = pack_harmonics(q0)
        _, rec = correct_moving_domain(mapping, qref, y0, "energy", target_a, sub, budget=3600.0, max_newton=12)
        if not rec.get("accepted"):
            raise RuntimeError(f"Sponge fold {label} k={k_offset} failed: {rec.get('failure')}")
        entry = dict(
            k=k_offset,
            A1=float(rec["A1"]),
            Rout=float(rec["Rout"]),
            omega=float(rec["omega"]),
            a=float(rec["a"]),
            independent=rec["independent"],
            fields=str((sub / "fields.npz").relative_to(ROOT)),
        )
        solved[k_offset] = entry
        return entry

    # Seed k=0 from homotopy_1
    p0 = get_point(0, cur_path)
    get_point(-1, ROOT / p0["fields"])
    get_point(+1, ROOT / p0["fields"])

    # Shift center k_min until (k_min-2 .. k_min+2) strictly brackets the minimum at its center!
    center_k = 0
    for _ in range(12):
        left_p = get_point(center_k - 1, ROOT / solved[center_k]["fields"])
        mid_p = solved[center_k]
        right_p = get_point(center_k + 1, ROOT / solved[center_k]["fields"])
        if left_p["Rout"] < mid_p["Rout"]:
            center_k -= 1
        elif right_p["Rout"] < mid_p["Rout"]:
            center_k += 1
        else:
            break

    # Ensure all 5 points [center_k-2, ..., center_k+2] are computed
    get_point(center_k - 2, ROOT / solved[center_k - 1]["fields"])
    get_point(center_k + 2, ROOT / solved[center_k + 1]["fields"])

    five_pts = [solved[center_k + dk] for dk in (-2, -1, 0, 1, 2)]
    three_pts = [solved[center_k + dk] for dk in (-1, 0, 1)]
    fit5 = quadratic_fold_fit(five_pts)
    fit3 = quadratic_fold_fit(three_pts)
    if not (fit5["sampled_bracket"] and fit5["vertex_inside"] and fit5["curvature"] > 0):
        raise RuntimeError(f"Sponge fold {label} failed bracket check: {fit5}")

    # Also compute exact N=32 linear neutral eigenfunction at a_c from sponge_test DONE.json
    done_tag = {"S14_W40s": "S14", "S56_W40s": "S56", "S28_W20s": "W20s"}[label]
    lin_done = json.loads(
        (ROOT / f"results/FULLBVP_PHASE2_20261104/analysis/sponge_test/ro_m0p500_{done_tag}_DONE.json").read_text()
    )
    a_c = float(lin_done["a_c"])
    rout_c = a_c + 100.0 * SCALE_M05
    lin_npz = out_dir / "neutral_state_N32.npz"
    if not lin_npz.exists():
        seed_lin = L.load_state(ROOT / "results/ro_scan_20261101/S1/ro_m0p500/N32/neutral_state.npz")
        g_meta = json.loads((ROOT / "results/ro_scan_20261101/S1/ro_m0p500/neutral_summary.json").read_text())["grids"][0]
        dr = (g_meta["Rout"] - g_meta["Rin"]) / g_meta["intervals"]
        nr_lin = round((rout_c - 400.0 * SCALE_M05) / dr)
        p_lin = GlobalRadial(
            np.linspace(400.0 * SCALE_M05, rout_c, nr_lin + 1),
            RadialConfig(ro=-0.5, beta=109, n=32, harmonics=1, omega=L.REF, nonlinear=False),
            outlet_alpha=0j,
            outlet_sponge=L.ScaledSponge(a_c, width_factor * SCALE_M05, strength, False, SCALE_M05),
        )
        A_mat, M_mat = L.complex_block(p_lin, 1)
        target_ev = complex(-lin_done["sigma"], lin_done["omega"] - L.REF)
        sh = target_ev + 0.025 + 0.035j
        lu = splu(A_mat - sh * M_mat)
        v0 = L.interpolate_mode(seed_lin, p_lin).ravel()
        v0 /= linalg.norm(v0)
        mu_ev, vec_ev = eigs(
            LinearOperator(A_mat.shape, matvec=lambda x: lu.solve(M_mat @ x), dtype=complex),
            k=6,
            ncv=24,
            which="LM",
            tol=1e-11,
            maxiter=1500,
            v0=v0,
        )
        lam_ev = sh + 1.0 / mu_ev
        corrs = [L.common_correlation(seed_lin, p_lin, vec_ev[:, i]) for i in range(len(lam_ev))]
        idx = int(np.argmin(np.abs(lam_ev - target_ev) + 0.3 * (1.0 - np.array(corrs))))
        q_ev = vec_ev[:, idx] / L.mass_norm(p_lin, vec_ev[:, idx])
        np.savez_compressed(
            lin_npz,
            q=q_ev.reshape(len(p_lin.radii), 4, p_lin.ops[0].m),
            radii=p_lin.radii,
            xi=p_lin.ops[0].grid.xi,
            omega_c=float(L.REF + lam_ev[idx].imag),
            sigma_residual=float(-lam_ev[idx].real),
            ro=-0.5,
            beta=109,
            scale=SCALE_M05,
        )
        del p_lin, A_mat, M_mat, lu, vec_ev
        gc.collect()

    out_summary = dict(
        label=label,
        outer_strength=strength,
        width_factor=width_factor,
        W_d=width_factor * SCALE_M05,
        distance=100.0 * SCALE_M05,
        linear_a_c=a_c,
        linear_Rout_c=rout_c,
        linear_omega_c=float(lin_done["omega"]),
        linear_sigma=float(lin_done["sigma"]),
        linear_npz=str(lin_npz.relative_to(ROOT)),
        center_k=center_k,
        five_points=five_pts,
        fold_5pt=fit5,
        fold_3pt=fit3,
        three_vs_five_Rout=float(fit3["Rout"] - fit5["Rout"]),
        subcritical_width_5pt=float(rout_c - fit5["Rout"]),
        subcritical_width_3pt=float(rout_c - fit3["Rout"]),
    )
    atomic_write_json(done_file, out_summary)
    print(
        f"[DONE SPONGE FOLD {label}] Rout_c={rout_c:.4f}, Rout_fold={fit5['Rout']:.4f} (A1={fit5['A1']:.5f}), "
        f"subcrit_width={out_summary['subcritical_width_5pt']:.4f}",
        flush=True,
    )
    return out_summary


def build_all_single_specs() -> list[dict]:
    specs: list[dict] = []

    # 1A. Ro=-1, beta=68, Rout=725.0, H=5 refined to (N=40, Nr=1400)
    specs.append(
        dict(
            name="ro_m1_upper_H5_N40_Nr1400",
            group="ro_m1_unification",
            mapping=dict(
                n=40,
                H=5,
                intervals=1400,
                ro=-1.0,
                beta=68.0,
                Rin=400.0,
                reference_R=720.0,
                reference_omega=53.0,
                rout_bounds=(660.0, 880.0),
            ),
            mode="Rout",
            target=725.0,
            source_fields=str(
                ROOT / "results/fullbvp_global_20261030/phaseC/attempts/Rout_step_52844e1c9bc6993d_try0/fields.npz"
            ),
            rel_tol=1e-12,
        )
    )

    # 1B. Ro=-1, beta=68, H=4 5-point fold bracket refined to (N=40, Nr=1400)
    ro_m1_fold_targets = [
        ("00", "fold_H4_A0.1584785", 0.15847854925016),
        ("01", "fold_H4_A0.1624785", 0.16247854925016),
        ("02", "fold_H4_A0.1664785", 0.16647854925016),
        ("03", "fold_H4_A0.1704785", 0.17047854925016),
        ("04", "fold_H4_A0.1744785", 0.17447854925016),
    ]
    for idx, folder, target_a1 in ro_m1_fold_targets:
        specs.append(
            dict(
                name=f"ro_m1_fold_H4_N40_Nr1400_{idx}",
                group="ro_m1_fold_N40",
                mapping=dict(
                    n=40,
                    H=4,
                    intervals=1400,
                    ro=-1.0,
                    beta=68.0,
                    Rin=400.0,
                    reference_R=720.0,
                    reference_omega=53.0,
                    rout_bounds=(660.0, 880.0),
                ),
                mode="energy",
                target=target_a1,
                rescale_energy=True,
                source_fields=str(ROOT / f"results/fullbvp_global_20261030/phaseB/attempts/{folder}/fields.npz"),
                rel_tol=1e-12,
            )
        )

    # 3A. Radial Nr convergence sweep at fixed N=32, H=4 on Ro=-0.5 subcritical upper-branch state (Rout=849.5733626621944)
    src_m05_h4 = str(ROOT / "results/ro_scan_20261101/S2/ro_m0p500/attempts/upper_0036_H4_try0/result/fields.npz")
    rout_m05_sub = 849.5733626621944
    for nr in (400, 600, 800, 1200, 1600, 2400):
        specs.append(
            dict(
                name=f"conv_radial_N32_H4_Nr{nr:04d}",
                group="radial_Nr_convergence",
                mapping=dict(
                    n=32,
                    H=4,
                    intervals=nr,
                    ro=-0.5,
                    beta=109.0,
                    scale=SCALE_M05,
                    Rin=RIN_M05,
                    reference_R=REF_R_M05,
                    reference_omega=REF_OMEGA_M05,
                ),
                mode="Rout",
                target=rout_m05_sub,
                source_fields=src_m05_h4,
                rel_tol=1e-13,
                fb_tol=1e-7,
                con_tol=1e-12,
            )
        )

    # 3B. Wall-normal Chebyshev spectral N convergence sweep at fixed Nr=1200, H=4 on the same state
    for n_val in (20, 24, 28, 32, 36, 40, 48):
        specs.append(
            dict(
                name=f"conv_wall_Nr1200_H4_N{n_val:02d}",
                group="wall_N_convergence",
                mapping=dict(
                    n=n_val,
                    H=4,
                    intervals=1200,
                    ro=-0.5,
                    beta=109.0,
                    scale=SCALE_M05,
                    Rin=RIN_M05,
                    reference_R=REF_R_M05,
                    reference_omega=REF_OMEGA_M05,
                ),
                mode="Rout",
                target=rout_m05_sub,
                source_fields=src_m05_h4,
                rel_tol=1e-13,
                fb_tol=1e-7,
                con_tol=1e-12,
            )
        )

    return specs


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    sponge_chains = [
        dict(label="S14_W40s", outer_strength=14.0, width_factor=40.0),
        dict(label="S56_W40s", outer_strength=56.0, width_factor=40.0),
        dict(label="S28_W20s", outer_strength=28.0, width_factor=20.0),
    ]
    single_specs = build_all_single_specs()

    t_start = time.monotonic()
    sponge_results = {}
    single_results = {}

    # 10 single-threaded workers on 192 physical cores -> zero oversubscription
    with cf.ProcessPoolExecutor(max_workers=10) as pool:
        fut_to_key = {}
        for ch in sponge_chains:
            fut = pool.submit(solve_sponge_fold_chain, ch)
            fut_to_key[fut] = ("sponge", ch["label"])
        for sp in single_specs:
            fut = pool.submit(solve_single_point, sp)
            fut_to_key[fut] = ("single", sp["name"])

        for fut in cf.as_completed(fut_to_key):
            kind, key = fut_to_key[fut]
            res = fut.result()
            if kind == "sponge":
                sponge_results[key] = res
            else:
                single_results[key] = res

    # Also save baseline S28_W40s N=32 linear neutral npz path for completeness
    ro_m1_fold_pts = [single_results[f"ro_m1_fold_H4_N40_Nr1400_{i:02d}"] for i in range(5)]
    ro_m1_fit5 = quadratic_fold_fit(ro_m1_fold_pts)
    ro_m1_fit3 = quadratic_fold_fit(ro_m1_fold_pts[1:4])

    master = dict(
        elapsed_wall_seconds=float(time.monotonic() - t_start),
        sponge_folds=sponge_results,
        ro_m1_upper_N40=single_results["ro_m1_upper_H5_N40_Nr1400"],
        ro_m1_fold_N40=dict(
            points=ro_m1_fold_pts,
            fold_5pt=ro_m1_fit5,
            fold_3pt=ro_m1_fit3,
            three_vs_five_Rout=float(ro_m1_fit3["Rout"] - ro_m1_fit5["Rout"]),
        ),
        radial_Nr_convergence=[
            single_results[f"conv_radial_N32_H4_Nr{nr:04d}"] for nr in (400, 600, 800, 1200, 1600, 2400)
        ],
        wall_N_convergence=[
            single_results[f"conv_wall_Nr1200_H4_N{n_val:02d}"] for n_val in (20, 24, 28, 32, 36, 40, 48)
        ],
    )
    atomic_write_json(OUT_ROOT / "PHASE2_MASTER_SUMMARY.json", master)
    print(f"[ALL PHASE 2 DONE in {master['elapsed_wall_seconds']:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
