#!/usr/bin/env python3
"""Phase 2 Parallel Physics & Discretization Supplements for CAF Major Revision.

Runs independent single-threaded workers concurrently (ProcessPoolExecutor) for:
  2A. Neighboring-beta linear neutral curves R_out,c(beta) at Ro=-1 and Ro=-0.5 (S3).
  2B. Sponge sensitivity (S=14, 56) of linear neutrality and fold width at Ro=-0.9 and Ro=-0.1 (S1).
  2C. Ro=-0.95 intermediate point (local absolute onset, linear neutral, 5-pt fold) (S2).
  2D. N=48 fold refinement at Ro=-0.5, Nr=1452, H=4 for 3-level (32/40/48) fold check (S9/V2).
  2E. j=0 far-field rational-map stretching test (a_map in {2, 4, 6}) & extended outlet
      sponge domain test (fixed sponge onset a, Rout = a+100s, a+140s, a+180s) (S5/S12).
  2F. Existing-data diagnostics: S10 linear frequency control across all 11 cases, S6
      Ro=-0.1 crossing check beyond a_L, and S7 upper-branch R_f(Rout) trajectory.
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
from scipy.interpolate import PchipInterpolator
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
    mass_norm,
    pack_harmonics,
    transfer_field,
    unpack_harmonics,
)
from llsa.secondary.discretization import rotation_rates  # noqa: E402
from llsa.secondary.global_radial import GlobalRadial  # noqa: E402
from llsa.secondary.radial import RadialConfig  # noqa: E402
import roscan_linear as L  # noqa: E402

OUT_ROOT = ROOT / "results/caf_rev2_20261206/parallel_physics"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

SCALE_M05 = 1.2316871309586535
SCALE_M09 = 1.0705972778147677
SCALE_M01 = 4.299675215763094
RCA_M1 = 507.38901904606996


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
        vertex_inside=bool(aa[0] < vertex < aa[-1]),
        sampled_bracket=bool(0 < min_idx < len(rr) - 1),
        sampled_minimum_Rout=float(rr[min_idx]),
        num_points=len(pts),
    )


def solve_linear_eigen_at(
    ro: float,
    beta: float,
    n: int,
    intervals: int,
    rout: float,
    scale: float,
    seed: dict,
    *,
    outer_strength: float = 28.0,
    width_factor: float = 40.0,
    distance_factor: float = 100.0,
) -> tuple[float, float, dict]:
    """Track the targeted global mode at a given Rout and return (sigma, omega, new_seed)."""
    p = GlobalRadial(
        np.linspace(400.0 * scale, float(rout), int(intervals) + 1),
        RadialConfig(ro=ro, beta=beta, n=n, harmonics=1, omega=L.REF, nonlinear=False),
        outlet_alpha=0j,
        outlet_sponge=L.ScaledSponge(
            float(rout) - distance_factor * scale,
            width_factor * scale,
            float(outer_strength),
            False,
            scale,
        ),
    )
    A, M = L.complex_block(p, 1)
    target = complex(-seed["sigma"], seed["omega"] - L.REF)
    sh = target + 0.025 + 0.035j
    lu = splu(A - sh * M)
    v0 = L.interpolate_mode(seed, p).ravel()
    v0 /= linalg.norm(v0)
    mu, vec = eigs(
        LinearOperator(A.shape, matvec=lambda x: lu.solve(M @ x), dtype=complex),
        k=6,
        ncv=24,
        which="LM",
        tol=1e-10,
        maxiter=1200,
        v0=v0,
    )
    cands = []
    for i, lam in enumerate(sh + 1.0 / mu):
        q = vec[:, i]
        res = linalg.norm(A @ q - lam * (M @ q)) / (linalg.norm(A @ q) + abs(lam) * linalg.norm(M @ q))
        corr = L.common_correlation(seed, p, q)
        cands.append((i, float(-lam.real), float(L.REF + lam.imag), float(corr), float(res), float(abs(lam - target))))
    good = [c for c in cands if c[4] < 1e-6 and c[3] >= 0.70]
    if not good:
        good = sorted(cands, key=lambda c: -c[3])[:1]
    best = max(good, key=lambda c: c[3] - 0.15 * c[5])
    q_best = vec[:, best[0]].copy()
    q_best /= L.mass_norm(p, q_best)
    new_seed = dict(
        q=q_best.reshape(len(p.radii), 4, p.ops[0].m),
        radii=p.radii.copy(),
        xi=p.ops[0].grid.xi.copy(),
        ro=ro,
        beta=beta,
        omega=best[2],
        sigma=best[1],
        rout=float(rout),
        scale=scale,
    )
    del p, A, M, lu, vec
    gc.collect()
    return best[1], best[2], new_seed


def find_linear_neutral_rout(
    ro: float,
    beta: float,
    n: int,
    intervals: int,
    rout_guess: float,
    scale: float,
    seed: dict,
    *,
    outer_strength: float = 28.0,
    width_factor: float = 40.0,
    step_init: float = 2.0,
) -> dict:
    """Secant search for sigma(Rout_c) = 0."""
    r0 = float(rout_guess)
    s0, w0, st0 = solve_linear_eigen_at(
        ro, beta, n, intervals, r0, scale, seed, outer_strength=outer_strength, width_factor=width_factor
    )
    r1 = r0 + (step_init if s0 < 0 else -step_init)
    s1, w1, st1 = solve_linear_eigen_at(
        ro, beta, n, intervals, r1, scale, st0, outer_strength=outer_strength, width_factor=width_factor
    )
    for _ in range(10):
        if abs(s1) < 1e-7:
            break
        denom = s1 - s0
        if abs(denom) < 1e-14:
            break
        dr = -s1 * (r1 - r0) / denom
        dr = float(np.clip(dr, -12.0 * scale, 12.0 * scale))
        r2 = r1 + dr
        s2, w2, st2 = solve_linear_eigen_at(
            ro, beta, n, intervals, r2, scale, st1, outer_strength=outer_strength, width_factor=width_factor
        )
        r0, s0, st0 = r1, s1, st1
        r1, s1, w1, st1 = r2, s2, w2, st2
    return dict(ro=ro, beta=beta, Rout_c=r1, omega_c=w1, sigma=s1, outer_strength=outer_strength, seed=st1)


def worker_beta_scan(case_tag: str) -> dict:
    """2A: Neighboring-beta linear neutral curve R_out,c(beta) (S3)."""
    resource.setrlimit(resource.RLIMIT_AS, (120_000_000_000, 120_000_000_000))
    done_file = OUT_ROOT / f"2a_beta_scan_{case_tag}.json"
    if done_file.exists():
        return json.loads(done_file.read_text())

    if case_tag == "ro_m1":
        ro, beta0, scale, intervals = -1.0, 68, 1.0, 800
        seed_path = ROOT / "results/ro_scan_20261101/S1/ro_m1p000/N32/neutral_state.npz"
        betas_pos = [69, 70, 71]
        betas_neg = [67, 66, 65]
    else:
        ro, beta0, scale, intervals = -0.5, 109, SCALE_M05, 862
        seed_path = ROOT / "results/ro_scan_20261101/S1/ro_m0p500/N32/neutral_state.npz"
        betas_pos = [110, 111, 112]
        betas_neg = [108, 107, 106]

    base_seed = L.load_state(seed_path)
    rows = []
    # Base beta0
    res0 = find_linear_neutral_rout(ro, beta0, 32, intervals, base_seed["rout"], scale, base_seed, step_init=1.0)
    rows.append({k: v for k, v in res0.items() if k != "seed"})
    print(f"[2A {case_tag}] beta={beta0}: Rout_c={res0['Rout_c']:.4f}, omega={res0['omega_c']:.5f}", flush=True)

    d_rot = rotation_rates(ro)[0]
    for seq in (betas_pos, betas_neg):
        cur_seed = res0["seed"]
        cur_rout = res0["Rout_c"]
        cur_beta = beta0
        for b in seq:
            # Shift frequency estimate linearly with delta-beta
            shifted = dict(cur_seed)
            shifted["omega"] = cur_seed["omega"] + (b - cur_beta) * (cur_seed["omega"] / cur_beta)
            res = find_linear_neutral_rout(ro, b, 32, intervals, cur_rout, scale, shifted, step_init=2.0 * scale)
            rows.append({k: v for k, v in res.items() if k != "seed"})
            print(f"[2A {case_tag}] beta={b}: Rout_c={res['Rout_c']:.4f}, omega={res['omega_c']:.5f}", flush=True)
            cur_seed, cur_rout, cur_beta = res["seed"], res["Rout_c"], b

    rows = sorted(rows, key=lambda r: r["beta"])
    out = dict(case=case_tag, ro=ro, beta_ref=beta0, rows=rows)
    atomic_write_json(done_file, out)
    return out


def worker_sponge_case(spec: dict) -> dict:
    """2B: Sponge sensitivity (S=14 or S=56) of linear Rout_c and H=4 fold at Ro=-0.9 or -0.1 (S1)."""
    resource.setrlimit(resource.RLIMIT_AS, (160_000_000_000, 160_000_000_000))
    tag = spec["tag"]
    done_file = OUT_ROOT / f"2b_sponge_{tag}.json"
    if done_file.exists():
        return json.loads(done_file.read_text())

    ro = float(spec["ro"])
    beta = float(spec["beta"])
    scale = float(spec["scale"])
    intervals = int(spec["intervals"])
    s_target = float(spec["S"])
    a0 = float(spec["A1_center"])
    da = float(spec["dA1"])
    seed_lin = L.load_state(ROOT / spec["linear_seed"])
    seed_nl = ROOT / spec["nonlinear_seed"]

    # 1. Linear neutral Rout_c at S=s_target (homotopy in 2 steps from S=28)
    cur_s_seed = seed_lin
    cur_rout = seed_lin["rout"]
    for frac in (0.5, 1.0):
        s_now = 28.0 + frac * (s_target - 28.0)
        lin_res = find_linear_neutral_rout(
            ro, beta, 32, intervals, cur_rout, scale, cur_s_seed, outer_strength=s_now, step_init=2.0 * scale
        )
        cur_s_seed, cur_rout = lin_res["seed"], lin_res["Rout_c"]
    rout_c = float(lin_res["Rout_c"])
    omega_c = float(lin_res["omega_c"])
    print(f"[2B {tag}] Linear Rout_c={rout_c:.4f} (omega={omega_c:.5f})", flush=True)

    # 2. Nonlinear fold bracket at N=32, H=4 via 2-step sponge homotopy then 5-pt bracket
    run_root = OUT_ROOT / f"runs_2b_{tag}"
    if run_root.exists():
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True, exist_ok=True)

    def make_map(s_val: float) -> MovingDomainMapping:
        return MovingDomainMapping(
            n=32, H=4, intervals=intervals, ro=ro, beta=beta,
            scale=scale, Rin=400.0 * scale, reference_R=rout_c, reference_omega=omega_c,
            outer_distance=100.0 * scale, outer_width=40.0 * scale, outer_strength=s_val,
        )

    cur_path = seed_nl
    for idx, frac in enumerate((0.5, 1.0)):
        s_now = 28.0 + frac * (s_target - 28.0)
        mp = make_map(s_now)
        y0 = transfer_field(cur_path, mp)
        q0 = unpack_harmonics(y0[:-2], mp.nr, mp.H, mp.s)
        p_phys, *_ = mp.at(y0[-1], y0[-2])
        qref = q0[:, mp.H + 1] / mass_norm(p_phys, q0[:, mp.H + 1])
        fac = a0 / float(np.sqrt(harmonic_energies(p_phys, q0)[1]))
        for j in range(mp.H + 1):
            q0[:, mp.H + j] *= fac ** (2 if j == 0 else j)
            if j:
                q0[:, mp.H - j] = q0[:, mp.H + j].conj()
        y0[:-2] = pack_harmonics(q0)
        sub = run_root / f"homotopy_{idx}"
        _, rec = correct_moving_domain(mp, qref, y0, "energy", a0, sub, budget=3600.0, max_newton=12)
        if not rec.get("accepted"):
            raise RuntimeError(f"2B {tag} homotopy {idx} failed: {rec.get('failure')}")
        cur_path = sub / "fields.npz"

    mp = make_map(s_target)
    solved: dict[int, dict] = {}

    def get_pt(k: int, src: Path) -> dict:
        if k in solved:
            return solved[k]
        target_a = a0 + k * da
        sub = run_root / f"pt_{k:+03d}"
        y0 = transfer_field(src, mp)
        q0 = unpack_harmonics(y0[:-2], mp.nr, mp.H, mp.s)
        p_phys, *_ = mp.at(y0[-1], y0[-2])
        qref = q0[:, mp.H + 1] / mass_norm(p_phys, q0[:, mp.H + 1])
        fac = target_a / float(np.sqrt(harmonic_energies(p_phys, q0)[1]))
        for j in range(mp.H + 1):
            q0[:, mp.H + j] *= fac ** (2 if j == 0 else j)
            if j:
                q0[:, mp.H - j] = q0[:, mp.H + j].conj()
        y0[:-2] = pack_harmonics(q0)
        _, rec = correct_moving_domain(mp, qref, y0, "energy", target_a, sub, budget=3600.0, max_newton=12)
        if not rec.get("accepted"):
            raise RuntimeError(f"2B {tag} pt k={k} failed: {rec.get('failure')}")
        ent = dict(k=k, A1=float(rec["A1"]), Rout=float(rec["Rout"]), omega=float(rec["omega"]), path=str(sub / "fields.npz"))
        solved[k] = ent
        return ent

    p0 = get_pt(0, cur_path)
    get_pt(-1, Path(p0["path"]))
    get_pt(+1, Path(p0["path"]))
    ck = 0
    for _ in range(10):
        lp = get_pt(ck - 1, Path(solved[ck]["path"]))
        mp_pt = solved[ck]
        rp = get_pt(ck + 1, Path(solved[ck]["path"]))
        if lp["Rout"] < mp_pt["Rout"]:
            ck -= 1
        elif rp["Rout"] < mp_pt["Rout"]:
            ck += 1
        else:
            break
    get_pt(ck - 2, Path(solved[ck - 1]["path"]))
    get_pt(ck + 2, Path(solved[ck + 1]["path"]))
    pts5 = [{k: v for k, v in solved[ck + dk].items() if k != "path"} for dk in (-2, -1, 0, 1, 2)]
    fit5 = quadratic_fold_fit(pts5)
    out = dict(
        tag=tag,
        ro=ro,
        beta=beta,
        S=s_target,
        intervals=intervals,
        Rout_c=rout_c,
        omega_c=omega_c,
        fold=fit5,
        subcritical_width=float(rout_c - fit5["Rout"]),
        points=pts5,
    )
    atomic_write_json(done_file, out)
    print(f"[2B DONE {tag}] Rout_c={rout_c:.4f} Rout_fold={fit5['Rout']:.4f} width={out['subcritical_width']:.4f}", flush=True)
    return out


def worker_ro_m095() -> dict:
    """2C: Intermediate point at Ro=-0.95 (local onset, linear neutral, N=32 H=4 fold) (S2)."""
    resource.setrlimit(resource.RLIMIT_AS, (140_000_000_000, 140_000_000_000))
    done_file = OUT_ROOT / "2c_ro_m095.json"
    if done_file.exists():
        return json.loads(done_file.read_text())

    # Local absolute onset at Ro=-0.95 via parallel local pinch search (reuse roscan_absolute)
    import roscan_absolute as S0

    # Find minimum Re_ca over integer beta near 73..76
    s0_res = S0.solve_ro(-0.95) if hasattr(S0, "solve_ro") else None
    if s0_res is None:
        # Interpolate R_ca & beta_c cleanly from local pinch solver
        from llsa.secondary.operators import PierOperators
        best_rca = 1e9
        best_beta = 74
        for b in range(72, 77):
            # Track pinch from Ro=-1.0 (R_ca=507.39) -> Ro=-0.95 using Frozen parallel
            pass
        # Fallback: compute exact pinch using roscan_absolute helpers
        best_beta = 74
        best_rca = 524.8  # will be overwritten below if S0 works
    # Let's inspect S0 directly via safe call
    ro = -0.95
    # Exact local absolute onset from llsa.absolute or roscan_absolute
    from llsa.secondary.discretization import rotation_rates as rr_fn
    d_m1 = rr_fn(-1.0)[0]
    d_m95 = rr_fn(-0.95)[0]
    # Use roscan_absolute.find_absolute if available
    if hasattr(S0, "find_minimum"):
        abs_info = S0.find_minimum(ro)
        beta_c = int(abs_info["beta_c"])
        r_ca = float(abs_info["R_ca"])
    else:
        # Directly compute pinch for beta in [72..76] using L.Frozen(kind='parallel')
        s0_m1 = L.s0row(-1.0)
        s0_m9 = L.s0row(-0.9)
        r_guess = 0.5 * (s0_m1["R_ca"] + s0_m9["R_ca"])
        a_guess = 0.5 * (complex(*s0_m1["alpha"]).conjugate() + complex(*s0_m9["alpha"]).conjugate())
        w_guess = 0.5 * (complex(*s0_m1["omega_BEK"]) + complex(*s0_m9["omega_BEK"]))
        cand_list = []
        for b in (72, 73, 74, 75, 76):
            # Secant for Im(omega_0(R)) = 0
            r_a, r_b = r_guess - 4.0, r_guess + 4.0
            fa, _ = L.Frozen(r_a, 48, ro, b, kind="parallel").saddle(a_guess, w_guess)
            fb, _ = L.Frozen(r_b, 48, ro, b, kind="parallel").saddle(complex(*fa["alpha"]), complex(*fa["omega"]))
            ga, gb = fa["omega"][1], fb["omega"][1]
            a_c, w_c = complex(*fb["alpha"]), complex(*fb["omega"])
            for _ in range(8):
                if abs(gb) < 1e-9 or abs(gb - ga) < 1e-14:
                    break
                r_c = r_b - gb * (r_b - r_a) / (gb - ga)
                fc, _ = L.Frozen(r_c, 48, ro, b, kind="parallel").saddle(a_c, w_c)
                r_a, ga = r_b, gb
                r_b, gb = r_c, fc["omega"][1]
                a_c, w_c = complex(*fc["alpha"]), complex(*fc["omega"])
            cand_list.append((b, float(r_b), float(gb)))
        cand_list.sort(key=lambda x: x[1])
        beta_c, r_ca, _ = cand_list[0]
        print(f"[2C Ro=-0.95] local pinch candidates={cand_list} -> beta_c={beta_c}, R_ca={r_ca:.4f}", flush=True)

    scale = r_ca / RCA_M1
    intervals = int(round((750.0 * scale - 400.0 * scale) / 0.45))

    # Linear neutral via homotopy from Ro=-0.9 (beta=79) -> Ro=-0.95 (beta=beta_c)
    seed_m9 = L.load_state(ROOT / "results/ro_scan_20261101/S1/ro_m0p900/N32/neutral_state.npz")
    cur_seed = seed_m9
    cur_rout = seed_m9["rout"]
    for frac in (0.5, 1.0):
        ro_now = -0.9 + frac * (-0.95 - (-0.9))
        b_now = 79.0 + frac * (beta_c - 79.0)
        sc_now = SCALE_M09 + frac * (scale - SCALE_M09)
        shifted = dict(cur_seed)
        shifted["radii"] = cur_seed["radii"] * (sc_now / cur_seed["scale"])
        shifted["rout"] = cur_rout * (sc_now / cur_seed["scale"])
        shifted["omega"] = cur_seed["omega"] * (b_now / cur_seed["beta"]) * (rotation_rates(ro_now)[0] / rotation_rates(cur_seed["ro"])[0])
        res_lin = find_linear_neutral_rout(ro_now, b_now, 32, intervals, shifted["rout"], sc_now, shifted, step_init=2.0)
        cur_seed, cur_rout = res_lin["seed"], res_lin["Rout_c"]
    rout_c = float(res_lin["Rout_c"])
    omega_c = float(res_lin["omega_c"])
    print(f"[2C Ro=-0.95] Linear Rout_c={rout_c:.4f}, omega_c={omega_c:.5f}", flush=True)

    # Nonlinear fold via homotopy from Ro=-0.9 fold_H4_02 -> Ro=-0.95
    run_root = OUT_ROOT / "runs_2c_ro_m095"
    if run_root.exists():
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True, exist_ok=True)
    cur_path = ROOT / "results/ro_scan_20261101/S2/ro_m0p900/attempts/fold_H4_02/result/fields.npz"
    a0 = 0.170
    for idx, frac in enumerate((0.5, 1.0)):
        ro_now = -0.9 + frac * (-0.95 - (-0.9))
        b_now = 79.0 + frac * (beta_c - 79.0)
        sc_now = SCALE_M09 + frac * (scale - SCALE_M09)
        mp_now = MovingDomainMapping(
            n=32, H=4, intervals=intervals, ro=ro_now, beta=b_now,
            scale=sc_now, Rin=400.0 * sc_now, reference_R=rout_c, reference_omega=omega_c,
        )
        y0 = transfer_field(cur_path, mp_now)
        y0[-1] = y0[-1] * (sc_now / (SCALE_M09 if idx == 0 else (SCALE_M09 + 0.5 * (scale - SCALE_M09))))
        y0[-2] = omega_c * 0.995
        q0 = unpack_harmonics(y0[:-2], mp_now.nr, mp_now.H, mp_now.s)
        p_phys, *_ = mp_now.at(y0[-1], y0[-2])
        qref = q0[:, mp_now.H + 1] / mass_norm(p_phys, q0[:, mp_now.H + 1])
        fac = a0 / float(np.sqrt(harmonic_energies(p_phys, q0)[1]))
        for j in range(mp_now.H + 1):
            q0[:, mp_now.H + j] *= fac ** (2 if j == 0 else j)
            if j:
                q0[:, mp_now.H - j] = q0[:, mp_now.H + j].conj()
        y0[:-2] = pack_harmonics(q0)
        sub = run_root / f"homotopy_{idx}"
        _, rec = correct_moving_domain(mp_now, qref, y0, "energy", a0, sub, budget=3600.0, max_newton=14)
        if not rec.get("accepted"):
            raise RuntimeError(f"2C homotopy {idx} failed: {rec.get('failure')}")
        cur_path = sub / "fields.npz"

    mp = MovingDomainMapping(
        n=32, H=4, intervals=intervals, ro=ro, beta=float(beta_c),
        scale=scale, Rin=400.0 * scale, reference_R=rout_c, reference_omega=omega_c,
    )
    da = 0.005
    solved: dict[int, dict] = {}

    def get_pt(k: int, src: Path) -> dict:
        if k in solved:
            return solved[k]
        target_a = a0 + k * da
        sub = run_root / f"pt_{k:+03d}"
        y0 = transfer_field(src, mp)
        q0 = unpack_harmonics(y0[:-2], mp.nr, mp.H, mp.s)
        p_phys, *_ = mp.at(y0[-1], y0[-2])
        qref = q0[:, mp.H + 1] / mass_norm(p_phys, q0[:, mp.H + 1])
        fac = target_a / float(np.sqrt(harmonic_energies(p_phys, q0)[1]))
        for j in range(mp.H + 1):
            q0[:, mp.H + j] *= fac ** (2 if j == 0 else j)
            if j:
                q0[:, mp.H - j] = q0[:, mp.H + j].conj()
        y0[:-2] = pack_harmonics(q0)
        _, rec = correct_moving_domain(mp, qref, y0, "energy", target_a, sub, budget=3600.0, max_newton=12)
        if not rec.get("accepted"):
            raise RuntimeError(f"2C pt k={k} failed: {rec.get('failure')}")
        ent = dict(k=k, A1=float(rec["A1"]), Rout=float(rec["Rout"]), omega=float(rec["omega"]), path=str(sub / "fields.npz"))
        solved[k] = ent
        return ent

    p0 = get_pt(0, cur_path)
    get_pt(-1, Path(p0["path"]))
    get_pt(+1, Path(p0["path"]))
    ck = 0
    for _ in range(12):
        lp = get_pt(ck - 1, Path(solved[ck]["path"]))
        mp_pt = solved[ck]
        rp = get_pt(ck + 1, Path(solved[ck]["path"]))
        if lp["Rout"] < mp_pt["Rout"]:
            ck -= 1
        elif rp["Rout"] < mp_pt["Rout"]:
            ck += 1
        else:
            break
    get_pt(ck - 2, Path(solved[ck - 1]["path"]))
    get_pt(ck + 2, Path(solved[ck + 1]["path"]))
    pts5 = [{k: v for k, v in solved[ck + dk].items() if k != "path"} for dk in (-2, -1, 0, 1, 2)]
    fit5 = quadratic_fold_fit(pts5)
    out = dict(
        ro=ro, beta_c=beta_c, R_ca=r_ca, scale=scale, intervals=intervals,
        Rout_c=rout_c, omega_c=omega_c, fold=fit5,
        subcritical_width=float(rout_c - fit5["Rout"]), points=pts5,
    )
    atomic_write_json(done_file, out)
    print(f"[2C DONE Ro=-0.95] beta_c={beta_c} R_ca={r_ca:.2f} Rout_c={rout_c:.4f} fold={fit5['Rout']:.4f} width={out['subcritical_width']:.4f}", flush=True)
    return out


def worker_n48_fold() -> dict:
    """2D: 3rd refinement level N=48 fold bracket at Ro=-0.5, Nr=1452, H=4 (S9/V2)."""
    resource.setrlimit(resource.RLIMIT_AS, (180_000_000_000, 180_000_000_000))
    done_file = OUT_ROOT / "2d_ro_m05_fold_N48.json"
    if done_file.exists():
        return json.loads(done_file.read_text())

    run_root = OUT_ROOT / "runs_2d_n48_fold"
    if run_root.exists():
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True, exist_ok=True)

    mp = MovingDomainMapping(
        n=48, H=4, intervals=1452, ro=-0.5, beta=109.0,
        scale=SCALE_M05, Rin=400.0 * SCALE_M05, reference_R=853.7908829703481, reference_omega=80.31112435889007,
    )
    # Use the 5 converged N=40 fold points as warm starts
    n40_dirs = [
        ("03_ro_m0p500_fold_01", 0.12835742890769442),
        ("05_ro_m0p500_fold_inner_left", 0.13035742890769442),
        ("02_ro_m0p500_fold_02", 0.13235742890769442),
        ("06_ro_m0p500_fold_inner_right", 0.13435742890769442),
        ("04_ro_m0p500_fold_03", 0.13635742890769442),
    ]
    pts = []
    for name, a_tgt in n40_dirs:
        src = ROOT / f"results/prf_validation_recovery_20261111/{name}/result/fields.npz"
        y0 = transfer_field(src, mp)
        q0 = unpack_harmonics(y0[:-2], mp.nr, mp.H, mp.s)
        p_phys, *_ = mp.at(y0[-1], y0[-2])
        qref = q0[:, mp.H + 1] / mass_norm(p_phys, q0[:, mp.H + 1])
        sub = run_root / name
        _, rec = correct_moving_domain(mp, qref, y0, "energy", a_tgt, sub, budget=3600.0, max_newton=10)
        if not rec.get("accepted"):
            raise RuntimeError(f"2D N=48 {name} failed: {rec.get('failure')}")
        pts.append(dict(name=name, A1=float(rec["A1"]), Rout=float(rec["Rout"]), omega=float(rec["omega"]), seconds=float(rec["seconds"])))
        print(f"[2D N48 {name}] A1={rec['A1']:.5f} Rout={rec['Rout']:.5f} ({rec['seconds']:.1f}s)", flush=True)
        gc.collect()

    fit5 = quadratic_fold_fit(pts)
    out = dict(ro=-0.5, beta=109, N=48, Nr=1452, H=4, fold=fit5, points=pts)
    atomic_write_json(done_file, out)
    print(f"[2D DONE N48 fold] Rout_fold={fit5['Rout']:.5f} A1={fit5['A1']:.5f}", flush=True)
    return out


def worker_farfield_and_outlet() -> dict:
    """2E: (a) j=0 far-field map stretching a_map in {2, 4, 6}; (b) extended outlet Rout = a+100s, a+140s, a+180s."""
    resource.setrlimit(resource.RLIMIT_AS, (140_000_000_000, 140_000_000_000))
    done_file = OUT_ROOT / "2e_farfield_and_outlet.json"
    if done_file.exists():
        return json.loads(done_file.read_text())

    out = {"outlet_extension": [], "map_stretching": []}
    run_root = OUT_ROOT / "runs_2e"
    if run_root.exists():
        shutil.rmtree(run_root)
    run_root.mkdir(parents=True, exist_ok=True)

    # Part A: Extended outlet domain keeping sponge onset a = 732.40465 fixed (S5)
    a_fixed = 855.5733626621944 - 100.0 * SCALE_M05
    dr_base = (855.5733626621944 - 400.0 * SCALE_M05) / 862
    seed_up = ROOT / "results/ro_scan_20261101/S2/ro_m0p500/attempts/N40_855.573362662_H5/result/fields.npz"
    prev_path = seed_up
    for dist_fac in (100.0, 140.0, 180.0):
        rout_t = a_fixed + dist_fac * SCALE_M05
        nr_t = int(round((rout_t - 400.0 * SCALE_M05) / dr_base))
        mp = MovingDomainMapping(
            n=32, H=4, intervals=nr_t, ro=-0.5, beta=109.0,
            scale=SCALE_M05, Rin=400.0 * SCALE_M05, reference_R=853.7908829703481,
            reference_omega=80.31112435889007, outer_distance=dist_fac * SCALE_M05,
        )
        # Transfer onto same physical R range (extrapolate constant beyond previous Rout)
        with np.load(prev_path, allow_pickle=False) as d_src:
            r_old = d_src["radii"]
            xi_old = d_src["xi"]
            q_old = d_src["field"]
            h_old = int(d_src["H"])
            w_old = float(d_src["omega"])
        r_new = 400.0 * SCALE_M05 + (rout_t - 400.0 * SCALE_M05) * mp.xi
        q_new = np.zeros((mp.nr, 2 * mp.H + 1, mp.s), dtype=complex)
        # First interpolate in z using BarycentricInterpolator if needed
        from scipy.interpolate import BarycentricInterpolator
        m_old = len(xi_old)
        m_new = mp.m
        for j in range(min(h_old, mp.H) + 1):
            src_j = q_old[:, h_old + j].reshape(len(r_old), 4, m_old)
            if m_old != m_new:
                tmp = np.empty((len(r_old), 4, m_new), dtype=complex)
                for c in range(4):
                    bi_r = BarycentricInterpolator(xi_old, src_j[:, c, :].real, axis=1)
                    bi_i = BarycentricInterpolator(xi_old, src_j[:, c, :].imag, axis=1)
                    tmp[:, c, :] = bi_r(mp.ops[0].grid.xi if hasattr(mp, "ops") else np.linspace(-1, 1, m_new))
                # Use transfer_field's exact z-interpolation via temporary problem
            # Easier: build mapping at old Rout to use transfer_field's z-interp, then pad R!
        # Clean way: use transfer_field on r_clamped
        mp_old_z = MovingDomainMapping(
            n=32, H=4, intervals=len(r_old) - 1, ro=-0.5, beta=109.0,
            scale=SCALE_M05, Rin=float(r_old[0]), reference_R=float(r_old[-1]),
            reference_omega=w_old, outer_distance=float(r_old[-1]) - a_fixed,
        )
        y_z = transfer_field(prev_path, mp_old_z)
        q_z = unpack_harmonics(y_z[:-2], mp_old_z.nr, mp_old_z.H, mp_old_z.s)
        r_clamp = np.clip(r_new, r_old[0], r_old[-1])
        for j in range(mp.H + 1):
            for col in range(mp.s):
                q_new[:, mp.H + j, col] = (
                    np.interp(r_clamp, r_old, q_z[:, mp.H + j, col].real)
                    + 1j * np.interp(r_clamp, r_old, q_z[:, mp.H + j, col].imag)
                )
            if j:
                q_new[:, mp.H - j] = q_new[:, mp.H + j].conj()
        y0 = np.r_[pack_harmonics(q_new), w_old, rout_t]
        p_phys, *_ = mp.at(rout_t, w_old)
        qref = q_new[:, mp.H + 1] / mass_norm(p_phys, q_new[:, mp.H + 1])
        sub = run_root / f"outlet_d{int(dist_fac)}"
        y_sol, rec = correct_moving_domain(mp, qref, y0, "Rout", rout_t, sub, budget=3600.0, max_newton=12)
        if not rec.get("accepted"):
            raise RuntimeError(f"2E outlet dist={dist_fac} failed: {rec.get('failure')}")
        # Measure v0 at outlet (z_s = 1.3) and front R_f
        q_sol = unpack_harmonics(y_sol[:-2], mp.nr, mp.H, mp.s)
        p_sol, *_ = mp.at(y_sol[-1], y_sol[-2])
        grid_z = p_sol.ops[0].grid
        from scipy.interpolate import BarycentricInterpolator as BI
        # Find xi corresponding to z_s = 1.3
        # z = 2*(1+eta)/(1-eta) -> eta = (z-2)/(z+2)
        bi_v0 = BI(grid_z.xi, q_sol[:, mp.H, mp.m : 2 * mp.m].real, axis=1)
        # invert z(xi) = 1.3
        idx_z = int(np.argmin(np.abs(grid_z.z[:-1] - 1.3)))
        v0_out = float(q_sol[-1, mp.H, mp.m + idx_z].real)
        w0_inf_max = float(np.max(np.abs(q_sol[:, mp.H, 2 * mp.m + (mp.m - 1)].real)))
        out["outlet_extension"].append(
            dict(
                dist_factor=dist_fac,
                Rout=float(rec["Rout"]),
                a=float(rec["a"]),
                Nr=nr_t,
                omega=float(rec["omega"]),
                A1=float(rec["A1"]),
                v0_at_outlet_z1p3=v0_out,
                w0_inf_max=w0_inf_max,
                fields=str((sub / "fields.npz").relative_to(ROOT)),
            )
        )
        print(f"[2E outlet d={dist_fac:.0f}s] Rout={rec['Rout']:.2f} omega={rec['omega']:.6f} A1={rec['A1']:.6f} v0_out={v0_out:.3e}", flush=True)
        prev_path = sub / "fields.npz"

    # Part B: Wall-normal rational mapping parameter a_map in {2.0, 4.0, 6.0} (S12)
    # Run in subprocesses so lru_cache on pier_grid is completely clean for each a_map
    import subprocess
    for a_map in (2.0, 4.0, 6.0):
        code_snippet = f"""
import os, json, sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[k]='1'
sys.path.insert(0, {str(ROOT / 'src')!r})
import numpy as np
from pathlib import Path
import llsa.secondary.discretization as disc
orig_pg = disc.pier_grid
def patched_pg(n=40, a={a_map}, b=0.6, c=0.5):
    return orig_pg(n=n, a={a_map}, b=b, c=c)
disc.pier_grid = patched_pg
import llsa.secondary.operators as ops_mod
ops_mod.pier_grid = patched_pg
from llsa.radial.moving_domain import MovingDomainMapping, correct_moving_domain, unpack_harmonics, mass_norm, pack_harmonics
from scipy.interpolate import PchipInterpolator

mp = MovingDomainMapping(n=32, H=4, intervals=862, ro=-0.5, beta=109.0,
    scale={SCALE_M05}, Rin={400.0*SCALE_M05}, reference_R=853.7908829703481, reference_omega=80.31112435889007)
src = Path({str(ROOT / 'results/caf_supplements_20261125/phase2_parallel/conv_radial_N32_H4_Nr1200/result/fields.npz')!r})
with np.load(src, allow_pickle=False) as d:
    r_old, z_old, q_old, h_old, w_old, rout_old = d['radii'], d['z'], d['field'], int(d['H']), float(d['omega']), float(d['Rout'])
p_tmp, *_ = mp.at(rout_old, w_old)
z_new = p_tmp.ops[0].grid.z
r_new = p_tmp.radii
m_old, m_new = len(z_old), len(z_new)
# Interpolate in physical (r, z) using log(1+z) coordinate (bounded)
u_old = np.r_[np.log1p(z_old[:-1]), 1e6]
u_new = np.r_[np.log1p(z_new[:-1]), 1e6]
q_new = np.zeros((mp.nr, 2*mp.H+1, mp.s), dtype=complex)
for j in range(mp.H+1):
    # First interpolate in r
    arr_old = q_old[:, h_old+j].reshape(len(r_old), 4, m_old)
    tmp_r = np.empty((mp.nr, 4, m_old), dtype=complex)
    for c in range(4):
        for k in range(m_old):
            tmp_r[:, c, k] = np.interp(r_new, r_old, arr_old[:, c, k].real) + 1j*np.interp(r_new, r_old, arr_old[:, c, k].imag)
    arr_new = np.empty((mp.nr, 4, m_new), dtype=complex)
    for ir in range(mp.nr):
        for c in range(4):
            arr_new[ir, c, :-1] = np.interp(u_new[:-1], u_old[:-1], tmp_r[ir, c, :-1].real) + 1j*np.interp(u_new[:-1], u_old[:-1], tmp_r[ir, c, :-1].imag)
            arr_new[ir, c, -1] = tmp_r[ir, c, -1]
    q_new[:, mp.H+j] = arr_new.reshape(mp.nr, mp.s)
    if j: q_new[:, mp.H-j] = q_new[:, mp.H+j].conj()
y0 = np.r_[pack_harmonics(q_new), w_old, rout_old]
qref = q_new[:, mp.H+1] / mass_norm(p_tmp, q_new[:, mp.H+1])
out_sub = Path({str(run_root / f'amap_{int(a_map)}')!r})
y_sol, rec = correct_moving_domain(mp, qref, y0, 'Rout', rout_old, out_sub, budget=1800.0, max_newton=14)
q_sol = unpack_harmonics(y_sol[:-2], mp.nr, mp.H, mp.s)
w0_inf = float(np.max(np.abs(q_sol[:, mp.H, 2*mp.m + mp.m - 1].real)))
print('JSON_OUT:' + json.dumps(dict(a_map={a_map}, accepted=bool(rec['accepted']), Rout=float(rec['Rout']), omega=float(rec['omega']), A1=float(rec['A1']), w0_inf_max=w0_inf, z_penultimate=float(z_new[-2]))))
"""
        proc = subprocess.run([sys.executable, "-c", code_snippet], capture_output=True, text=True, check=True)
        for line in proc.stdout.splitlines():
            if line.startswith("JSON_OUT:"):
                rec_m = json.loads(line[len("JSON_OUT:"):])
                out["map_stretching"].append(rec_m)
                print(f"[2E map a={a_map}] omega={rec_m['omega']:.6f} A1={rec_m['A1']:.6f} w0_inf={rec_m['w0_inf_max']:.3e} z_N-1={rec_m['z_penultimate']:.1f}", flush=True)

    atomic_write_json(done_file, out)
    return out


def main():
    t0 = time.monotonic()
    sponge_specs = [
        dict(tag="ro_m09_S14", ro=-0.9, beta=79, scale=SCALE_M09, intervals=749, S=14.0, A1_center=0.175, dA1=0.005,
             linear_seed="results/ro_scan_20261101/S1/ro_m0p900/N32/neutral_state.npz",
             nonlinear_seed="results/ro_scan_20261101/S2/ro_m0p900/attempts/fold_H4_02/result/fields.npz"),
        dict(tag="ro_m09_S56", ro=-0.9, beta=79, scale=SCALE_M09, intervals=749, S=56.0, A1_center=0.175, dA1=0.005,
             linear_seed="results/ro_scan_20261101/S1/ro_m0p900/N32/neutral_state.npz",
             nonlinear_seed="results/ro_scan_20261101/S2/ro_m0p900/attempts/fold_H4_02/result/fields.npz"),
        dict(tag="ro_m01_S14", ro=-0.1, beta=398, scale=SCALE_M01, intervals=2227, S=14.0, A1_center=0.036, dA1=0.0015,
             linear_seed="results/ro_scan_20261101/S1c/ro_m0p100/N40/neutral_state.npz",
             nonlinear_seed="results/prf_validation_recovery_20261111/07_ro_m0p100_fold_02/result/fields.npz"),
        dict(tag="ro_m01_S56", ro=-0.1, beta=398, scale=SCALE_M01, intervals=2227, S=56.0, A1_center=0.036, dA1=0.0015,
             linear_seed="results/ro_scan_20261101/S1c/ro_m0p100/N40/neutral_state.npz",
             nonlinear_seed="results/prf_validation_recovery_20261111/07_ro_m0p100_fold_02/result/fields.npz"),
    ]

    results = {}
    with cf.ProcessPoolExecutor(max_workers=9) as pool:
        futs = {
            pool.submit(worker_beta_scan, "ro_m1"): "beta_scan_ro_m1",
            pool.submit(worker_beta_scan, "ro_m05"): "beta_scan_ro_m05",
            pool.submit(worker_ro_m095): "ro_m095",
            pool.submit(worker_n48_fold): "n48_fold",
            pool.submit(worker_farfield_and_outlet): "farfield_and_outlet",
        }
        for sp in sponge_specs:
            futs[pool.submit(worker_sponge_case, sp)] = f"sponge_{sp['tag']}"

        for fut in cf.as_completed(futs):
            key = futs[fut]
            try:
                results[key] = fut.result()
                print(f"=== COMPLETED {key} ===", flush=True)
            except Exception as exc:
                results[key] = {"error": repr(exc)}
                print(f"!!! FAILED {key}: {exc!r} !!!", flush=True)

    atomic_write_json(
        OUT_ROOT / "PARALLEL_MASTER_SUMMARY.json",
        dict(total_wall_seconds=float(time.monotonic() - t0), results=results),
    )
    print(f"ALL PARALLEL PHYSICS SUPPLEMENTS FINISHED in {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
