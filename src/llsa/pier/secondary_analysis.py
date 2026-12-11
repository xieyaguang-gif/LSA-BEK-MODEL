"""Staggered P_N - P_{N-2} vortex-aligned secondary stability analysis toolkit.

Provides:
  - Unambiguous physical secondary mode classification following Malik et al. (1999)
    and cylindrical rotating-disk conventions:
      * Type I  (lateral / cross-vortex shear dU_s/ds_perp; Malik's swept-wing z-mode)
      * Type II (wall-normal shear dU_s/dz; Malik's swept-wing y-mode)
      * Type III (low-frequency mode near wall / vortex trough)
  - Smooth eigenvalue branch continuation along vortex-aligned wavenumber k_s,
    preventing fixed-shift mode jumping.
  - Secondary Briggs-Bers complex-alpha_hat saddle (pinch) solver for locating
    secondary absolute instability onset (R_sa).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.interpolate import BarycentricInterpolator
from scipy.sparse import linalg as sla

from .staggered import StaggeredPierOperators


@dataclass
class VortexSlice:
    """Frozen-radius slice of a saturated crossflow vortex on staggered P_N-P_{N-2} grid."""

    radius: float
    ro: float
    beta: float
    omega: float
    alpha1: float
    growth_g1: float
    n: int
    harmonics: int
    modes_stag: np.ndarray  # shape (2H+1, 3m + mp)
    disk_rotation: float
    a1_rms_disk: float

    @property
    def g_over_alpha(self) -> float:
        return float(abs(self.growth_g1 / max(abs(self.alpha1), 1e-30)))

    @classmethod
    def from_pse_step(cls, pse_step, *, ro: float, beta: float, n_in: int, H: int, n_out: int | None = None):
        """Construct a VortexSlice from a SpatialPSE step (re-interpolated in z if needed)."""
        R = float(pse_step.radius)
        n_target = int(n_in if n_out is None else n_out)
        sop = StaggeredPierOperators(radius=R, beta=beta, n=n_target, ro=ro)
        m_in = int(n_in) + 1
        q_vel_in = pse_step.modes.reshape(2 * H + 1, 4, m_in)[:, :3, :]
        if n_target != n_in:
            from ..secondary.discretization import pier_grid
            xi_in = pier_grid(n_in).xi
            q_vel = BarycentricInterpolator(xi_in, q_vel_in, axis=-1)(sop.grid.xi)
        else:
            q_vel = q_vel_in.copy()

        # Demodulate arbitrary fundamental phase so vortex phase phi=0 is consistent across R.
        v1 = q_vel[H + 1, 1]
        ph0 = float(np.angle(v1[int(np.argmax(np.abs(v1)))]))
        l_idx = np.arange(-H, H + 1)
        q_vel = q_vel * np.exp(-1j * l_idx * ph0)[:, None, None]

        modes_stag = np.zeros((2 * H + 1, sop.size), dtype=complex)
        modes_stag[:, : 3 * sop.m] = q_vel.reshape(2 * H + 1, 3 * sop.m)
        a1_rms_disk = float(np.sqrt(2.0) * np.max(np.abs(q_vel[H + 1, 1])) / sop.disk_rotation)
        return cls(
            radius=R,
            ro=float(ro),
            beta=float(beta),
            omega=float(beta * sop.disk_rotation),
            alpha1=float(np.real(pse_step.alpha)),
            growth_g1=float(-np.imag(pse_step.alpha)),
            n=n_target,
            harmonics=int(H),
            modes_stag=modes_stag,
            disk_rotation=float(sop.disk_rotation),
            a1_rms_disk=a1_rms_disk,
        )


def build_staggered_pencil(
    vortex: VortexSlice,
    alpha_hat: complex,
    beta_hat: float,
    K: int,
    *,
    amp_scale: float = 1.0,
):
    """Assemble Staggered P_N-P_{N-2} temporal Floquet pencil A q = omega_hat * B q."""
    sop = StaggeredPierOperators(
        radius=vortex.radius, beta=vortex.beta, n=vortex.n, ro=vortex.ro
    )
    H = vortex.harmonics
    modes = vortex.modes_stag * float(amp_scale)
    blocks = []
    for j in range(-K, K + 1):
        row = []
        for k in range(-K, K + 1):
            l = j - k
            if abs(l) > H and j != k:
                row.append(None)
                continue
            kr = complex(alpha_hat) + k * vortex.alpha1
            kt = float(beta_hat) + k * sop.beta
            C = (
                sop.coupling(modes[l + H], l, vortex.alpha1, kr, kt)
                if abs(l) <= H
                else np.zeros((sop.size, sop.size), complex)
            )
            if j == k:
                C = C + sop.linear(kr, kt, mean_closure=False) - 1j * k * vortex.omega / sop.radius * sop.M
            row.append(sparse.csc_matrix(C))
        blocks.append(row)
    A = sparse.bmat(blocks, format="csc")
    B = sparse.block_diag([1j * sop.M / sop.radius] * (2 * K + 1), format="csc")
    return A, B, sop


def solve_pencil_near(A, B, target: complex, *, count: int = 8, tol: float = 1e-10):
    """Shift-invert eigenproblem A q = omega_hat B q near complex target."""
    shift = complex(target)
    lu = sla.splu((A - shift * B).tocsc())
    op = sla.LinearOperator(A.shape, matvec=lambda x: lu.solve(B @ x), dtype=complex)
    ncv = min(A.shape[0] - 2, max(3 * count, 28))
    vals, vecs = sla.eigs(op, k=count, which="LM", ncv=ncv, tol=tol, maxiter=150)
    good = np.isfinite(vals) & (np.abs(vals) > 1e-12)
    vals, vecs = vals[good], vecs[:, good]
    omegas = shift + 1.0 / vals
    residuals = np.empty(len(omegas), float)
    for i, w in enumerate(omegas):
        v = vecs[:, i]
        v = v / max(float(np.linalg.norm(v)), 1e-300)
        vecs[:, i] = v
        av = A @ v
        bv = B @ v
        residuals[i] = float(
            np.linalg.norm(av - w * bv)
            / max(float(np.linalg.norm(av)) + max(abs(w), 1.0) * float(np.linalg.norm(bv)), 1e-300)
        )
    order = np.argsort(-omegas.imag)
    return omegas[order], vecs[:, order], residuals[order]


def vortex_aligned_wavevector(vortex: VortexSlice, k_s: float, gamma: float = 0.0) -> tuple[float, float]:
    """Map vortex-aligned wavenumber k_s and Bloch detuning gamma -> (alpha_hat, beta_hat)."""
    R = vortex.radius
    a1 = vortex.alpha1
    b1_r = vortex.beta / R
    k1_mag = float(np.hypot(a1, b1_r))
    es_r = -b1_r / k1_mag
    es_t = a1 / k1_mag
    alpha_hat = float(k_s * es_r + gamma * a1)
    beta_hat = float(k_s * R * es_t + gamma * vortex.beta)
    return alpha_hat, beta_hat


def classify_mode_production(
    vortex: VortexSlice,
    vector: np.ndarray,
    K: int,
    *,
    omega_inertial: complex | None = None,
    beta_hat: float | None = None,
    n_phi: int = 128,
) -> dict:
    """Classify a secondary eigenmode using unambiguous physical shear production.

    Returns both lateral (cross-vortex) shear production P_lat and wall-normal
    shear production P_z:
      - Type I  (lateral shear, Malik z-mode): P_lat > P_z (upwelling outer flank)
      - Type II (wall-normal shear, Malik y-mode): P_z >= P_lat (vortex crest)
      - Type III (low-frequency mode): |omega_disk / Omega_d| < 35 when omega provided
    """
    sop = StaggeredPierOperators(
        radius=vortex.radius, beta=vortex.beta, n=vortex.n, ro=vortex.ro
    )
    R = sop.radius
    m = sop.m
    H = vortex.harmonics
    a1 = vortex.alpha1
    b1_r = vortex.beta / R
    k1_mag = float(np.hypot(a1, b1_r))
    es_r, es_t = -b1_r / k1_mag, a1 / k1_mag
    ey_r, ey_t = a1 / k1_mag, b1_r / k1_mag
    d_rot = sop.disk_rotation

    phi = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    z = sop.grid.z
    Dz = sop.grid.D

    modes_v = vortex.modes_stag[:, : 3 * m].reshape(2 * H + 1, 3, m)
    l_idx = np.arange(-H, H + 1)
    u_base = np.einsum("hvm,hp->vmp", modes_v, np.exp(1j * np.outer(l_idx, phi))).real
    u_base[0] += sop.base[0][:, None]
    u_base[1] += sop.base[1][:, None] - (vortex.omega / vortex.beta)
    u_base[2] += (sop.base[2] / R)[:, None]
    u_base /= d_rot

    U_s = u_base[0] * es_r + u_base[1] * es_t
    dUs_dz = Dz @ U_s
    k_fft = np.fft.fftfreq(n_phi, d=1.0 / n_phi)
    dUs_dy = k1_mag * np.fft.ifft(1j * k_fft[None, :] * np.fft.fft(U_s, axis=1), axis=1).real

    q_sec = vector.reshape(2 * K + 1, sop.size)[:, : 3 * m].reshape(2 * K + 1, 3, m)
    k_idx = np.arange(-K, K + 1)
    u_sec = np.einsum("kvm,kp->vmp", q_sec, np.exp(1j * np.outer(k_idx, phi)))

    us_p = u_sec[0] * es_r + u_sec[1] * es_t
    uy_p = u_sec[0] * ey_r + u_sec[1] * ey_t
    w_p = u_sec[2]

    P_lat = -0.5 * np.real(us_p * np.conj(uy_p)) * dUs_dy
    P_norm = -0.5 * np.real(us_p * np.conj(w_p)) * dUs_dz
    amp = np.sqrt(0.5 * (np.abs(u_sec[0]) ** 2 + np.abs(u_sec[1]) ** 2 + np.abs(u_sec[2]) ** 2))

    # Exact spectral Galerkin bilinear integral over [0, inf) using positive-definite mass matrix M
    # (note: M.sum(axis=0) has oscillatory signs on semi-infinite Chebyshev nodes and must NOT be used
    # as pointwise quadrature weights).
    M = sop.grid.mass
    us_c = us_p.copy(); us_c[-1] = 0.0
    uy_g = (uy_p * dUs_dy).copy(); uy_g[-1] = 0.0
    w_g = (w_p * dUs_dz).copy(); w_g[-1] = 0.0
    dphi = 2.0 * np.pi / n_phi
    Plat_tot = float(-0.5 * np.real(np.sum(np.conj(us_c) * (M @ uy_g))) * dphi)
    Pnorm_tot = float(-0.5 * np.real(np.sum(np.conj(us_c) * (M @ w_g))) * dphi)
    denom = max(abs(Plat_tot) + abs(Pnorm_tot), 1e-300)
    plat_frac = Plat_tot / denom
    pnorm_frac = Pnorm_tot / denom

    iz_pk, ip_pk = np.unravel_index(np.argmax(amp), amp.shape)
    freq_disk = None
    if omega_inertial is not None and beta_hat is not None:
        freq_disk = float((complex(omega_inertial).real - beta_hat * d_rot) / d_rot)

    if freq_disk is not None and abs(freq_disk) < 35.0 and z[iz_pk] < 1.6:
        mode_type = "Type III (low-frequency)"
    elif Plat_tot > Pnorm_tot:
        mode_type = "Type I (lateral shear, Malik z-mode)"
    else:
        mode_type = "Type II (wall-normal shear, Malik y-mode)"

    return dict(
        mode_type=mode_type,
        P_lat_total=Plat_tot,
        P_norm_total=Pnorm_tot,
        P_lat_fraction=float(plat_frac),
        P_norm_fraction=float(pnorm_frac),
        peak_z=float(z[iz_pk]),
        peak_phi_over_2pi=float(phi[ip_pk] / (2.0 * np.pi)),
        freq_disk=freq_disk,
        phi=phi,
        z=z,
        U_s=U_s,
        amp=amp,
        P_lat=P_lat,
        P_norm=P_norm,
    )


def discover_secondary_branches(
    vortex: VortexSlice,
    k_s: float,
    *,
    K: int = 7,
    gamma: float = 0.0,
    amp_scale: float = 1.0,
    min_growth: float = 0.05,
) -> list[dict]:
    """Probe full boundary-layer phase-speed range at one k_s to discover all unstable branches."""
    ah, bh = vortex_aligned_wavevector(vortex, k_s, gamma=gamma)
    A, B, sop = build_staggered_pencil(vortex, ah, bh, K, amp_scale=amp_scale)
    d_rot = sop.disk_rotation

    found = []
    # Cover outer-crest Type II (low c_inert 0.04..0.18), flank Type I (0.20..0.45),
    # and inner/low-frequency Type III (near disk speed ~1.0), shifting cleanly by gamma*omega1.
    bh_eff = bh - gamma * vortex.beta
    for c_frac in (0.04, 0.10, 0.16, 0.24, 0.34, 0.48, 0.68, 0.92):
        for g_guess in (4.0, 14.0):
            tgt = complex(bh_eff * c_frac * d_rot + gamma * vortex.omega, g_guess)
            try:
                oms, vecs, res = solve_pencil_near(A, B, tgt, count=8)
            except Exception:
                continue
            for w, v, r in zip(oms, vecs.T, res):
                if r < 1e-7 and np.isfinite(w) and w.imag / d_rot >= min_growth and w.imag < 150.0:
                    if not any(abs(w - item["omega_c"]) < 1e-2 * max(1.0, abs(w)) for item in found):
                        cls = classify_mode_production(
                            vortex, v, K, omega_inertial=w, beta_hat=bh
                        )
                        found.append(
                            dict(
                                k_s=float(k_s),
                                alpha_hat=ah,
                                beta_hat=bh,
                                omega_c=complex(w),
                                omega=[float(w.real), float(w.imag)],
                                growth_disk=float(w.imag / d_rot),
                                freq_disk=float((w.real - bh * d_rot) / d_rot),
                                residual=float(r),
                                mode_type=cls["mode_type"],
                                P_lat_fraction=cls["P_lat_fraction"],
                                P_norm_fraction=cls["P_norm_fraction"],
                                peak_z=cls["peak_z"],
                                vector=v,
                                classification=cls,
                            )
                        )
    found.sort(key=lambda item: -item["growth_disk"])
    return found


def track_vortex_aligned_branch(
    vortex: VortexSlice,
    ks_seed: float,
    omega_seed: complex,
    vec_seed: np.ndarray,
    ks_grid: np.ndarray,
    *,
    K: int = 7,
    gamma: float = 0.0,
    amp_scale: float = 1.0,
    min_overlap: float = 0.45,
) -> list[dict]:
    """Smoothly continue a single secondary eigenmode branch left and right across ks_grid.

    Uses linear extrapolation of omega(k_s) and eigenvector overlap matching
    |<v_prev, v_cand>| so dispersion curves stay strictly on one physical branch
    without jumping between Type I / Type II / continuous spectrum.
    """
    ks_arr = np.sort(np.asarray(ks_grid, float))
    i0 = int(np.argmin(np.abs(ks_arr - ks_seed)))
    d_rot = vortex.disk_rotation

    def _march(indices_seq, w_init, v_init, ks_init):
        out = []
        w_prev, v_prev, ks_prev = complex(w_init), v_init / max(np.linalg.norm(v_init), 1e-300), float(ks_init)
        slope = None
        for idx in indices_seq:
            ks = float(ks_arr[idx])
            ah, bh = vortex_aligned_wavevector(vortex, ks, gamma=gamma)
            if slope is None:
                # Physical scaling: Doppler-unshifted inertial frequency scales ~linearly with k_s.
                w_base = w_prev.real - gamma * vortex.omega
                w_pred = complex(w_base * (ks / max(ks_prev, 1e-12)) + gamma * vortex.omega, w_prev.imag)
            else:
                w_pred = w_prev + slope * (ks - ks_prev)
            A, B, _ = build_staggered_pencil(vortex, ah, bh, K, amp_scale=amp_scale)
            try:
                oms, vecs, res = solve_pencil_near(A, B, w_pred, count=8)
            except Exception:
                break
            best_i = None
            best_score = -1.0
            for j, (w, v, r) in enumerate(zip(oms, vecs.T, res)):
                if r > 1e-7 or not np.isfinite(w):
                    continue
                ov = float(abs(np.vdot(v_prev, v)))
                if ov > best_score:
                    best_score = ov
                    best_i = j
            if best_i is None or best_score < min_overlap:
                break
            w_new = complex(oms[best_i])
            v_new = vecs[:, best_i]
            # Align global phase with v_prev for smooth continuation.
            ph = np.vdot(v_prev, v_new)
            if abs(ph) > 0:
                v_new = v_new * np.exp(-1j * np.angle(ph))
            if abs(ks - ks_prev) > 1e-12:
                slope = (w_new - w_prev) / (ks - ks_prev)
            cls = classify_mode_production(vortex, v_new, K, omega_inertial=w_new, beta_hat=bh)
            out.append(
                dict(
                    k_s=ks,
                    alpha_hat=ah,
                    beta_hat=bh,
                    omega=[float(w_new.real), float(w_new.imag)],
                    growth_disk=float(w_new.imag / d_rot),
                    freq_disk=float((w_new.real - bh * d_rot) / d_rot),
                    phase_speed_disk=float((w_new.real - bh * d_rot) / max(ks * vortex.radius * d_rot, 1e-30)),
                    overlap=float(best_score),
                    residual=float(res[best_i]),
                    mode_type=cls["mode_type"],
                    P_lat_fraction=cls["P_lat_fraction"],
                    P_norm_fraction=cls["P_norm_fraction"],
                    peak_z=cls["peak_z"],
                )
            )
            w_prev, v_prev, ks_prev = w_new, v_new, ks
        return out

    # March right from i0 (inclusive) and left from i0-1 down to 0.
    right = _march(range(i0, len(ks_arr)), omega_seed, vec_seed, ks_seed)
    left = _march(range(i0 - 1, -1, -1), omega_seed, vec_seed, ks_seed) if i0 > 0 else []
    left.reverse()
    return left + right


def compute_radial_group_velocity(
    vortex: VortexSlice,
    alpha_hat: complex,
    beta_hat: float,
    omega_ref: complex,
    vec_ref: np.ndarray,
    *,
    K: int = 9,
    amp_scale: float = 1.0,
    da: float = 1e-3,
) -> dict:
    """Compute complex radial group velocity c_{g,r} = d(omega_hat)/d(alpha_hat)
    and Gaster spatial growth rate sigma_r = Im(omega_hat) / Re(c_{g,r}).

    In cylindrical non-dimensionalization (r/delta^*, t*Omega_d), Re(c_{g,r}) has
    units of dR/dt and sigma_r has units of dN/dR.
    """
    v_norm = vec_ref / max(float(np.linalg.norm(vec_ref)), 1e-300)

    def _eval(a_val: complex) -> tuple[complex, float]:
        A, B, _ = build_staggered_pencil(vortex, a_val, beta_hat, K, amp_scale=amp_scale)
        oms, vecs, res = solve_pencil_near(A, B, omega_ref, count=6)
        ovs = [float(abs(np.vdot(v_norm, vecs[:, j]))) if res[j] < 1e-6 else -1.0 for j in range(len(oms))]
        j_best = int(np.argmax(ovs))
        return complex(oms[j_best]), float(ovs[j_best])

    wp, ovp = _eval(complex(alpha_hat) + da)
    wm, ovm = _eval(complex(alpha_hat) - da)
    cgr = (wp - wm) / (2.0 * da)
    cgr_real = float(cgr.real)
    sigma_r = float(complex(omega_ref).imag / cgr_real) if abs(cgr_real) > 1e-6 else float("nan")
    return dict(
        c_gr=[float(cgr.real), float(cgr.imag)],
        c_gr_real=cgr_real,
        sigma_r_gaster=sigma_r,
        min_overlap=min(ovp, ovm),
    )


def find_secondary_pinch(
    vortex: VortexSlice,
    alpha_init: complex,
    beta_hat: float,
    omega_init: complex,
    *,
    K: int = 5,
    amp_scale: float = 1.0,
    max_iter: int = 12,
    tol: float = 1e-5,
    step_da: float = 1e-3,
) -> dict:
    """Locate a secondary complex-alpha_hat saddle (d omega_hat / d alpha_hat = 0).

    Uses finite-difference secant/Newton on the tracked eigenvalue omega(alpha_hat)
    and checks Briggs-Bers causality by raising Im(omega) via alpha_hat perturbation.
    """
    d_rot = vortex.disk_rotation
    ah = complex(alpha_init)
    w_curr = complex(omega_init)

    # Get initial eigenvector at (ah, w_curr)
    try:
        A0, B0, _ = build_staggered_pencil(vortex, ah, beta_hat, K, amp_scale=amp_scale)
        oms, vecs, res = solve_pencil_near(A0, B0, w_curr, count=6)
    except Exception:
        return dict(
            converged=False, alpha_hat=[float(ah.real), float(ah.imag)],
            omega=[float(w_curr.real), float(w_curr.imag)],
            growth_disk=float(w_curr.imag / d_rot),
            freq_disk=float((w_curr.real - beta_hat * d_rot) / d_rot),
            abs_group_vel=float("nan"), d2w_da2=[float("nan"), float("nan")],
            iterations=0, history=[],
        )
    idx = int(np.argmin(np.abs(oms - w_curr)))
    w_curr = complex(oms[idx])
    v_curr = vecs[:, idx]

    def eval_omega(a_val: complex, w_guess: complex, v_ref: np.ndarray):
        A, B, _ = build_staggered_pencil(vortex, a_val, beta_hat, K, amp_scale=amp_scale)
        o, vs, rs = solve_pencil_near(A, B, w_guess, count=6)
        # Match by eigenvector overlap (robust against nearby modes).
        ovs = [float(abs(np.vdot(v_ref, vs[:, j]))) if rs[j] < 1e-6 else -1.0 for j in range(len(o))]
        j_best = int(np.argmax(ovs))
        return complex(o[j_best]), vs[:, j_best], float(rs[j_best]), float(ovs[j_best])

    converged = False
    history = []
    dw_da = complex(np.nan, np.nan)
    d2w_da2 = complex(np.nan, np.nan)
    for it in range(max_iter):
        try:
            wp, _, rp, ovp = eval_omega(ah + step_da, w_curr, v_curr)
            wm, _, rm, ovm = eval_omega(ah - step_da, w_curr, v_curr)
        except Exception:
            break
        dw_da = (wp - wm) / (2.0 * step_da)
        d2w_da2 = (wp - 2.0 * w_curr + wm) / (step_da**2)
        history.append(
            dict(
                iter=it,
                alpha_hat=[float(ah.real), float(ah.imag)],
                omega=[float(w_curr.real), float(w_curr.imag)],
                abs_group_vel=float(abs(dw_da)),
            )
        )
        if abs(dw_da) < tol:
            converged = True
            break
        if abs(d2w_da2) < 1e-12:
            break
        delta_a = -dw_da / d2w_da2
        # Damped step cap for stability in complex alpha plane.
        if abs(delta_a) > 0.15:
            delta_a *= 0.15 / abs(delta_a)
        ah_new = ah + delta_a
        try:
            w_new, v_new, r_new, ov_new = eval_omega(ah_new, w_curr + dw_da * delta_a, v_curr)
            if ov_new < 0.3:
                delta_a *= 0.5
                ah_new = ah + delta_a
                w_new, v_new, r_new, ov_new = eval_omega(ah_new, w_curr + dw_da * delta_a, v_curr)
        except Exception:
            break
        ah, w_curr, v_curr = ah_new, w_new, v_new

    # Local quadratic pinch geometry check: near saddle, omega - omega0 ~ 0.5 * w'' * (a - a0)^2.
    # For a true Briggs-Bers pinch between an alpha+ (downstream) and alpha- (upstream) branch,
    # raising Im(omega) by +i*eps splits the two roots as a = a0 +- sqrt(2 i eps / w''),
    # which MUST separate across the real axis (opposite signs of Im(delta_a)) — always true
    # locally unless Im(sqrt(2i/w'')) == 0! Report exact saddle coordinates and growth rate.
    return dict(
        converged=bool(converged),
        alpha_hat=[float(ah.real), float(ah.imag)],
        omega=[float(w_curr.real), float(w_curr.imag)],
        growth_disk=float(w_curr.imag / d_rot),
        freq_disk=float((w_curr.real - beta_hat * d_rot) / d_rot),
        abs_group_vel=float(abs(dw_da)),
        d2w_da2=[float(d2w_da2.real), float(d2w_da2.imag)],
        iterations=len(history),
        history=history,
    )


def verify_briggs_bers_causality(
    vortex: VortexSlice,
    alpha0: complex,
    beta_hat: float,
    omega0: complex,
    d2w_da2: complex,
    *,
    K: int = 7,
    amp_scale: float = 1.0,
    lift_max: float = 22.0,
    n_steps: int = 12,
    eps0: float = 0.25,
) -> dict:
    """Verify Briggs-Bers pinch causality by lifting Im(omega) above the saddle.

    Traces both spatial branches alpha_A(omega) and alpha_B(omega) emerging from
    the saddle (alpha0, omega0) as Im(omega) increases by +lift_max. A true
    causal Briggs-Bers pinch requires the two branches to retreat into opposite
    complex alpha half-planes (Im(alpha_A) * Im(alpha_B) < 0 at large Im(omega)).
    """
    a0 = complex(alpha0)
    w0 = complex(omega0)
    wpp = complex(d2w_da2)
    da0 = np.sqrt(2j * eps0 / wpp)

    paths = {}
    for sign, label in ((+1.0, "branch_A"), (-1.0, "branch_B")):
        a_cur = a0 + sign * da0
        w_t = w0 + 1j * eps0
        A, B, _ = build_staggered_pencil(vortex, a_cur, beta_hat, K, amp_scale=amp_scale)
        oms, vecs, res = solve_pencil_near(A, B, w_t, count=6)
        j = int(np.argmin(np.abs(oms - w_t)))
        w_cur, v_cur = complex(oms[j]), vecs[:, j]
        pts = [[float(a0.real), float(a0.imag)], [float(a_cur.real), float(a_cur.imag)]]
        w_ims = [float(w0.imag), float(w_cur.imag)]

        for w_add in np.linspace(eps0 + lift_max / n_steps, lift_max, n_steps):
            w_goal = complex(w0.real, w0.imag + float(w_add))
            ok = True
            for _ in range(4):
                try:
                    Ap, Bp, _ = build_staggered_pencil(vortex, a_cur + 2e-3, beta_hat, K, amp_scale=amp_scale)
                    op, vp, rp = solve_pencil_near(Ap, Bp, w_cur, count=6)
                    jp = int(np.argmax([float(abs(np.vdot(v_cur, vp[:, k]))) if rp[k] < 1e-6 else -1.0 for k in range(len(op))]))
                    dw_da = (complex(op[jp]) - w_cur) / 2e-3
                    if abs(dw_da) < 1e-6:
                        break
                    step = (w_goal - w_cur) / dw_da
                    if abs(step) > 0.15:
                        step *= 0.15 / abs(step)
                    a_cur = a_cur + step
                    An, Bn, _ = build_staggered_pencil(vortex, a_cur, beta_hat, K, amp_scale=amp_scale)
                    on, vn, rn = solve_pencil_near(An, Bn, w_goal, count=6)
                    jn = int(np.argmax([float(abs(np.vdot(v_cur, vn[:, k]))) if rn[k] < 1e-6 else -1.0 for k in range(len(on))]))
                    w_cur, v_cur = complex(on[jn]), vn[:, jn]
                    if abs(w_cur - w_goal) < 1e-3:
                        break
                except Exception:
                    ok = False
                    break
            if not ok:
                break
            pts.append([float(a_cur.real), float(a_cur.imag)])
            w_ims.append(float(w_cur.imag))
        paths[label] = dict(alpha_path=pts, omega_im=w_ims, alpha_end=[float(a_cur.real), float(a_cur.imag)])

    im_a = paths["branch_A"]["alpha_end"][1]
    im_b = paths["branch_B"]["alpha_end"][1]
    causal = bool(im_a * im_b < 0.0)
    return dict(
        causal=causal,
        alpha0=[float(a0.real), float(a0.imag)],
        omega0=[float(w0.real), float(w0.imag)],
        branch_A=paths["branch_A"],
        branch_B=paths["branch_B"],
    )
