"""Certified shift-invert Arnoldi solver with shared-LU adjoint recovery.

Implements D2f (normwise + componentwise backward error) and D2g (normwise +
RHS-relative error) inverse certification policies, iterative refinement,
bounded GMRES repair, optional extended-precision residual evaluation, and
independent physical-pencil residual certification for both right and left modes.
"""
from time import monotonic

import numpy as np
from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs, gmres

from .factors import RowScaledSuperLU

VALID_INVERSE_POLICIES = ("backward", "rhs_relative", "normwise_rhs_relative")


def _build_inverse_operator(
    *,
    matrix,
    b_diag,
    factor,
    adjoint,
    policy,
    normwise_accept,
    componentwise_accept,
    relative_accept,
    extended_refinement,
    stats,
    check,
    inverse_diagnostic,
    recovery,
):
    side = "left" if adjoint else "right"
    stats[side + "_linear_policy"] = dict(
        name="D2g"
        if policy == "normwise_rhs_relative"
        else ("D2f" if policy == "backward" else "rhs_relative"),
        normwise_accept=normwise_accept if policy != "rhs_relative" else None,
        componentwise_accept=componentwise_accept if policy == "backward" else None,
        rhs_relative_accept=relative_accept if policy != "backward" else None,
        componentwise_diagnostic_only=policy != "backward",
    )
    for key in ("normwise_backward", "componentwise_backward", "rhs_relative"):
        stats[side + "_maximum_" + key] = 0.0

    A = matrix.conj().T if adjoint else matrix
    absA = abs(A).tocsr()
    anorm = float(np.max(np.asarray(absA.sum(axis=1))))
    csr = A.tocsr()
    singleton_rows = np.flatnonzero(np.diff(csr.indptr) == 1)
    offsets = csr.indptr[singleton_rows]
    singleton_cols, singleton_vals = csr.indices[offsets], csr.data[offsets]
    extended = A.astype(np.clongdouble) if extended_refinement else A
    accurate = LinearOperator(
        A.shape,
        matvec=lambda y: np.asarray(extended @ y, dtype=complex),
        dtype=complex,
    )
    solve = factor.solve_adjoint if adjoint else factor.solve

    def projected_solve(rhs):
        y = np.asarray(solve(rhs), complex)
        y[singleton_cols] = rhs[singleton_rows] / singleton_vals
        return y

    def measure(y, rhs, denom):
        r = np.asarray(np.asarray(rhs, dtype=extended.dtype) - extended @ y, dtype=complex)
        relative = float(np.linalg.norm(r) / denom)
        normwise = float(
            np.linalg.norm(r, np.inf)
            / max(anorm * np.linalg.norm(y, np.inf) + np.linalg.norm(rhs, np.inf), 1e-300)
        )
        componentwise = float(
            np.max(abs(r) / np.maximum(absA @ abs(y) + abs(rhs), 1e-300))
        )
        if policy == "backward":
            score = max(normwise / normwise_accept, componentwise / componentwise_accept)
        elif policy == "normwise_rhs_relative":
            score = max(normwise / normwise_accept, relative / relative_accept)
        else:
            score = relative / relative_accept
        return r, relative, normwise, componentwise, score

    def action(x, raw=False):
        check()
        # True adjoint of T = -K^-1 B is -B^H K^-H. Its Arnoldi vectors y
        # recover the physical pencil left mode K^-H y.
        rhs = np.asarray(x) if adjoint else -b_diag * x
        denom = max(np.linalg.norm(rhs), 1e-300)
        y = projected_solve(rhs)
        best, err = y.copy(), np.inf
        best_score = np.inf
        direct = []
        krylov_info = None
        for attempt in range(3):
            r, relative, normwise, componentwise, score = measure(y, rhs, denom)
            direct.append(
                dict(
                    accurate_relative=float(relative),
                    float64_relative=float(np.linalg.norm(rhs - A @ y) / denom),
                    amplification=float(np.linalg.norm(y) / denom),
                    normwise_backward=normwise,
                    componentwise_backward=componentwise,
                )
            )
            if score < best_score:
                best, err, best_score = y.copy(), relative, score
            if score <= 1 or attempt == 2:
                break
            y += projected_solve(r)
            y[singleton_cols] = rhs[singleton_rows] / singleton_vals
            stats["refinement_calls"] += 1

        if best_score > 1:
            stats["krylov_repairs"] += 1

            def precondition(v):
                check()
                return projected_solve(v)

            pre = LinearOperator(A.shape, matvec=precondition, dtype=complex)
            candidate, krylov_info = gmres(
                accurate,
                rhs,
                x0=best,
                M=pre,
                rtol=1e-10,
                atol=0,
                restart=35,
                maxiter=5,
                callback=lambda value: check(),
                callback_type="pr_norm",
            )
            candidate[singleton_cols] = rhs[singleton_rows] / singleton_vals
            _, rel, _, _, score = measure(candidate, rhs, denom)
            if score < best_score:
                best, err, best_score = candidate, rel, score

        check()
        _, err, normwise, componentwise, best_score = measure(best, rhs, denom)
        stats["inverse_calls"] += 1
        stats["maximum_inverse_relative"] = max(stats["maximum_inverse_relative"], err)
        float64_relative = float(np.linalg.norm(rhs - A @ best) / denom)
        stats["maximum_inverse_float64_relative"] = max(
            stats["maximum_inverse_float64_relative"], float64_relative
        )
        stats["maximum_normwise_backward"] = max(stats["maximum_normwise_backward"], normwise)
        stats["maximum_componentwise_backward"] = max(
            stats["maximum_componentwise_backward"], componentwise
        )
        for key, value in (
            ("normwise_backward", normwise),
            ("componentwise_backward", componentwise),
            ("rhs_relative", float64_relative),
        ):
            stats[side + "_maximum_" + key] = max(stats[side + "_maximum_" + key], value)

        if inverse_diagnostic is not None:
            failed = not np.isfinite(best_score) or best_score > 1
            record = dict(
                call=stats["inverse_calls"],
                adjoint=adjoint,
                direct=direct,
                krylov_info=krylov_info,
                accurate_relative=err,
                float64_relative=float64_relative,
                rhs_norm=float(denom),
                amplification=float(np.linalg.norm(best) / denom),
                residual_precision=stats["inverse_residual_precision"],
                inverse_policy=policy,
                inverse_accept=None if policy == "backward" else relative_accept,
                normwise_backward=normwise,
                componentwise_backward=componentwise,
                normwise_accept=normwise_accept,
                componentwise_accept=componentwise_accept if policy == "backward" else None,
                componentwise_is_diagnostic=policy != "backward",
                accepted=not failed,
            )
            if failed or stats["inverse_calls"] == 1:
                record["cancellation_ratio"] = float(np.linalg.norm(abs(A) @ abs(best)) / denom)
            arrays = dict(rhs=rhs, solution=best) if failed else None
            inverse_diagnostic(record, arrays)

        if not np.isfinite(best_score) or best_score > 1:
            raise RuntimeError(
                f"uncertified inverse action: rhs={err:.3e}, "
                f"normwise={normwise:.3e}, componentwise={componentwise:.3e}"
            )
        return -b_diag * best if adjoint and not raw else best

    if adjoint:
        recovery["left"] = lambda x: action(x, raw=True)
    return LinearOperator(matrix.shape, matvec=action, dtype=complex)


def certified_shift_invert(
    J,
    B,
    b_diag,
    shift,
    *,
    residual_fn,
    energy_fn,
    assembly_seconds=0.0,
    check=None,
    k=6,
    ncv=None,
    tol=1e-9,
    maxiter=250,
    factor_factory=None,
    left=True,
    residual_accept=1e-8,
    inverse_accept=1e-8,
    v0=None,
    extended_refinement=False,
    inverse_diagnostic=None,
    inverse_policy="backward",
    normwise_accept=1e-12,
    componentwise_accept=1e-10,
    adjoint_inverse_policy="normwise_rhs_relative",
    adjoint_inverse_accept=1e-5,
    reused_right=None,
    reused_right_complete=False,
):
    """Run certified shift-invert Arnoldi on ``(J + sigma * B) v = 0``."""
    check = check or (lambda: None)
    check()
    if inverse_policy not in VALID_INVERSE_POLICIES or adjoint_inverse_policy not in VALID_INVERSE_POLICIES:
        raise ValueError("unknown inverse certification policy")
    size = J.shape[0]
    if reused_right is not None:
        reuse_values = np.asarray(reused_right[0], complex)
        reuse_vectors = np.asarray(reused_right[1], complex)
        if (
            reuse_values.shape != (k,)
            or reuse_vectors.shape != (size, k)
            or not np.all(np.isfinite(reuse_values))
            or not np.all(np.isfinite(reuse_vectors))
        ):
            raise ValueError("reused_right must contain finite k values and physical right vectors")
        if any(residual_fn(z, reuse_vectors[:, i]) > residual_accept for i, z in enumerate(reuse_values)):
            raise ValueError("reused right eigenpair fails current physical pencil certificate")

    start = monotonic()
    shift = complex(shift)
    matrix = (J + shift * B).tocsc()
    factor = (factor_factory or RowScaledSuperLU)(matrix)
    stats = dict(
        shift=[shift.real, shift.imag],
        inverse_calls=0,
        maximum_inverse_relative=0.0,
        refinement_calls=0,
        maximum_inverse_float64_relative=0.0,
        maximum_normwise_backward=0.0,
        maximum_componentwise_backward=0.0,
        inverse_policy="side_specific; see right_linear_policy and left_linear_policy",
        right_inverse_policy=inverse_policy,
        normwise_accept=normwise_accept,
        right_componentwise_accept=componentwise_accept,
        maximum_componentwise_backward_is_diagnostic=True,
        right_rhs_relative_gate=None if inverse_policy == "backward" else inverse_accept,
        inverse_residual_precision="complex256" if extended_refinement else "complex128",
        krylov_repairs=0,
        arpack_complete=True,
        left_arpack_complete=True,
    )
    recovery = {}

    def inverse(adjoint=False):
        return _build_inverse_operator(
            matrix=matrix,
            b_diag=b_diag,
            factor=factor,
            adjoint=adjoint,
            policy=adjoint_inverse_policy if adjoint else inverse_policy,
            normwise_accept=normwise_accept,
            componentwise_accept=componentwise_accept,
            relative_accept=adjoint_inverse_accept if adjoint else inverse_accept,
            extended_refinement=extended_refinement,
            stats=stats,
            check=check,
            inverse_diagnostic=inverse_diagnostic,
            recovery=recovery,
        )

    def arnoldi(T, seed, side):
        try:
            return eigs(T, k=k, which="LM", ncv=ncv, tol=tol, maxiter=maxiter, v0=seed)
        except ArpackNoConvergence as exc:
            stats[side + "arpack_complete" if side else "arpack_complete"] = False
            return exc.eigenvalues, exc.eigenvectors

    try:
        seed = (
            np.random.default_rng(731).normal(size=size).astype(complex)
            if v0 is None
            else v0
        )
        if reused_right is None:
            right_started = monotonic()
            mu, right = arnoldi(inverse(False), seed, "")
            values = shift + 1 / mu
            stats["right_spectrum_reused"] = False
            stats["right_arnoldi_seconds"] = monotonic() - right_started
        else:
            values, right = reuse_values, reuse_vectors
            stats["right_spectrum_reused"] = True
            stats["arpack_complete"] = bool(reused_right_complete)
            stats["right_arnoldi_seconds"] = 0.0
            stats["right_linear_policy"] = dict(
                name="supplied eigenpairs; original physical residuals recertified"
            )

        order = np.argsort(-values.real)
        values, right = values[order], right[:, order]
        left_vectors = None
        left_values = None
        if left and len(values):
            left_started = monotonic()
            try:
                lm, lv = arnoldi(inverse(True), seed.conj(), "left_")
                # lm = 1 / (conj(sigma) - conj(shift)); convert to sigma.
                left_values = np.conj(np.conj(shift) + 1 / lm)
                left_vectors = (
                    np.column_stack(
                        [recovery["left"](lv[:, np.argmin(abs(left_values - z))]) for z in values]
                    )
                    if len(lm)
                    else None
                )
            except Exception as exc:
                stats["left_arpack_complete"] = False
                stats["left_error"] = type(exc).__name__ + ": " + str(exc)
            stats["left_arnoldi_seconds"] = monotonic() - left_started

        records = []
        for i, value in enumerate(values):
            rr = residual_fn(value, right[:, i])
            record = dict(
                value=[float(value.real), float(value.imag)],
                residual=rr,
                accepted=bool(rr <= residual_accept),
                right=energy_fn(right[:, i]),
                left_accepted=False if left else None,
            )
            if left_vectors is not None:
                lr = residual_fn(value, left_vectors[:, i], left=True)
                record.update(
                    left_residual=lr,
                    left=energy_fn(left_vectors[:, i]),
                    left_accepted=bool(lr <= residual_accept),
                    left_eigenvalue_distance=float(np.min(abs(left_values - value))),
                )
            records.append(record)

        stats.update(
            seconds=monotonic() - start,
            matrix_nnz=int(J.nnz),
            assembly_seconds=assembly_seconds,
            factor=getattr(factor, "info", {}),
            exhaustive_spectrum=False,
        )
        return values, right, left_vectors, records, stats
    finally:
        if hasattr(factor, "close"):
            factor.close()
