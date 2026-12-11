"""Linear solver strategies for GlobalRadial Newton steps.

Separates direct SuperLU, harmonic-block-preconditioned GMRES (including exact
half-size complex LU for 2*j > H and block Gauss-Seidel sweeps), and MKL PARDISO
/ PARDISO-GMRES from the outer Newton and line-search driver.
"""
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, gmres, splu, spsolve


class RadialLinearSolver:
    """Stateful linear solver for a single GlobalRadial Newton solve."""

    def __init__(
        self,
        *,
        linear_solver,
        nr,
        H,
        s,
        width,
        field_size,
        coupled_harmonics=1,
        preconditioner_refresh=1,
        complex_high_harmonics=True,
        preconditioner_sweep="diagonal",
        preconditioning_side="left",
        gmres_restart=60,
        gmres_maxiter=12,
        pardiso_backend=None,
        has_gauge=False,
    ):
        self.linear_solver = linear_solver
        self.nr = int(nr)
        self.H = int(H)
        self.s = int(s)
        self.width = int(width)
        self.field_size = int(field_size)
        self.coupled_harmonics = int(coupled_harmonics)
        self.preconditioner_refresh = int(preconditioner_refresh)
        self.complex_high_harmonics = bool(complex_high_harmonics)
        self.preconditioner_sweep = preconditioner_sweep
        self.preconditioning_side = preconditioning_side
        self.gmres_restart = int(gmres_restart)
        self.gmres_maxiter = int(gmres_maxiter)
        self.has_gauge = bool(has_gauge)

        self.factors = None
        self.factor_iteration = -1
        self.backend = pardiso_backend
        self.own_backend = pardiso_backend is None
        if linear_solver.startswith("pardiso") and self.backend is None:
            from .pardiso import PardisoBackend
            self.backend = PardisoBackend()

    def close(self):
        self.factors = None
        if self.own_backend and self.backend is not None:
            self.backend.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def solve(
        self,
        *,
        iteration,
        J,
        equilibrated,
        rhs,
        row_scale,
        norm,
        linear_progress=None,
        stage_progress=None,
    ):
        """Solve ``equilibrated @ change = rhs`` and return diagnostics tuple."""
        started = perf_counter()
        krylov_iterations = []
        forcing_tolerance = min(0.05, max(1e-10, 0.2 * np.sqrt(norm)))

        def monitor(value):
            krylov_iterations.append(float(value))
            if linear_progress is not None and (
                len(krylov_iterations) == 1 or len(krylov_iterations) % 20 == 0
            ):
                linear_progress(iteration, len(krylov_iterations), float(value))

        if self.linear_solver == "direct":
            change = spsolve(equilibrated, rhs)
            factor_seconds = 0.0
            factor_age = 0
        elif self.linear_solver.startswith("pardiso"):
            change, factor_seconds, factor_age = self._solve_pardiso(
                iteration=iteration,
                J=J,
                equilibrated=equilibrated,
                rhs=rhs,
                forcing_tolerance=forcing_tolerance,
                monitor=monitor,
                stage_progress=stage_progress,
            )
        else:
            change, factor_seconds, factor_age = self._solve_harmonic_gmres(
                iteration=iteration,
                J=J,
                equilibrated=equilibrated,
                rhs=rhs,
                row_scale=row_scale,
                forcing_tolerance=forcing_tolerance,
                monitor=monitor,
                stage_progress=stage_progress,
            )

        if not np.all(np.isfinite(change)):
            raise RuntimeError("Global Jacobian is singular or ill-conditioned")
        return change, factor_seconds, factor_age, krylov_iterations, perf_counter() - started

    def _solve_pardiso(
        self,
        *,
        iteration,
        J,
        equilibrated,
        rhs,
        forcing_tolerance,
        monitor,
        stage_progress,
    ):
        backend = self.backend
        started = perf_counter()

        def direct_progress(values):
            if stage_progress is not None:
                stage_progress(dict(newton_iteration=iteration, **values))

        try:
            refreshed = (
                self.linear_solver == "pardiso"
                or backend.matrix is None
                or backend.matrix.shape != equilibrated.shape
                or backend.newton_steps >= self.preconditioner_refresh
            )
            if refreshed:
                backend.factorize(equilibrated, progress=direct_progress)
                self.factor_iteration = iteration
            factor_seconds = perf_counter() - started
            if self.linear_solver == "pardiso":
                change = backend.solve(rhs)
            else:
                def krylov_solve():
                    if self.preconditioning_side == "right":
                        operator = LinearOperator(
                            J.shape,
                            matvec=lambda v: equilibrated @ backend.solve(v),
                            dtype=float,
                        )
                        y, info = gmres(
                            operator,
                            rhs,
                            rtol=forcing_tolerance,
                            atol=0,
                            restart=self.gmres_restart,
                            maxiter=self.gmres_maxiter,
                            callback=monitor,
                            callback_type="pr_norm",
                        )
                        return backend.solve(y), info
                    pre = LinearOperator(J.shape, matvec=backend.solve, dtype=float)
                    return gmres(
                        equilibrated,
                        rhs,
                        M=pre,
                        rtol=forcing_tolerance,
                        atol=0,
                        restart=self.gmres_restart,
                        maxiter=self.gmres_maxiter,
                        callback=monitor,
                        callback_type="pr_norm",
                    )

                change, info = krylov_solve()
                if info != 0 and not refreshed:
                    refresh_started = perf_counter()
                    backend.factorize(equilibrated, progress=direct_progress)
                    self.factor_iteration = iteration
                    factor_seconds += perf_counter() - refresh_started
                    change, info = krylov_solve()
                achieved = np.linalg.norm(equilibrated @ change - rhs) / np.linalg.norm(rhs)
                if not np.isfinite(achieved) or achieved > forcing_tolerance * (1 + 1e-6):
                    info = info or 1
                if info != 0:
                    raise RuntimeError(
                        f"Full-LU-preconditioned GMRES failed: residual {achieved:.3e}"
                    )
        except Exception as exc:
            # A failed native factorization/backsolve must not leave
            # an apparently reusable factor for the next station.
            backend.close()
            raise RuntimeError(f"PARDISO factorization/solve failed: {exc}") from exc

        if self.linear_solver == "pardiso-gmres":
            factor_age = backend.newton_steps
            backend.newton_steps += 1
        else:
            factor_age = 0
        return change, factor_seconds, factor_age

    def _solve_harmonic_gmres(
        self,
        *,
        iteration,
        J,
        equilibrated,
        rhs,
        row_scale,
        forcing_tolerance,
        monitor,
        stage_progress,
    ):
        started = perf_counter()
        n_total = J.shape[0]
        # Couple mean and fundamental in the preconditioner: their
        # feedback is essential near nonlinear saturation.
        groups = [np.arange((2 * self.coupled_harmonics + 1) * self.s)] + [
            np.arange((2 * j - 1) * self.s, (2 * j + 1) * self.s)
            for j in range(self.coupled_harmonics + 1, self.H + 1)
        ]

        def factorize():
            answer = []
            for group_number, local in enumerate(groups):
                factor_started = perf_counter()
                if stage_progress is not None:
                    stage_progress(
                        dict(stage="factor_start", newton_iteration=iteration, group=group_number)
                    )
                ix = np.concatenate([i * self.width + local for i in range(self.nr)])
                if self.has_gauge and group_number == 0:
                    ix = np.r_[ix, np.arange(self.field_size, n_total)]
                harmonic = self.coupled_harmonics + group_number
                if self.complex_high_harmonics and group_number and 2 * harmonic > self.H:
                    # dN_j/dq_-j=0 if 2*j>H. This diagonal block is complex-linear,
                    # so a half-size complex LU is an exact substitute for the doubled real LU.
                    re = ix.reshape(self.nr, 2 * self.s)[:, : self.s].ravel()
                    im = re + self.s
                    matrix = J[re][:, re] + 1j * J[im][:, re]
                    answer.append(
                        (
                            ix,
                            splu(matrix.tocsc()),
                            (re, im, row_scale[re].copy(), row_scale[im].copy()),
                        )
                    )
                else:
                    answer.append((ix, splu(equilibrated[ix][:, ix].tocsc()), None))
                if stage_progress is not None:
                    stage_progress(
                        dict(
                            stage="factor_complete",
                            newton_iteration=iteration,
                            group=group_number,
                            seconds=perf_counter() - factor_started,
                        )
                    )
            return answer

        if self.factors is None or iteration - self.factor_iteration >= self.preconditioner_refresh:
            self.factors = None
            self.factors = factorize()
            self.factor_iteration = iteration

        couplings = []
        if self.preconditioner_sweep != "diagonal":
            eq_csr = equilibrated.tocsr()
            for g, (ix, _, _) in enumerate(self.factors):
                lower = (
                    np.concatenate([f[0] for f in self.factors[:g]])
                    if g
                    else np.array([], int)
                )
                upper = (
                    np.concatenate([f[0] for f in self.factors[g + 1 :]])
                    if g + 1 < len(self.factors)
                    else np.array([], int)
                )
                block_rows = eq_csr[ix]
                couplings.append((lower, upper, block_rows[:, lower], block_rows[:, upper]))

        def solve_block(entry, values):
            _, factor, complex_rows = entry
            if complex_rows is None:
                return factor.solve(values)
            _, _, sr, si = complex_rows
            v = values.reshape(self.nr, 2 * self.s)
            value = factor.solve(sr * v[:, : self.s].ravel() + 1j * si * v[:, self.s :].ravel())
            value = value.reshape(self.nr, self.s)
            return np.concatenate((value.real, value.imag), axis=1).ravel()

        def precondition(vector):
            answer = np.zeros_like(vector)
            for g, entry in enumerate(self.factors):
                ix = entry[0]
                rhs_block = vector[ix]
                if couplings:
                    lower, _, L, _ = couplings[g]
                    rhs_block = rhs_block - L @ answer[lower]
                answer[ix] = solve_block(entry, rhs_block)
            if self.preconditioner_sweep == "symmetric":
                for g in range(len(self.factors) - 2, -1, -1):
                    ix = self.factors[g][0]
                    lower, upper, L, U = couplings[g]
                    answer[ix] = solve_block(
                        self.factors[g],
                        vector[ix] - L @ answer[lower] - U @ answer[upper],
                    )
            return answer

        pre = LinearOperator(J.shape, matvec=precondition, dtype=float)
        factor_seconds = perf_counter() - started
        change, info = gmres(
            equilibrated,
            rhs,
            M=pre,
            rtol=forcing_tolerance,
            atol=0,
            restart=self.gmres_restart,
            maxiter=self.gmres_maxiter,
            callback=monitor,
            callback_type="pr_norm",
        )
        if info != 0 and self.factor_iteration != iteration:
            refresh_started = perf_counter()
            self.factors = None
            self.factors = factorize()
            self.factor_iteration = iteration
            factor_seconds += perf_counter() - refresh_started
            change, info = gmres(
                equilibrated,
                rhs,
                M=pre,
                rtol=forcing_tolerance,
                atol=0,
                restart=self.gmres_restart,
                maxiter=self.gmres_maxiter,
                callback=monitor,
                callback_type="pr_norm",
            )
        if info != 0:
            achieved = np.linalg.norm(equilibrated @ change - rhs) / np.linalg.norm(rhs)
            raise RuntimeError(
                f"Harmonic-preconditioned GMRES failed: relative linear residual {achieved:.3e}"
            )
        return change, factor_seconds, iteration - self.factor_iteration
