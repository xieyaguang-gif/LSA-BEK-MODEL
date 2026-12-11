"""Sparse equilibration, row-scaled LU, and cos/sin coordinate factors."""
from time import monotonic

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def equilibrate_rows(matrix, floor=1e-30):
    """Return ``(row_scale, equilibrated_matrix)`` using infinity-norm row scaling."""
    row_scale = np.asarray(abs(matrix).max(axis=1).toarray()).ravel()
    row_scale = np.maximum(row_scale, floor)
    return row_scale, sparse.diags(1.0 / row_scale) @ matrix


def equilibrate_ruiz(matrix, steps=6, floor=1e-300):
    """Iterative infinity-norm Ruiz row/column equilibration."""
    A = matrix.tocsr().copy()
    n, m = A.shape
    rows = np.ones(n, dtype=float)
    cols = np.ones(m, dtype=float)
    for _ in range(steps):
        r = np.maximum(np.asarray(abs(A).max(axis=1).toarray()).ravel(), floor)
        dr = 1.0 / np.sqrt(r)
        A = sparse.diags(dr) @ A
        rows *= dr
        c = np.maximum(np.asarray(abs(A).max(axis=0).toarray()).ravel(), floor)
        dc = 1.0 / np.sqrt(c)
        A = A @ sparse.diags(dc)
        cols *= dc
    return A.tocsc(), rows, cols


class RowScaledSuperLU:
    """Row-equilibrated SuperLU wrapper supporting both forward and adjoint solves."""

    def __init__(self, matrix, label=None):
        start = monotonic()
        self.scale = np.maximum(np.asarray(abs(matrix).max(axis=1).toarray()).ravel(), 1e-300)
        scaled = (sparse.diags(1.0 / self.scale) @ matrix).tocsc()
        self.factor = splu(scaled)
        self.info = dict(
            backend="row_scaled_superlu",
            label=label,
            size=int(matrix.shape[0]),
            matrix_nnz=int(matrix.nnz),
            factor_nnz=int(self.factor.L.nnz + self.factor.U.nnz),
            seconds=monotonic() - start,
        )

    def solve(self, rhs):
        return self.factor.solve(np.asarray(rhs) / self.scale)

    def solve_adjoint(self, rhs):
        return self.factor.solve(np.asarray(rhs), trans="H") / self.scale

    def close(self):
        self.factor = None


class CosineCoordinateFactor:
    """Invertible cos/sin harmonic change of basis for signed complex Floquet pencils.

    Transforms the signed-harmonic coordinates into cos/sin combinations while
    retaining all ``2K+1`` independent complex degrees of freedom. Physical
    operators and returned vectors remain in signed complex representation.
    """

    def __init__(self, matrix, nr, nh, s, *, factor_factory=None, equilibration_steps=6):
        if nh % 2 != 1:
            raise ValueError("CosineCoordinateFactor requires odd harmonic count 2K+1")
        K = (nh - 1) // 2
        T = np.zeros((nh, nh), complex)
        T[K, 0] = 1.0
        for k in range(1, K + 1):
            T[K + k, 2 * k - 1] = T[K - k, 2 * k - 1] = 1.0
            T[K + k, 2 * k] = 1j
            T[K - k, 2 * k] = -1j
        inverse = np.linalg.inv(T)
        self.S = sparse.kron(
            sparse.eye(nr), sparse.kron(sparse.csr_matrix(T), sparse.eye(s)), format="csr"
        )
        self.inverse = sparse.kron(
            sparse.eye(nr), sparse.kron(sparse.csr_matrix(inverse), sparse.eye(s)), format="csr"
        )
        transformed = (self.inverse @ matrix @ self.S).tocsr()
        transformed.eliminate_zeros()
        balanced, self.rows, self.cols = equilibrate_ruiz(transformed, steps=equilibration_steps)
        self.factor = (factor_factory or RowScaledSuperLU)(balanced)
        self.info = dict(getattr(self.factor, "info", {}))
        self.info.update(
            coordinates="invertible cos/sin; every coordinate remains complex",
            physical_matrix_nnz=int(matrix.nnz),
            transformed_matrix_nnz=int(transformed.nnz),
            equilibration_steps=int(equilibration_steps),
            row_scale_range=[float(self.rows.min()), float(self.rows.max())],
            column_scale_range=[float(self.cols.min()), float(self.cols.max())],
            transformation_condition_number=float(np.linalg.cond(T)),
        )

    def solve(self, rhs):
        return self.S @ (self.cols * self.factor.solve(self.rows * (self.inverse @ rhs)))

    def solve_adjoint(self, rhs):
        return self.inverse.conj().T @ (
            self.rows * self.factor.solve_adjoint(self.cols * (self.S.conj().T @ rhs))
        )

    def close(self):
        if hasattr(self.factor, "close"):
            self.factor.close()
