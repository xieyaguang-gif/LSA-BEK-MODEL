"""Full complex global secondary Floquet pencil, with independent base/sidebands.

For exp(sigma*t+i*beta_hat*theta) sum_k v_k exp(ik(beta*theta-omega*t)),
the equations are (J + sigma*B)v=0.  J contains -ik*omega*B.  Arrays use
radius, signed harmonic, (u,v,w,p) collocation order; no real compression.
"""
from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy import sparse

from ..linalg.certified_eigs import certified_shift_invert
from ..linalg.factors import RowScaledSuperLU as _SuperLU
from .radial import radial_matrices, convection_blocks


def convection_block(op, base, base_radial, j, k, beta_hat):
    """C(base,delta) uses beta_hat+k*beta; C(delta,base) uses (j-k)*beta."""
    Q, T = convection_blocks(op, base, base_radial, j, k)
    H = (len(base)-1)//2
    if abs(j-k) <= H and beta_hat:
        a = base[j-k+H].reshape(4, op.m)
        for v in range(3):
            ix = v*op.m+np.arange(op.m)
            Q[ix, ix] += 1j*beta_hat/op.radius*a[1]
        Q[op.boundary_rows] = 0
    return Q, T


@dataclass
class Spectrum:
    values: np.ndarray
    right_vectors: np.ndarray
    left_vectors: np.ndarray | None
    records: list
    stats: dict


class GlobalFloquet:
    """Sparse exact Galerkin linearization of an existing GlobalRadial field.

    ``problem`` supplies its actual D,D2, operators, endpoint and sponge data;
    this also accepts D2 Mapping.at's physical-grid problem. ``harmonics``
    defaults to H and ``indices`` optionally gives a contiguous shifted window.
    Nonzero beta_hat always retains every complex signed-mode degree of freedom.
    The sponge damps a sideband iff its physical azimuthal number is nonzero,
    or the original sponge explicitly damps the mean.
    """
    def __init__(self, problem, base, beta_hat=0., harmonics=None, *,
                 indices=None, prescribed_outlet=False, check=None):
        self.problem = problem
        self.base = np.asarray(base, complex)
        self.H, self.s = problem.H, problem.s
        self.nr = len(problem.radii)
        if self.base.shape != (self.nr, 2*self.H+1, self.s):
            raise ValueError('base shape must be (nr,2H+1,size)')
        K = self.H if harmonics is None else harmonics
        if int(K) != K or K < 0:
            raise ValueError('nonnegative integer perturbation harmonics required')
        self.indices = np.arange(-K, K+1) if indices is None else np.asarray(indices)
        if (self.indices.ndim != 1 or not len(self.indices) or
                np.any(self.indices != self.indices.astype(int)) or
                np.any(np.diff(self.indices) != 1)):
            raise ValueError('indices must be a nonempty contiguous integer window')
        self.indices = self.indices.astype(int)
        if len(self.indices)%2 != 1:
            raise ValueError('perturbation window must contain 2K+1 signed harmonics')
        if indices is not None:
            if harmonics is not None and len(self.indices) != 2*K+1:
                raise ValueError('explicit window length must agree with perturbation harmonics')
            K = (len(self.indices)-1)//2
        self.K, self.beta_hat = int(K), float(beta_hat)
        if not np.isfinite(self.beta_hat):
            raise ValueError('finite beta_hat required')
        self.beta = problem.config.beta
        self.omega = problem.config.frequency(problem.ops[0])
        self.nh = len(self.indices)
        self.shape = (self.nr, self.nh, self.s)
        self.size = int(np.prod(self.shape))
        self.width = self.nh*self.s
        self.prescribed_outlet = prescribed_outlet
        self.check = check or (lambda: None)
        constraints = getattr(problem, 'outlet_constraints', {})
        if constraints and self.beta_hat:
            raise ValueError('modal outlet constraints need an explicit noninteger-angle model')
        if not self.beta and getattr(problem, 'outlet_alpha', 0j):
            raise ValueError('nonzero Robin carrier requires nonzero base beta')
        self.base_radial = (problem.D@self.base.reshape(self.nr, -1)).reshape(self.base.shape)
        self.J, self.B = self._assemble()
        self.b = self.B.diagonal().real

    def _linear(self, op, i, k):
        p, mu = self.problem, self.beta_hat+k*self.beta
        A, B, C = radial_matrices(op, 0, 0.)
        A += op.linear(0, mu)-op.linear(0, 0)-1j*k*self.omega/op.radius*op.M
        rows = p.velocity_rows
        sponge = p.outlet_sponge
        if sponge is not None and (mu != 0 or getattr(sponge, 'damp_mean', False)):
            A[rows, rows] += p.sponge_strength[i]/op.radius
        if i in (0, self.nr-1):
            A[rows] = B[rows] = C[rows] = 0
            if i == 0 or self.prescribed_outlet:
                A[rows, rows] = 1
            elif k in getattr(p, 'outlet_constraints', {}):
                constraint = p.outlet_constraints[k]
                A[rows] = constraint[:, :self.s]
                B[rows] = constraint[:, self.s:]
            else:
                alpha = getattr(p, 'outlet_alpha', 0j)
                # Continue the original harmonic Robin carrier by physical angle.
                number = mu/self.beta if self.beta else k
                A[rows, rows] = -(1j*number*alpha.real-abs(number)*alpha.imag)
                B[rows, rows] = 1
        return A, B, C

    def _assemble(self):
        start = monotonic()
        aa, bb, cc, qq, tt = [], [], [], [], []
        for i, op in enumerate(self.problem.ops):
            self.check()
            abc = [self._linear(op, i, int(k)) for k in self.indices]
            for col, dest in enumerate((aa, bb, cc)):
                dest.append(sparse.block_diag([sparse.csr_matrix(t[col]) for t in abc], format='csr'))
            shape = (self.width, self.width)
            if i in (0, self.nr-1) or not self.problem.config.nonlinear:
                qq.append(sparse.csr_matrix(shape)); tt.append(sparse.csr_matrix(shape))
                continue
            blocks = [[convection_block(op, self.base[i], self.base_radial[i],
                       int(j), int(k), self.beta_hat) for k in self.indices] for j in self.indices]
            for col, dest in ((0, qq), (1, tt)):
                dest.append(sparse.bmat([[sparse.csr_matrix(t[col]) for t in row]
                                         for row in blocks], format='csr'))
        D = sparse.kron(self.problem.D, sparse.eye(self.width), format='csr')
        D2 = sparse.kron(self.problem.D2, sparse.eye(self.width), format='csr')
        J = (sparse.block_diag(aa, format='csr') + sparse.block_diag(qq, format='csr')
             +(sparse.block_diag(bb, format='csr')+sparse.block_diag(tt, format='csr'))@D
             +sparse.block_diag(cc, format='csr')@D2).tocsr()
        J.sum_duplicates(); J.eliminate_zeros(); J.sort_indices()
        mass = np.zeros(self.shape)
        mass[1:-1, :, self.problem.velocity_rows] = 1/self.problem.radii[1:-1, None, None]
        self.assembly_seconds = monotonic()-start
        return J, sparse.diags(mass.ravel(), format='csr')

    def matvec(self, vector):
        self.check()
        return self.J@np.asarray(vector).ravel()

    def residual(self, value, vector, *, left=False):
        if left:
            jv, bv = self.J.conj().T@vector, self.B.conj().T@vector
            value = np.conj(value)
        else:
            jv, bv = self.J@vector, self.B@vector
        return float(np.linalg.norm(jv+value*bv)/max(
            np.linalg.norm(jv)+max(abs(value), 1)*np.linalg.norm(bv), 1e-300))

    def energies(self, vector):
        """Physical velocity quadratic norm, R**2 plus cylindrical volume R*dR."""
        p = self.problem
        q = np.asarray(vector).reshape(self.nr, self.nh, 4, p.ops[0].m)[:, :, :3]
        density = np.einsum('rkvi,ij,rkvj->rk', q.conj(), p.ops[0].grid.mass, q).real
        density = np.maximum(density, 0)*p.radii[:, None]**2
        w = np.empty(self.nr)
        w[0] = (p.radii[1]-p.radii[0])/2
        w[-1] = (p.radii[-1]-p.radii[-2])/2
        w[1:-1] = (p.radii[2:]-p.radii[:-2])/2
        energy = density*(w*p.radii)[:, None]
        total = float(energy.sum())
        radial = density.sum(axis=1)
        split = self.nr//2
        return dict(total=total, harmonic=energy.sum(axis=0).tolist(),
                    harmonic_fraction=(energy.sum(axis=0)/max(total, 1e-300)).tolist(),
                    radial_density=radial.tolist(), radial_energy=energy.sum(axis=1).tolist(),
                    peak_R=float(p.radii[np.argmax(radial)]),
                    radial_left_fraction=float(energy[:split].sum()/max(total, 1e-300)),
                    radial_right_fraction=float(energy[split:].sum()/max(total, 1e-300)))

    def shift_invert(self, shift, *, k=6, ncv=None, tol=1e-9, maxiter=250,
                     factor_factory=None, left=True, residual_accept=1e-8,
                     inverse_accept=1e-8, v0=None, extended_refinement=False,
                     inverse_diagnostic=None, inverse_policy='backward',
                     normwise_accept=1e-12, componentwise_accept=1e-10,
                     adjoint_inverse_policy='normwise_rhs_relative',
                     adjoint_inverse_accept=1e-5, reused_right=None,
                     reused_right_complete=False):
        """D2-style LU, two best-iterate corrections, then bounded GMRES repair.

        Default right inverse certification is D2f: normwise backward error
        <=1e-12 and componentwise backward error <=1e-10. Default adjoint
        certification is D2g: normwise <=1e-12 and original RHS-relative error
        <=1e-5; its componentwise error is diagnostic because T^H has exact
        zero constraint rows. ``inverse_accept`` only gates the optional
        rhs_relative policy, and is diagnostic under the default right policy.
        Final right and left eigenpairs independently require the same original
        complex128 pencil residual <=residual_accept (default 1e-8).

        Factor protocol: solve(rhs), solve_adjoint(rhs), optional close()/info.
        Default uses row-scaled SuperLU. Left and right pencils share one LU.
        Every inverse action is certified against the original sparse pencil.
        ``reused_right=(values,vectors)`` skips right Arnoldi only after all
        supplied physical eigenpairs pass shape, finiteness and residual checks;
        the caller must explicitly preserve its original completion flag.
        """
        values, right, left_vectors, records, stats = certified_shift_invert(
            self.J,
            self.B,
            self.b,
            shift,
            residual_fn=self.residual,
            energy_fn=self.energies,
            assembly_seconds=self.assembly_seconds,
            check=self.check,
            k=k,
            ncv=ncv,
            tol=tol,
            maxiter=maxiter,
            factor_factory=factor_factory or _SuperLU,
            left=left,
            residual_accept=residual_accept,
            inverse_accept=inverse_accept,
            v0=v0,
            extended_refinement=extended_refinement,
            inverse_diagnostic=inverse_diagnostic,
            inverse_policy=inverse_policy,
            normwise_accept=normwise_accept,
            componentwise_accept=componentwise_accept,
            adjoint_inverse_policy=adjoint_inverse_policy,
            adjoint_inverse_accept=adjoint_inverse_accept,
            reused_right=reused_right,
            reused_right_complete=reused_right_complete,
        )
        return Spectrum(values, right, left_vectors, records, stats)
