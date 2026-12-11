"""Independent pressure-elimination audit of a saved general-Ro parallel-mean wave.

Canonical implementation lives in ``llsa.pier.pressure_elimination``.
"""
import argparse
import json
from pathlib import Path

from llsa.pier.pressure_elimination import Vorticity, finite_op, primary, raw_coupling, raw_linear
from llsa.secondary import PrimaryWave

__all__ = ["Vorticity", "finite_op", "primary", "raw_coupling", "raw_linear", "main"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave", type=Path, required=True)
    parser.add_argument("--n", type=int, nargs="+", default=[80, 100])
    parser.add_argument("--zmax", type=float, nargs="+", default=[320, 640])
    parser.add_argument("--secondary-harmonics", type=int, default=5)
    parser.add_argument("--beta-hat", type=float, default=20.0)
    parser.add_argument("--alpha-hat", type=complex, default=-0.00163221046 - 0.03698086207j)
    parser.add_argument("--target", type=complex, default=8.607 + 0.856j)
    parser.add_argument("--output", type=Path, default=Path("results/pier2003/pressure_elimination.json"))
    args = parser.parse_args()
    old = PrimaryWave.load(args.wave)
    if (old.operators.grid.a, old.operators.grid.b, old.operators.grid.c) != (2.0, 0.6, 0.5):
        parser.error("Source wave must use the reference semi-infinite mapping a=2, b=0.6, c=0.5")
    if old.operators.mean_mode != "parallel":
        parser.error("This pressure-elimination diagnostic currently requires a parallel-mean primary")
    if len(args.n) != len(args.zmax):
        parser.error("Require one zmax for each N")
    records = []
    for n, Z in zip(args.n, args.zmax):
        wave = primary(old, n, Z)
        problem = Vorticity(wave, args.secondary_harmonics, args.beta_hat)
        omega = problem.eig(args.alpha_hat, args.target)
        record = dict(
            n=n,
            zmax=Z,
            H=wave.harmonics,
            K=args.secondary_harmonics,
            alpha=wave.alpha,
            alpha_hat=[args.alpha_hat.real, args.alpha_hat.imag],
            omega_hat=[float(omega.real), float(omega.imag)],
            matrix_residual=problem.last_residual,
            ro=wave.operators.ro,
            re=wave.operators.re,
            radius=wave.operators.radius,
            beta=wave.operators.beta,
            beta_hat=args.beta_hat,
            primary_omega=wave.omega,
        )
        records.append(record)
        print(json.dumps(record), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            dict(
                status="independent pressure elimination; frequency at prescribed alpha_hat; not a saddle search",
                shared_components="laminar BVP and nonlinear primary solver",
                records=records,
            ),
            indent=2,
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
