"""CLI driver for matrix-free cylindrical IMEX global Floquet & Resolvent analysis.

Supports any certified moving-domain rotating-wave NPZ field produced by
``MovingDomainMapping`` / ``solver_ashift.py`` (or ``fields.npz`` with standard
keys ``field, radii, n, H, intervals, omega, Rout, a, width, strength, Ro, beta``).

Subcommands:
  - ``impulse``: localized wavepacket time evolution (convective vs absolute test)
  - ``arnoldi``: shift-free time-stepper Arnoldi for rightmost global eigenmodes
  - ``resolvent``: matrix-free optimal harmonic forcing/response gain sweep
"""
from __future__ import annotations

import argparse
import json
import resource
from pathlib import Path
from time import perf_counter

import numpy as np

from .imex_floquet import ImexGlobalFloquet
from .moving_domain import MovingDomainMapping


def _load_field_npz(path: Path, *, inner_end=420.0, inner_width=10.0, inner_strength=0.8, damp_mean=False):
    d = np.load(path)
    n = int(d["n"])
    H = int(d["H"])
    intervals = int(d["intervals"]) if "intervals" in d else len(d["radii"]) - 1
    omega = float(d["omega"])
    Rout = float(d["Rout"])
    a = float(d["a"])
    width = float(d["width"]) if "width" in d else 40.0
    strength = float(d["strength"]) if "strength" in d else 28.0
    ro = float(d["Ro"]) if "Ro" in d else float(d["ro"])
    beta = float(d["beta"])
    radii = d["radii"]
    field = d["field"]

    mapping = MovingDomainMapping(
        n=n,
        H=H,
        intervals=intervals,
        ro=ro,
        beta=beta,
        Rin=float(radii[0]),
        outer_distance=float(Rout - a),
        outer_width=width,
        outer_strength=strength,
        inner_end=float(inner_end),
        inner_width=float(inner_width),
        inner_strength=float(inner_strength),
        damp_mean=bool(damp_mean),
    )
    problem, _, _, _ = mapping.at(Rout, omega)
    meta = dict(
        path=str(Path(path).resolve()),
        n=n,
        H=H,
        intervals=intervals,
        omega=omega,
        Rout=Rout,
        a=a,
        width=width,
        strength=strength,
        ro=ro,
        beta=beta,
    )
    return problem, field, meta


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="llsa imex-floquet",
        description="Matrix-free cylindrical (r, z) x Fourier(theta) IMEX Floquet & Resolvent solver",
    )
    parser.add_argument("mode", choices=["impulse", "arnoldi", "resolvent"], help="analysis workflow")
    parser.add_argument("--field", type=Path, required=True, help="certified moving-domain fields.npz")
    parser.add_argument("--gamma", type=float, default=0.0, help="Bloch fraction gamma = beta_hat / beta")
    parser.add_argument("--beta-hat", type=float, default=None, help="explicit beta_hat (overrides --gamma)")
    parser.add_argument("--K", type=int, default=None, help="perturbation harmonic cutoff (defaults to base H)")
    parser.add_argument("--laminar", action="store_true", help="zero out base wave for laminar control")
    parser.add_argument("--workers", type=int, default=8, help="parallel threads across decoupled 2D harmonics")
    parser.add_argument("--scheme", choices=["ars222", "sbdf2"], default="sbdf2", help="IMEX DAE scheme")
    parser.add_argument("--T", type=float, default=1.0, help="time horizon (impulse total T or Arnoldi propagator T)")
    parser.add_argument("--dt", type=float, default=0.02, help="IMEX time step size")
    parser.add_argument("--r-pulse", type=float, default=595.0, help="impulse Gaussian center radius")
    parser.add_argument("--r-width", type=float, default=6.0, help="impulse Gaussian radial width")
    parser.add_argument("--record-every", type=int, default=4, help="impulse snapshot stride")
    parser.add_argument("--k", type=int, default=4, help="number of eigenpairs / resolvent modes")
    parser.add_argument("--ncv", type=int, default=None, help="Arnoldi subspace size")
    parser.add_argument("--tol", type=float, default=1e-5, help="Arnoldi convergence tolerance")
    parser.add_argument("--no-polish", action="store_true", help="skip block-preconditioned shift-invert polishing")
    parser.add_argument("--omegas", type=str, default="0,10,25,50,80", help="comma-separated omega_s for resolvent")
    parser.add_argument("--upstream-sponge", action="store_true", help="restrict resolvent response to r <= a")
    parser.add_argument("--inner-end", type=float, default=420.0)
    parser.add_argument("--inner-width", type=float, default=10.0)
    parser.add_argument("--inner-strength", type=float, default=0.8)
    parser.add_argument("--output", type=Path, required=True, help="output JSON path")
    args = parser.parse_args(argv)

    t0 = perf_counter()
    problem, field, meta = _load_field_npz(
        args.field,
        inner_end=args.inner_end,
        inner_width=args.inner_width,
        inner_strength=args.inner_strength,
    )
    if args.laminar:
        field = np.zeros_like(field)
    beta_hat = args.gamma * meta["beta"] if args.beta_hat is None else float(args.beta_hat)

    out_payload = dict(
        mode=args.mode,
        meta=meta,
        laminar=bool(args.laminar),
        beta_hat=beta_hat,
        gamma=beta_hat / meta["beta"] if meta["beta"] else 0.0,
    )

    with ImexGlobalFloquet(
        problem, field, beta_hat=beta_hat, harmonics=args.K, max_workers=args.workers
    ) as imex:
        out_payload["setup_seconds"] = imex.setup_seconds
        out_payload["complex_unknowns"] = imex.size

        if args.mode == "impulse":
            v0 = imex.localized_pulse(args.r_pulse, r_width=args.r_width, project=True)
            ev = imex.evolve(v0, T=args.T, dt=args.dt, scheme=args.scheme, record_every=args.record_every)
            out_payload["impulse"] = dict(
                r_pulse=args.r_pulse,
                r_width=args.r_width,
                times=ev.times.tolist(),
                total_energy=ev.total_energy.tolist(),
                peak_R=ev.peak_R.tolist(),
                max_energy_ratio=float(np.max(ev.total_energy) / max(ev.total_energy[0], 1e-300)),
                final_energy_ratio=float(ev.total_energy[-1] / max(ev.total_energy[0], 1e-300)),
                stats=ev.stats,
            )
        elif args.mode == "arnoldi":
            spec = imex.arnoldi_eigs(
                T=args.T,
                dt=args.dt,
                k=args.k,
                ncv=args.ncv,
                tol=args.tol,
                scheme=args.scheme,
                polish=not args.no_polish,
            )
            out_payload["arnoldi"] = dict(records=spec.records, stats=spec.stats)
        else:
            r_arr = problem.radii
            resp_mask = (
                np.broadcast_to((r_arr <= meta["a"])[:, None, None], imex.shape).astype(float)
                if args.upstream_sponge
                else None
            )
            omegas = [float(x) for x in args.omegas.split(",") if x.strip()]
            rows = []
            for ws in omegas:
                res = imex.resolvent_gain(
                    ws, k=args.k, ncv=args.ncv, tol=args.tol, response_mask=resp_mask
                )
                imex.clear_factors()
                rows.append(dict(omega_s=ws, gains=res.gains.tolist(), records=res.records, stats=res.stats))
            out_payload["resolvent"] = rows

    out_payload["wall_seconds"] = perf_counter() - t0
    out_payload["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out_payload, indent=2) + "\n")
    print(f"Saved {args.output} ({out_payload['wall_seconds']:.1f}s, RSS={out_payload['peak_rss_gb']:.2f} GB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
