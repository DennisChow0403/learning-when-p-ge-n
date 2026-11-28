"""Command-line entry point for the simulation study.

Examples
  python run_simulation.py all --quick                 # smoke test, about a minute
  python run_simulation.py methods --n-jobs 8          # core grid behind Fig. 3
  python run_simulation.py optimism --resume           # continue an interrupted run
  python run_simulation.py stress --methods ridge,lasso,ridge+robust
  python run_simulation.py all --list                  # show sizes, run nothing
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

# one BLAS thread per worker; parallelism comes from joblib across tasks
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(var, "1")

from hdsim.experiments import EXPERIMENTS, filter_methods, quick_version, run_experiment  # noqa: E402

HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiment", choices=[*EXPERIMENTS, "all"])
    ap.add_argument("--reps", type=int, help="override the number of replications per cell")
    ap.add_argument("--methods", help="comma-separated method names or labels to keep")
    ap.add_argument("--n-jobs", type=int, default=-1, help="parallel workers (default: all cores)")
    ap.add_argument("--seed", type=int, default=2026, help="base seed")
    ap.add_argument("--out", type=Path, default=HERE / "results", help="output folder")
    ap.add_argument("--quick", action="store_true", help="a few cells, 2 reps, small test set")
    ap.add_argument("--resume", action="store_true", help="skip (cell, rep) tasks already in the CSV")
    ap.add_argument("--list", action="store_true", help="print experiment sizes and exit")
    args = ap.parse_args(argv)

    names = list(EXPERIMENTS) if args.experiment == "all" else [args.experiment]
    for name in names:
        exp = EXPERIMENTS[name]()
        if args.reps:
            exp = replace(exp, reps=args.reps)
        if args.quick:
            exp = quick_version(exp)
        if args.methods:
            exp = filter_methods(exp, [m.strip() for m in args.methods.split(",")])
        if args.list:
            print(f"{name:15} {len(exp.cells):4} cells x {exp.reps:4} reps = {exp.n_tasks:6} tasks, "
                  f"{len(exp.methods)} methods: {', '.join(m.label for m in exp.methods)}")
            continue
        suffix = "_quick" if args.quick else ""
        run_experiment(exp, args.out / f"{name}{suffix}.csv", n_jobs=args.n_jobs,
                       base_seed=args.seed, resume=args.resume)
    return 0


if __name__ == "__main__":
    sys.exit(main())
