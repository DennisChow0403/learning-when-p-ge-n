"""The four simulation experiments and the engine that runs them.

  methods         which learner predicts best: 144 cells x 9 learners, true test R^2 only
  optimism        how optimistic is cross-validation: reported CV R^2 vs true test R^2,
                  nested CV vs selecting features on all rows first
  double_descent  minimum-norm OLS vs ridge as p/n sweeps through 1 (n = 40)
  stress          one factor at a time (heavy tails, missing values, low SNR), each with
                  standard and robust (signed log + winsorize) preprocessing, around two
                  base cells (n 20, p 50) and (n 50, p 100)

A task is one (cell, replication) pair: it draws one data set with its own seed and
evaluates every method of the experiment on it. run_experiment runs the tasks in
parallel and appends one CSV row per (task, method) as tasks finish.
"""
from __future__ import annotations

import csv
import math
import sys
import time
import zlib
from dataclasses import dataclass, replace
from itertools import product
from pathlib import Path

import numpy as np

from .evaluate import OuterCV, cv_r2, naive_best_subset_cv_r2, r2, rmse, selection_metrics
from .methods import METHODS, make_method, selected_mask
from .simulate import Scenario, draw


@dataclass(frozen=True)
class MethodSpec:
    name: str
    preprocess: str = "standard"

    @property
    def label(self) -> str:
        return self.name if self.preprocess == "standard" else f"{self.name}+{self.preprocess}"


@dataclass(frozen=True)
class Experiment:
    name: str
    cells: tuple[Scenario, ...]
    methods: tuple[MethodSpec, ...]
    reps: int
    mode: str = "test"                 # "test" | "optimism"
    outer: OuterCV = OuterCV()

    @property
    def n_tasks(self) -> int:
        return len(self.cells) * self.reps


ALL = tuple(MethodSpec(m) for m in METHODS)
LINEAR_ROBUST = tuple(MethodSpec(m, "robust") for m in ("best_subset", "ridge", "lasso", "elastic_net", "pls"))


def methods_experiment(reps: int = 100) -> Experiment:
    cells = tuple(
        Scenario(n=n, p=p, rho=rho, signal=signal, form=form)
        for n, p, rho, signal, form in product(
            (20, 50, 100), (20, 50, 100, 500), (0.0, 0.5, 0.9), ("sparse", "dense"), ("linear", "nonlinear"))
    )
    return Experiment("methods", cells, ALL, reps)


def optimism_experiment(reps: int = 50) -> Experiment:
    cells = tuple(
        Scenario(n=n, p=p, rho=0.5, signal=signal)
        for n, p, signal in product((20, 50), (20, 50, 100), ("none", "sparse", "dense"))
    )
    methods = tuple(MethodSpec(m) for m in ("best_subset", "ridge", "lasso", "elastic_net"))
    # leave-one-out for n = 20; 5-fold x 2 repeats for n = 50 to keep the cost down
    return Experiment("optimism", cells, methods, reps, mode="optimism", outer=OuterCV(n_repeats=2))


DD_P = (4, 8, 12, 16, 20, 24, 28, 32, 36, 38, 42, 44, 48, 56, 64, 80, 100, 140, 200, 300, 400)


def double_descent_experiment(reps: int = 100, n: int = 40) -> Experiment:
    cells = tuple(Scenario(n=n, p=p, rho=0.0, signal="dense", snr=5.0) for p in DD_P)
    return Experiment("double_descent", cells, (MethodSpec("min_norm_ols"), MethodSpec("ridge")), reps)


STRESS_BASES = (Scenario(n=20, p=50, rho=0.5, signal="sparse", form="linear"),    # cells 0-4, small-sample regime
                Scenario(n=50, p=100, rho=0.5, signal="sparse", form="linear"))   # cells 5-9, signal is learnable


def stress_experiment(reps: int = 100) -> Experiment:
    # New bases go at the end so earlier cells keep their index, and so their seeds.
    cells = tuple(c for base in STRESS_BASES
                  for c in (base, base.with_(tails="lognormal"), base.with_(tails="t3"),
                            base.with_(missing=0.15), base.with_(snr=0.5)))
    return Experiment("stress", cells, ALL + LINEAR_ROBUST, reps)


EXPERIMENTS = {
    "methods": methods_experiment,
    "optimism": optimism_experiment,
    "double_descent": double_descent_experiment,
    "stress": stress_experiment,
}


def quick_version(exp: Experiment, max_cells: int = 4, reps: int = 2, n_test: int = 2_000) -> Experiment:
    """A smoke-test version: a spread of a few cells, few reps, a smaller test set."""
    step = max(1, math.ceil(len(exp.cells) / max_cells))
    cells = tuple(c.with_(n_test=n_test) for c in exp.cells[::step])
    return replace(exp, cells=cells, reps=reps, outer=replace(exp.outer, n_repeats=1))


def filter_methods(exp: Experiment, names: list[str]) -> Experiment:
    keep = tuple(m for m in exp.methods if m.name in names or m.label in names)
    if not keep:
        raise ValueError(f"no method of {exp.name} matches {names}")
    return replace(exp, methods=keep)


# ----------------------------------------------------------------------------- engine

COLUMNS = ["experiment", "cell", "rep", *Scenario.__dataclass_fields__.keys(), "method", "validation",
           "true_r2", "test_rmse", "oracle_r2", "cv_r2", "optimism", "n_selected", "tpr", "fdr",
           "fit_seconds", "cv_seconds"]


def _seeds(exp_name: str, base_seed: int, cell: int, rep: int):
    ss = np.random.SeedSequence([base_seed, zlib.crc32(exp_name.encode()), cell, rep])
    data_seed, method_seed = ss.spawn(2)
    return data_seed, int(method_seed.generate_state(1)[0] % (2**31 - 1))


def run_task(exp: Experiment, cell: int, rep: int, base_seed: int = 2026) -> list[dict]:
    """Simulate one data set for (cell, rep) and evaluate every method on it."""
    sc = exp.cells[cell]
    data_seed, mseed = _seeds(exp.name, base_seed, cell, rep)
    d = draw(sc, data_seed)
    base = {"experiment": exp.name, "cell": cell, "rep": rep, **sc.as_dict(), "oracle_r2": d.oracle_r2}
    outer = replace(exp.outer, seed=mseed)
    rows = []
    for spec in exp.methods:
        est = make_method(spec.name, spec.preprocess, seed=mseed)
        t0 = time.perf_counter()
        est.fit(d.X, d.y)
        fit_s = time.perf_counter() - t0
        pred = est.predict(d.X_test)
        row = {**base, "method": spec.label, "validation": "none",
               "true_r2": r2(d.y_test, pred), "test_rmse": rmse(d.y_test, pred),
               **selection_metrics(selected_mask(est, sc.p), d.support),
               "fit_seconds": fit_s, "cv_r2": np.nan, "optimism": np.nan, "cv_seconds": np.nan}
        if exp.mode == "optimism":
            t0 = time.perf_counter()
            est_cv = cv_r2(make_method(spec.name, spec.preprocess, seed=mseed), d.X, d.y, outer)
            row.update(validation="nested", cv_r2=est_cv, optimism=est_cv - row["true_r2"],
                       cv_seconds=time.perf_counter() - t0)
            if spec.name == "best_subset":
                # the naive pipeline ends in the same final model, so it shares true_r2
                t0 = time.perf_counter()
                naive, _ = naive_best_subset_cv_r2(d.X, d.y, outer, spec.preprocess)
                rows.append({**row, "validation": "naive", "cv_r2": naive,
                             "optimism": naive - row["true_r2"], "cv_seconds": time.perf_counter() - t0})
        rows.append(row)
    return rows


def _done_tasks(path: Path) -> set[tuple[int, int]]:
    if not path.exists():
        return set()
    with path.open() as f:
        return {(int(r["cell"]), int(r["rep"])) for r in csv.DictReader(f)}


def run_experiment(exp: Experiment, out_csv: Path, n_jobs: int = -1, base_seed: int = 2026,
                   resume: bool = False, log=sys.stderr) -> Path:
    """Run every (cell, rep) task in parallel, appending rows to out_csv as tasks finish."""
    from joblib import Parallel, delayed, parallel_config

    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = _done_tasks(out_csv) if resume else set()
    tasks = [(c, r) for c in range(len(exp.cells)) for r in range(exp.reps) if (c, r) not in done]
    mode = "a" if resume and out_csv.exists() else "w"
    print(f"[{exp.name}] {len(exp.cells)} cells x {exp.reps} reps x {len(exp.methods)} methods; "
          f"{len(tasks)} tasks to run ({len(done)} already done) -> {out_csv}", file=log, flush=True)

    t_start, n_done, next_report = time.perf_counter(), 0, 0.0
    with out_csv.open(mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        if mode == "w":
            writer.writeheader()
        with parallel_config(backend="loky", inner_max_num_threads=1):
            results = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
                delayed(run_task)(exp, c, r, base_seed) for c, r in tasks)
            for rows in results:
                writer.writerows(rows)
                f.flush()
                n_done += 1
                frac = n_done / max(len(tasks), 1)
                if frac >= next_report or n_done == len(tasks):
                    el = time.perf_counter() - t_start
                    eta = el / frac - el if frac > 0 else float("nan")
                    print(f"[{exp.name}] {n_done}/{len(tasks)} tasks  {el / 60:.1f} min elapsed, "
                          f"~{eta / 60:.1f} min left", file=log, flush=True)
                    next_report += 0.05
    return out_csv
