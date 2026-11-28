"""Selection bias in about 20 seconds: pure noise looks predictive if features are chosen first.

    python examples/selection_bias_demo.py

Each data set has n = 20 rows, p = 50 features and a response that is pure noise, so
every honest estimate of R^2 should be at or below zero. The best-subset rule (best
3-feature OLS by adjusted R^2, VIF < 10) is scored three ways:

  1. choose the 3 features on all 20 rows, then leave-one-out CV of that model
  2. nested leave-one-out CV: the search is redone inside every training set
  3. the truth: fit on all 20 rows, score on 10,000 new rows
"""
import sys
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from hdsim import OuterCV, Scenario, cv_r2, draw, make_method, naive_best_subset_cv_r2  # noqa: E402
from hdsim.evaluate import r2  # noqa: E402


def score_one(seed: int, scenario: Scenario) -> tuple[float, float, float]:
    d = draw(scenario, seed)
    loo = OuterCV()                                   # leave-one-out, since n < 30
    selected_first, _ = naive_best_subset_cv_r2(d.X, d.y, loo)
    nested = cv_r2(make_method("best_subset"), d.X, d.y, loo)
    model = make_method("best_subset").fit(d.X, d.y)
    true = r2(d.y_test, model.predict(d.X_test))
    return selected_first, nested, true


def main(n_datasets: int = 20) -> None:
    scenario = Scenario(n=20, p=50, rho=0.5, signal="none")
    scores = np.array([score_one(seed, scenario) for seed in range(n_datasets)])

    print(f"Pure noise, n = {scenario.n}, p = {scenario.p} ({comb(scenario.p, 3):,} candidate triples), "
          f"{n_datasets} data sets\n")
    print(f"{'':45}{'median R^2':>12}{'range':>18}")
    labels = ("1. choose features on all rows, then LOO CV",
              "2. nested LOO CV",
              "3. true test R^2 of the chosen model")
    for label, col in zip(labels, scores.T):
        print(f"{label:45}{np.median(col):>12.2f}{f'{col.min():.2f} to {col.max():.2f}':>18}")


if __name__ == "__main__":
    main()
