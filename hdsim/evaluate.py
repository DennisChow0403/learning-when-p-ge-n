"""Validation: nested CV of a whole pipeline, the naive 'select on all data,
then cross-validate' practice, permutation tests and selection metrics."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, LeaveOneOut

from .methods import make_method


def r2(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    sst = np.sum((y - y.mean()) ** 2)
    return float(1 - np.sum((y - yhat) ** 2) / sst) if sst > 0 else float("nan")


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(yhat, float)) ** 2)))


@dataclass(frozen=True)
class OuterCV:
    """Outer resampling. 'auto' = leave-one-out below `loo_below` rows, else repeated k-fold."""

    kind: str = "auto"
    n_splits: int = 5
    n_repeats: int = 10
    loo_below: int = 30
    seed: int = 0

    def resolve(self, n: int) -> str:
        if self.kind == "auto":
            return "loo" if n < self.loo_below else "kfold"
        return self.kind

    def repeats(self, n: int) -> list[list[tuple[np.ndarray, np.ndarray]]]:
        """A list of repeats; each repeat is a partition of range(n) into (train, test) splits."""
        dummy = np.zeros(n)
        if self.resolve(n) == "loo":
            return [list(LeaveOneOut().split(dummy))]
        return [list(KFold(self.n_splits, shuffle=True, random_state=self.seed + r).split(dummy))
                for r in range(self.n_repeats)]

    def n_fits(self, n: int) -> int:
        return n if self.resolve(n) == "loo" else self.n_splits * self.n_repeats


def cv_predictions(estimator, X, y, outer: OuterCV) -> list[np.ndarray]:
    """Out-of-fold predictions of `estimator` (cloned per fold), one array per repeat.

    If `estimator` is a full pipeline, everything it learns (imputation, scaling,
    selection, tuning) is refit inside each fold, so the estimate is nested.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    out = []
    for splits in outer.repeats(len(y)):
        pred = np.empty_like(y)
        for tr, te in splits:
            pred[te] = clone(estimator).fit(X[tr], y[tr]).predict(X[te])
        out.append(pred)
    return out


def cv_r2(estimator, X, y, outer: OuterCV) -> float:
    """Pooled out-of-fold R^2, averaged over repeats."""
    return float(np.mean([r2(y, p) for p in cv_predictions(estimator, X, y, outer)]))


def naive_best_subset_predictions(X, y, outer: OuterCV, preprocess: str = "standard") -> tuple[list, tuple]:
    """The current practice: preprocess and pick the best subset on ALL rows, then
    cross-validate only the OLS refit on the chosen columns. Optimistic by design."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    pipe = make_method("best_subset", preprocess).fit(X, y)
    support = pipe.named_steps["model"].support_
    if not support:
        return cv_predictions(make_method("mean"), X, y, outer), support
    Xs = pipe.named_steps["prep"].transform(X)[:, list(support)]
    return cv_predictions(LinearRegression(), Xs, y, outer), support


def naive_best_subset_cv_r2(X, y, outer: OuterCV, preprocess: str = "standard") -> tuple[float, tuple]:
    preds, support = naive_best_subset_predictions(X, y, outer, preprocess)
    return float(np.mean([r2(y, p) for p in preds])), support


def permutation_test(score_fn: Callable[[np.ndarray, np.ndarray], float], X, y,
                     n_perm: int = 200, seed: int = 0) -> dict:
    """Shuffle y n_perm times and rerun the whole scoring procedure.

    p-value = (1 + #{null >= observed}) / (1 + n_perm).
    """
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    observed = score_fn(X, y)
    null = np.array([score_fn(X, rng.permutation(y)) for _ in range(n_perm)])
    return {"observed": observed, "null": null,
            "p_value": float((1 + np.sum(null >= observed)) / (1 + n_perm))}


def selection_metrics(mask: np.ndarray | None, support: np.ndarray) -> dict:
    """True-positive rate and false-discovery rate of a selected-feature mask."""
    if mask is None:
        return {"n_selected": np.nan, "tpr": np.nan, "fdr": np.nan}
    n_sel = int(mask.sum())
    tp = int(np.sum(mask & support))
    return {"n_selected": n_sel,
            "tpr": tp / support.sum() if support.sum() > 0 else np.nan,
            "fdr": (n_sel - tp) / n_sel if n_sel > 0 else 0.0}
