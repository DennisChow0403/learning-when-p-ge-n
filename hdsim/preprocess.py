"""Preprocessing steps. Every step is a scikit-learn transformer, so inside a
Pipeline it is refit on each training fold and cannot leak the held-out rows."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PREPROCESSORS = ("standard", "robust")


class SignedLogWinsorizer(TransformerMixin, BaseEstimator):
    """x -> sign(x) * log(1 + |x|), then clip to the training percentiles [lower, upper].

    NaN passes through untouched (the imputer after it fills it in).
    """

    def __init__(self, lower: float = 5.0, upper: float = 95.0):
        self.lower = lower
        self.upper = upper

    @staticmethod
    def _slog(X):
        X = np.asarray(X, dtype=float)
        return np.sign(X) * np.log1p(np.abs(X))

    def fit(self, X, y=None):
        L = self._slog(X)
        with np.errstate(all="ignore"):
            self.lo_ = np.nanpercentile(L, self.lower, axis=0)
            self.hi_ = np.nanpercentile(L, self.upper, axis=0)
        # an all-NaN column has no percentiles: leave it unclipped
        self.lo_ = np.where(np.isnan(self.lo_), -np.inf, self.lo_)
        self.hi_ = np.where(np.isnan(self.hi_), np.inf, self.hi_)
        self.n_features_in_ = L.shape[1]
        return self

    def transform(self, X):
        return np.clip(self._slog(X), self.lo_, self.hi_)


def make_preprocessor(kind: str = "standard") -> Pipeline:
    """'standard' = median impute + standardize; 'robust' = signed log + winsorize first."""
    if kind not in PREPROCESSORS:
        raise ValueError(f"kind must be one of {PREPROCESSORS}")
    steps = []
    if kind == "robust":
        steps.append(("slog_winsor", SignedLogWinsorizer()))
    steps += [
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ]
    return Pipeline(steps)
