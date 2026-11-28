"""The compared methods, each one scikit-learn Pipeline: preprocessing -> model.

Tuning happens inside the model step (RidgeKFoldCV, LassoCV, GridSearchCV, ...), so
when the whole pipeline is cross-validated from outside, tuning is nested.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNetCV, LassoCV, LinearRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

from .best_subset import BestSubsetOLS
from .preprocess import make_preprocessor

METHODS = (
    "mean",            # baseline: predict the training mean
    "min_norm_ols",    # least squares; minimum-norm solution when p > n
    "best_subset",     # current practice: best 3-feature OLS by adjusted R^2
    "ridge",
    "lasso",
    "elastic_net",
    "pls",
    "kernel_ridge",
    "random_forest",
)
SPARSE_METHODS = ("best_subset", "lasso", "elastic_net")  # methods that select features


class PLS1(RegressorMixin, BaseEstimator):
    """PLS regression for one target; caps n_components at what the fold allows."""

    def __init__(self, n_components: int = 2):
        self.n_components = n_components

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        k = max(1, min(self.n_components, X.shape[1], X.shape[0] - 1))
        self.model_ = PLSRegression(n_components=k, scale=False).fit(X, y)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.ravel(self.model_.predict(np.asarray(X, dtype=float)))


class RBFKernelRidge(RegressorMixin, BaseEstimator):
    """Kernel ridge with an RBF kernel, an intercept (centered y) and gamma = gamma_scale / p."""

    def __init__(self, alpha: float = 1.0, gamma_scale: float = 1.0):
        self.alpha = alpha
        self.gamma_scale = gamma_scale

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.y_mean_ = y.mean()
        self.model_ = KernelRidge(alpha=self.alpha, kernel="rbf",
                                  gamma=self.gamma_scale / X.shape[1]).fit(X, y - self.y_mean_)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=float)) + self.y_mean_


class RidgeKFoldCV(RegressorMixin, BaseEstimator):
    """Ridge with alpha chosen by k-fold CV, the whole alpha path from one SVD per fold.

    scikit-learn's RidgeCV tunes by efficient leave-one-out. When p is close to or above the
    training size, the leave-one-out residuals e_i / (1 - h_ii) approach 0/0 as alpha -> 0,
    the computed error turns small, and the smallest alpha on the grid wins: the model
    interpolates and can miss a test point by several standard deviations. k-fold CV fits
    on rows it then predicts out of sample, so an interpolating alpha shows its real error.
    """

    def __init__(self, alphas=tuple(np.logspace(-3, 4, 50)), n_splits: int = 5, seed: int = 0):
        self.alphas = alphas
        self.n_splits = n_splits
        self.seed = seed

    @staticmethod
    def _path(X, y, alphas):
        """Centered ridge solutions for every alpha: coef (p x A), x mean, y mean."""
        xm, ym = X.mean(axis=0), y.mean()
        U, s, Vt = np.linalg.svd(X - xm, full_matrices=False)
        d = s[:, None] / (s[:, None] ** 2 + alphas[None, :])           # k x A
        return Vt.T @ (d * (U.T @ (y - ym))[:, None]), xm, ym

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        alphas = np.asarray(self.alphas, dtype=float)
        sse = np.zeros(len(alphas))
        folds = KFold(min(self.n_splits, len(y)), shuffle=True, random_state=self.seed).split(X)
        for tr, te in folds:
            coef, xm, ym = self._path(X[tr], y[tr], alphas)
            sse += np.sum((y[te, None] - ym - (X[te] - xm) @ coef) ** 2, axis=0)
        # ties (flat error curve) go to the largest alpha
        best = len(alphas) - 1 - np.argmin(sse[::-1])
        self.alpha_, self.cv_mse_ = float(alphas[best]), sse / len(y)
        coef, xm, ym = self._path(X, y, alphas[best:best + 1])
        self.coef_ = coef[:, 0]
        self.intercept_ = float(ym - xm @ self.coef_)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


def _model(name: str, inner_folds: int, seed: int):
    """The model step of a pipeline; tuned methods carry their own inner CV."""
    inner = KFold(inner_folds, shuffle=True, random_state=seed)
    if name == "mean":
        return DummyRegressor()
    if name == "min_norm_ols":
        return LinearRegression()          # scipy lstsq: minimum-norm solution if p > n
    if name == "best_subset":
        return BestSubsetOLS()
    if name == "ridge":
        return RidgeKFoldCV(np.logspace(-3, 4, 50), n_splits=inner_folds, seed=seed)
    if name == "lasso":
        return LassoCV(cv=inner, max_iter=50_000, random_state=seed)
    if name == "elastic_net":
        return ElasticNetCV(l1_ratio=[0.2, 0.5, 0.8], cv=inner, max_iter=50_000, random_state=seed)
    if name == "pls":
        return GridSearchCV(PLS1(), {"n_components": [1, 2, 3, 4, 5]}, cv=inner,
                            scoring="neg_mean_squared_error")
    if name == "kernel_ridge":
        return GridSearchCV(RBFKernelRidge(),
                            {"alpha": [0.01, 0.1, 1.0, 10.0], "gamma_scale": [0.1, 1.0, 10.0]},
                            cv=inner, scoring="neg_mean_squared_error")
    if name == "random_forest":
        return RandomForestRegressor(n_estimators=300, max_features=1 / 3, min_samples_leaf=2,
                                     random_state=seed, n_jobs=1)
    raise ValueError(f"unknown method {name!r}; choose from {METHODS}")


def make_method(name: str, preprocess: str = "standard", inner_folds: int = 5, seed: int = 0) -> Pipeline:
    """A fresh, unfitted pipeline for `name`."""
    return Pipeline([("prep", make_preprocessor(preprocess)), ("model", _model(name, inner_folds, seed))])


def selected_mask(fitted: Pipeline, p: int) -> np.ndarray | None:
    """Boolean mask of the features a fitted sparse method kept; None for dense methods."""
    model = fitted.named_steps["model"]
    if isinstance(model, BestSubsetOLS):
        mask = np.zeros(p, dtype=bool)
        mask[list(model.support_)] = True
        return mask
    if isinstance(model, (LassoCV, ElasticNetCV)):
        return np.abs(model.coef_) > 1e-10
    return None
