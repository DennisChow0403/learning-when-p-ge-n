"""Best-subset OLS with a VIF filter, as a scikit-learn estimator.

This is the selection rule the project studies (the "current practice" in the
README): search every k-feature OLS model (k = 3), drop any whose largest
variance inflation factor (VIF) is 10 or more, and keep the one with the highest
in-sample adjusted R^2. If no 3-feature model passes, fall back to 2 features.
VIF is computed on centered features, and missing values must be imputed
upstream (the pipelines in methods.py do that).

The search is vectorized: for all combinations at once it slices the k x k
Gram blocks and solves them in one batched call, so p = 100 (161,700 triples)
takes a fraction of a second. Above `max_exhaustive_p` it switches to forward
stepwise selection, because 500 features give about 20.7 million triples.
"""
from __future__ import annotations

from functools import lru_cache
from itertools import combinations
from math import comb

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_is_fitted


@lru_cache(maxsize=32)
def _all_combos(p: int, k: int) -> np.ndarray:
    out = np.fromiter((i for c in combinations(range(p), k) for i in c), dtype=np.int32, count=comb(p, k) * k)
    out = out.reshape(-1, k)
    out.flags.writeable = False
    return out


def _search_exhaustive(G, c, yy, d, k, max_vif, chunk):
    """Return (rss, combo) of the best valid k-subset, or (inf, None).

    G = Xc'Xc, c = Xc'yc and yy = yc'yc come from the centered data, d = sqrt(diag(G)).
    For a fixed k the highest adjusted R^2 is the smallest residual sum of squares,
    so the search minimizes RSS.
    """
    p = G.shape[0]
    best_rss, best_combo = np.inf, None
    combos = _all_combos(p, k)
    for start in range(0, len(combos), chunk):
        cb = combos[start:start + chunk]
        Gs = G[cb[:, :, None], cb[:, None, :]]                # (m, k, k)
        ds = d[cb]
        R = Gs / (ds[:, :, None] * ds[:, None, :])           # correlation blocks
        ok = np.linalg.det(R) > 1e-10
        if not ok.any():
            continue
        idx = np.flatnonzero(ok)
        vif = np.diagonal(np.linalg.inv(R[idx]), axis1=1, axis2=2).max(axis=1)
        idx = idx[vif < max_vif]
        if idx.size == 0:
            continue
        cs = c[cb[idx]]
        beta = np.linalg.solve(Gs[idx], cs[..., None])[..., 0]
        rss = yy - np.einsum("ij,ij->i", cs, beta)
        j = int(np.argmin(rss))
        if rss[j] < best_rss:
            best_rss, best_combo = float(rss[j]), tuple(int(v) for v in cb[idx[j]])
    return best_rss, best_combo


def _search_forward(G, c, yy, d, k, max_vif):
    """Greedy forward selection up to k features with the same VIF rule."""
    chosen: list[int] = []
    p = G.shape[0]
    for _ in range(k):
        best = (np.inf, None)
        for j in range(p):
            if j in chosen or d[j] == 0:
                continue
            S = chosen + [j]
            Gs = G[np.ix_(S, S)]
            R = Gs / np.outer(d[S], d[S])
            if np.linalg.det(R) <= 1e-10:
                continue
            if len(S) > 1 and np.diag(np.linalg.inv(R)).max() >= max_vif:
                continue
            rss = yy - c[S] @ np.linalg.solve(Gs, c[S])
            if rss < best[0]:
                best = (rss, j)
        if best[1] is None:
            break
        chosen.append(best[1])
    return (best[0] if chosen else np.inf), (tuple(chosen) if chosen else None)


class BestSubsetOLS(RegressorMixin, BaseEstimator):
    """Best k-feature OLS model by adjusted R^2 among subsets whose VIFs are all below max_vif.

    Parameters
      k                 subset size to search
      fallback_k        size to try when no k-subset passes the VIF filter
      max_vif           VIF threshold
      max_exhaustive_p  above this many features, forward stepwise replaces the exhaustive search
      chunk             subsets evaluated per batched linear-algebra call (memory vs speed)

    Fitted attributes: support_ (chosen columns), coef_, intercept_, adj_r2_ and
    search_ ("exhaustive", "forward" or "none").
    """

    def __init__(self, k: int = 3, fallback_k: int = 2, max_vif: float = 10.0,
                 max_exhaustive_p: int = 100, chunk: int = 200_000):
        self.k = k
        self.fallback_k = fallback_k
        self.max_vif = max_vif
        self.max_exhaustive_p = max_exhaustive_p
        self.chunk = chunk

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n, p = X.shape
        x_mean, y_mean = X.mean(axis=0), y.mean()
        Xc, yc = X - x_mean, y - y_mean
        G, c, yy = Xc.T @ Xc, Xc.T @ yc, float(yc @ yc)
        d = np.sqrt(np.diag(G))
        live = d > 1e-12                       # drop constant columns from the search
        live_idx = np.flatnonzero(live)
        Gl, cl, dl = G[np.ix_(live_idx, live_idx)], c[live_idx], d[live_idx]

        combo = None
        self.search_ = "none"
        for k in (self.k, self.fallback_k):
            if k is None or k < 1 or k > len(live_idx) or k > n - 2:
                continue
            if len(live_idx) <= self.max_exhaustive_p:
                _, combo = _search_exhaustive(Gl, cl, yy, dl, k, self.max_vif, self.chunk)
                self.search_ = "exhaustive"
            else:
                _, combo = _search_forward(Gl, cl, yy, dl, k, self.max_vif)
                self.search_ = "forward"
            if combo is not None:
                break

        coef = np.zeros(p)
        if combo is None:                       # nothing valid: intercept-only model
            self.support_ = ()
        else:
            S = live_idx[list(combo)]
            coef[S] = np.linalg.solve(G[np.ix_(S, S)], c[S])
            self.support_ = tuple(int(s) for s in S)
        self.coef_ = coef
        self.intercept_ = float(y_mean - x_mean @ coef)
        rss = float(np.sum((y - X @ coef - self.intercept_) ** 2))
        k_used = len(self.support_)
        self.adj_r2_ = 1 - (rss / max(n - k_used - 1, 1)) / (yy / (n - 1)) if yy > 0 else 0.0
        self.n_features_in_ = p
        return self

    def predict(self, X):
        check_is_fitted(self, "coef_")
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_
