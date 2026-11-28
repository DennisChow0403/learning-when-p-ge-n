"""Asymptotic test R^2 of minimum-norm least squares (Hastie, Montanari, Rosset and
Tibshirani 2022, isotropic well-specified case), for overlaying on the
double-descent experiment. gamma = p / n, snr = r^2 / sigma^2 = Var(f) / Var(noise).

  excess risk  R(gamma) = sigma^2 * gamma / (1 - gamma)                  gamma < 1
               R(gamma) = r^2 * (1 - 1/gamma) + sigma^2 / (gamma - 1)     gamma > 1
  test R^2     = 1 - (R + sigma^2) / (r^2 + sigma^2)

Above gamma = 1 the risk is lowest at gamma* = sqrt(snr) / (sqrt(snr) - 1) when snr > 1.
"""
from __future__ import annotations

import numpy as np


def min_norm_excess_risk(gamma, snr: float, sigma2: float = 1.0):
    gamma = np.asarray(gamma, dtype=float)
    r2 = snr * sigma2
    with np.errstate(divide="ignore", invalid="ignore"):
        under = sigma2 * gamma / (1 - gamma)
        over = r2 * (1 - 1 / gamma) + sigma2 / (gamma - 1)
    risk = np.where(gamma < 1, under, over)
    return np.where(gamma == 1, np.inf, risk)


def min_norm_test_r2(gamma, snr: float):
    """Population test R^2 of min-norm OLS on a noisy test response."""
    risk = min_norm_excess_risk(gamma, snr, 1.0)
    return 1 - (risk + 1.0) / (snr + 1.0)


def best_overparameterized_gamma(snr: float) -> float:
    return float(np.sqrt(snr) / (np.sqrt(snr) - 1)) if snr > 1 else float("inf")
