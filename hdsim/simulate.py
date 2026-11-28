"""Data-generating process for the p >= n simulation study.

Design:
  * Features come in `n_blocks` contiguous blocks. Inside a block the latent
    features Z follow a Toeplitz / AR(1) correlation  corr(z_i, z_j) = rho^|i-j|;
    blocks are independent. This mimics financial ratios that cluster into
    leverage, profitability, liquidity and size.
  * The signal is always defined on the latent Z. The learner sees X = g(Z):
      - "gaussian":  X = Z
      - "lognormal": X = exp(Z)                 (dollar amounts: the signal is in log X)
      - "t3":        X = Z * sqrt(3 / chi2_3)   (ratio blow-ups: extreme X values are noise)
  * signal = "sparse" (n_active nonzero, alternating signs), "dense" (all p
    nonzero, N(0,1)) or "none" (pure noise, used to measure selection bias).
  * form = "linear" or "nonlinear" (linear part + two thresholds + one
    interaction, the nonlinear part scaled to the same variance as the linear part).
  * Noise variance is set so that Var(f) / Var(noise) = snr, using the large
    test sample as the population.
  * missing = share of feature cells set to NaN completely at random (train and test).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

SIGNALS = ("sparse", "dense", "none")
FORMS = ("linear", "nonlinear")
TAILS = ("gaussian", "lognormal", "t3")


@dataclass(frozen=True)
class Scenario:
    n: int = 20
    p: int = 50
    rho: float = 0.5
    n_blocks: int = 4
    signal: str = "sparse"
    n_active: int = 5
    form: str = "linear"
    tails: str = "gaussian"
    missing: float = 0.0
    snr: float = 2.0
    n_test: int = 10_000

    def __post_init__(self):
        if self.signal not in SIGNALS:
            raise ValueError(f"signal must be one of {SIGNALS}")
        if self.form not in FORMS:
            raise ValueError(f"form must be one of {FORMS}")
        if self.tails not in TAILS:
            raise ValueError(f"tails must be one of {TAILS}")
        if not 0 <= self.rho < 1:
            raise ValueError("rho must be in [0, 1)")
        if not 0 <= self.missing < 1:
            raise ValueError("missing must be in [0, 1)")
        if self.signal == "sparse" and self.n_active > self.p:
            raise ValueError("n_active cannot exceed p")

    def as_dict(self) -> dict:
        return asdict(self)

    def with_(self, **changes) -> "Scenario":
        return replace(self, **changes)


@dataclass
class Draw:
    """One simulated data set: a small training sample and a large test sample."""

    X: np.ndarray            # (n, p) observed training features, may contain NaN
    y: np.ndarray            # (n,)
    X_test: np.ndarray       # (n_test, p)
    y_test: np.ndarray       # (n_test,)
    beta: np.ndarray         # (p,) linear coefficients on the latent Z scale
    support: np.ndarray      # (p,) bool, features that enter f
    noise_sd: float
    oracle_r2: float         # R^2 of the true f on the test sample (best achievable)


def block_slices(p: int, n_blocks: int) -> list[slice]:
    """Split range(p) into n_blocks contiguous blocks of near-equal size."""
    n_blocks = max(1, min(n_blocks, p))
    edges = np.linspace(0, p, n_blocks + 1).round().astype(int)
    return [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]


def latent_features(m: int, p: int, rho: float, n_blocks: int, rng: np.random.Generator) -> np.ndarray:
    """m draws of p standard-normal features with block AR(1) correlation rho^|i-j|."""
    E = rng.standard_normal((m, p))
    if rho == 0:
        return E
    Z = np.empty_like(E)
    s = np.sqrt(1 - rho**2)
    for blk in block_slices(p, n_blocks):
        cols = range(blk.start, blk.stop)
        prev = None
        for j in cols:
            Z[:, j] = E[:, j] if prev is None else rho * Z[:, prev] + s * E[:, j]
            prev = j
    return Z


def observe(Z: np.ndarray, tails: str, rng: np.random.Generator) -> np.ndarray:
    if tails == "gaussian":
        return Z.copy()
    if tails == "lognormal":
        return np.exp(Z)
    # t3: scale every cell by an independent sqrt(3 / chi2_3) factor
    return Z * np.sqrt(3.0 / rng.chisquare(3, size=Z.shape))


def make_coefficients(sc: Scenario, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    beta = np.zeros(sc.p)
    if sc.signal == "sparse":
        idx = np.linspace(0, sc.p - 1, sc.n_active).round().astype(int)  # spread across blocks
        beta[idx] = np.where(np.arange(sc.n_active) % 2 == 0, 1.0, -1.0)
    elif sc.signal == "dense":
        beta = rng.standard_normal(sc.p)
    return beta, beta != 0


def _nonlinear_part(Z: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """Two thresholds and one interaction on the three largest-|beta| features."""
    a1, a2, a3 = np.argsort(-np.abs(beta), kind="stable")[:3]
    return (Z[:, a1] > 1.0).astype(float) - (Z[:, a2] < -1.0).astype(float) + Z[:, a1] * Z[:, a3]


def signal_fn(Z: np.ndarray, beta: np.ndarray, form: str, scales: tuple[float, float]) -> np.ndarray:
    lin = Z @ beta
    if form == "linear":
        return lin / scales[0]
    return lin / scales[0] + _nonlinear_part(Z, beta) / scales[1]


def draw(sc: Scenario, seed) -> Draw:
    """Simulate one training set of size sc.n and one test set of size sc.n_test.

    `seed` may be an int or a np.random.SeedSequence; the same seed gives the same draw.
    """
    rng = np.random.default_rng(seed)
    beta, support = make_coefficients(sc, rng)

    Z_test = latent_features(sc.n_test, sc.p, sc.rho, sc.n_blocks, rng)
    Z = latent_features(sc.n, sc.p, sc.rho, sc.n_blocks, rng)

    if sc.signal == "none":
        f, f_test, noise_sd = np.zeros(sc.n), np.zeros(sc.n_test), 1.0
    else:
        # scale constants from the large test sample, so train and test share them
        lin_sd = np.std(Z_test @ beta)
        nl_sd = np.std(_nonlinear_part(Z_test, beta)) if sc.form == "nonlinear" else 1.0
        scales = (lin_sd, nl_sd)
        f_test = signal_fn(Z_test, beta, sc.form, scales)
        f = signal_fn(Z, beta, sc.form, scales)
        noise_sd = float(np.std(f_test) / np.sqrt(sc.snr)) if sc.snr > 0 else 1.0
        if sc.snr == 0:
            f, f_test = np.zeros(sc.n), np.zeros(sc.n_test)

    y = f + noise_sd * rng.standard_normal(sc.n)
    y_test = f_test + noise_sd * rng.standard_normal(sc.n_test)

    X, X_test = observe(Z, sc.tails, rng), observe(Z_test, sc.tails, rng)
    if sc.missing > 0:
        X[rng.random(X.shape) < sc.missing] = np.nan
        X_test[rng.random(X_test.shape) < sc.missing] = np.nan

    sst = np.sum((y_test - y_test.mean()) ** 2)
    oracle_r2 = 1 - np.sum((y_test - f_test) ** 2) / sst
    return Draw(X, y, X_test, y_test, beta, support, noise_sd, float(oracle_r2))
