from __future__ import annotations

import numpy as np
from scipy import stats


def reference_simulation(
    kind: str, n_train: int = 400, n_test: int = 400, seed: int = 1
):
    """Type A/B designs in Ye et al. (2024), Table 3.

    Returns X_train, y_train, X_test, y_test and a callable for the true
    conditional quantile. Laplace denotes the standard Laplace law; this
    explicit convention is recorded because the paper does not state a scale.
    """
    kind = kind.upper()
    if kind not in {"A1", "A2", "A3", "B1", "B2", "B3"}:
        raise ValueError("kind must be A1..A3 or B1..B3")
    rng = np.random.default_rng(seed)
    n = n_train + n_test
    x = rng.uniform(-4.0, 4.0, n)
    if kind[0] == "A":
        location = (1 - x + 2 * x**2) * np.exp(-0.5 * x**2)
        local_scale = 0.2 * (1 + 0.2 * x)
        if kind == "A1":
            noise = rng.chisquare(3, n)
            noise_ppf = lambda tau: stats.chi2.ppf(tau, 3)
        elif kind == "A2":
            noise = rng.chisquare(5, n)
            noise_ppf = lambda tau: stats.chi2.ppf(tau, 5)
        else:
            noise = rng.laplace(0.0, 1.0, n)
            noise_ppf = lambda tau: stats.laplace.ppf(tau)

        def true_quantile(x_new, tau):
            x_new = np.asarray(x_new).reshape(-1)
            mu = (1 - x_new + 2 * x_new**2) * np.exp(-0.5 * x_new**2)
            scale = 0.2 * (1 + 0.2 * x_new)
            return mu + scale * noise_ppf(tau)

    else:
        location = 6 * np.sin(0.5 * np.pi - x)
        local_scale = 3 * np.sin(0.5 * np.pi - x)
        if kind == "B1":
            noise = rng.normal(0.3, 0.6, n)
            noise_ppf = lambda tau: stats.norm.ppf(tau, 0.3, 0.6)
        elif kind == "B2":
            noise = rng.normal(0.5, 0.8, n)
            noise_ppf = lambda tau: stats.norm.ppf(tau, 0.5, 0.8)
        else:
            noise = rng.laplace(0.0, 1.0, n)
            noise_ppf = lambda tau: stats.laplace.ppf(tau)

        # When the multiplier is negative, quantiles reverse direction.
        def true_quantile(x_new, tau):
            x_new = np.asarray(x_new).reshape(-1)
            mu = 6 * np.sin(0.5 * np.pi - x_new)
            scale = 3 * np.sin(0.5 * np.pi - x_new)
            p = np.where(scale >= 0, tau, 1 - tau)
            return mu + scale * np.array([noise_ppf(value) for value in p])

    y = location + local_scale * noise
    return x[:n_train, None], y[:n_train], x[n_train:, None], y[n_train:], true_quantile
