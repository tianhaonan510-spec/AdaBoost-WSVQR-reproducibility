"""Parameter grids and training-only selection for epsilon-SVQR and WSVQR."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import time

import numpy as np

from .baselines import fit_epsilon_svqr, fit_svwqr
from .core import metrics


ROOT = Path(__file__).resolve().parents[2]
KINDS = ("A1", "A2", "A3", "B1", "B2", "B3")
GRIDS = {
    "epsilon-SVQR": tuple(product((8.0, 32.0, 128.0, 512.0, 2048.0), (0.25, 0.5, 1.0, 2.0, 4.0), (0.001, 0.01, 0.05, 0.10, 0.20, 0.50))),
    "SVWQR": tuple(product((8.0, 32.0, 128.0, 512.0, 2048.0), (0.25, 0.5, 1.0, 2.0, 4.0), (0.0, 0.10, 0.50, 1.50, 3.0, 5.0))),
}


def predict(method, xtr, ytr, xnew, tau, c, variance, third):
    if method == "epsilon-SVQR":
        # epsilon is dimensional. Selecting a fraction of training-response
        # SD is equivalent to the archived MATLAB convention of standardizing
        # Y before fitting, and remains comparable across Type A/B scales.
        epsilon = third * max(float(np.std(ytr, ddof=1)), 1e-8)
        return fit_epsilon_svqr(xtr, ytr, tau, c, variance, epsilon).predict(xnew)
    return fit_svwqr(xtr, ytr, tau, c, variance, third).predict(xnew)


def evaluate(method, xtr, ytr, xte, yte, truth, tau, seed):
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(len(ytr)), 3)
    best = None
    for c, variance, third in GRIDS[method]:
        scores = []
        for index, validation in enumerate(folds):
            training = np.concatenate([fold for j, fold in enumerate(folds) if j != index])
            if method == "SVWQR":
                training = np.sort(training)
            fitted = predict(method, xtr[training], ytr[training], xtr[validation], tau, c, variance, third)
            scores.append(metrics(ytr[validation], fitted, tau)["risk"])
        candidate = (float(np.mean(scores)), c, variance, third)
        if best is None or candidate < best:
            best = candidate
    validation_risk, c, variance, third = best
    fitted = predict(method, xtr, ytr, xte, tau, c, variance, third)
    response = metrics(yte, fitted, tau)
    truth_scores = metrics(truth, fitted, tau)
    return {
        "method": method,
        "selected_c": c,
        "selected_variance": variance,
        "selected_epsilon_ratio": third if method == "epsilon-SVQR" else "",
        "selected_gamma": third if method == "SVWQR" else "",
        "validation_risk": validation_risk,
        "seconds_with_selection": time.perf_counter() - start,
        **{f"response_{key}": value for key, value in response.items()},
        **{f"truth_{key}": value for key, value in truth_scores.items()},
    }
