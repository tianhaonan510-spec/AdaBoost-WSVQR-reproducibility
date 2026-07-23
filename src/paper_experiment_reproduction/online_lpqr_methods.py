"""Parameter grids and training-only selection for Online-SVQR and LPQR."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import time

import numpy as np

from .baselines import fit_online_svqr, predict_local_linear_qr
from .core import metrics


ROOT = Path(__file__).resolve().parents[2]
KINDS = ("A1", "A2", "A3", "B1", "B2", "B3")
ONLINE_GRID = tuple(
    product(
        (32.0, 128.0),
        (0.5, 1.0, 2.0),
        (0.01, 0.10, 0.20),
        (50, 100),
    )
)
LPQR_BANDWIDTH_RATIOS = (0.025, 0.05, 0.10, 0.20, 0.40, 0.80)


def folds_for(n: int, seed: int) -> list[np.ndarray]:
    return list(np.array_split(np.random.default_rng(seed).permutation(n), 3))


def evaluate_online(xtr, ytr, xte, yte, truth, tau, seed):
    start = time.perf_counter()
    folds = folds_for(len(ytr), seed)
    best = None
    for c, variance, epsilon_ratio, batch_size in ONLINE_GRID:
        scores = []
        for fold_index, validation in enumerate(folds):
            training = np.concatenate(
                [fold for index, fold in enumerate(folds) if index != fold_index]
            )
            prediction = fit_online_svqr(
                xtr[training], ytr[training], tau, c, variance,
                epsilon_ratio, batch_size,
            ).predict(xtr[validation])
            scores.append(metrics(ytr[validation], prediction, tau)["risk"])
        candidate = (
            float(np.mean(scores)), c, variance, epsilon_ratio, batch_size
        )
        if best is None or candidate < best:
            best = candidate
    validation_risk, c, variance, epsilon_ratio, batch_size = best
    prediction = fit_online_svqr(
        xtr, ytr, tau, c, variance, epsilon_ratio, batch_size
    ).predict(xte)
    response = metrics(yte, prediction, tau)
    truth_scores = metrics(truth, prediction, tau)
    return {
        "method": "Online-SVQR-incremental",
        "selected_c": c,
        "selected_variance": variance,
        "selected_epsilon_ratio": epsilon_ratio,
        "selected_batch_size": batch_size,
        "selected_bandwidth": "",
        "validation_risk": validation_risk,
        "seconds_with_selection": time.perf_counter() - start,
        **{f"response_{key}": value for key, value in response.items()},
        **{f"truth_{key}": value for key, value in truth_scores.items()},
    }


def evaluate_lpqr(xtr, ytr, xte, yte, truth, tau, seed):
    start = time.perf_counter()
    folds = folds_for(len(ytr), seed)
    x_scale = max(float(np.std(xtr[:, 0], ddof=1)), 1e-8)
    best = None
    for ratio in LPQR_BANDWIDTH_RATIOS:
        bandwidth = ratio * x_scale
        scores = []
        for fold_index, validation in enumerate(folds):
            training = np.concatenate(
                [fold for index, fold in enumerate(folds) if index != fold_index]
            )
            prediction = predict_local_linear_qr(
                xtr[training], ytr[training], xtr[validation], tau, bandwidth
            )
            scores.append(metrics(ytr[validation], prediction, tau)["risk"])
        candidate = (float(np.mean(scores)), bandwidth, ratio)
        if best is None or candidate < best:
            best = candidate
    validation_risk, bandwidth, ratio = best
    prediction = predict_local_linear_qr(xtr, ytr, xte, tau, bandwidth)
    response = metrics(yte, prediction, tau)
    truth_scores = metrics(truth, prediction, tau)
    return {
        "method": "LPQR-local-linear",
        "selected_c": "",
        "selected_variance": "",
        "selected_epsilon_ratio": "",
        "selected_batch_size": "",
        "selected_bandwidth": bandwidth,
        "selected_bandwidth_ratio": ratio,
        "validation_risk": validation_risk,
        "seconds_with_selection": time.perf_counter() - start,
        **{f"response_{key}": value for key, value in response.items()},
        **{f"truth_{key}": value for key, value in truth_scores.items()},
    }
