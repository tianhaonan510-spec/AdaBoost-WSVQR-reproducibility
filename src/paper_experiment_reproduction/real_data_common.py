"""Shared data loading, splitting, fitting, and selection for real-data runs."""

from __future__ import annotations

from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .baseline_methods import GRIDS as BASE_GRIDS
from .baselines import (
    fit_epsilon_svqr,
    fit_online_svqr,
    fit_svwqr,
    predict_local_linear_qr,
)
from .core import (
    TAUS,
    fit_ada_wsvqr,
    fit_svqr,
    metrics,
    predict_ensemble,
)
from .formal_experiments import METHOD_GRIDS
from .online_lpqr_methods import ONLINE_GRID
from .tsvqr import (
    fit_ada_tsvqr,
    fit_weighted_tsvqr,
    predict_tsvqr_ensemble,
)


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
METHODS = (
    "epsilon-SVQR", "Online-SVQR-incremental", "LPQR-local-linear",
    "SVQR", "SVWQR", "Ada-WSVQR", "TSVQR", "Ada-TSVQR",
)
LPQR_GRID = (0.05, 0.10, 0.20, 0.40, 0.80, 1.60)


def load_data(name: str):
    if name == "bone":
        frame = pd.read_csv(RAW / "bone_official.csv")
        x = np.column_stack([
            frame["age"].to_numpy(float),
            frame["gender"].eq("male").to_numpy(float),
        ])
        y = frame["spnbmd"].to_numpy(float)
        groups = frame["idnum"].to_numpy(int)
    elif name == "motorcycle":
        frame = pd.read_csv(RAW / "mcycle_official.csv")
        x = frame[["time"]].to_numpy(float)
        y = frame["accel"].to_numpy(float)
        groups = None
    elif name == "engel":
        frame = pd.read_csv(RAW / "engel_official.csv")
        x = frame[["income"]].to_numpy(float)
        y = frame["foodexp"].to_numpy(float)
        groups = None
    else:
        raise ValueError(name)
    return x, y, groups


def outer_split(n: int, groups, seed: int):
    rng = np.random.default_rng(seed)
    if groups is None:
        order = rng.permutation(n)
        n_test = max(1, round(0.2 * n))
        return np.sort(order[n_test:]), np.sort(order[:n_test])
    unique = rng.permutation(np.unique(groups))
    n_test_groups = max(1, round(0.2 * len(unique)))
    test_groups = set(unique[:n_test_groups])
    test = np.flatnonzero([group in test_groups for group in groups])
    train = np.flatnonzero([group not in test_groups for group in groups])
    return train, test


def cv_folds(indices: np.ndarray, groups, seed: int):
    rng = np.random.default_rng(seed)
    if groups is None:
        return list(np.array_split(rng.permutation(len(indices)), 3))
    local_groups = groups[indices]
    unique_folds = np.array_split(rng.permutation(np.unique(local_groups)), 3)
    return [
        np.flatnonzero(np.isin(local_groups, validation_groups))
        for validation_groups in unique_folds
    ]


def standardize(x_train, y_train, x_new):
    mx = x_train.mean(axis=0)
    sx = np.maximum(x_train.std(axis=0, ddof=1), 1e-8)
    my = float(y_train.mean())
    sy = max(float(y_train.std(ddof=1)), 1e-8)
    return (x_train - mx) / sx, (y_train - my) / sy, (x_new - mx) / sx, my, sy


def fit_predict(method, x, y, x_new, tau, params):
    # Deterministic covariate order for methods whose definition uses row order.
    if method in {"Online-SVQR-incremental", "SVWQR"}:
        order = np.argsort(x[:, 0], kind="stable")
        x, y = x[order], y[order]
    if method == "epsilon-SVQR":
        c, variance, ratio = params
        epsilon = ratio * max(float(np.std(y, ddof=1)), 1e-8)
        return fit_epsilon_svqr(x, y, tau, c, variance, epsilon).predict(x_new)
    if method == "Online-SVQR-incremental":
        c, variance, ratio, batch = params
        return fit_online_svqr(x, y, tau, c, variance, ratio, batch).predict(x_new)
    if method == "LPQR-local-linear":
        return predict_local_linear_qr(x, y, x_new, tau, params[0])
    if method == "SVQR":
        c, variance = params
        return fit_svqr(x, y, tau, c, variance).predict(x_new)
    if method == "SVWQR":
        c, variance, gamma = params
        return fit_svwqr(x, y, tau, c, variance, gamma).predict(x_new)
    if method == "Ada-WSVQR":
        c, variance = params
        return predict_ensemble(
            fit_ada_wsvqr(
                x, y, tau, c, variance, rounds=5,
                weight_scale="probability",
            ),
            x_new,
        )
    if method == "TSVQR":
        c, variance = params
        return fit_weighted_tsvqr(
            x, y, tau, c1=c, c2=c, variance=variance
        ).predict(x_new)
    if method == "Ada-TSVQR":
        effective_c, variance = params
        # The manuscript uses probability weights q_i and C q_i.  Scaling
        # C by the current training-fold size makes effective_c comparable
        # to ordinary TSVQR's literature-scale 0 <= alpha_i <= C.
        c = effective_c * len(y)
        return predict_tsvqr_ensemble(
            fit_ada_tsvqr(
                x, y, tau, c1=c, c2=c, variance=variance, rounds=5
            ),
            x_new,
        )
    raise ValueError(method)


def grid_for(method):
    if method in BASE_GRIDS:
        return BASE_GRIDS[method]
    if method == "Online-SVQR-incremental":
        return ONLINE_GRID
    if method == "LPQR-local-linear":
        return tuple((value,) for value in LPQR_GRID)
    return METHOD_GRIDS[method]


def evaluate(method, x, y, train, test, groups, tau, seed, stability_guard=False):
    started = time.perf_counter()
    folds = cv_folds(train, groups, seed)
    best = None
    candidates = []
    for params in grid_for(method):
        risks = []
        for fold_index, validation_local in enumerate(folds):
            training_local = np.concatenate([
                fold for index, fold in enumerate(folds) if index != fold_index
            ])
            training = train[training_local]
            validation = train[validation_local]
            xtr, ytr, xval, my, sy = standardize(
                x[training], y[training], x[validation]
            )
            prediction = (
                fit_predict(method, xtr, ytr, xval, tau, params) * sy + my
            )
            risks.append(metrics(y[validation], prediction, tau)["risk"])
        candidate = (float(np.mean(risks)), *params)
        if stability_guard and method in {"TSVQR", "Ada-TSVQR"}:
            candidates.append(candidate)
        elif best is None or candidate < best:
            best = candidate
    if stability_guard and method in {"TSVQR", "Ada-TSVQR"}:
        xfull, yfull, _, _, _ = standardize(x[train], y[train], x[train])
        limit = 1.5 * float(np.max(np.abs(yfull)))
        for candidate in sorted(candidates):
            _, *candidate_params = candidate
            train_prediction = fit_predict(
                method, xfull, yfull, xfull, tau, tuple(candidate_params)
            )
            if float(np.max(np.abs(train_prediction))) <= limit:
                best = candidate
                break
    if best is None:
        raise RuntimeError(f"no stable candidate for {method}, tau={tau}")
    validation_risk, *params = best
    xtr, ytr, xte, my, sy = standardize(x[train], y[train], x[test])
    prediction = fit_predict(method, xtr, ytr, xte, tau, tuple(params)) * sy + my
    scores = metrics(y[test], prediction, tau)
    coverage = float(np.mean(y[test] <= prediction))
    return {
        "method": method,
        "selected_parameters": json.dumps(params),
        "validation_risk": validation_risk,
        "seconds_with_selection": time.perf_counter() - started,
        **scores,
        "coverage": coverage,
        "coverage_error": abs(coverage - tau),
    }, prediction
