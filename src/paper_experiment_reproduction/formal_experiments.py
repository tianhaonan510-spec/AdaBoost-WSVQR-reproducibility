"""Repeated Type A/B experiments with training-only parameter selection."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from itertools import product
from pathlib import Path
import time

import numpy as np

from .core import TAUS, fit_ada_wsvqr, fit_svqr, metrics, predict_ensemble
from .data import reference_simulation
from .tsvqr import fit_ada_tsvqr, fit_weighted_tsvqr, predict_tsvqr_ensemble


ROOT = Path(__file__).resolve().parents[2]
KINDS = ("A1", "A2", "A3", "B1", "B2", "B3")
# Final variance grid used in the reported 20-repeat experiments.
VARIANCES = (0.25, 0.5, 1.0, 2.0, 4.0)
METHOD_GRIDS = {
    "SVQR": tuple(product((8.0, 32.0, 128.0, 512.0, 2048.0), VARIANCES)),
    "Ada-WSVQR": tuple(product((128.0, 512.0, 2048.0, 8192.0, 32768.0), VARIANCES)),
    "TSVQR": tuple(product((200.0, 800.0, 3200.0, 12800.0, 51200.0), VARIANCES)),
    "Ada-TSVQR": tuple(product((200.0, 800.0, 3200.0, 12800.0, 51200.0), VARIANCES)),
}


def fit_predict(method, xtr, ytr, xnew, tau, c, variance):
    if method == "SVQR":
        return fit_svqr(xtr, ytr, tau, c=c, variance=variance).predict(xnew)
    if method == "Ada-WSVQR":
        ensemble = fit_ada_wsvqr(
            xtr, ytr, tau, c=c, variance=variance, rounds=5,
            weight_scale="probability",
        )
        return predict_ensemble(ensemble, xnew)
    if method == "TSVQR":
        return fit_weighted_tsvqr(
            xtr, ytr, tau, c1=c, c2=c, variance=variance,
        ).predict(xnew)
    if method == "Ada-TSVQR":
        ensemble = fit_ada_tsvqr(
            xtr, ytr, tau, c1=c, c2=c, variance=variance, rounds=5,
        )
        return predict_tsvqr_ensemble(ensemble, xnew)
    raise ValueError(method)


def select_parameters(method, x, y, tau, seed, cv_folds):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    folds = np.array_split(order, cv_folds)
    best = None
    for c, variance in METHOD_GRIDS[method]:
        fold_scores = []
        for fold_index, validation in enumerate(folds):
            training = np.concatenate(
                [fold for index, fold in enumerate(folds) if index != fold_index]
            )
            prediction = fit_predict(
                method, x[training], y[training], x[validation], tau, c, variance
            )
            fold_scores.append(metrics(y[validation], prediction, tau)["risk"])
        score = float(np.mean(fold_scores))
        candidate = (score, c, variance)
        if best is None or candidate < best:
            best = candidate
    assert best is not None
    return best[1], best[2], best[0]


def evaluate_method(method, xtr, ytr, xte, yte, truth, tau, selection_seed, cv_folds):
    start = time.perf_counter()
    c, variance, validation_risk = select_parameters(
        method, xtr, ytr, tau, selection_seed, cv_folds
    )
    prediction = fit_predict(method, xtr, ytr, xte, tau, c, variance)
    response = metrics(yte, prediction, tau)
    truth_scores = metrics(truth, prediction, tau)
    return {
        "method": method,
        "selected_c": c,
        "selected_variance": variance,
        "validation_risk": validation_risk,
        "seconds_with_selection": time.perf_counter() - start,
        **{f"response_{key}": value for key, value in response.items()},
        **{f"truth_{key}": value for key, value in truth_scores.items()},
    }


def run(repeats: int, output: Path, cv_folds: int, start_repeat: int, workers: int) -> None:
    rows = []
    if start_repeat > 1:
        with output.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        rows = [row for row in rows if int(row["repetition"]) < start_repeat]
        print(f"resuming with {len(rows)} preserved rows", flush=True)
    with ThreadPoolExecutor(max_workers=workers) as executor:
      for repetition in range(start_repeat, repeats + 1):
        for kind_index, kind in enumerate(KINDS):
            data_seed = 10_000 * repetition + kind_index
            xtr, ytr, xte, yte, true_quantile = reference_simulation(
                kind, 400, 400, seed=data_seed
            )
            futures = []
            for tau in TAUS:
                truth = true_quantile(xte, tau)
                for method_index, method in enumerate(METHOD_GRIDS):
                    selection_seed = data_seed + round(tau * 100) + method_index
                    future = executor.submit(
                        evaluate_method, method, xtr, ytr, xte, yte, truth,
                        tau, selection_seed, cv_folds,
                    )
                    futures.append((tau, future))
            for tau, future in futures:
                result = future.result()
                rows.append({
                        "repetition": repetition,
                        "seed": data_seed,
                        "dataset": kind,
                        "tau": tau,
                        **result,
                })
            print(f"repeat={repetition}/{repeats} {kind} all taus", flush=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"checkpoint: {len(rows)} rows -> {output}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--start-repeat", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/reference_type_ab/tuned_repeated.csv",
    )
    args = parser.parse_args()
    if args.cv_folds < 2:
        parser.error("--cv-folds must be at least 2")
    run(args.repeats, args.output, args.cv_folds, args.start_repeat, args.workers)


if __name__ == "__main__":
    main()
