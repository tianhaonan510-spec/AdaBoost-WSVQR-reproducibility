"""Correct-scale resumable TSVQR/Ada-TSVQR Type A/B experiment."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
from itertools import product

import numpy as np
import pandas as pd

from .core import TAUS, metrics
from .data import reference_simulation
from .formal_experiments import KINDS, ROOT, VARIANCES
from .tsvqr import fit_ada_tsvqr, fit_weighted_tsvqr, predict_tsvqr_ensemble


METHODS = ("TSVQR", "Ada-TSVQR")
METHOD_OFFSETS = {"TSVQR": 2, "Ada-TSVQR": 3}
CS = tuple(2.0 ** exponent for exponent in range(-8, 9))
GRID = tuple(product(CS, VARIANCES))
TARGET = ROOT / "results/reference_type_ab/twin_corrected_scale_20repeats_checkpoint.csv"


def fit_predict(method, x, y, xnew, tau, effective_c, variance):
    if method == "TSVQR":
        return fit_weighted_tsvqr(
            x, y, tau, effective_c, effective_c, variance
        ).predict(xnew)
    actual_c = effective_c * len(y)
    ensemble = fit_ada_tsvqr(
        x, y, tau, actual_c, actual_c, variance, rounds=5
    )
    return predict_tsvqr_ensemble(ensemble, xnew)


def evaluate(method, xtr, ytr, xte, yte, truth, tau, seed):
    folds = np.array_split(np.random.default_rng(seed).permutation(len(ytr)), 3)
    best = None
    for effective_c, variance in GRID:
        risks = []
        for fold_index, validation in enumerate(folds):
            training = np.concatenate([
                fold for index, fold in enumerate(folds) if index != fold_index
            ])
            prediction = fit_predict(
                method, xtr[training], ytr[training], xtr[validation], tau,
                effective_c, variance,
            )
            risks.append(metrics(ytr[validation], prediction, tau)["risk"])
        candidate = (float(np.mean(risks)), effective_c, variance)
        if best is None or candidate < best:
            best = candidate
    validation_risk, effective_c, variance = best
    prediction = fit_predict(
        method, xtr, ytr, xte, tau, effective_c, variance
    )
    response = metrics(yte, prediction, tau)
    truth_score = metrics(truth, prediction, tau)
    return {
        "method": method, "selected_effective_c": effective_c,
        "selected_variance": variance, "validation_risk": validation_risk,
        **{f"response_{key}": value for key, value in response.items()},
        **{f"truth_{key}": value for key, value in truth_score.items()},
    }, prediction


def save(rows):
    temporary = TARGET.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(TARGET)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--through-repeat", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.through_repeat <= 20:
        parser.error("--through-repeat must be between 1 and 20")
    rows = pd.read_csv(TARGET).to_dict("records") if TARGET.exists() else []
    completed = {int(row["repetition"]) for row in rows}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for repetition in range(1, args.through_repeat + 1):
            if repetition in completed:
                continue
            batch = []
            for kind_index, kind in enumerate(KINDS):
                seed = 10_000 * repetition + kind_index
                xtr, ytr, xte, yte, true_quantile = reference_simulation(
                    kind, 400, 400, seed
                )
                jobs = []
                for tau in TAUS:
                    truth = true_quantile(xte, tau)
                    for method in METHODS:
                        future = executor.submit(
                            evaluate, method, xtr, ytr, xte, yte, truth, tau,
                            seed + round(100 * tau) + METHOD_OFFSETS[method],
                        )
                        jobs.append((tau, method, future))
                predictions = {}
                kind_rows = []
                for tau, method, future in jobs:
                    result, prediction = future.result()
                    predictions[(tau, method)] = prediction
                    kind_rows.append({
                        "repetition": repetition, "seed": seed,
                        "dataset": kind, "tau": tau, **result,
                    })
                for method in METHODS:
                    matrix = np.column_stack([
                        predictions[(tau, method)] for tau in TAUS
                    ])
                    differences = np.diff(matrix, axis=1)
                    crossing = float(np.mean(np.any(differences < 0, axis=1)))
                    maximum = float(np.maximum(-differences, 0).max())
                    for row in kind_rows:
                        if row["method"] == method:
                            row["crossing_rate"] = crossing
                            row["maximum_crossing_violation"] = maximum
                batch.extend(kind_rows)
                print(f"corrected synthetic repeat={repetition} {kind}", flush=True)
            rows.extend(batch); save(rows)
            print(f"checkpoint rows={len(rows)}/1200", flush=True)


if __name__ == "__main__":
    main()
