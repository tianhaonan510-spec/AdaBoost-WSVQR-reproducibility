"""Correct-scale 20-repeat TSVQR experiment with raw and rearranged metrics."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import csv

import numpy as np
import pandas as pd

from .core import TAUS, metrics
from .real_data_grids import TWIN_VARIANCES
from .real_data_common import ROOT, evaluate, load_data, outer_split


METHODS = ("TSVQR", "Ada-TSVQR")
DATASETS = ("bone", "motorcycle", "engel")
CS = tuple(2.0 ** exponent for exponent in range(-8, 9))
GRID = tuple((c, variance) for c in CS for variance in TWIN_VARIANCES)
TARGET = ROOT / "results/real_data/twin_corrected_scale_20repeats_checkpoint.csv"


def corrected_grid(method: str):
    if method not in METHODS:
        raise ValueError(method)
    return GRID


def save(rows: list[dict]) -> None:
    temporary = TARGET.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    temporary.replace(TARGET)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--through-repeat", type=int, default=20)
    args = parser.parse_args()
    if not 1 <= args.through_repeat <= 20:
        parser.error("--through-repeat must be between 1 and 20")

    import paper_experiment_reproduction.real_data_common as common

    rows = pd.read_csv(TARGET).to_dict("records") if TARGET.exists() else []
    completed = {(row["dataset"], int(row["repeat"])) for row in rows}
    saved_grid = common.grid_for
    common.grid_for = corrected_grid
    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            for repeat in range(args.through_repeat):
                for dataset_index, dataset in enumerate(DATASETS):
                    if (dataset, repeat) in completed:
                        continue
                    x, y, groups = load_data(dataset)
                    split_seed = 80_000 + repeat * 100 + dataset_index
                    train, test = outer_split(len(y), groups, split_seed)
                    jobs = []
                    for tau in TAUS:
                        for method_index, method in enumerate(METHODS, start=6):
                            future = executor.submit(
                                evaluate, method, x, y, train, test, groups, tau,
                                split_seed + round(100 * tau) + method_index,
                                stability_guard=True,
                            )
                            jobs.append((tau, method, future))
                    batch, predictions = [], {}
                    for tau, method, future in jobs:
                        result, prediction = future.result()
                        predictions[(tau, method)] = prediction
                        batch.append({
                            "dataset": dataset, "repeat": repeat,
                            "split_seed": split_seed, "n_train": len(train),
                            "n_test": len(test), "tau": tau, **result,
                        })
                    for method in METHODS:
                        matrix = np.column_stack([predictions[(tau, method)] for tau in TAUS])
                        rearranged = np.sort(matrix, axis=1)
                        differences = np.diff(matrix, axis=1)
                        crossing = float(np.mean(np.any(differences < 0, axis=1)))
                        maximum = float(np.maximum(-differences, 0).max())
                        for row in batch:
                            if row["method"] != method:
                                continue
                            tau_index = TAUS.index(float(row["tau"]))
                            tau = TAUS[tau_index]
                            score = metrics(y[test], rearranged[:, tau_index], tau)
                            coverage = float(np.mean(y[test] <= rearranged[:, tau_index]))
                            row["crossing_rate"] = crossing
                            row["maximum_crossing_violation"] = maximum
                            row["rearranged_risk"] = score["risk"]
                            row["rearranged_rmse"] = score["rmse"]
                            row["rearranged_mae"] = score["mae"]
                            row["rearranged_coverage_error"] = abs(coverage - tau)
                    rows.extend(batch); save(rows)
                    print(
                        f"corrected checkpoint {dataset} repeat={repeat + 1}; "
                        f"rows={len(rows)}/600", flush=True,
                    )
    finally:
        common.grid_for = saved_grid


if __name__ == "__main__":
    main()
