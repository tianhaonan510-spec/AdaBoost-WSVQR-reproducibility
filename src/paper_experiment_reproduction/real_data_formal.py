"""Twenty matched repetitions on three verified real data sets, with checkpoints."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from .core import TAUS
from .real_data_grids import stable_grid
from .real_data_common import METHODS, ROOT, evaluate, load_data, outer_split


DATASETS = ("bone", "motorcycle", "engel")
REPEATS = 20
TARGET = ROOT / "results/real_data/formal_20repeats_checkpoint.csv"


def save(rows: list[dict]) -> None:
    temporary = TARGET.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(TARGET)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--through-repeat", type=int, default=REPEATS,
        help="Stop after this human-numbered repeat (1--20).",
    )
    args = parser.parse_args()
    if not 1 <= args.through_repeat <= REPEATS:
        parser.error("--through-repeat must be between 1 and 20")
    import paper_experiment_reproduction.real_data_common as common

    rows = []
    if TARGET.exists():
        rows = pd.read_csv(TARGET).to_dict("records")
    completed = {(row["dataset"], int(row["repeat"])) for row in rows}
    saved_grid = common.grid_for
    common.grid_for = stable_grid
    try:
        with ThreadPoolExecutor(max_workers=8) as executor:
            for repeat in range(args.through_repeat):
                for dataset_index, dataset in enumerate(DATASETS):
                    if (dataset, repeat) in completed:
                        print(f"skip completed {dataset} repeat={repeat + 1}", flush=True)
                        continue
                    x, y, groups = load_data(dataset)
                    split_seed = 80_000 + repeat * 100 + dataset_index
                    train, test = outer_split(len(y), groups, split_seed)
                    jobs = []
                    for tau in TAUS:
                        for method_index, method in enumerate(METHODS):
                            selection_seed = split_seed + round(100 * tau) + method_index
                            future = executor.submit(
                                evaluate, method, x, y, train, test, groups, tau,
                                selection_seed, stability_guard=True,
                            )
                            jobs.append((tau, method, future))

                    batch = []
                    predictions = {}
                    for tau, method, future in jobs:
                        result, prediction = future.result()
                        predictions[(tau, method)] = prediction
                        batch.append({
                            "dataset": dataset, "repeat": repeat,
                            "split_seed": split_seed, "n_train": len(train),
                            "n_test": len(test), "tau": tau, **result,
                        })
                    for method in METHODS:
                        matrix = np.column_stack([
                            predictions[(tau, method)] for tau in TAUS
                        ])
                        differences = np.diff(matrix, axis=1)
                        crossing = float(np.mean(np.any(differences < 0, axis=1)))
                        maximum = float(np.maximum(-differences, 0).max())
                        for row in batch:
                            if row["method"] == method:
                                row["crossing_rate"] = crossing
                                row["maximum_crossing_violation"] = maximum
                    rows.extend(batch)
                    save(rows)
                    print(
                        f"checkpoint {dataset} repeat={repeat + 1}/{REPEATS}; "
                        f"rows={len(rows)}/2400", flush=True,
                    )
    finally:
        common.grid_for = saved_grid
    print(f"completed formal experiment: {TARGET}")


if __name__ == "__main__":
    main()
