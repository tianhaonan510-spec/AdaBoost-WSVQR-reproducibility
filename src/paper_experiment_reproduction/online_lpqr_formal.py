"""Resumable 20-repeat experiment for incremental Online-SVQR and LPQR."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

import pandas as pd

from .core import TAUS
from .data import reference_simulation
from .online_lpqr_methods import (
    KINDS,
    ROOT,
    evaluate_lpqr,
    evaluate_online,
)


DEFAULT_OUTPUT = (
    ROOT / "results/reference_type_ab/online_lpqr_formal_20repeats.csv"
)


def existing_repetitions(path: Path) -> set[int]:
    if not path.exists():
        return set()
    data = pd.read_csv(path, usecols=["repetition"])
    return set(data["repetition"].astype(int))


def run_repetition(repetition: int, workers: int) -> list[dict]:
    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for kind_index, kind in enumerate(KINDS):
            jobs = []
            seed = repetition * 10_000 + kind_index
            xtr, ytr, xte, yte, true_quantile = reference_simulation(
                kind, 400, 400, seed
            )
            for tau in TAUS:
                truth = true_quantile(xte, tau)
                cv_seed = seed + round(100 * tau)
                for method, evaluator in (
                    ("Online-SVQR-incremental", evaluate_online),
                    ("LPQR-local-linear", evaluate_lpqr),
                ):
                    future = executor.submit(
                        evaluator, xtr, ytr, xte, yte, truth, tau, cv_seed
                    )
                    jobs.append((seed, kind, tau, method, future))
            for job_seed, job_kind, tau, method, future in jobs:
                result = future.result()
                if result["method"] != method:
                    raise RuntimeError("method label mismatch")
                rows.append(
                    {
                        "repetition": repetition,
                        "seed": job_seed,
                        "dataset": job_kind,
                        "tau": tau,
                        **result,
                    }
                )
            print(
                f"repetition {repetition}: finished {kind}", flush=True
            )
    return rows


def append_rows(path: Path, rows: list[dict]) -> None:
    fields = [
        "repetition", "seed", "dataset", "tau", "method",
        "selected_c", "selected_variance", "selected_epsilon_ratio",
        "selected_batch_size", "selected_bandwidth",
        "selected_bandwidth_ratio", "validation_risk",
        "seconds_with_selection", "response_risk", "response_rmse",
        "response_mae", "response_mape", "truth_risk", "truth_rmse",
        "truth_mae", "truth_mape",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-repeat", type=int, default=1)
    parser.add_argument("--end-repeat", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    completed = existing_repetitions(args.output)
    for repetition in range(args.start_repeat, args.end_repeat + 1):
        if repetition in completed:
            print(f"skip complete repetition {repetition}", flush=True)
            continue
        rows = run_repetition(repetition, args.workers)
        if len(rows) != 60:
            raise RuntimeError(f"repetition {repetition} has {len(rows)} rows")
        append_rows(args.output, rows)
        print(f"saved repetition {repetition}: 60 rows", flush=True)


if __name__ == "__main__":
    main()
