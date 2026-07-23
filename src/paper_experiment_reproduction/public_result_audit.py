"""Self-contained audit of the public paper-ready data and result files."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
EXPECTED_METHODS = {
    "epsilon-SVQR",
    "Online-SVQR-incremental",
    "LPQR-local-linear",
    "SVQR",
    "SVWQR",
    "Ada-WSVQR",
    "TSVQR",
    "Ada-TSVQR",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)
    print(f"PASS: {message}")


def audit_summary(
    detail: pd.DataFrame,
    summary: pd.DataFrame,
    keys: list[str],
    mappings: dict[str, str],
) -> None:
    indexed = summary.set_index(keys)
    for detail_column, summary_column in mappings.items():
        calculated = detail.groupby(keys)[detail_column].mean().sort_index()
        archived = indexed[summary_column].sort_index()
        require(
            calculated.index.equals(archived.index)
            and np.allclose(calculated.to_numpy(), archived.to_numpy()),
            f"{summary_column} agrees with the detailed results",
        )


def audit_data_hashes() -> None:
    raw = ROOT / "data/raw"
    manifest = pd.read_csv(raw / "official_data_manifest.csv")
    for row in manifest.itertuples(index=False):
        path = raw / row.file
        require(path.exists(), f"{row.file} is present")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        require(digest == row.sha256, f"{row.file} matches its SHA-256 digest")


def main() -> None:
    synthetic = pd.read_csv(RESULTS / "synthetic/detail_20repeats.csv")
    synthetic_summary = pd.read_csv(RESULTS / "synthetic/summary_20repeats.csv")
    skeys = ["repetition", "dataset", "tau", "method"]
    require(len(synthetic) == 4800, "synthetic detail contains 4800 rows")
    require(not synthetic.duplicated(skeys).any(), "synthetic keys are unique")
    require(set(synthetic.method) == EXPECTED_METHODS, "synthetic results contain eight methods")
    require(
        (synthetic.groupby(["dataset", "tau", "method"]).size() == 20).all(),
        "every synthetic cell contains 20 repetitions",
    )
    require(
        np.isfinite(
            synthetic[
                ["response_risk", "truth_risk", "truth_rmse"]
            ].to_numpy()
        ).all(),
        "formal synthetic metrics are finite",
    )
    audit_summary(
        synthetic,
        synthetic_summary,
        ["dataset", "tau", "method"],
        {
            "response_risk": "response_risk_mean",
            "truth_risk": "truth_risk_mean",
            "truth_rmse": "truth_rmse_mean",
        },
    )

    real = pd.read_csv(RESULTS / "real_data/detail_20repeats.csv")
    real_summary = pd.read_csv(RESULTS / "real_data/summary_20repeats.csv")
    rkeys = ["repeat", "dataset", "tau", "method"]
    require(len(real) == 2400, "real-data detail contains 2400 rows")
    require(not real.duplicated(rkeys).any(), "real-data keys are unique")
    require(set(real.method) == EXPECTED_METHODS, "real-data results contain eight methods")
    require(
        (real.groupby(["dataset", "tau", "method"]).size() == 20).all(),
        "every real-data cell contains 20 repetitions",
    )
    require(
        np.isfinite(real[["risk", "coverage", "coverage_error"]].to_numpy()).all(),
        "formal real-data metrics are finite",
    )
    require(
        np.allclose(real.coverage_error, np.abs(real.coverage - real.tau)),
        "coverage_error equals abs(coverage - tau)",
    )
    audit_summary(
        real,
        real_summary,
        ["dataset", "tau", "method"],
        {
            "risk": "risk_mean",
            "coverage": "coverage_mean",
            "coverage_error": "coverage_error_mean",
        },
    )

    audit_data_hashes()
    print("Public result audit: PASS")


if __name__ == "__main__":
    main()
