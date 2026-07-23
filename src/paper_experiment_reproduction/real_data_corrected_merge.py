"""Merge six unaffected models with correct-scale TSVQR formal results."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .real_data_common import ROOT


def main() -> None:
    results = ROOT / "results/real_data"
    original = pd.read_csv(results / "formal_20repeats.csv")
    corrected = pd.read_csv(results / "twin_corrected_scale_20repeats_checkpoint.csv")
    twins = {"TSVQR", "Ada-TSVQR"}
    combined = pd.concat(
        [original[~original.method.isin(twins)], corrected],
        ignore_index=True, sort=False,
    )
    keys = ["dataset", "repeat", "tau", "method"]
    if len(combined) != 2400 or combined.duplicated(keys).any():
        raise RuntimeError("corrected combined result has invalid keys")
    if not (combined.groupby(["dataset", "tau", "method"]).size() == 20).all():
        raise RuntimeError("corrected combined cells do not all have 20 repeats")
    required = ["risk", "rmse", "mae", "coverage_error", "crossing_rate"]
    if not np.isfinite(combined[required]).all().all():
        raise RuntimeError("corrected combined result has non-finite metrics")
    target = results / "formal_corrected_20repeats.csv"
    combined.to_csv(target, index=False)
    print(f"wrote {len(combined)} audited rows to {target}")


if __name__ == "__main__":
    main()
