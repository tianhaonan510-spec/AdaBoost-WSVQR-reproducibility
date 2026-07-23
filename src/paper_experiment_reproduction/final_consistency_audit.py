"""Final provenance and numerical consistency audit for paper-ready results."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .combined_tables import METHODS
from .formal_experiments import KINDS
from .real_data_common import ROOT


RESULTS = ROOT / "results"
REPORT = ROOT / "results/final_consistency_audit.json"
TWIN = {"TSVQR", "Ada-TSVQR"}
POWERS = {2.0 ** exponent for exponent in range(-8, 9)}


def require(condition: bool, message: str, checks: dict) -> None:
    checks[message] = bool(condition)
    if not condition:
        raise RuntimeError(message)


def frame_equal_on(left, right, keys, values) -> bool:
    merged = left[keys + values].merge(
        right[keys + values], on=keys, suffixes=("_left", "_right"),
        how="outer", indicator=True,
    )
    if not merged["_merge"].eq("both").all():
        return False
    return all(np.allclose(merged[f"{v}_left"], merged[f"{v}_right"]) for v in values)


def main() -> None:
    checks = {}
    synthetic = pd.read_csv(
        RESULTS / "reference_type_ab/formal_corrected_eightmodel_20repeats.csv"
    )
    skeys = ["repetition", "dataset", "tau", "method"]
    require(len(synthetic) == 4800, "synthetic has 4800 rows", checks)
    require(not synthetic.duplicated(skeys).any(), "synthetic keys are unique", checks)
    require(set(synthetic.method) == set(METHODS), "synthetic has exactly eight methods", checks)
    require(
        (synthetic.groupby(["dataset", "tau", "method"]).size() == 20).all(),
        "synthetic cells each have 20 repeats", checks,
    )
    kind_index = {kind: index for index, kind in enumerate(KINDS)}
    expected_seed = synthetic.repetition * 10_000 + synthetic.dataset.map(kind_index)
    require((synthetic.seed == expected_seed).all(), "synthetic seeds match protocol", checks)
    smetrics = ["response_risk", "response_rmse", "response_mae", "truth_risk", "truth_rmse"]
    require(np.isfinite(synthetic[smetrics]).all().all(), "synthetic main metrics are finite", checks)
    require("GPQR" not in set(synthetic.method), "synthetic excludes GPQR", checks)
    selected = synthetic[synthetic.method.isin(TWIN)].selected_c.dropna()
    require(set(selected).issubset(POWERS), "synthetic twin C uses literature powers", checks)

    old_core = pd.read_csv(RESULTS / "reference_type_ab/formal_20repeats_3fold.csv")
    online = pd.read_csv(RESULTS / "reference_type_ab/online_lpqr_formal_20repeats.csv")
    baseline = pd.read_csv(RESULTS / "reference_type_ab/baseline_formal_20repeats.csv")
    unaffected = pd.concat([
        old_core[old_core.method.isin({"SVQR", "Ada-WSVQR"})], online, baseline
    ], ignore_index=True, sort=False)
    require(
        frame_equal_on(synthetic[~synthetic.method.isin(TWIN)], unaffected, skeys, smetrics),
        "synthetic six unaffected methods are preserved", checks,
    )

    real = pd.read_csv(RESULTS / "real_data/formal_corrected_20repeats.csv")
    rkeys = ["repeat", "dataset", "tau", "method"]
    require(len(real) == 2400, "real data has 2400 rows", checks)
    require(not real.duplicated(rkeys).any(), "real-data keys are unique", checks)
    require(set(real.method) == set(METHODS), "real data has exactly eight methods", checks)
    require(
        (real.groupby(["dataset", "tau", "method"]).size() == 20).all(),
        "real-data cells each have 20 repeats", checks,
    )
    dataset_index = {"bone": 0, "motorcycle": 1, "engel": 2}
    expected_split = 80_000 + real.repeat * 100 + real.dataset.map(dataset_index)
    require((real.split_seed == expected_split).all(), "real-data split seeds match protocol", checks)
    rmetrics = ["risk", "rmse", "mae", "coverage_error", "crossing_rate"]
    require(np.isfinite(real[rmetrics]).all().all(), "real-data main metrics are finite", checks)
    require("GPQR" not in set(real.method), "real data excludes GPQR", checks)
    real_twin_c = real[real.method.isin(TWIN)].selected_parameters.map(
        lambda value: float(json.loads(value)[0])
    )
    require(set(real_twin_c).issubset(POWERS), "real twin effective C uses literature powers", checks)

    original_real = pd.read_csv(RESULTS / "real_data/formal_20repeats.csv")
    require(
        frame_equal_on(
            real[~real.method.isin(TWIN)],
            original_real[~original_real.method.isin(TWIN)], rkeys, rmetrics,
        ),
        "real six unaffected methods are preserved", checks,
    )

    manifest = pd.read_csv(ROOT / "data/raw/official_data_manifest.csv")
    hash_ok = []
    for _, row in manifest.iterrows():
        path = ROOT / "data/raw" / row.file
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hash_ok.append(path.exists() and digest == row.sha256)
    require(all(hash_ok), "official dataset hashes match manifest", checks)

    ssummary = pd.read_csv(
        RESULTS / "reference_type_ab/formal_corrected_eightmodel_20repeats_summary.csv"
    )
    recalculated_s = synthetic.groupby(["dataset", "tau", "method"]).response_risk.mean()
    saved_s = ssummary.set_index(["dataset", "tau", "method"]).response_risk_mean
    require(np.allclose(recalculated_s.sort_index(), saved_s.sort_index()), "synthetic summary matches detail", checks)
    rsummary = pd.read_csv(RESULTS / "real_data/formal_corrected_20repeats_summary.csv")
    recalculated_r = real.groupby(["dataset", "tau", "method"]).risk.mean()
    saved_r = rsummary.set_index(["dataset", "tau", "method"]).risk_mean
    require(np.allclose(recalculated_r.sort_index(), saved_r.sort_index()), "real summary matches detail", checks)

    report = {
        "status": "PASS", "checks": checks,
        "synthetic_rows": len(synthetic), "real_rows": len(real),
        "check_count": len(checks),
    }
    REPORT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
