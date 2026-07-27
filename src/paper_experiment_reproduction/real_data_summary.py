"""Audit and summarize the completed 20-repeat real-data experiment."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from .real_data_common import METHODS, ROOT


SOURCE = ROOT / "results/real_data/formal_20repeats_checkpoint.csv"
FORMAL = ROOT / "results/real_data/formal_20repeats.csv"
SUMMARY = ROOT / "results/real_data/formal_20repeats_summary.csv"
TABLES = ROOT / "results/real_data/formal_20repeats_tables.tex"
METRICS = (
    ("risk", "Risk"), ("coverage", r"$p_\tau$"),
    ("coverage_error", r"$E_\tau$"),
)
LABELS = {
    "epsilon-SVQR": r"$\varepsilon$-SVQR",
    "Online-SVQR-incremental": "Online-SVQR",
    "LPQR-local-linear": "LPQR",
    "SVQR": "SVQR", "SVWQR": "SVWQR", "Ada-WSVQR": "Ada-WSVQR",
    "TSVQR": "TSVQR", "Ada-TSVQR": "Ada-TSVQR",
}


def fmt(value: float) -> str:
    if abs(value) < 0.1:
        return f"{value:.5f}"
    return f"{value:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--formal", type=Path, default=FORMAL)
    parser.add_argument("--summary", type=Path, default=SUMMARY)
    parser.add_argument("--tables", type=Path, default=TABLES)
    args = parser.parse_args()
    frame = pd.read_csv(args.source)
    keys = ["dataset", "repeat", "tau", "method"]
    expected = 3 * 20 * 5 * 8
    if len(frame) != expected or frame.duplicated(keys).any():
        raise RuntimeError("formal result has missing or duplicate keys")
    counts = frame.groupby(["dataset", "tau", "method"]).size()
    if not (counts == 20).all():
        raise RuntimeError("not every dataset/tau/method cell has 20 repeats")
    audit_columns = [
        "repeat", "split_seed", "n_train", "n_test", "tau",
        "validation_risk", "seconds_with_selection", "risk", "rmse", "mae",
        "coverage", "coverage_error", "crossing_rate",
        "maximum_crossing_violation",
    ]
    if not np.isfinite(frame[audit_columns]).all().all():
        raise RuntimeError("formal result contains non-finite numeric values")
    if not np.allclose(frame["coverage_error"], np.abs(frame["coverage"] - frame["tau"])):
        raise RuntimeError("coverage_error does not equal abs(coverage - tau)")
    if args.source.resolve() != args.formal.resolve():
        shutil.copyfile(args.source, args.formal)

    value_columns = [name for name, _ in METRICS] + ["validation_risk", "seconds_with_selection"]
    summary = frame.groupby(["dataset", "tau", "method"])[value_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(args.summary, index=False)

    lines = []
    sd_lines = []
    for dataset in ("bone", "motorcycle", "engel"):
        title = {"bone": "Bone Density", "motorcycle": "Motorcycle", "engel": "Engel"}[dataset]
        subset = summary.reset_index()
        subset = subset[subset.dataset == dataset]
        lines.extend([
            "\\begin{table}[htbp]", "\\centering", "\\small",
            f"\\caption{{Results on {title} (means over 20 matched repetitions)}}",
            f"\\label{{tab:real-{dataset}-20}}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{l" + "r" * len(METHODS) + "}",
            "\\toprule",
            "Index & " + " & ".join(LABELS[method] for method in METHODS) + " \\\\",
            "\\midrule",
        ])
        for tau in sorted(subset.tau.unique()):
            lines.append(f"\\multicolumn{{{len(METHODS)+1}}}{{c}}{{${{\\tau}}={tau:.2f}$}} \\\\")
            block = subset[subset.tau == tau].set_index("method")
            for metric, label in METRICS:
                values = [float(block.loc[method, f"{metric}_mean"]) for method in METHODS]
                best = min(values)
                cells = [
                    f"\\textbf{{{fmt(value)}}}"
                    if metric != "coverage" and np.isclose(value, best)
                    else fmt(value)
                    for value in values
                ]
                lines.append(label + " & " + " & ".join(cells) + " \\\\")
            lines.append("\\midrule")
        lines[-1] = "\\bottomrule"
        lines.extend(["\\end{tabular}%", "}", "\\end{table}", ""])
        sd_lines.extend([
            "\\begin{table}[htbp]", "\\centering", "\\small",
            f"\\caption{{Standard deviations on {title} over 20 matched repetitions}}",
            f"\\label{{tab:real-{dataset}-20-sd}}",
            "\\resizebox{\\textwidth}{!}{%",
            "\\begin{tabular}{l" + "r" * len(METHODS) + "}",
            "\\toprule", "Index & " + " & ".join(LABELS[method] for method in METHODS) + r" \\", "\\midrule",
        ])
        for tau in sorted(subset.tau.unique()):
            sd_lines.append(f"\\multicolumn{{{len(METHODS)+1}}}{{c}}{{${{\\tau}}={tau:.2f}$}} " + r"\\")
            block = subset[subset.tau == tau].set_index("method")
            for metric, label in METRICS:
                values = [float(block.loc[method, f"{metric}_std"]) for method in METHODS]
                sd_lines.append(label + " & " + " & ".join(fmt(value) for value in values) + r" \\")
            sd_lines.append("\\midrule")
        sd_lines[-1] = "\\bottomrule"
        sd_lines.extend(["\\end{tabular}%", "}", "\\end{table}", ""])
    args.tables.write_text("\n".join(lines), encoding="utf-8")
    sd_tables = args.tables.with_name(args.tables.stem + "_sd" + args.tables.suffix)
    sd_tables.write_text("\n".join(sd_lines), encoding="utf-8")
    print(f"audited {len(frame)} rows; wrote summary, mean tables, and {sd_tables}")


if __name__ == "__main__":
    main()
