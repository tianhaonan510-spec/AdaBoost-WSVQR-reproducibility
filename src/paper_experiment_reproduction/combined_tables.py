"""Generate manuscript-style eight-model tables from matched 20 repeats."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "results/reference_type_ab/formal_20repeats_3fold.csv"
NEW = ROOT / "results/reference_type_ab/online_lpqr_formal_20repeats.csv"
BASE = ROOT / "results/reference_type_ab/baseline_formal_20repeats.csv"
SUMMARY = ROOT / "results/reference_type_ab/combined_eightmodel_20repeats_summary.csv"
TABLES = ROOT / "results/reference_type_ab/combined_eightmodel_20repeats_tables.tex"
METHODS = [
    "epsilon-SVQR", "Online-SVQR-incremental", "LPQR-local-linear",
    "SVQR", "SVWQR", "Ada-WSVQR", "TSVQR", "Ada-TSVQR",
]
LABELS = {
    "epsilon-SVQR": r"$\varepsilon$-SVQR",
    "SVQR": "SVQR",
    "SVWQR": "SVWQR",
    "Online-SVQR-incremental": "OnlineSVQR",
    "LPQR-local-linear": "LPQR",
    "Ada-WSVQR": "Ada-WSVQR",
    "TSVQR": "TSVQR",
    "Ada-TSVQR": "Ada-TSVQR",
}
METRICS = [
    ("response_risk", "Risk", 5),
    ("response_rmse", "RMSE", 4),
    ("response_mae", "MAE", 4),
    ("response_mape", "MAPE", 4),
]


def main() -> None:
    data = pd.concat(
        [pd.read_csv(CORE), pd.read_csv(NEW), pd.read_csv(BASE)],
        ignore_index=True,
    )
    keys = ["dataset", "tau", "method"]
    columns = [name for name, _, _ in METRICS]
    summary = data.groupby(keys, as_index=False)[columns].agg(["mean", "std"])
    summary.columns = [
        "_".join(part for part in column if part) for column in summary.columns
    ]
    summary = summary.reset_index()
    summary.to_csv(SUMMARY, index=False)

    lines = []
    for dataset in ("A1", "A2", "A3", "B1", "B2", "B3"):
        subset = data[data["dataset"].eq(dataset)]
        means = subset.groupby(["tau", "method"])[columns].mean()
        lines.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{20-repeat results on {dataset}}}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llrrrrrrrr}",
            r"\toprule",
            "Quantile & Indices & " + " & ".join(LABELS[m] for m in METHODS) + r" \\",
            r"\midrule",
        ])
        for tau in sorted(subset["tau"].unique()):
            for metric_index, (metric, label, digits) in enumerate(METRICS):
                values = [float(means.loc[(tau, method), metric]) for method in METHODS]
                minimum = min(values)
                formatted = []
                for value in values:
                    text = f"{value:.{digits}f}"
                    formatted.append(
                        rf"\textbf{{{text}}}" if abs(value - minimum) < 1e-12 else text
                    )
                tau_text = rf"$\tau={tau:.2f}$" if metric_index == 0 else ""
                lines.append(
                    f"{tau_text} & {label} & " + " & ".join(formatted) + r" \\"
                )
            if tau != sorted(subset["tau"].unique())[-1]:
                lines.append(r"\midrule")
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
            "",
        ])
    TABLES.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {SUMMARY}")
    print(f"wrote {TABLES}")


if __name__ == "__main__":
    main()
