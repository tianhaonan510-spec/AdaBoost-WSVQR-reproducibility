"""Generate the manuscript simulation tables from the public final results."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DETAIL = ROOT / "results/synthetic/detail_20repeats.csv"
SUMMARY = ROOT / "results/synthetic/summary_20repeats.csv"
TABLES = ROOT / "results/synthetic/mean_tables.tex"
METHODS = [
    "epsilon-SVQR", "Online-SVQR-incremental", "LPQR-local-linear",
    "SVQR", "SVWQR", "Ada-WSVQR", "TSVQR", "Ada-TSVQR",
]
LABELS = {
    "epsilon-SVQR": r"$\varepsilon$-SVQR",
    "SVQR": "SVQR",
    "SVWQR": "WSVQR",
    "Online-SVQR-incremental": "Online-SVQR",
    "LPQR-local-linear": "LPQR",
    "Ada-WSVQR": "Ada-WSVQR",
    "TSVQR": "TSVQR",
    "Ada-TSVQR": "Ada-TSVQR",
}
METRICS = [
    ("response_risk", "Risk", 5),
    ("truth_rmse", r"$\mathrm{RMSE}_Q$", 5),
]
SUMMARY_COLUMNS = ["response_risk", "truth_risk", "truth_rmse"]


def main() -> None:
    data = pd.read_csv(DETAIL)
    keys = ["dataset", "tau", "method"]
    columns = [name for name, _, _ in METRICS]
    summary = data.groupby(keys, as_index=False)[SUMMARY_COLUMNS].agg(["mean", "std"])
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
            r"\color{red}",
            rf"\caption{{Results on Simulation {dataset} (means over 20 Monte Carlo replications)}}",
            r"\resizebox{\textwidth}{!}{%",
            r"\begin{tabular}{llrrrrrrrr}",
            r"\toprule",
            "Quantile & Metric & " + " & ".join(LABELS[m] for m in METHODS) + r" \\",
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
