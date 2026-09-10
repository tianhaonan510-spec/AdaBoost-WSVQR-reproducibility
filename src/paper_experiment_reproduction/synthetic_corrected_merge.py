"""Merge and tabulate the correct-scale eight-model synthetic experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .combined_tables import LABELS, METHODS, ROOT


# Names and definitions follow the two principal reference papers.  ``Risk``
# is the response-based empirical quantile risk used by Ye et al. (2024),
# whereas the subscript Q marks the true-conditional-quantile criteria in
# Xu et al. (2015), equations (26)--(27).
METRICS = (
    ("response_risk", "Risk", 5),
    ("truth_rmse", r"$\mathrm{RMSE}_Q$", 5),
)


def main() -> None:
    result_dir = ROOT / "results/reference_type_ab"
    old_core = pd.read_csv(result_dir / "formal_20repeats_3fold.csv")
    twin = pd.read_csv(result_dir / "twin_corrected_scale_20repeats_checkpoint.csv")
    twin = twin.rename(columns={"selected_effective_c": "selected_c"})
    online = pd.read_csv(result_dir / "online_lpqr_formal_20repeats.csv")
    baseline = pd.read_csv(result_dir / "baseline_formal_20repeats.csv")
    core = old_core[old_core.method.isin({"SVQR", "Ada-WSVQR"})]
    data = pd.concat([core, online, baseline, twin], ignore_index=True, sort=False)
    keys = ["repetition", "dataset", "tau", "method"]
    if len(data) != 4800 or data.duplicated(keys).any():
        raise RuntimeError("corrected synthetic merge has missing or duplicate keys")
    if not (data.groupby(["dataset", "tau", "method"]).size() == 20).all():
        raise RuntimeError("not every corrected synthetic cell has 20 repeats")
    metric_columns = [name for name, _, _ in METRICS]
    if not np.isfinite(data[metric_columns]).all().all():
        raise RuntimeError("corrected synthetic merge has non-finite metrics")
    data.to_csv(result_dir / "formal_corrected_eightmodel_20repeats.csv", index=False)

    summary_columns = ["response_risk", "truth_risk", "truth_rmse"]
    summary = data.groupby(["dataset", "tau", "method"])[summary_columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary.reset_index().to_csv(
        result_dir / "formal_corrected_eightmodel_20repeats_summary.csv", index=False
    )

    mean_lines = []
    sd_lines = []
    for dataset in ("A1", "A2", "A3", "B1", "B2", "B3"):
        subset = data[data.dataset.eq(dataset)]
        grouped = subset.groupby(["tau", "method"])[metric_columns]
        means, sds = grouped.mean(), grouped.std()
        mean_lines.extend([
            r"\begin{table}[htbp]", r"\centering", r"\color{red}",
            rf"\caption{{Results on Simulation {dataset} (means over 20 Monte Carlo replications)}}",
            r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llrrrrrrrr}",
            r"\toprule",
            "Quantile & Metric & " + " & ".join(LABELS[m] for m in METHODS) + r" \\",
            r"\midrule",
        ])
        taus = sorted(subset.tau.unique())
        for tau in taus:
            for metric_index, (metric, label, digits) in enumerate(METRICS):
                values = [float(means.loc[(tau, method), metric]) for method in METHODS]
                minimum = min(values)
                cells = []
                for value in values:
                    text = f"{value:.{digits}f}"
                    cells.append(
                        rf"\textbf{{{text}}}" if abs(value - minimum) < 1e-12 else text
                    )
                tau_text = rf"$\tau={tau:.2f}$" if metric_index == 0 else ""
                mean_lines.append(f"{tau_text} & {label} & " + " & ".join(cells) + r" \\")
            if tau != taus[-1]:
                mean_lines.append(r"\midrule")
        mean_lines.extend([r"\bottomrule", r"\end{tabular}%", "}",
                           r"\end{table}", ""])

        sd_lines.extend([
            r"\begin{table}[htbp]", r"\centering", r"\color{red}",
            rf"\caption{{Standard deviations on Simulation {dataset} over 20 Monte Carlo replications}}",
            r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{llrrrrrrrr}",
            r"\toprule",
            "Quantile & Metric & " + " & ".join(LABELS[m] for m in METHODS) + r" \\",
            r"\midrule",
        ])
        for tau in taus:
            for metric_index, (metric, label, digits) in enumerate(METRICS):
                values = [float(sds.loc[(tau, method), metric]) for method in METHODS]
                tau_text = rf"$\tau={tau:.2f}$" if metric_index == 0 else ""
                sd_lines.append(
                    f"{tau_text} & {label} & "
                    + " & ".join(f"{value:.{digits}f}" for value in values) + r" \\"
                )
            if tau != taus[-1]:
                sd_lines.append(r"\midrule")
        sd_lines.extend([r"\bottomrule", r"\end{tabular}%", "}",
                         r"\end{table}", ""])
    (result_dir / "formal_corrected_eightmodel_20repeats_tables.tex").write_text(
        "\n".join(mean_lines), encoding="utf-8"
    )
    (result_dir / "formal_corrected_eightmodel_20repeats_sd_tables.tex").write_text(
        "\n".join(sd_lines), encoding="utf-8"
    )
    print("wrote audited synthetic summary, six mean tables, and six SD tables")


if __name__ == "__main__":
    main()
