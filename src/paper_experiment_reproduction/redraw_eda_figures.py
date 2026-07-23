"""Redraw the three manuscript EDA panels from the verified raw CSV files."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "实验复现" / "data" / "raw"
OUT = ROOT / "论文修订副本"
TAUS = np.array([0.10, 0.25, 0.50, 0.75, 0.90])
COLORS = ["#0072B2", "#D55E00", "#E69F00", "#CC79A7", "#009E73"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1))]


mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 12,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.fontsize": 10,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def bin_quantiles(x: np.ndarray, y: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Match the original equal-width MATLAB binning and quantile calculation."""
    edges = np.linspace(x.min(), x.max(), bins + 1)
    centers = np.empty(bins)
    quantiles = np.full((bins, len(TAUS)), np.nan)
    for b in range(bins):
        mask = (x >= edges[b]) & (x < edges[b + 1])
        if b == bins - 1:
            mask |= x == edges[-1]
        centers[b] = x[mask].mean() if mask.any() else edges[b : b + 2].mean()
        if mask.any():
            quantiles[b] = np.quantile(y[mask], TAUS)
    return centers, quantiles


def draw_panel(
    csv_name: str,
    x_name: str,
    y_name: str,
    short_y: str,
    display_y: str,
    data_title: str,
    output_stem: str,
) -> None:
    data = pd.read_csv(DATA / csv_name)[[x_name, y_name]].dropna().sort_values(x_name)
    x = data[x_name].to_numpy(float)
    y = data[y_name].to_numpy(float)
    n = len(data)
    window = max(5, round(0.08 * n))
    rolling_sd = pd.Series(y).rolling(window, center=True, min_periods=2).std().to_numpy()
    bins = max(10, min(20, round(n / 4)))
    centers, quantiles = bin_quantiles(x, y, bins)

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.4), constrained_layout=True)
    fig.suptitle(f"{data_title}: exploratory data analysis", fontsize=15, fontweight="semibold")

    ax = axes[0, 0]
    ax.scatter(x, y, s=23, marker="x", linewidths=1.1, color=COLORS[0])
    ax.set(title=f"{display_y} versus {x_name}", xlabel=x_name, ylabel=short_y)

    ax = axes[0, 1]
    ax.plot(x, rolling_sd, color=COLORS[0], linewidth=2.0)
    ax.set(
        title=f"Rolling standard deviation (window = {window})",
        xlabel=x_name,
        ylabel=f"SD of {short_y}",
    )

    ax = axes[1, 0]
    ax.hist(y, bins=max(10, round(np.sqrt(n))), color="#56B4E9", edgecolor="#333333", linewidth=0.7)
    ax.set(title=f"Distribution of {display_y.lower()}", xlabel=short_y, ylabel="Frequency")

    ax = axes[1, 1]
    for j, tau in enumerate(TAUS):
        valid = np.isfinite(quantiles[:, j])
        ax.plot(
            centers[valid],
            quantiles[valid, j],
            color=COLORS[j],
            linestyle=LINESTYLES[j],
            linewidth=2.1,
            label=rf"$\tau={tau:.2f}$",
        )
    finite_centers = centers[np.isfinite(quantiles).any(axis=1)]
    if len(finite_centers) > 1:
        pad = 0.02 * (finite_centers.max() - finite_centers.min())
        ax.set_xlim(finite_centers.min() - pad, finite_centers.max() + pad)
    ax.set(
        title="Bin-wise conditional quantiles",
        xlabel=f"{x_name} (bin center)",
        ylabel=f"Quantile of {short_y}",
    )
    ax.legend(loc="best", frameon=True, handlelength=3.0)

    for ax in axes.flat:
        ax.grid(True, color="#B0B0B0", alpha=0.35, linewidth=0.7)
        ax.tick_params(direction="out", length=3.5, width=0.8)

    for suffix, kwargs in (("pdf", {}), ("png", {"dpi": 600})):
        fig.savefig(OUT / f"{output_stem}.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def main() -> None:
    draw_panel(
        "bone_official.csv", "age", "spnbmd", "spnbmd", "Spinal BMD", "Bone Density", "bone_eda_panel",
    )
    draw_panel(
        "mcycle_official.csv", "time", "accel", "accel", "Acceleration", "Motorcycle", "motorcycle_eda_panel",
    )
    draw_panel(
        "engel_official.csv", "income", "foodexp", "foodexp", "Food expenditure", "Engel", "engel_eda_panel",
    )


if __name__ == "__main__":
    main()
