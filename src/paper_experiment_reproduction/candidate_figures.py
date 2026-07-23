"""Generate candidate figures for visual review before manuscript inclusion."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .core import fit_svqr
from .data import reference_simulation
from .real_data_common import fit_predict, load_data, standardize


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "candidate_figures"
SYNTHETIC = ROOT / "results/reference_type_ab/formal_corrected_eightmodel_20repeats.csv"
REAL = ROOT / "results/real_data/formal_corrected_20repeats.csv"
TAUS = (0.10, 0.25, 0.50, 0.75, 0.90)
METHODS = (
    "epsilon-SVQR", "Online-SVQR-incremental", "LPQR-local-linear", "SVQR",
    "SVWQR", "Ada-WSVQR", "TSVQR", "Ada-TSVQR",
)
LABELS = {
    "epsilon-SVQR": r"$\varepsilon$-SVQR",
    "Online-SVQR-incremental": "Online-SVQR",
    "LPQR-local-linear": "LPQR",
    "SVQR": "SVQR", "SVWQR": "SVWQR", "Ada-WSVQR": "Ada-WSVQR",
    "TSVQR": "TSVQR", "Ada-TSVQR": "Ada-TSVQR",
}
COLORS = ["#0072B2", "#D55E00", "#E69F00", "#CC79A7", "#009E73"]


mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "axes.titlesize": 11.5,
    "axes.labelsize": 11, "xtick.labelsize": 8.5, "ytick.labelsize": 9,
    "legend.fontsize": 9, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def boxplot_panel(frame: pd.DataFrame, dataset: str, metric: str, real: bool) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.0), constrained_layout=True)
    for ax, tau in zip(axes.flat, TAUS):
        block = frame[(frame["dataset"] == dataset) & np.isclose(frame["tau"], tau)]
        values = [block.loc[block["method"] == method, metric].to_numpy() for method in METHODS]
        bp = ax.boxplot(values, patch_artist=True, widths=0.62, showfliers=True)
        for box in bp["boxes"]:
            box.set(facecolor="#9ecae1", edgecolor="#2b6f92", linewidth=0.9)
        for median in bp["medians"]:
            median.set(color="#b2182b", linewidth=1.5)
        ax.set_xticks(range(1, len(METHODS) + 1), [LABELS[m] for m in METHODS], rotation=38, ha="right")
        ax.set_title(rf"$\tau={tau:.2f}$")
        ax.set_ylabel("Risk" if real else r"$\mathrm{Risk}_Q$")
        ax.grid(axis="y", alpha=0.3)
    axes[1, 2].axis("off")
    kind = "real data" if real else "simulation"
    fig.suptitle(f"{dataset}: 20-repeat {kind} distribution", fontsize=14, fontweight="bold")
    save(fig, f"boxplot_{dataset.lower()}_{metric}")


def generate_boxplots() -> None:
    synthetic = pd.read_csv(SYNTHETIC)
    real = pd.read_csv(REAL)
    for dataset in ("A1", "A2", "A3", "B1", "B2", "B3"):
        boxplot_panel(synthetic, dataset, "truth_risk", real=False)
    for dataset in ("bone", "motorcycle", "engel"):
        boxplot_panel(real, dataset, "risk", real=True)


def composite_boxplot(
    frame: pd.DataFrame,
    datasets: tuple[str, ...],
    metric: str,
    stem: str,
    title: str,
    ylabel: str,
) -> None:
    selected_taus = (0.10, 0.50, 0.90)
    fig, axes = plt.subplots(len(datasets), 3, figsize=(13.2, 10.0), constrained_layout=True)
    for row, dataset in enumerate(datasets):
        for col, tau in enumerate(selected_taus):
            ax = axes[row, col]
            block = frame[(frame["dataset"] == dataset) & np.isclose(frame["tau"], tau)]
            values = [block.loc[block["method"] == method, metric].to_numpy() for method in METHODS]
            bp = ax.boxplot(values, patch_artist=True, widths=0.62, showfliers=True)
            for index, box in enumerate(bp["boxes"]):
                box.set(facecolor=mpl.colormaps["tab20"](index * 2), alpha=0.72,
                        edgecolor="#333333", linewidth=0.8)
            for median in bp["medians"]:
                median.set(color="#a50f15", linewidth=1.5)
            if row == len(datasets) - 1:
                ax.set_xticks(range(1, len(METHODS) + 1), [LABELS[m] for m in METHODS],
                              rotation=38, ha="right")
            else:
                ax.set_xticks(range(1, len(METHODS) + 1), [])
            if row == 0:
                ax.set_title(rf"$\tau={tau:.2f}$", fontsize=13)
            if col == 0:
                ax.set_ylabel(f"{dataset}\n{ylabel}", fontsize=11.5)
            else:
                ax.set_ylabel(ylabel)
            ax.grid(axis="y", alpha=0.28)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    save(fig, stem)


def generate_composite_boxplots() -> None:
    synthetic = pd.read_csv(SYNTHETIC)
    real = pd.read_csv(REAL)
    composite_boxplot(
        synthetic, ("A1", "A2", "A3"), "truth_risk", "boxplot_composite_type_a",
        r"Type A simulations: 20-repeat $\mathrm{Risk}_Q$ distributions", r"$\mathrm{Risk}_Q$",
    )
    composite_boxplot(
        synthetic, ("B1", "B2", "B3"), "truth_risk", "boxplot_composite_type_b",
        r"Type B simulations: 20-repeat $\mathrm{Risk}_Q$ distributions", r"$\mathrm{Risk}_Q$",
    )
    composite_boxplot(
        real, ("bone", "motorcycle", "engel"), "risk", "boxplot_composite_real",
        "Real data: 20-repeat Risk distributions", "Risk",
    )


def modal_params(frame: pd.DataFrame, dataset: str, tau: float, method: str) -> tuple:
    values = frame[
        (frame["dataset"] == dataset)
        & np.isclose(frame["tau"], tau)
        & (frame["method"] == method)
    ]["selected_parameters"]
    parsed = [tuple(json.loads(value)) for value in values]
    return Counter(parsed).most_common(1)[0][0]


def fit_real_curves(dataset: str, frame: pd.DataFrame):
    x, y, _ = load_data(dataset)
    if dataset == "bone":
        ages = np.linspace(x[:, 0].min(), x[:, 0].max(), 260)
        grids = [("Female", np.column_stack([ages, np.zeros_like(ages)])),
                 ("Male", np.column_stack([ages, np.ones_like(ages)]))]
        x_axis = ages
    else:
        upper = np.quantile(x[:, 0], 0.99) if dataset == "engel" else x[:, 0].max()
        x_axis = np.linspace(x[:, 0].min(), upper, 300)
        grids = [("", x_axis[:, None])]
    curves = {}
    for method in ("SVWQR", "Ada-WSVQR", "TSVQR", "Ada-TSVQR"):
        for tau in (0.10, 0.50, 0.90):
            params = modal_params(frame, dataset, tau, method)
            for group, grid in grids:
                xtr, ytr, xnew, my, sy = standardize(x, y, grid)
                curves[(method, tau, group)] = fit_predict(method, xtr, ytr, xnew, tau, params) * sy + my
    return x, y, x_axis, grids, curves


def generate_real_fit_figures() -> None:
    frame = pd.read_csv(REAL)
    for dataset in ("motorcycle", "bone", "engel"):
        x, y, x_axis, grids, curves = fit_real_curves(dataset, frame)
        rows = len(grids)
        fig, axes = plt.subplots(rows, 2, figsize=(11.7, 4.4 * rows), squeeze=False, constrained_layout=True)
        for row, (group, _) in enumerate(grids):
            for col, (base, ada) in enumerate((("SVWQR", "Ada-WSVQR"), ("TSVQR", "Ada-TSVQR"))):
                ax = axes[row, col]
                if dataset == "bone":
                    gender = 1.0 if group == "Male" else 0.0
                    mask = x[:, 1] == gender
                    ax.scatter(x[mask, 0], y[mask], s=13, color="#777777", alpha=0.48, label="Observations")
                else:
                    ax.scatter(x[:, 0], y, s=13, color="#777777", alpha=0.48, label="Observations")
                for color, tau in zip((COLORS[0], COLORS[2], COLORS[4]), (0.10, 0.50, 0.90)):
                    ax.plot(x_axis, curves[(base, tau, group)], color=color, linestyle="--", linewidth=1.8,
                            label=rf"{base}, $\tau={tau:.1f}$")
                    ax.plot(x_axis, curves[(ada, tau, group)], color=color, linestyle="-", linewidth=2.2,
                            label=rf"{ada}, $\tau={tau:.1f}$")
                suffix = f" ({group})" if group else ""
                ax.set_title(f"{base} versus {ada}{suffix}")
                ax.set_xlabel("age" if dataset == "bone" else ("time" if dataset == "motorcycle" else "income"))
                ax.set_ylabel("spnbmd" if dataset == "bone" else ("accel" if dataset == "motorcycle" else "foodexp"))
                ax.grid(alpha=0.25)
                ax.legend(ncol=2, fontsize=7.4, frameon=True)
                ax.set_xlim(x_axis.min(), x_axis.max())
                if dataset == "engel":
                    ax.text(0.99, 0.02, "Display limited to the 99th percentile of income;\nall observations used for fitting",
                            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5,
                            color="#444444", bbox={"facecolor": "white", "alpha": 0.72, "edgecolor": "none"})
        fig.suptitle(f"{dataset.title()}: fitted conditional quantile curves", fontsize=14, fontweight="bold")
        save(fig, f"real_fit_{dataset}")


def generate_weight_evolution() -> None:
    dataset, seed, tau = "A1", 10000, 0.90
    results = pd.read_csv(SYNTHETIC)
    row = results[(results["dataset"] == dataset) & (results["seed"] == seed)
                  & np.isclose(results["tau"], tau) & (results["method"] == "Ada-WSVQR")].iloc[0]
    c, variance = float(row["selected_c"]), float(row["selected_variance"])
    x, y, _, _, truth = reference_simulation(dataset, 400, 400, seed=seed)
    weights = np.full(len(y), 1.0 / len(y))
    history, errors, ratios = [], [], []
    for _ in range(5):
        history.append(weights.copy())
        model = fit_svqr(x, y, tau, c, variance, weights, weight_scale="probability")
        residual = y - model.predict(x)
        loss = np.maximum(tau * residual, (tau - 1) * residual)
        scale = max(float(np.quantile(loss, 0.90)), 1e-12)
        normalized = np.minimum(loss / scale, 1.0)
        risk = float(weights @ normalized)
        if risk >= 0.5:
            break
        beta = max(risk, 1e-12) / (1 - max(risk, 1e-12))
        new = np.maximum(weights * beta ** (1 - normalized), 1e-12)
        new /= new.sum()
        errors.append(normalized)
        ratios.append(new / weights)
        weights = new
    history.append(weights.copy())
    order = np.argsort(x[:, 0])

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.1), constrained_layout=True)
    ax = axes[0]
    size = 12 + 1800 * weights
    points = ax.scatter(x[:, 0], y, c=weights, s=size, cmap="viridis", alpha=0.75)
    grid = np.linspace(x[:, 0].min(), x[:, 0].max(), 300)[:, None]
    ax.plot(grid[:, 0], truth(grid, tau), color="#b2182b", linewidth=2.2, label=rf"True $Q_{{{tau:.1f}}}(x)$")
    ax.set(title="Data and final sample weights", xlabel="$x$", ylabel="$y$")
    ax.legend()
    fig.colorbar(points, ax=ax, label="Final probability weight")

    ax = axes[1]
    matrix = np.vstack(history)[:, order]
    image = ax.imshow(matrix, aspect="auto", cmap="magma", interpolation="nearest")
    ax.set(title="Weight distribution across rounds", xlabel="Samples ordered by $x$", ylabel="Weight state")
    ax.set_yticks(range(len(history)), [f"$q^{{({i+1})}}$" for i in range(len(history))])
    fig.colorbar(image, ax=ax, label="Probability weight")

    ax = axes[2]
    for i, (error, ratio) in enumerate(zip(errors, ratios), 1):
        ax.scatter(error, ratio, s=13, alpha=0.48, label=f"Round {i}")
    ax.axhline(1.0, color="#444444", linestyle="--", linewidth=1.1)
    ax.set(title="Loss-driven relative reweighting", xlabel=r"Normalized pinball error $e_i^{(t)}$",
           ylabel=r"Weight ratio $q_i^{(t+1)}/q_i^{(t)}$")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.suptitle(rf"Ada-WSVQR weight evolution: {dataset}, $\tau={tau:.2f}$, seed={seed}",
                 fontsize=14, fontweight="bold")
    save(fig, "ada_weight_evolution_A1_tau090")


def weight_history(dataset: str, seed: int, tau: float, results: pd.DataFrame):
    row = results[(results["dataset"] == dataset) & (results["seed"] == seed)
                  & np.isclose(results["tau"], tau) & (results["method"] == "Ada-WSVQR")].iloc[0]
    c, variance = float(row["selected_c"]), float(row["selected_variance"])
    x, y, _, _, _ = reference_simulation(dataset, 400, 400, seed=seed)
    weights = np.full(len(y), 1.0 / len(y))
    history, errors, ratios = [], [], []
    for _ in range(5):
        history.append(weights.copy())
        model = fit_svqr(x, y, tau, c, variance, weights, weight_scale="probability")
        residual = y - model.predict(x)
        loss = np.maximum(tau * residual, (tau - 1) * residual)
        scale = max(float(np.quantile(loss, 0.90)), 1e-12)
        normalized = np.minimum(loss / scale, 1.0)
        risk = float(weights @ normalized)
        if risk >= 0.5:
            break
        beta = max(risk, 1e-12) / (1 - max(risk, 1e-12))
        new = np.maximum(weights * beta ** (1 - normalized), 1e-12)
        new /= new.sum()
        errors.append(normalized)
        ratios.append(new / weights)
        weights = new
    history.append(weights.copy())
    return x[:, 0], history, errors, ratios


def generate_multi_tau_weight_evolution() -> None:
    dataset, seed = "A1", 10000
    results = pd.read_csv(SYNTHETIC)
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2), constrained_layout=True)
    for col, tau in enumerate((0.10, 0.50, 0.90)):
        x, history, errors, ratios = weight_history(dataset, seed, tau, results)
        order = np.argsort(x)
        ax = axes[0, col]
        matrix = np.vstack(history)[:, order]
        image = ax.imshow(matrix, aspect="auto", cmap="magma", interpolation="nearest")
        ax.set_title(rf"$\tau={tau:.2f}$", fontsize=13)
        ax.set_xlabel("Samples ordered by $x$")
        if col == 0:
            ax.set_ylabel("Weight state")
        ax.set_yticks(range(len(history)), [f"$q^{{({i+1})}}$" for i in range(len(history))])
        fig.colorbar(image, ax=ax, fraction=0.045, pad=0.02, label="Probability weight")

        ax = axes[1, col]
        for round_index, (error, ratio) in enumerate(zip(errors, ratios), 1):
            ax.scatter(error, ratio, s=10, alpha=0.38, label=f"Round {round_index}")
        ax.axhline(1.0, color="#444444", linestyle="--", linewidth=1.0)
        ax.set_xlabel(r"Normalized pinball error $e_i^{(t)}$")
        if col == 0:
            ax.set_ylabel(r"$q_i^{(t+1)}/q_i^{(t)}$")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.4, ncol=2)
    fig.suptitle(f"Ada-WSVQR quantile-dependent weight evolution: {dataset}, seed={seed}",
                 fontsize=15, fontweight="bold")
    save(fig, "ada_weight_evolution_A1_multi_tau")


def main() -> None:
    generate_boxplots()
    generate_composite_boxplots()
    generate_weight_evolution()
    generate_multi_tau_weight_evolution()
    generate_real_fit_figures()
    print(f"Candidate figures written to {OUT}")


if __name__ == "__main__":
    main()
