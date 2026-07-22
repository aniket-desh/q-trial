"""Rebuild the Day 1/2 tables and figures from scored run caches."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from measures import MEASURE_CACHE_FILENAME
from score import AXES, granulated_tau, kendall_tau


DAY1 = ["n_params", "weight_norm", "distill_xgap", "causal_codec"]
DAY5 = ["frontier_distortion", "frontier_tier_2x128",
        "frontier_tier_4x256", "frontier_tier_8x512",
        "frontier_tier_12x768", "spectral_v3_matched_margin"]
LABEL = {
    "n_params": "Parameters",
    "weight_norm": "Weight norm",
    "distill_xgap": "Distillation",
    "causal_codec": "Causal codec",
    "semantic_interface_deficit": "Sparse interface",
    "semantic_reference_delta": "Reference A-B",
    "dense_interface_deficit": "Dense interface",
    "frontier_distortion": "Integrated frontier",
    "frontier_tier_2x128": "Student 2x128",
    "frontier_tier_4x256": "Student 4x256",
    "frontier_tier_8x512": "Student 8x512",
    "frontier_tier_12x768": "Student 12x768",
    "spectral_v3_matched_margin": "Epiplexity margin",
}


def load_runs(root):
    runs = []
    for result_path in sorted(Path(root).glob("*/result.json")):
        result = json.loads(result_path.read_text())
        if not result.get("reached_target"):
            continue
        cache = json.loads((result_path.parent / "measures.json").read_text())
        row = {
            "run_id": result_path.parent.name,
            "hparams": result["hparams"],
            **result["hparams"],
            "train_loss": result["train_loss"],
            "val_loss": result["val_loss"],
            "gap": result["val_loss"] - result["train_loss"],
            **cache["values"],
        }
        row.update({f"seconds_{k}": v for k, v in cache["seconds"].items()})
        current_path = result_path.parent / MEASURE_CACHE_FILENAME
        if current_path.exists():
            current = json.loads(current_path.read_text())
            row.update(current["values"])
            row.update({f"seconds_current_{k}": v
                        for k, v in current["seconds"].items()})
        runs.append(row)
    if len(runs) != 24:
        raise SystemExit(f"expected 24 complete runs, found {len(runs)}")
    return runs


def series(runs, key):
    return [r[key] for r in runs]


def score(runs, measure, target):
    x, y = series(runs, measure), series(runs, target)
    axes, granulated = granulated_tau(runs, x, y)
    return kendall_tau(x, y), granulated, axes


def write_csv(runs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [field for field in runs[0] if field != "hparams"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in runs)


def label_bars(ax, bars):
    for bar in bars:
        value = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, value + (0.025 if value >= 0 else -0.04),
                f"{value:.2f}", ha="center", va="bottom" if value >= 0 else "top",
                fontsize=7)


def plot_day1_scores(runs, out):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True, constrained_layout=True)
    x = np.arange(len(DAY1))
    width = 0.34
    for ax, target, title in zip(axs, ["val_loss", "gap"],
                                 ["Validation cross-entropy", "Validation - training gap"]):
        ordinary = [score(runs, m, target)[0] for m in DAY1]
        granulated = [score(runs, m, target)[1] for m in DAY1]
        a = ax.bar(x - width / 2, ordinary, width, label="Kendall tau", color="#4c78a8")
        b = ax.bar(x + width / 2, granulated, width, label="Granulated tau", color="#f58518")
        label_bars(ax, a)
        label_bars(ax, b)
        ax.axhline(0, color="0.25", linewidth=0.8)
        ax.set_title(title)
        ax.set_xticks(x, [LABEL[m] for m in DAY1], rotation=20, ha="right")
        ax.set_ylim(-0.4, 0.9)
        ax.grid(axis="y", alpha=0.2)
    axs[0].set_ylabel("Rank correlation")
    axs[0].legend(frameon=False, loc="upper left")
    fig.savefig(out / "day1_scores.svg", bbox_inches="tight")
    plt.close(fig)


def plot_day1_axes(runs, out):
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.5), constrained_layout=True)
    for ax, target, title in zip(axs, ["val_loss", "gap"],
                                 ["Validation cross-entropy", "Validation - training gap"]):
        matrix = np.array([[score(runs, m, target)[2][axis] for axis in AXES]
                           for m in DAY1])
        image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
        ax.set_title(title)
        ax.set_xticks(range(4), ["Size", "LR", "Batch", "WD"])
        ax.set_yticks(range(4), [LABEL[m] for m in DAY1])
        for i in range(4):
            for j in range(4):
                color = "white" if abs(matrix[i, j]) > 0.55 else "black"
                ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center",
                        color=color, fontsize=8)
    fig.colorbar(image, ax=axs, label="Conditional Kendall tau", shrink=0.85)
    fig.savefig(out / "day1_axes.svg", bbox_inches="tight")
    plt.close(fig)


def plot_day2(runs, out):
    sparse = np.array(series(runs, "semantic_interface_deficit"))
    dense = np.array(series(runs, "dense_interface_deficit"))
    val = np.array(series(runs, "val_loss"))
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8), constrained_layout=True)

    colors = {16: "#4c78a8", 20: "#e45756"}
    marks = {32768: "o", 98304: "^"}
    for layer in [16, 20]:
        for batch in [32768, 98304]:
            mask = np.array([(r["n_layer"] == layer and r["total_batch_size"] == batch)
                             for r in runs])
            axs[0].scatter(sparse[mask], val[mask], c=colors[layer], marker=marks[batch],
                           label=f"L{layer}, batch {batch // 1024}k", alpha=0.85)
    tau, granulated, _ = score(runs, "semantic_interface_deficit", "val_loss")
    gap_tau = score(runs, "semantic_interface_deficit", "gap")[0]
    axs[0].text(0.03, 0.97, f"tau={tau:.3f}  granulated={granulated:.3f}\ngap tau={gap_tau:.3f}",
                transform=axs[0].transAxes, va="top")
    axs[0].set(xlabel="Semantic interface deficit", ylabel="Validation cross-entropy")
    axs[0].grid(alpha=0.2)
    axs[0].legend(frameon=False, fontsize=7)

    for layer, marker in [(16, "o"), (20, "^")]:
        mask = np.array([r["n_layer"] == layer for r in runs])
        points = axs[1].scatter(dense[mask], sparse[mask], c=val[mask], cmap="viridis",
                                marker=marker, vmin=val.min(), vmax=val.max(),
                                label=f"L{layer}", alpha=0.9)
    agreement = kendall_tau(sparse.tolist(), dense.tolist())
    axs[1].text(0.03, 0.97, f"rank agreement tau={agreement:.3f}",
                transform=axs[1].transAxes, va="top")
    axs[1].set(xlabel="Dense interface deficit", ylabel="Sparse interface deficit")
    axs[1].grid(alpha=0.2)
    axs[1].legend(frameon=False, fontsize=8, loc="lower right")
    fig.colorbar(points, ax=axs[1], label="Validation cross-entropy")
    fig.savefig(out / "day2_semantic.svg", bbox_inches="tight")
    plt.close(fig)


def plot_day5(runs, out):
    x = np.arange(len(DAY5))
    ordinary = [score(runs, measure, "val_loss")[0] for measure in DAY5]
    granulated = [score(runs, measure, "val_loss")[1] for measure in DAY5]
    fig, ax = plt.subplots(figsize=(9, 3.8), constrained_layout=True)
    width = 0.36
    a = ax.bar(x - width / 2, ordinary, width, label="Kendall tau", color="#4c78a8")
    b = ax.bar(x + width / 2, granulated, width,
               label="Granulated tau", color="#f58518")
    label_bars(ax, a)
    label_bars(ax, b)
    ax.axhline(0, color="0.25", linewidth=0.8)
    ax.set_xticks(x, [LABEL[name] for name in DAY5], rotation=20, ha="right")
    ax.set(ylabel="Rank correlation", title="Day 5 TRAIN-only functional measures")
    ax.set_ylim(-0.15, 0.4)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(out / "day5_scores.svg", bbox_inches="tight")
    plt.close(fig)


def write_day5_scores(runs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("measure", "tau", "granulated", *AXES))
        for name in DAY5:
            tau, granulated, axes = score(runs, name, "val_loss")
            writer.writerow((name, tau, granulated, *(axes[axis] for axis in AXES)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--out", default="figures")
    parser.add_argument("--csv", default="results/day1_day2.csv")
    args = parser.parse_args()
    runs = load_runs(args.runs)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(runs, Path(args.csv))
    plot_day1_scores(runs, out)
    plot_day1_axes(runs, out)
    plot_day2(runs, out)
    if all(name in runs[0] for name in DAY5):
        plot_day5(runs, out)
        write_day5_scores(runs, Path("results/day5_scores.csv"))

    average = series(runs, "semantic_interface_deficit")
    delta = series(runs, "semantic_reference_delta")
    ref_a = [x + d / 2 for x, d in zip(average, delta)]
    ref_b = [x - d / 2 for x, d in zip(average, delta)]
    print(f"reference A/B tau: {kendall_tau(ref_a, ref_b):.3f}")
    print(f"sparse/dense tau: {kendall_tau(average, series(runs, 'dense_interface_deficit')):.3f}")


if __name__ == "__main__":
    main()
