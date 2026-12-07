"""Plot saved trot duty-factor and paired randomization evaluations."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from report_trot import DR_RUNS, NOMINAL_RUNS, aggregate


def plot(suite):
    """Export static comparisons, leaving unfinished measurements blank."""
    suite = Path(suite).resolve()
    manifest = json.loads((suite / "suite.json").read_text())
    baseline = (suite / manifest["baseline"]).resolve().parent
    names = ("original-trot-4", *NOMINAL_RUNS, *DR_RUNS)
    labels = ("Original .60\nseed 0", "Duty .55\nseed 1", "Duty .65\nseed 1", "Duty .60\nseed 1", "Mild DR", "Aggressive DR")
    colors = ["#718096", "#238b8d", "#c38c28", "#4575b4", "#9455a1", "#cd5860"]
    folders = [baseline, *[suite / n for n in names[1:]]]
    data = []
    for folder in folders:
        path = folder / "native-eval.json"
        data.append(aggregate(json.loads(path.read_text())["results"]) if path.exists() else {})
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.7), layout="constrained")
    for ax, key, title, factor in zip(axes, ("moving_vx_rmse", "yaw_rms", "pattern"),
            ("Forward tracking RMSE (m/s) ↓", "Yaw RMS (rad/s) ↓", "Whole contact pattern (%) ↑"), (1, 1, 100)):
        values = [row.get(key, np.nan) * factor for row in data]
        bars = ax.bar(range(len(names)), values, color=colors)
        ax.set_xticks(range(len(names)), labels, rotation=35, ha="right")
        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.bar_label(bars, fmt="%.3f" if factor == 1 else "%.1f", fontsize=8, padding=3)
        ax.set_ylim(0, max([v for v in values if np.isfinite(v)] or [1]) * 1.2)
    fig.suptitle("Trot-4: nominal 20-second tests across six moving commands", fontsize=14)
    fig.supxlabel("DR policies have 30.1M total steps; others have 15.1M. Contact targets differ with duty factor.", fontsize=9)
    for ext in ("png", "svg"):
        fig.savefig(suite / f"comparison.{ext}", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7), layout="constrained")
    for index, (label, folder) in enumerate(zip(("Original", "Mild DR", "Aggressive DR"), (suite / "reference", *folders[-2:]))):
        values, survival = [], []
        for profile in ("mild", "aggressive"):
            path = folder / f"{profile}-eval.json"
            row = aggregate(json.loads(path.read_text())["results"]) if path.exists() else {}
            values.append(row.get("moving_vx_rmse", np.nan))
            survival.append(row.get("survived", np.nan))
        x = np.arange(2) + (index - 1) * .25
        for ax, ys in zip(axes, (survival, values)):
            bars = ax.bar(x, ys, .23, label=label, color=[colors[0], *colors[-2:]][index])
            ax.bar_label(bars, fmt="%.0f" if ax is axes[0] else "%.3f", fontsize=8, padding=3)
    for ax in axes:
        ax.set_xticks(range(2), ("Mild test domains", "Aggressive test domains"))
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.legend(fontsize=9)
    axes[0].set_title("Trials completed / 128 ↑")
    axes[0].set_ylim(0, 145)
    axes[1].set_title("Moving-command forward RMSE (m/s) ↓")
    axes[1].set_ylim(bottom=0)
    fig.suptitle("Paired held-out domains: seeds 20001–20016", fontsize=14)
    fig.supxlabel("Errors include samples until a fall; consult shared-survivor comparisons in the summary.", fontsize=9)
    for ext in ("png", "svg"):
        fig.savefig(suite / f"robustness.{ext}", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    args = parser.parse_args()
    plot(args.suite)
