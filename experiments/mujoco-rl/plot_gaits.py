"""Plot saved native gait evaluations alongside the historical nominal references."""

import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "hrc-quad-matplotlib"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_comparison(suite):
    """Write PNG/SVG tables of measured speed, yaw, and foot loading."""
    suite = Path(suite).resolve()
    manifest = json.loads((suite / "suite.json").read_text())
    names = manifest["experiments"]
    sources = [(name, suite / name / "native-eval.json") for name in names]
    scripts = Path(__file__).resolve().parent
    sources += [("Legacy baseline", scripts / "runs/no-imu-forward-20261201/native-eval.json"),
                ("Legacy DR policy", scripts / "runs/no-imu-dr-all-20261201/nominal-eval.json")]
    commands = np.array([-.3, -.15, -.075, 0., .075, .15, .3])
    velocity = np.full((len(sources), len(commands)), np.nan)
    yaw = velocity.copy()
    contact = np.full((len(sources), 4), np.nan)
    stance = contact.copy()
    fallen = np.zeros_like(velocity, dtype=bool)
    labels = []
    for row, (name, path) in enumerate(sources):
        labels.append(name if path.exists() else f"{name} (pending)")
        if not path.exists():
            continue
        results = json.loads(path.read_text())["results"]
        for case in results.values():
            if len(case["commands"]) != 1:
                continue
            command = case["commands"][0]
            column = int(np.argmin(np.abs(commands - command)))
            if not np.isclose(commands[column], command):
                continue
            velocity[row, column] = case["mean_velocity"][0]
            yaw[row, column] = case["mean_velocity"][2]
            fallen[row, column] = case["fell"]
            if np.isclose(command, .15):
                contact[row] = 100 * np.asarray(case["contact_fraction"])
                if "gait" in case:
                    stance[row] = 100 * np.asarray(case["gait"]["stance_contact_recall"])
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), layout="constrained")

    def heatmap(axis, color, values, title, columns, limits, palette, legend, decimals, failed=None):
        cmap = plt.get_cmap(palette).copy()
        cmap.set_bad("#f1f3f5")
        image = axis.imshow(color, cmap=cmap, vmin=limits[0], vmax=limits[1], aspect="auto")
        axis.set(title=title, xticks=np.arange(len(columns)), xticklabels=columns,
                 yticks=np.arange(len(labels)), yticklabels=labels)
        axis.tick_params(axis="both", length=0, pad=7, labelsize=9)
        axis.axhline(len(names) - .5, color="#555555", linewidth=1.5)
        for row in range(values.shape[0]):
            for column in range(values.shape[1]):
                value = values[row, column]
                if not np.isfinite(value):
                    text = "—"
                else:
                    text = f"{value:.{decimals}f}"
                    if failed is not None and failed[row, column]:
                        text += "*"
                rgba = image.cmap(image.norm(color[row, column]))
                luminance = .2126 * rgba[0] + .7152 * rgba[1] + .0722 * rgba[2]
                axis.text(column, row, text, ha="center", va="center", fontsize=9,
                          color="white" if luminance < .45 else "#17202a")
        fig.colorbar(image, ax=axis, shrink=.8, label=legend,
                     extend="both" if limits[0] < 0 else "neither")

    command_labels = [f"{x:+.3f}" for x in commands]
    feet = ["1: rear right", "2: front right", "3: front left", "4: rear left"]
    contact_falls = np.repeat(fallen[:, 5:6], 4, axis=1)
    heatmap(axes[0, 0], velocity - commands, velocity,
            "Average forward velocity (m/s)", command_labels, (-.15, .15), "RdBu_r",
            "Average − commanded velocity (m/s)", 3, fallen)
    heatmap(axes[0, 1], yaw, yaw, "Average signed yaw rate (rad/s)", command_labels,
            (-.1, .1), "RdBu_r", "Yaw rate (rad/s); target = 0", 3, fallen)
    heatmap(axes[1, 0], contact, contact, "Contact percentage at +0.15 m/s", feet,
            (0, 100), "YlGnBu", "Samples with foot force >1 N (%)", 1, contact_falls)
    heatmap(axes[1, 1], stance, stance, "Stance contact recall at +0.15 m/s", feet,
            (0, 100), "YlGnBu", "Scheduled stance samples with force >1 N (%)", 1, contact_falls)
    for axis in axes[0]:
        axis.set_xlabel("Commanded forward velocity (m/s)")
    complete = sum((suite / name / "native-eval.json").exists() for name in names)
    fig.suptitle(f"Gait policy comparison — {complete}/{len(names)} new policies evaluated", fontsize=17)
    fig.supxlabel("20-second native tests, including startup. * = fall shortened the trial. "
                  "Gray = pending or not recorded.\n"
                  "Historical references use the legacy model; the DR policy is evaluated without randomization. "
                  "High contact alone does not prove correct swing timing.", fontsize=10)
    for suffix in ("png", "svg"):
        fig.savefig(suite / f"comparison.{suffix}", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(len(names), 1, figsize=(13, 1.7 * len(names) + 1.5),
                             sharex=True, layout="constrained", squeeze=False)
    cmap = plt.get_cmap("YlGnBu").copy()
    cmap.set_bad("#f1f3f5")
    for axis, (name, path) in zip(axes[:, 0], sources[:len(names)]):
        fractions = np.full((4, 32), np.nan)
        label = f"{name}\npending"
        gait = None
        if path.exists():
            results = json.loads(path.read_text())["results"]
            case = next(case for case in results.values()
                        if len(case["commands"]) == 1 and np.isclose(case["commands"][0], .15))
            gait = case["gait"]
            fractions = 100 * np.asarray(gait["phase_bin_contact_fraction"], dtype=float).T
            label = f"{name}\n{100*gait['whole_pattern_match']:.1f}% full match"
            if case["fell"]:
                label += "\nFELL"
        image = axis.imshow(fractions, cmap=cmap, vmin=0, vmax=100, aspect="auto",
                            extent=(0, 1, 3.5, -.5))
        axis.set(yticks=range(4), yticklabels=["1 RR", "2 FR", "3 FL", "4 RL"], ylabel=label)
        axis.tick_params(axis="y", length=0)
        if gait is not None:
            bins = fractions.shape[1]
            centers = (np.arange(bins) + .5) / bins
            desired = ((centers[None] + np.asarray(gait["phase_offsets"])[:, None]) % 1
                       < gait["duty_factor"])
            for foot in range(4):
                indices = np.flatnonzero(desired[foot])
                axis.hlines(np.full(len(indices), foot + .35), indices / bins,
                            (indices + 1) / bins, color="#d62728", linewidth=2.5)
    axes[-1, 0].set_xlabel("Global gait phase (cycles)")
    fig.colorbar(image, ax=list(axes[:, 0]), shrink=.7, label="Actual contact fraction in phase bin (%)")
    fig.suptitle("Contact timing at +0.15 m/s", fontsize=17)
    fig.supxlabel("Red bars = desired stance, sampled at each bin center. "
                  "Color = observed contact >1 N across 20 seconds.\n"
                  "RR: rear right, FR: front right, FL: front left, RL: rear left. "
                  "FELL indicates a shortened trial; gray indicates no observations.", fontsize=10)
    for suffix in ("png", "svg"):
        fig.savefig(suite / f"contact-phase.{suffix}", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    args = parser.parse_args()
    plot_comparison(args.suite)


if __name__ == "__main__":
    main()
