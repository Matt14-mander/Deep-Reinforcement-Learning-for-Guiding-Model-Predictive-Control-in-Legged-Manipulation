"""Replot the fixed-observation single-update experiment from gradient.json."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder):
    report = json.loads((folder / "gradient.json").read_text())
    blocks = report["replay"]
    labels = [
        f'{x["start"]+1}–{x["start"]+x["requests"]//report["environments"]}\n{x["effective"]} events'
        for x in report["heads"]["gait"]["blocks"]
    ]
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 3.9), layout="constrained")
    for ax, state, title in zip(
        axes, ("restored", "fresh"), ("a   Restored Adam state", "b   Fresh Adam state")
    ):
        ax.axhline(0, color="#273e55", lw=0.8)
        for i, (key, name, color) in enumerate(
            [
                ("joint", "Joint PPO", "#007F83"),
                ("boundary", "Boundary only", "#DC7035"),
                ("no_cycle_gradient", "No cycle gradient", "#524299"),
            ]
        ):
            ax.bar(
                [j + (i - 1) * 0.25 for j in range(len(blocks))],
                [100 * (b[state][key] - b["before"]) for b in blocks],
                color=color,
                width=0.235,
                label=name,
            )
        ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d9dee5", lw=0.55)
        ax.set_axisbelow(True)
        ax.set_xlabel("Policy steps in frozen rollout")
    axes[0].set_ylabel("Change in mean P(trot) (percentage points)")
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(1.05, -0.46),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    for ext in ("pdf", "png"):
        fig.savefig(folder / ("gradient_probe." + ext), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
