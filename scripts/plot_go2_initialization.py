"""Draw the initialization pilot from the archived measurements."""

import argparse, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder):
    data = json.loads((folder / "comparison.json").read_text())
    order = ["original", "weak", "zero"]
    colors = ["#46576f", "#097e80", "#cf662b"]
    names = ["Original", "Weak", "Zero"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    for i, name in enumerate(order):
        result = data[name]
        groups = list(result["groups"].values())
        xs = [j + (i - 1) * 0.255 for j in range(4)]
        rates = [
            100 * g["training"]["trot"] / g["training"]["effective"] for g in groups
        ]
        response = [g["probe"]["fast_minus_slow_pp"] for g in groups]
        mae = [g["evaluation"]["time_mae_s"] for g in groups]
        if any(v is None for v in mae):
            raise ValueError("Incomplete physical evaluation")
        for ax, y in zip(axes, (rates, response, mae)):
            ax.bar(xs, y, 0.24, color=colors[i], label=names[i])
    for ax, title, unit in zip(
        axes,
        [
            "a   Training exploration",
            "b   Fixed-state response",
            "c   Deterministic evaluation",
        ],
        [
            "Executed trot cycles (%)",
            "Fast minus slow P(trot) (pp)",
            "Mean absolute timing error (s)",
        ],
    ):
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel(unit)
        ax.set_xticks(range(4), ["B1", "B2", "B3", "B4"])
        ax.grid(axis="y", color="#d9dee5", lw=0.55)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 100)
    axes[1].axhline(0, color="#243a48", lw=0.8)
    axes[1].legend(
        loc="lower center", bbox_to_anchor=(0.5, -0.29), frameon=False, ncol=3
    )
    rule = json.loads((folder / "summary.json").read_text())["rule_time_mae_s"][
        "scheduled"
    ]
    line = axes[2].axhline(
        rule, color="#292d35", ls="--", lw=1, label=f"Rule ({rule:.2f} s)"
    )
    axes[2].margins(y=0.2)
    axes[2].legend(handles=[line], loc="upper right", fontsize=9, frameon=False)
    for ext in ("png", "pdf"):
        fig.savefig(folder / ("initialization." + ext), dpi=140, bbox_inches="tight")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    plot(p.parse_args().folder)
