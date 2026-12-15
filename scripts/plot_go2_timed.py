"""Rebuild paired task figures from the two audited rollout folders."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_go2_timed import assess


def plot(folder):
    original, alternate = [
        assess(json.loads((p / "episodes.json").read_text()))
        for p in (folder, folder / "medium10")
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7), layout="constrained", sharey=True)
    for ax, data, key, title in zip(
        axes,
        [original, original, alternate],
        ["legacy", "timed", "timed"],
        ["a   Original reward", "b   Timed reward", "c   Revised middle target"],
    ):
        rows = data["rows"]
        for i, (color, label) in enumerate(
            zip(
                ["#007F83", "#D06C2C", "#56449F", "#8D99AE"],
                ["Crawl", "Trot then crawl", "Trot", "Stationary"],
            )
        ):
            values = [r[key] for r in rows[i * 3 : i * 3 + 3]]
            ax.bar(
                [x + (i - 1.5) * 0.2 for x in range(3)],
                values,
                0.183,
                color=color,
                label=label,
            )
        ax.set_xticks(range(3), [f'{r["target_s"]:.2f}' for r in rows[:3]])
        ax.set_xlabel("Requested completion time (s)")
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d9dee5", lw=0.55)
        ax.axhline(0, lw=0.7, color="#243A48")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Discounted return")
    axes[1].legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.48),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(folder / ("timed40." + ext), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
