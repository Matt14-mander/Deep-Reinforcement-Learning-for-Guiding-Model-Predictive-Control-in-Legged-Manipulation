"""Plot paired training seeds and held-out categorical accuracy."""

import json, argparse
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from statistics import median


def plot(folder):
    runs = json.loads((folder / "fit.json").read_text())
    fig, (ax, bx) = plt.subplots(
        1,
        2,
        figsize=(9, 3.7),
        layout="constrained",
        gridspec_kw={"width_ratios": [1.6, 1]},
    )
    arms = ["original", "encoded"]
    colors = ["#305680", "#c45426"]
    labels = ["Original", "Time encoder"]
    counts = []
    for arm, color, label in zip(arms, colors, labels):
        trials = [r for r in runs if r["arm"] == arm]
        groups = list(zip(*(r["curve"][1:6] for r in trials)))
        steps = [c[0]["k"] for c in groups]
        score = [100 * sum(r["test"]["joint"] for r in c) / 60 for c in groups]
        ax.plot(
            steps,
            score,
            color=color,
            label=label,
            lw=2,
            marker="o" if arm == "encoded" else "s",
            markersize=6 if arm == "encoded" else 9,
            markerfacecolor="white",
        )
        counts.append([r["first_train_perfect"] for r in trials])
    ax.set_xscale("log")
    ax.set_xticks(steps, labels=steps)
    ax.minorticks_off()
    ax.set_ylim(55, 105)
    ax.set_xlabel("Supervised updates (log scale)")
    ax.set_ylabel("Joint accuracy (%)")
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Held-out gait and period", loc="left", weight="bold")
    for k, (a, b) in enumerate(zip(*counts)):
        dx = 0.035 * (k - 2)
        bx.plot([dx, 1 + dx], [a, b], lw=0.9, c="#bac6d3")
        bx.scatter([dx, 1 + dx], [a, b], color=colors, s=23, zorder=3)
    for i, c in enumerate(counts):
        bx.text(
            i, max(c) + 17, str(median(c)), ha="center", color=colors[i], weight="bold"
        )
    bx.set(xlim=(-0.3, 1.3), ylim=(0, 440), ylabel="Updates")
    bx.set_xticks([0, 1], labels=labels)
    bx.set_title("First perfect training fit", loc="left", weight="bold")
    for a in ax, bx:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", alpha=0.2)
    fig.savefig(folder / "learning.png", dpi=125)
    fig.savefig(folder / "learning.pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    plot(p.parse_args().folder)
