"""Generate a paper figure from the recorded PhysX control trajectories."""

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from audit_go2_rewards import audit


def plot(folder):
    rows, results = audit(folder)
    colors = ["#007F83", "#DC7035", "#524299", "#778292"]
    labels = ["Crawl", "Trot then crawl", "Trot", "Stationary"]
    arms = ["crawl_only", "trot_then_crawl", "trot_only", "stand"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.9), layout="constrained")
    for i, arm in enumerate(arms):
        subset = sorted([r for r in rows if r["arm"] == arm], key=lambda x: x["goal"])
        for ax, field in zip(axes[:2], ("old", "candidate")):
            ax.bar(
                [j + (i - 1.5) * 0.2 for j in range(3)],
                [r[field] for r in subset],
                width=0.185,
                color=colors[i],
                label=labels[i],
            )
    for ax, title in zip(axes[:2], ("a   Original reward", "b   Candidate reward")):
        ax.set_xticks(range(3), ["32", "40", "48"])
        ax.set_xlabel("Goal distance (mm)")
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.axhline(0, color="#273e55", lw=0.7)
        ax.set_ylabel("Discounted return")
    ax = axes[2]
    for i, r in enumerate(results):
        pair = [e for e in rows if e["goal"] == r["goal"]]
        crawl = next(e for e in pair if e["arm"] == "crawl_only")
        fast = next(e for e in pair if e["arm"] == "trot_then_crawl")
        x = [0, 0.2]
        ax.plot(
            x,
            [
                crawl["old"]
                - fast["old"]
                - c * (crawl["discounted_seconds"] - fast["discounted_seconds"])
                for c in x
            ],
            lw=2,
            color=colors[i],
            label=str(r["goal"]) + " mm",
        )
    ax.axhline(0, color="#273e55", ls="--", lw=0.9)
    ax.set_xlabel("Time cost per second")
    ax.set_ylabel("Return gap (crawl minus mixed)")
    ax.set_title("c   Time cost alone", loc="left", fontweight="bold", fontsize=11)
    ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d9dee5", lw=0.55)
        ax.set_axisbelow(True)
    axes[0].legend(
        loc="lower center",
        bbox_to_anchor=(1.1, -0.45),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    for ext in ("pdf", "png"):
        fig.savefig(folder / ("reward_audit." + ext), dpi=240, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
