"""Plot execution counts, classifier switch bounds, and actual completion times."""

import argparse, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from report_go2_ablation import summarize, GROUPS, read, RULES


def plot(folder):
    summary = summarize(folder)
    bounds = read(folder / "bounds.json")
    it = summary["updates"]
    b = [r for r in bounds if r["iteration"] == it]
    if [r["group"] for r in b] != GROUPS:
        raise ValueError("Missing bounds")
    labels = ["Slow", "Medium", "Fast"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), layout="constrained")
    teal, orange, navy = "#007F83", "#C35824", "#33436C"
    ax = axes[0]
    counts = [summary["training"][g] for g in GROUPS]
    for offset, key, color in [(-0.16, "requests", navy), (0.16, "effective", teal)]:
        bars = ax.bar(
            [i + offset for i in range(4)],
            [v[key] for v in counts],
            0.3,
            color=color,
            label=key.capitalize(),
        )
        ax.bar_label(bars, fontsize=8, padding=2)
    ax.set_xticks(range(4), GROUPS)
    ax.set_ylim(0, max(v["requests"] for v in counts) * 1.25)
    ax.set_ylabel("Cycle requests / group")
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper center")
    ax = axes[1]
    for offset, key, color, label in [
        (-0.16, "trot_minus_crawl_upper", teal, "Trot"),
        (0.16, "alternative_minus_middle_upper", orange, "Other period"),
    ]:
        ax.bar(
            [i + offset for i in range(4)],
            [r[key] for r in b],
            0.3,
            color=color,
            label=label,
        )
    ax.set_xticks(range(4), GROUPS)
    ax.axhline(0, color=navy, lw=1)
    ax.set_ylabel("Upper bound on logit difference")
    ax.margins(y=0.24)
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="lower center")
    ax = axes[2]
    times = read(folder / "task.json")["times"]
    ax.plot(range(3), times, "--o", color=navy, label="Requested")
    rule = read(RULES)["rows"]
    ax.plot(
        range(3),
        [
            next(r["elapsed_s"] for r in rule if r["arm"] == name and r["slot"] == i)
            for i, name in enumerate(("crawl", "mixed", "trot"))
        ],
        "s",
        color=orange,
        label="Rule",
    )
    for i, g in enumerate(GROUPS):
        result = summary["evaluation"][g]
        if result["arrivals"] != 3:
            raise ValueError("Use raw evaluation for incomplete episodes")
        ax.scatter(
            [j + (i - 1.5) * 0.043 for j in range(3)],
            result["elapsed_s"],
            color=teal,
            s=20,
            label="B1–B4" if not i else None,
        )
    ax.set_xticks(range(3), labels)
    ax.set_ylim(bottom=0, top=max(19, ax.get_ylim()[1]))
    ax.set_ylabel("Completion time (s)")
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="lower center")
    for ax, title in zip(
        axes,
        [
            "a   Training events",
            "b   Can the mode switch?",
            "c   Deterministic evaluation",
        ],
    ):
        ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#d9dee5", lw=0.55)
        ax.set_axisbelow(True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / ("pilot." + ext), dpi=125, bbox_inches="tight")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
