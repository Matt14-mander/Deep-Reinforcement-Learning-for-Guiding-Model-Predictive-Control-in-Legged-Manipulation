"""Plot complete paired deterministic episodes, without dropping failures."""

import argparse, json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder):
    report = json.loads((folder / "milestones.json").read_text())
    rounds = [1, 4, 8, 12]
    data = [report["evaluations"][str(i)] for i in rounds]
    colors = ["#345987", "#cc5d29", "#267d67", "#7450a3"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4), layout="constrained")
    for i, init in enumerate(["zero", "weak"]):
        for j, metric in enumerate(["time_mae_s", "slow_minus_fast_s"]):
            ax = axes[j, i]
            for k, color in enumerate(colors):
                key = f"{init}_B{k+1}"
                rows = [r["evaluation"][key] for r in data]
                y = [r[metric] if r["physical_pass"] else float("nan") for r in rows]
                ax.plot(
                    [x + (k - 1.5) * 0.09 for x in rounds],
                    y,
                    lw=1.6,
                    marker="os^D"[k],
                    ms=5,
                    color=color,
                    label=f"B{k+1}",
                )
            ref = data[0]["rule_time_mae_s"]["scheduled"] if j == 0 else 16 - 6.25
            ax.axhline(ref, color="#353b48", ls="--", lw=1.1, label="Rule")
            ax.set_xticks(rounds)
            if j == 0:
                ax.set_title(("Zero" if not i else "Weak") + " bias", fontweight="bold")
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(0, color="#8996a4", lw=0.7)
                ax.set_xlabel("PPO updates")
            if not i:
                ax.set_ylabel(
                    ["Mean absolute timing error (s)", "Slow minus fast duration (s)"][
                        j
                    ]
                )
            ax.grid(axis="y", color="#dce2e8", lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
    for row in axes:
        lo = min(ax.get_ylim()[0] for ax in row)
        hi = max(ax.get_ylim()[1] for ax in row)
        for ax in row:
            ax.set_ylim(lo, hi + 0.3)
    axes[1, 0].legend(
        loc="lower center", bbox_to_anchor=(1.06, -0.45), frameon=False, ncol=5
    )
    for ext in ("pdf", "png"):
        fig.savefig(folder / ("learning." + ext), dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    plot(p.parse_args().folder)
