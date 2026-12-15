"""Audit paired timed Go2 rollouts without Isaac Lab or PyTorch."""

import json
import argparse
import math
from pathlib import Path

ARMS = ("crawl", "mixed", "trot", "stand")
GAITS = (["crawl", "crawl"], ["trot", "crawl"], ["trot", "trot"], [])
TIMES = (2 + 40 / 3, 2 + 40 / 6, 2 + 40 / 9)


def assess(data):
    episodes = data["episodes"]
    times = tuple(data.get("times_s", TIMES))
    if times not in (TIMES, (TIMES[0], 10.0, TIMES[2])):
        raise ValueError("Unknown timing protocol")
    if (
        sorted(e["row"] for e in episodes) != list(range(12))
        or data["gamma"] != 0.99
        or data["dt"] != 0.25
        or data["columns"] != ["elapsed_s", "legacy", "timed", "x_mm"]
    ):
        raise ValueError("Incomplete or incompatible timed rollout")
    rows = []
    for e in sorted(episodes, key=lambda e: e["row"]):
        arm, slot = divmod(e["row"], 3)
        trace = e["trace"]
        if (
            not trace
            or not math.isclose(e["target_s"], times[slot], abs_tol=1e-5)
            or trace[-1][0] != e["elapsed_s"]
            or any(len(t) != 4 or t[0] != (i + 1) * 0.25 for i, t in enumerate(trace))
            or len(e["drift_mm"]) != 4
            or len(e["loads_N"]) != 4
        ):
            raise ValueError("Invalid timing or trace shape")
        json.dumps(e, allow_nan=False)
        old, new = [
            math.fsum(t[j] * 0.99**i for i, t in enumerate(trace)) for j in (1, 2)
        ]
        err = abs(e["dx_mm"] - 40)
        drift = max(e["drift_mm"])
        time_error = abs(e["elapsed_s"] - e["target_s"])
        stopped = e["stable_ticks"] >= 50 and min(e["loads_N"]) > 5
        physical = (
            not e["failed"]
            and e["gaits"] == GAITS[arm]
            and drift <= 10
            and (
                e["timeout"]
                and not e["arrived"]
                and e["elapsed_s"] == 20
                and abs(e["dx_mm"]) < 1
                if arm == 3
                else not e["timeout"]
                and e["arrived"]
                and stopped
                and err <= 4
                and abs(trace[-1][3] - 40) <= 4
            )
        )
        rows.append(
            dict(
                arm=ARMS[arm],
                slot=slot,
                target_s=e["target_s"],
                elapsed_s=e["elapsed_s"],
                time_error_s=time_error if e["arrived"] else None,
                dx_mm=e["dx_mm"],
                error_mm=err,
                stable_ticks=e["stable_ticks"],
                max_drift_mm=drift,
                physical=physical,
                legacy=old,
                timed=new,
            )
        )
    rankings = []
    for i, name in enumerate(("slow", "medium", "fast")):
        group = rows[i::3]
        best = group[i]
        rivals = [r for r in group if r is not best]

        def winner(k):
            return max(group, key=lambda r: r[k])["arm"]

        # Perturb completion timestamps by up to one policy interval.
        # Keep all other discounted terms unchanged.
        def shifted(r, worst):
            d = r["time_error_s"]
            if d is None:
                return r["timed"]
            alt = d + 0.25 if worst else max(0, d - 0.25)
            return r["timed"] + 10 * (math.exp(-alt / 3) - math.exp(-d / 3))

        margin = best["timed"] - max(r["timed"] for r in rivals)
        worst = shifted(best, True) - max(shifted(r, False) for r in rivals)

        # A completion-time relabelling probe. Rule actions ignore target time.
        # Keep terminal timing separate from the other reward components.
        def retime(r, target, shift=0.0):
            if r["time_error_s"] is None:
                return r["timed"]
            return r["timed"] + 10 * (
                math.exp(-max(0.0, abs(r["elapsed_s"] - target) + shift) / 3)
                - math.exp(-r["time_error_s"] / 3)
            )

        alt = 10.0 if i == 1 else TIMES[i]
        alt_margin = retime(best, alt) - max(retime(r, alt) for r in rivals)
        rankings.append(
            dict(
                task=name,
                expected=ARMS[i],
                legacy=winner("legacy"),
                timed=winner("timed"),
                margin=margin,
                one_step_margin=worst,
                offline_target_s=alt,
                offline_margin=alt_margin,
                offline_one_step_margin=retime(best, alt, 0.25)
                - max(retime(r, alt, -0.25) for r in rivals),
            )
        )
    physical = all(r["physical"] for r in rows)
    return dict(
        physical=physical,
        nominal_pass=physical and all(r["margin"] > 0 for r in rankings),
        robust_pass=physical and all(r["one_step_margin"] > 0 for r in rankings),
        rankings=rankings,
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--require-robust", action="store_true")
    args = parser.parse_args()
    report = assess(json.loads((args.folder / "episodes.json").read_text()))
    (args.folder / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))
    if not report["nominal_pass"] or (
        args.require_robust and not report["robust_pass"]
    ):
        raise SystemExit(1)
