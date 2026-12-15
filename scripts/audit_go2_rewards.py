"""Offline paired reward audit. Only Python's standard library is needed."""

import argparse
import csv
import json
import math
from pathlib import Path


def discounted(xs, gamma):
    return math.fsum(x * gamma**i for i, x in enumerate(xs))


def audit(folder):
    data = json.loads((folder / "physical_traces.json").read_text())
    report = json.loads((folder / "summary.json").read_text())
    dt, gamma = data["dt"], data["gamma"]
    if data["columns"] != [
        "progress",
        "speed",
        "effort",
        "action_change",
        "failure",
        "arrival",
        "x_m",
        "vx_mps",
        "drift_m",
    ]:
        raise ValueError("Unexpected trace schema")
    if len(report["episodes"]) != 12 or sorted(
        e["row"] for e in report["episodes"]
    ) != list(range(12)):
        raise ValueError("Expected exactly one episode per row")
    if len(data["rows"]) != 12 or gamma != 0.99 or dt != 0.25:
        raise ValueError("Expected 12 rows sampled at 4 Hz and gamma=.99")
    events = json.loads((folder / "events.json").read_text())
    rows = []
    for episode in report["episodes"]:
        executed = [e["gait"] for e in events if e["env"] == episode["row"]]
        if episode["controller"] == "stand" and executed:
            raise ValueError("Stationary control dispatched a cycle")
        trace = data["rows"][episode["row"]]
        if (
            not trace
            or len(trace) * dt != episode["elapsed_s"]
            or any(len(x) != 9 for x in trace)
        ):
            raise ValueError("Incomplete episode")
        if not all(math.isfinite(v) for x in trace for v in x):
            raise ValueError("Nonfinite trajectory")
        if not math.isclose(
            max(x[-1] for x in trace) * 1000, episode["max_drift_mm"], abs_tol=1e-4
        ):
            raise ValueError("Drift mismatch")
        if (
            bool(trace[-1][5]) != episode["arrived"]
            or bool(trace[-1][4]) != episode["failed"]
        ):
            raise ValueError("Terminal flags mismatch")
        rewards = [sum(x[:6]) for x in trace]
        old = discounted(rewards, gamma)
        if abs(old - episode["discounted_return"]) > 1e-4:
            raise ValueError("Failed to reproduce original discounted return")
        seconds = discounted([dt] * len(trace), gamma)
        # Controlled ablation: subtract a per-second cost, then separately
        # increase the failure penalty from 1 to 20 and success bonus from 1 to 10.
        time_only = old - 0.8 * seconds
        candidate = [
            r - 0.8 * dt + 19 * x[4] + 9 * x[5] for r, x in zip(rewards, trace)
        ]

        # Synthetic failure at each possible tick, replacing the terminal terms.
        # This uses the same prefix; no physical fall or state change is simulated.
        def best_abort(rate, penalty):
            prefix, best = 0.0, -math.inf
            for i, x in enumerate(trace):
                prefix += (sum(x[:4]) - rate * dt) * gamma**i
                best = max(best, prefix - penalty * gamma**i)
            return best

        # Rule actions do not depend on commanded speed. Validate the
        # tolerance gate against recorded speed rewards before relabelling.
        def speed_return(mmps):
            parts = []
            for x in trace:
                desired = (
                    0
                    if abs(episode["target_mm"] * 0.001 - x[6]) <= 0.004
                    else mmps * 0.001
                )
                parts.append(dt * math.exp(-(((x[7] - desired) / 0.01) ** 2)))
            return discounted(parts, gamma)

        base_speed = discounted([x[1] for x in trace], gamma)
        if abs(speed_return(6) - base_speed) > 1e-4:
            raise ValueError("Cannot reproduce original speed term")
        scores = {}
        for speed in (3, 6, 9, 12):
            # Independent schedule error: one second each for settle and hold.
            expected = 2 + episode["target_mm"] / speed
            scores[f"schedule_error_s_at_{speed}"] = (
                abs(expected - episode["elapsed_s"]) if episode["arrived"] else None
            )
            delta = speed_return(speed) - base_speed
            scores[f"old_{speed}mmps"] = old + delta
            scores[f"candidate_{speed}mmps"] = discounted(candidate, gamma) + delta
        rows.append(
            dict(
                goal=episode["target_mm"],
                arm=episode["controller"],
                schedule="/".join(executed),
                dx_mm=episode["dx_mm"],
                task_speed_mmps=episode["dx_mm"] / episode["elapsed_s"],
                elapsed=episode["elapsed_s"],
                arrived=episode["arrived"],
                timeout=episode["truncated"],
                failed=episode["failed"],
                error_mm=abs(episode["dx_mm"] - episode["target_mm"]),
                drift_mm=episode["max_drift_mm"],
                old=old,
                discounted_seconds=seconds,
                cost_015=old - 0.15 * seconds,
                cost_080=time_only,
                candidate=discounted(candidate, gamma),
                abort_080=best_abort(0.8, 1),
                abort_candidate=best_abort(0.8, 20),
                **scores,
            )
        )
    results = []
    for goal in (32, 40, 48):
        arms = {r["arm"]: r for r in rows if r["goal"] == goal}
        slow, fast, stand = (
            arms[k] for k in ("crawl_only", "trot_then_crawl", "stand")
        )
        if (
            set(arms) != {"crawl_only", "trot_only", "trot_then_crawl", "stand"}
            or not stand["timeout"]
            or stand["arrived"]
        ):
            raise ValueError("Missing matched controls")
        gap = slow["old"] - fast["old"]
        delta = slow["discounted_seconds"] - fast["discounted_seconds"]
        if delta <= 0:
            raise ValueError("Unexpected controller duration order")
        successful = [r for r in arms.values() if r["arrived"] and not r["failed"]]
        results.append(
            dict(
                goal=goal,
                break_even_per_s=gap / delta,
                closest_schedule={
                    str(v): (
                        min(
                            successful, key=lambda row: row[f"schedule_error_s_at_{v}"]
                        )["arm"]
                        if successful
                        else None
                    )
                    for v in (3, 6, 9, 12)
                },
                winners_among_successes={
                    key: (
                        max(successful, key=lambda r: r[key])["arm"]
                        if successful
                        else None
                    )
                    for key in slow
                    if key.startswith(("old_", "candidate_")) and key.endswith("mmps")
                },
                crawl_minus_mixed={
                    key: slow[key] - fast[key]
                    for key in ("old", "cost_015", "cost_080", "candidate")
                },
                stand_minus_mixed_old=stand["old"] - fast["old"],
                time_only_abort_beats_success=any(
                    r["abort_080"] > r["cost_080"] for r in successful
                ),
                candidate_fast_preferred=slow["arrived"]
                and fast["arrived"]
                and fast["candidate"] > slow["candidate"] > stand["candidate"],
                candidate_abort_beats_success=any(
                    r["abort_candidate"] >= r["candidate"] for r in successful
                ),
            )
        )
    return rows, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    rows, results = audit(args.folder)
    with (args.folder / "scores.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output = json.dumps(results, indent=2, allow_nan=False)
    (args.folder / "ranking.json").write_text(output, encoding="utf-8")
    print(output)
