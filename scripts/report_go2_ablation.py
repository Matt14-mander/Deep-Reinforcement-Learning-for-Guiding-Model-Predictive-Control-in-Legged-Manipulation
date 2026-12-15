"""Summarize B1–B4 with time errors conditional on success and explicit failures."""

import argparse, json, math
from pathlib import Path
from statistics import mean

GROUPS = ["B1", "B2", "B3", "B4"]
RULES = (
    Path(__file__).resolve().parents[1]
    / "docs/benchmarks/go2_timed40_2026-12-15/medium10/report.json"
)


def read(file):
    data = json.loads(file.read_text())
    json.dumps(data, allow_nan=False)
    return data


def summarize(folder, milestone=None):
    task = read(folder / "task.json")
    variants = task.get("initializations", {})
    groups = (
        [f"{name}_{g}" for name in variants for g in GROUPS] if variants else GROUPS
    )
    if (
        task["groups"] != groups
        or task["goal_mm"] != 40
        or task["times"] != [2 + 40 / 3, 10.0, 2 + 40 / 9]
    ):
        raise ValueError("Wrong task")
    updates = sorted(
        folder.glob("update_*.json"), key=lambda p: int(p.stem.split("_")[1])
    )
    if milestone is not None:
        if not 1<=milestone<=len(updates):
            raise ValueError("Requested update not completed")
        updates=updates[:milestone]
    if not updates:
        raise ValueError("No completed updates")
    paired = {}
    counts = {
        name: dict(
            samples=0, requests=0, effective=0, trot=0, success=0, failed=0, timeouts=0
        )
        for name in groups
    }
    wall = 0.0
    for i, file in enumerate(updates, 1):
        data = read(file)
        events = read(folder / f"events_{i}.json")
        wall += data["wall_s"]

        def signature(group):
            return [
                (e["step"], e["row"] % 3, e["identity"][1:], e["target"], e["action"])
                for e in events
                if e["row"] // 3 == group
            ]

        paired[str(i)] = {
            f"{groups[k]}_{groups[k+1]}": signature(k) == signature(k + 1)
            for k in range(0, len(groups), 2)
        }
        if [s["group"] for s in data["stats"]] != groups:
            raise ValueError("Missing group")
        seen = set()
        for e in events:
            key = tuple(e["identity"])
            if (
                not 0 <= e["row"] < 3 * len(groups)
                or e["row"] != key[0]
                or key in seen
                or not 0 <= e["step"] < task["steps"]
            ):
                raise ValueError("Invalid event identity")
            seen.add(key)
        for j, s in enumerate(data["stats"]):
            g = groups[j]
            ev = [e for e in events if e["row"] // 3 == j]
            if (
                s["iteration"] != i
                or s["effective"] != len(ev)
                or s["samples"] != 3 * task["steps"]
                or s["requests"] != (s["samples"] if j % 4 < 2 else len(ev))
                or s["actor_change"] <= 0
            ):
                raise ValueError("Bad update or request accounting")
            for k in counts[g]:
                counts[g][k] += (
                    sum(e["action"][0] > 0 for e in ev) if k == "trot" else s[k]
                )
    rows = read(folder / ("evaluation.json" if milestone is None else f"evaluation_{milestone}.json"))
    if len(rows) != 3 * len(groups):
        raise ValueError("Incomplete evaluation")
    if milestone is None and (folder / "evaluated_iteration.json").exists() and read(
        folder / "evaluated_iteration.json"
    )["iteration"] != len(updates):
        raise ValueError("Evaluation and updates disagree")
    results = {}
    for i, g in enumerate(groups):
        group = rows[i * 3 : i * 3 + 3]
        for r, t in zip(group, task["times"]):
            if (
                r["group"] != g
                or r["target"] != t
                or sum([r["success"], r["failed"], r["timeout"]]) != 1
                or not math.isclose(r["error_mm"], abs(r["dx_mm"] - 40))
                or (
                    r["success"]
                    and not math.isclose(r["time_error"], abs(r["elapsed"] - t))
                )
            ):
                raise ValueError("Mismatched evaluation")
        ok = [r for r in group if r["success"]]
        results[g] = dict(
            arrivals=len(ok),
            failures=sum(r["failed"] for r in group),
            timeouts=sum(r["timeout"] for r in group),
            physical_pass=all(
                r["stable"] >= 50
                and r["min_load"] > 5
                and r["error_mm"] <= 4
                and r["drift_mm"] <= 10
                for r in ok
            )
            and len(ok) == 3,
            time_mae_s=mean(r["time_error"] for r in ok) if ok else None,
            mean_error_mm=mean(r["error_mm"] for r in group),
            peak_drift_mm=max(r["drift_mm"] for r in group),
            schedules=["/".join(r["gaits"]) for r in group],
            elapsed_s=[r["elapsed"] for r in group],
        )
    rules = read(RULES)["rows"]
    comparison = {
        name: mean(r["time_error_s"] for r in rules if r["arm"] == name)
        for name in ("crawl", "mixed", "trot")
    }
    comparison["scheduled"] = mean(
        next(r["time_error_s"] for r in rules if r["slot"] == i and r["arm"] == name)
        for i, name in enumerate(("crawl", "mixed", "trot"))
    )

    def contrast(arms):
        if not all(results[g]["physical_pass"] for g in arms):
            return None
        a, b, c, d = [results[g]["time_mae_s"] for g in arms]
        return dict(
            timed_minus_legacy_s=((b - a) + (d - c)) / 2,
            event_minus_fixed_s=((c - a) + (d - b)) / 2,
            interaction_s=(d - c) - (b - a),
        )

    contrasts = (
        {n: contrast(groups[i * 4 : i * 4 + 4]) for i, n in enumerate(variants)}
        if variants
        else contrast(groups)
    )
    return dict(
        seed=task["seed"],
        updates=len(updates),
        sampling_wall_s=wall,
        effective_per_wall_s=sum(v["effective"] for v in counts.values()) / wall,
        training=counts,
        matching_events=paired,
        evaluation=results,
        rule_time_mae_s=comparison,
        contrasts=contrasts,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--require-physical", action="store_true")
    args = parser.parse_args()
    result = summarize(args.folder)
    output = json.dumps(result, indent=2, allow_nan=False)
    (args.folder / "summary.json").write_text(output)
    print(output)
    if args.require_physical and not all(
        g["physical_pass"] for g in result["evaluation"].values()
    ):
        raise SystemExit(1)
