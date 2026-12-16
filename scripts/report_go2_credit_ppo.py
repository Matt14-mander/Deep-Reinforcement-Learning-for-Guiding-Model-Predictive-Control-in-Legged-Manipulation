"""Validate and summarize completed credit pilot updates without Isaac Lab."""

import argparse, json, math
from pathlib import Path
from statistics import mean


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def read(path):
    data = json.loads(path.read_text())
    json.dumps(data, allow_nan=False)
    return data


def report(folder, complete):
    out = {}
    if complete:
        ref = read(folder / "initial_1.json")[0]
        for k in [1, 4, 8, 12]:
            initial = read(folder / f"initial_{k}.json")
            check(
                len(initial) == 9
                and all(
                    len(row) == len(ref)
                    and max(abs(x - y) for x, y in zip(row, ref)) <= 2e-6
                    for row in initial
                ),
                "initial state",
            )
    for i, arm in enumerate(("B4", "B5", "B6")):
        samples = cuts = events = episodes = 0
        updates = []
        evaluation = {}
        for it in range(1, 13):
            path = folder / f"update_{it}.json"
            if not path.exists() and not complete:
                break
            data = read(path)
            a = data["stats"][i]
            check(
                data["it"] == it
                and a["arm"] == arm
                and (folder / f"{arm}_{it:02d}.pt").exists(),
                "checkpoint",
            )
            check(a["samples"] >= 240 and (i == 2 or a["samples"] == 240), "samples")
            check(
                a["probability_delta"] > 0 and (it > 1 or a["descent_dot"] > 0),
                "gradient",
            )
            seen = set()
            owners = {}
            for e in a["events"]:
                row, ep, tick = e["identity"]
                check(
                    row == 3 * i + e["row"] and (row, ep, tick) not in seen, "ownership"
                )
                seen.add((row, ep, tick))
                check(
                    e["event_step"]
                    <= e["end_step"]
                    <= e["episode_end_step"]
                    < data["steps"],
                    "boundaries",
                )
                if (row, ep) in owners:
                    last = owners[row, ep]
                    check(
                        last["end_step"] + 1 == e["event_step"]
                        and last["episode_end_step"] == e["episode_end_step"]
                        and last["target"] == e["target"],
                        "cycle gap",
                    )
                owners[row, ep] = e
                for p in (e["before"], e["after"]):
                    check(
                        len(p) == 5
                        and min(p) >= 0
                        and max(p) <= 1
                        and abs(sum(p[:2]) - 1) < 1e-5
                        and abs(sum(p[2:]) - 1) < 1e-5,
                        "probability",
                    )
            check(
                all(e["end_step"] == e["episode_end_step"] for e in owners.values()),
                "lost tail",
            )
            check(
                a["cut_events"] == sum(e["cut"] for e in a["events"])
                and (i != 2 or not a["cut_events"]),
                "B6 cut",
            )
            finished = [e for e in data["episodes"] if e["row"] // 3 == i]
            check(len(finished) == a["episodes"], "episode count")
            for e in finished:
                row, ep, k = e["identity"]
                check(
                    (row, ep) in owners
                    and owners[row, ep]["target"] == e["target"]
                    and not owners[row, ep]["cut"],
                    "missing terminal",
                )
            samples += a["samples"]
            events += len(seen)
            cuts += a["cut_events"]
            episodes += len(finished)
            alignment = []
            for j, offset in [(0, 0), (1, 2)]:
                scores = []
                for e in a["events"]:
                    k = int(e["latent"][j]) + offset
                    scores.append(
                        e["actor_adv"] * math.log(e["after"][k] / e["before"][k])
                    )
                alignment.append(mean(scores))
            updates.append(
                dict(
                    iteration=it,
                    gait_alignment=alignment[0],
                    slot_alignment=alignment[1],
                    delta=a["probability_delta"],
                    dot=a["descent_dot"],
                    positive=sum(e["actor_adv"] > 0 for e in a["events"]),
                    events=len(seen),
                    successes=sum(e["success"] for e in finished),
                    episodes=len(finished),
                )
            )
        for it in (1, 4, 8, 12):
            path = folder / f"eval_{it}.json"
            if not path.exists() and not complete:
                continue
            trials = read(path)[3 * i : 3 * i + 3]
            check(
                len(trials) == 3
                and all(
                    e["arm"] == arm
                    and e["row"] == 3 * i + j
                    and abs(e["target"] - target) < 1e-5
                    for j, (e, target) in enumerate(
                        zip(trials, (2 + 40 / 3, 10, 2 + 40 / 9))
                    )
                ),
                "command",
            )
            good = all(
                e["success"]
                and not e["timeout"]
                and e["stable"] >= 50
                and e["load"] > 5
                and e["error"] <= 4
                and e["drift"] <= 10
                and len(e["actions"]) == 2
                for e in trials
            )
            durations = [e["elapsed"] for e in trials]
            evaluation[it] = dict(
                physical=good,
                seconds=durations,
                ordered=good and durations[0] > durations[1] > durations[2],
                schedules=[
                    "".join("CT"[int(g)] + str(int(p)) for g, p in e["actions"])
                    for e in trials
                ],
                mae=(
                    mean(abs(e["elapsed"] - e["target"]) for e in trials)
                    if good
                    else None
                ),
                max_error_mm=max(e["error"] for e in trials),
                max_drift_mm=max(e["drift"] for e in trials),
            )
        out[arm] = dict(
            samples=samples,
            events=events,
            cuts=cuts,
            episodes=episodes,
            updates=updates,
            evaluation=evaluation,
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--complete", action="store_true")
    args = p.parse_args()
    result = report(args.folder, args.complete)
    for arm, a in result.items():
        print(
            arm,
            len(a["updates"]),
            a["samples"],
            a["events"],
            a["cuts"],
            a["episodes"],
            a["evaluation"],
        )
    if args.complete:
        (args.folder / "summary.json").write_text(
            json.dumps(result, indent=2, allow_nan=False)
        )
