"""Matched credit audit on completed interventions. No PPO updates."""

import argparse
import csv
import json
from pathlib import Path
import torch
from go2_ablation import TIMES, Policy
from go2_feedback_training import save_json

PRIOR = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_paired12_2026-12-15"


def advantage(rewards, values, boundaries, gamma=0.99, lam=0.95):
    """Complete terminal episode only. Apply lambda once per interval."""
    if not (
        len(values) == len(rewards)
        and boundaries
        and 0 <= boundaries[0]
        and boundaries[-1] < len(rewards)
        and sorted(set(boundaries)) == boundaries
    ):
        raise ValueError("Invalid boundaries")
    result = []
    carry = next_v = 0.0
    end = len(rewards)
    for start in reversed(boundaries):
        segment = 0.0
        for r in reversed(rewards[start:end]):
            segment = r + gamma * segment
        carry = (
            segment - values[start] + gamma ** (end - start) * (next_v + lam * carry)
        )
        result.append(carry)
        end, next_v = start, values[start]
    return result[::-1]


def validate(data):
    initial = data["initial"]
    torch.testing.assert_close(
        initial, initial[:1].expand_as(initial), atol=2e-6, rtol=0
    )
    episodes = data["episodes"]
    expected = {
        (s, p, t) for s in ("CC", "CT", "TC", "TT") for p in range(3) for t in TIMES
    }
    if (
        len(episodes) != 36
        or len(initial) != 36
        or {(e["seq"], e["slot"], e["target"]) for e in episodes} != expected
    ):
        raise ValueError("Incomplete factorial")
    for e in episodes:
        x = e["trace"]
        if not (
            e["success"]
            and e["stable"] >= 50
            and e["load"] > 5
            and e["drift"] <= 10
            and e["error"] <= 4
            and e["seq"] == e["actual"]
            and len(e["events"]) == 2
            and x.shape[1] == 59
            and torch.isfinite(x).all()
        ):
            raise ValueError(str({k: v for k, v in e.items() if k != "trace"}))
        torch.testing.assert_close(
            x[:, 1] * 10, e["target"] - torch.arange(len(x)) * 0.25, atol=2e-5, rtol=0
        )
        for k, g in zip(e["events"], e["seq"]):
            if x[k + 1, 32:36].tolist() != [1 if g == "T" else -1, 0, e["slot"] - 1, 0]:
                raise ValueError("Action mismatch")
    return episodes


def export(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def historical_boundaries():
    """Count real decision-to-terminal spans in the original 12 rollouts."""
    task = json.loads((PRIOR / "task.json").read_text())
    pending = {}
    spans = []
    for it in range(1, 13):
        for e in json.loads((PRIOR / f"events_{it}.json").read_text()):
            row, ep, k = e["identity"]
            pending.setdefault((row, ep), []).append(
                (it, k, e["action"][0], e["target"])
            )
        for e in json.loads((PRIOR / f"physical_{it}.json").read_text())["episodes"]:
            row, ep, end = e["identity"]
            for j, (start, k, g, target) in enumerate(pending.pop((row, ep))):
                if abs(target - e["target"]) > 1e-5 or k > end:
                    raise ValueError("Historical episode mismatch")
                spans.append(
                    dict(
                        group=task["groups"][row // 3],
                        row=row,
                        episode=ep,
                        event=j + 1,
                        target=target,
                        gait="T" if g > 0 else "C",
                        start_update=start,
                        end_update=it,
                        delay=end - k,
                        lambda_weight=0.95 ** (end - k) if start == it else 0.0,
                    )
                )
    return spans, sum(map(len, pending.values()))


def slot_ranks(rows):
    # Compare time scales for a full two-cycle schedule, from event one.
    cells = {}
    for r in rows:
        if r["event"] == 1:
            key = (r["group"], r["iteration"], r["target"], r["seq"])
            cells.setdefault(key, []).append(r)
    result = []
    for (group, it, target, seq), choices in cells.items():
        if sorted(a["slot"] for a in choices) != [0, 1, 2]:
            raise ValueError("Missing slot")
        result.append(
            dict(
                group=group,
                iteration=it,
                target=target,
                seq=seq,
                **{
                    k: max(choices, key=lambda a: a[k])["slot"]
                    for k in ("event_return", "step", "cycle", "mc")
                },
            )
        )
    return result


@torch.no_grad()
def report(folder):
    episodes = validate(
        torch.load(folder / "matched.pt", map_location="cpu", weights_only=True)
    )
    rows = []
    task = json.loads((PRIOR / "task.json").read_text())
    for group in task["groups"]:
        for it in (1, 4, 8, 12):
            state = torch.load(
                PRIOR / f"{group}_{it:04d}.pt", map_location="cpu", weights_only=True
            )
            if (
                state["group"] != group
                or state["iteration"] != it
                or json.loads(json.dumps(state["task"])) != task
            ):
                raise ValueError("Wrong checkpoint")
            model = Policy()
            model.load_state_dict(state["policy"])
            for e in episodes:
                x = e["trace"]
                r = x[:, 57 if group.endswith(("2", "4")) else 58].tolist()
                v = model.value(x[:, :57]).tolist()
                events = e["events"]
                step = advantage(r, v, list(range(len(r))))
                cycle = advantage(r, v, events)
                mc = advantage(r, v, events, lam=1.0)
                for j, k in enumerate(events):
                    rows.append(
                        dict(
                            group=group,
                            iteration=it,
                            target=e["target"],
                            seq=e["seq"],
                            slot=e["slot"],
                            elapsed=len(x) / 4,
                            event=j + 1,
                            tick=k,
                            delay=len(x) - 1 - k,
                            discounted=sum(0.99**a * b for a, b in enumerate(r)),
                            step=step[k],
                            cycle=cycle[j],
                            mc=mc[j],
                            event_return=mc[j] + v[k],
                        )
                    )
    export(folder / "advantages.csv", rows)
    pairs = []
    idx = {
        (a["group"], a["iteration"], a["target"], a["slot"], a["event"], a["seq"]): a
        for a in rows
    }
    for (*key, s), a in idx.items():
        j = a["event"] - 1
        if s[j] != "C":
            continue
        b = idx[(*key, s[:j] + "T" + s[j + 1 :])]
        if a["tick"] != b["tick"]:
            raise ValueError("Mismatched event times")
        pair = dict(
            group=a["group"],
            iteration=a["iteration"],
            target=a["target"],
            slot=a["slot"],
            event=j + 1,
            contrast=s + "-" + b["seq"],
        )
        for name in ("event_return", "step", "cycle", "mc"):
            pair[name] = a[name] - b[name]
        pairs.append(pair)
    export(folder / "pairs.csv", pairs)
    summary = dict(
        n=len(episodes),
        peak_drift_mm=max(e["drift"] for e in episodes),
        peak_error_mm=max(e["error"] for e in episodes),
        min_stable=min(e["stable"] for e in episodes),
        min_load_N=min(e["load"] for e in episodes),
        alignment=[],
    )
    for group in task["groups"]:
        for it in (1, 4, 8, 12):
            for event in (1, 2):
                for target in TIMES:
                    selected = [
                        p
                        for p in pairs
                        if (p["group"], p["iteration"], p["event"], p["target"])
                        == (group, it, event, target)
                    ]
                    summary["alignment"].append(
                        dict(
                            group=group,
                            iteration=it,
                            event=event,
                            target=target,
                            n=len(selected),
                            **{
                                name: sum(
                                    p[name] * p["event_return"] > 0 for p in selected
                                )
                                for name in ("step", "cycle", "mc")
                            },
                        )
                    )
    spans, unfinished = historical_boundaries()
    export(folder / "historical.csv", spans)
    export(folder / "slots.csv", slot_ranks(rows))
    summary["historical"] = dict(
        completed_events=len(spans),
        unfinished_events=unfinished,
        split=sum(a["start_update"] != a["end_update"] for a in spans),
    )
    export(
        folder / "physical.csv",
        [
            {
                **{k: v for k, v in e.items() if k != "trace"},
                "elapsed": len(e["trace"]) / 4,
            }
            for e in episodes
        ],
    )
    save_json(folder / "summary.json", summary)
    for a in summary["alignment"]:
        if a["group"] == "zero_B4" and a["iteration"] == 12:
            print(a)
    print({k: v for k, v in summary.items() if k != "alignment"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
