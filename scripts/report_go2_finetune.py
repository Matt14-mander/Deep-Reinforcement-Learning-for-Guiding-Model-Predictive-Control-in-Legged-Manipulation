"""Audit the B6-B9 complete-episode comparison and re-score fixed demo states."""

import argparse, json
from pathlib import Path
from statistics import mean
import torch
from go2_finetune import BC, ARMS, gate, assess, policy
from go2_feedback_training import save_json
from train_go2_bc import samples, measure, probe


def read(p):
    a = json.loads(p.read_text())
    json.dumps(a, allow_nan=False)
    return a


@torch.no_grad()
def report(p):
    gate(p)
    test = samples(torch.load(BC / "demo.pt", weights_only=True, map_location="cpu"))[
        "test"
    ]
    ref = torch.tensor(read(p / "initial_0.json"), dtype=torch.float64)
    out = {}
    for j, arm in enumerate(ARMS):
        updates = []
        evaluation = []
        m = policy(arm)
        for it in range(1, 13):
            u = read(p / f"update_{it}.json")
            s = u["stats"][j]
            ends = {
                tuple(e["identity"][:2]): e for e in u["episodes"] if e["row"] // 3 == j
            }
            if (
                u["it"] != it
                or s["arm"] != arm
                or s["cut_events"]
                or len(ends) != s["episodes"]
                or sum(e["identity"][2] + 1 for e in ends.values()) != s["samples"]
            ):
                raise ValueError("Incomplete rollout")
            seen = set()
            for key, e in ends.items():
                events = [a for a in s["events"] if tuple(a["identity"][:2]) == key]
                if (
                    not events
                    or events[-1]["end_step"] != events[-1]["episode_end_step"]
                ):
                    raise ValueError("Missing final event")
                for i, a in enumerate(events):
                    if (
                        tuple(a["identity"]) in seen
                        or a["target"] != e["target"]
                        or a["cut"]
                        or a["episode_end_step"] - a["event_step"]
                        != e["identity"][2] - a["identity"][2]
                        or (i and events[i - 1]["end_step"] + 1 != a["event_step"])
                    ):
                        raise ValueError("Event ownership")
                    seen.add(tuple(a["identity"]))
            if len(seen) != len(s["events"]):
                raise ValueError("Unmatched event")
            updates.append(
                dict(
                    it=it,
                    samples=s["samples"],
                    events=len(seen),
                    episodes=len(ends),
                    success=sum(
                        e["success"] and not e["timeout"] for e in ends.values()
                    ),
                    dot=s["descent_dot"],
                    delta_pp=100 * s["probability_delta"],
                )
            )
        for it in (0, 1, 4, 8, 12):
            torch.testing.assert_close(
                torch.tensor(read(p / f"initial_{it}.json"), dtype=torch.float64),
                ref,
                atol=2e-6,
                rtol=0,
            )
            rows = read(p / f"eval_{it}.json")
            sl = slice(j * 3, j * 3 + 3)
            a = assess(rows)[sl]
            if it:
                state = torch.load(
                    p / f"{arm}_{it:02d}.pt", map_location="cpu", weights_only=True
                )
                if (state["arm"], state["iteration"]) != (arm, it):
                    raise ValueError("Wrong model")
                m.load_state_dict(state["policy"])
            checks = measure(m.actor, test)
            y = m.actor(test[0])
            prob = torch.cat(
                (
                    y[:, :2].softmax(-1).gather(1, test[1][:, :1]),
                    y[:, 2:5].softmax(-1).gather(1, test[1][:, 1:]),
                ),
                1,
            )
            evaluation.append(
                dict(
                    it=it,
                    seconds=[e["seconds"] for e in a],
                    schedules=[e["schedule"] for e in a],
                    physical=sum(e["physical"] for e in a),
                    exact=sum(e["exact"] for e in a),
                    mae=mean(abs(e["seconds"] - e["target"]) for e in a),
                    max_error=max(e["error"] for e in rows[sl]),
                    max_drift=max(e["drift"] for e in rows[sl]),
                    min_stable=min(e["stable"] for e in rows[sl]),
                    mean_gait_prob=float(prob[:, 0].mean()),
                    mean_slot_prob=float(prob[:, 1].mean()),
                    min_prob=float(prob.min()),
                    test=checks,
                    probe=probe(m.actor, test),
                )
            )
        out[arm] = dict(updates=updates, evaluation=evaluation)
        print(
            arm,
            [
                sum(r[key] for r in updates)
                for key in ("samples", "events", "episodes", "success")
            ],
        )
        for e in evaluation:
            print(
                e["it"],
                e["schedules"],
                e["seconds"],
                e["physical"],
                round(e["mae"], 3),
                round(e["min_prob"], 5),
            )
    save_json(p / "summary.json", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
