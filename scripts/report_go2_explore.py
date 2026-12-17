"""Audit exploration at executed boundaries, retention, and unseen deadlines."""

import argparse
from pathlib import Path
from statistics import mean
import torch
from go2_finetune import gate, assess, TIMES, BC
from go2_explore import ARMS, policy, NOVEL
from go2_feedback_training import save_json
from report_go2_finetune import read
from train_go2_bc import samples, physical


def exploration(e):
    b = e["before"]
    flags = []
    for j, v in enumerate((b[:2], b[2:])):
        if min(v) < 0 or abs(sum(v) - 1) > 1e-5:
            raise ValueError("Invalid distribution")
        flags.append(e["latent"][j] != v.index(max(v)))
    return flags


@torch.no_grad()
def report(path):
    gate(path, ARMS)
    ref = torch.tensor(read(path / "initial_0.json"), dtype=torch.float64)
    x, _ = samples(torch.load(BC / "demo.pt", weights_only=True, map_location="cpu"))[
        "test"
    ]
    result = {}
    for j, arm in enumerate(ARMS):
        m = policy(arm)
        teacher = m.actor(x)[:, :5]
        episodes = []
        events = []
        updates = []
        for k in range(1, 13):
            u = read(path / f"update_{k}.json")
            s = u["stats"][j]
            ends = {
                tuple(e["identity"][:2]): e for e in u["episodes"] if e["row"] // 3 == j
            }
            if (
                u["it"] != k
                or s["arm"] != arm
                or s["temperature"] != m.temperature
                or s["cut_events"]
                or len(ends) != s["episodes"]
                or s["samples"] != sum(e["identity"][2] + 1 for e in ends.values())
            ):
                raise ValueError("Bad rollout")
            seen = set()
            for key, a in ends.items():
                seq = [e for e in s["events"] if tuple(e["identity"][:2]) == key]
                if not seq or seq[-1]["end_step"] != seq[-1]["episode_end_step"]:
                    raise ValueError("Missing cycle")
                for i, e in enumerate(seq):
                    event_id = tuple(e["identity"])
                    if (
                        event_id in seen
                        or e["cut"]
                        or a["target"] != e["target"]
                        or a["identity"][2] - event_id[2]
                        != e["episode_end_step"] - e["event_step"]
                        or (i and seq[i - 1]["end_step"] + 1 != e["event_step"])
                    ):
                        raise ValueError("Crossed boundary")
                    seen.add(event_id)
                episodes.append(
                    dict(
                        explored=any(any(exploration(e)) for e in seq),
                        passed=physical(a) and not a["timeout"],
                        error_s=abs(a["elapsed"] - a["target"]),
                        drift=a["drift"],
                        error=a["error"],
                    )
                )
            if len(seen) != len(s["events"]):
                raise ValueError("Unowned event")
            events.extend(s["events"])
            state = torch.load(
                path / f"{arm}_{k:02d}.pt", weights_only=True, map_location="cpu"
            )
            if (state["arm"], state["iteration"]) != (arm, k):
                raise ValueError("Wrong checkpoint")
            m.load_state_dict(state["policy"])
            learned = m.actor(x)[:, :5]
            kl = 0.0
            for sl in (slice(0, 2), slice(2, 5)):
                logt = (teacher[:, sl] / 3).log_softmax(1)
                kl += float(
                    (logt.exp() * (logt - (learned[:, sl] / 3).log_softmax(1)))
                    .sum(1)
                    .mean()
                )
            updates.append(
                dict(
                    it=k,
                    samples=s["samples"],
                    kl_at_T3=kl,
                    delta=s["probability_delta"],
                    dot=s["descent_dot"],
                    events=len(seen),
                    explore=sum(any(exploration(e)) for e in s["events"]),
                )
            )
        a = dict(
            episodes=len(episodes),
            physical=sum(e["passed"] for e in episodes),
            events=len(events),
            gait=sum(exploration(e)[0] for e in events),
            period=sum(exploration(e)[1] for e in events),
            either=sum(any(exploration(e)) for e in events),
            expected=sum(
                1 - max(e["before"][:2]) * max(e["before"][2:]) for e in events
            ),
            train_mae=mean(e["error_s"] for e in episodes),
            max_drift=max(e["drift"] for e in episodes),
            max_error=max(e["error"] for e in episodes),
            samples=sum(e["samples"] for e in updates),
        )
        print(arm, a, updates[-1]["kl_at_T3"])
        evals = {}
        for prefix, times, steps in (
            ("", TIMES, [0, 1, 4, 8, 12]),
            ("novel_", NOVEL, [0, 12]),
        ):
            for k in steps:
                initial = torch.tensor(
                    read(path / f"{prefix}initial_{k}.json"), dtype=torch.float64
                )
                torch.testing.assert_close(initial, ref, atol=2e-6, rtol=0)
                rows = read(path / f"{prefix}eval_{k}.json")
                sl = slice(j * 3, j * 3 + 3)
                trials = assess(rows, ARMS, times)[sl]
                e = dict(
                    seconds=[r["seconds"] for r in trials],
                    schedules=[r["schedule"] for r in trials],
                    physical=sum(r["physical"] for r in trials),
                    mae=mean(abs(r["seconds"] - r["target"]) for r in trials),
                    drift=max(r["drift"] for r in rows[sl]),
                    error=max(r["error"] for r in rows[sl]),
                )
                evals[prefix + str(k)] = e
                if k == 12 or prefix:
                    print(
                        prefix + str(k),
                        e["seconds"],
                        e["schedules"],
                        round(e["mae"], 4),
                    )
        result[arm] = dict(train=a, updates=updates, evals=evals)
    save_json(path / "summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
