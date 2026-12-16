"""Matched full-batch behavioral cloning. No checkpoint selection on held-out data."""

import argparse
import json
from pathlib import Path
from statistics import mean
import torch
from torch.nn import functional as F
from go2_bc import model, TRAIN, TEST, RULE, TIMES
from go2_feedback_training import save_json, save_checkpoint

SEEDS = (37, 38, 39, 40, 41)
STEPS = (0, 12, 48, 100, 200, 400, 800, 1000)


def physical(e):
    return (
        e["success"]
        and e["error"] <= 4
        and e["load"] > 5
        and e["stable"] >= 50
        and e["drift"] <= 10
    )


def samples(data):
    split = {"train": [], "test": []}
    seen = set()
    if len(data["episodes"]) != len(data["events"]):
        raise ValueError("Missing episode")
    for e, events in zip(data["episodes"], data["events"]):
        j = e["command"]
        s = e["stride"]
        if (
            (s, j) in seen
            or e["arm"] != "rule"
            or not physical(e)
            or e["target"] != TIMES[j]
        ):
            raise ValueError("Invalid demo")
        seen.add((s, j))
        seq, p = RULE[j]
        if (
            e["seq"] != seq
            or e["slots"] != [p, p]
            or len(events) != 2
            or events[0]["step"] != 4
            or events[1]["step"] <= 4
        ):
            raise ValueError("Invalid schedule")
        for k, a in enumerate(events):
            x = a["x"]
            if (
                x.shape != (57,)
                or not torch.isfinite(x).all()
                or abs(float(x[1]) * 10 + a["step"] * 0.25 - TIMES[j]) > 2e-5
                or a["g"] != int(seq[k] == "T")
                or a["p"] != p
            ):
                raise ValueError("Mismatched event")
            split["train" if s in TRAIN else "test"].append(
                (x, torch.tensor([a["g"], a["p"]]))
            )
    if seen != {(s, j) for s in (*TRAIN, *TEST) for j in range(3)}:
        raise ValueError("Incomplete grid")
    return {
        key: tuple(torch.stack(col) for col in zip(*rows))
        for key, rows in split.items()
    }


def objective(y, t):
    return F.cross_entropy(y[:, :2], t[:, 0]) + F.cross_entropy(y[:, 2:5], t[:, 1])


@torch.no_grad()
def measure(m, batch):
    x, t = batch
    y = m(x)
    g = y[:, :2].argmax(1) == t[:, 0]
    p = y[:, 2:5].argmax(1) == t[:, 1]
    return dict(
        loss=float(objective(y, t)),
        gait=int(g.sum()),
        slot=int(p.sum()),
        joint=int((g & p).sum()),
        episodes=int((g & p).reshape(-1, 2).all(1).sum()),
        first=int((g & p)[::2].sum()),
        n=len(t),
    )


@torch.no_grad()
def probe(m, batch):
    # Cross every held first state with all deadlines, no trajectory ID as input.
    x = batch[0][::2].repeat_interleave(3, 0)
    x[:, 1] = ((torch.tensor(TIMES) - 1) / 10).repeat(len(x) // 3)
    y = m(x)
    g = y[:, :2].softmax(-1).view(-1, 3, 2)
    p = y[:, 2:5].softmax(-1).view(-1, 3, 3)
    ok = (g.argmax(-1) == torch.tensor([0, 1, 1])) & (
        p.argmax(-1) == torch.tensor([1, 2, 1])
    )
    return dict(
        correct=int(ok.sum()),
        total=ok.numel(),
        trot=g[:, :, 1].mean(0).tolist(),
        fast_slot=p[:, :, 2].mean(0).tolist(),
    )


def fit(folder):
    torch.set_num_threads(1)
    splits = samples(
        torch.load(folder / "demo.pt", weights_only=True, map_location="cpu")
    )
    x, t = splits["train"]
    results = []
    for arm in ("original", "encoded"):
        for seed in SEEDS:
            torch.manual_seed(seed)
            m = model(arm)
            opt = torch.optim.Adam(m.parameters(), lr=0.003)
            first = None
            curve = []
            for k in range(max(STEPS) + 1):
                y = m(x)
                loss = objective(y, t)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite loss")
                if (
                    first is None
                    and (y[:, :2].argmax(1) == t[:, 0]).all()
                    and (y[:, 2:5].argmax(1) == t[:, 1]).all()
                ):
                    first = k
                if k in STEPS:
                    curve.append(
                        dict(
                            k=k,
                            train=measure(m, splits["train"]),
                            test=measure(m, splits["test"]),
                            probe=probe(m, splits["test"]),
                        )
                    )
                if k < max(STEPS):
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            path = folder / f"{arm}_{seed}.pt"
            save_checkpoint(path, m.state_dict())
            clone = model(arm)
            clone.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)
            )
            torch.testing.assert_close(clone(x), m(x))
            results.append(
                dict(
                    arm=arm,
                    seed=seed,
                    parameters=sum(a.numel() for a in m.parameters()),
                    first_train_perfect=first,
                    curve=curve,
                )
            )
            print(arm, seed, first, curve[-1]["test"], curve[-1]["probe"], flush=True)
    save_json(folder / "fit.json", results)


def summarize(folder):
    fit_rows = json.loads((folder / "fit.json").read_text())
    closed = json.loads((folder / "closed.json").read_text())
    if len(closed) != 18 or {(e["arm"], e["stride"], e["command"]) for e in closed} != {
        (arm, s, j)
        for arm in ("original", "encoded")
        for s in (0.0, *TEST)
        for j in range(3)
    }:
        raise ValueError("Incomplete evaluation")
    summary = {}
    for arm in ("original", "encoded"):
        trials = [e for e in closed if e["arm"] == arm]
        runs = [r for r in fit_rows if r["arm"] == arm]
        if [r["seed"] for r in runs] != list(SEEDS):
            raise ValueError("Missing seed")
        exact = [
            e["seq"] == RULE[e["command"]][0]
            and e["slots"] == [RULE[e["command"]][1]] * 2
            for e in trials
        ]
        curve = [
            dict(
                step=k,
                **{
                    key: sum(r["curve"][i]["test"][key] for r in runs)
                    for key in ("gait", "slot", "joint", "episodes")
                },
            )
            for i, k in enumerate(STEPS)
        ]
        summary[arm] = dict(
            parameters=runs[0]["parameters"],
            test=curve,
            closed_exact=sum(exact),
            physical=sum(map(physical, trials)),
            peak_error=max(e["error"] for e in trials),
            peak_drift=max(e["drift"] for e in trials),
            time_mae=mean(abs(e["elapsed"] - e["target"]) for e in trials),
            seconds=[e["elapsed"] for e in trials],
            probe=sum(r["curve"][-1]["probe"]["correct"] for r in runs),
        )
        print(arm, summary[arm])
    save_json(folder / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    (summarize if args.report else fit)(args.folder)
