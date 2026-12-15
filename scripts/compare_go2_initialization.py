"""Compare one matched PPO update against the archived seed-37 original arm."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from report_go2_ablation import read, summarize, GROUPS
from probe_go2_ablation import inspect
from go2_ablation import BIASES, Policy, TIMES
import torch

ORIGINAL = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_b1b4_2026-12-15"


@torch.no_grad()
def command_probe(folder, key, iteration=1):
    # Matched pre-decision states from three previously recorded 40 mm rows.
    sample = ORIGINAL.parent / "go2_reward_audit_2026-12-15/sample/transitions.pt"
    batch = torch.load(sample, map_location="cpu", weights_only=True)
    x = batch["observations"][4, [1, 4, 7]].clone()
    if not ((x[:, 0] - 0.4).abs() < 0.01).all():
        raise ValueError("Unexpected 40 mm probe")
    # After four 250 ms intervals, just before the first cycle request.
    obs = x.repeat(3, 1)
    obs[:, 1] = ((torch.tensor(TIMES) - 1) / 10).repeat_interleave(len(x))
    policy = Policy()
    policy.load_state_dict(
        torch.load(folder / f"{key}_{iteration:04d}.pt", map_location="cpu", weights_only=True)[
            "policy"
        ]
    )
    gait, period, _ = policy.distributions(obs)
    prob = gait.probs[:, 1].reshape(3, -1)
    diff = 100 * (prob[-1] - prob[0])
    return dict(
        mean_trot_probability=prob.mean(1).tolist(),
        fast_minus_slow_pp=float(diff.mean()),
        fast_minus_slow_range_pp=[float(diff.min()), float(diff.max())],
        mean_fast_period_probability=period.probs[:, 2].reshape(3, -1).mean(1).tolist(),
        gait_switches=int(
            (gait.logits.argmax(-1).reshape(3, -1).diff(dim=0) != 0).sum()
        ),
    )


def collect(folder):
    task = read(folder / "task.json")
    baseline = read(ORIGINAL / "task.json")
    if any(task[k] != baseline[k] for k in baseline if k != "groups"):
        raise ValueError("Archived comparison requires matched seed, task and steps")
    summary = summarize(folder)
    if summary["updates"] != 1:
        raise ValueError("Expected a single update")
    variants = task.get("initializations", {"original": BIASES["original"]})
    bounds = {r["group"]: r for r in inspect(folder)}
    events = read(folder / "events_1.json")
    physical = (
        read(folder / "physical_1.json")
        if (folder / "physical_1.json").exists()
        else None
    )
    eval_rows = read(folder / "evaluation.json")
    output = {}
    for name, bias in variants.items():
        if tuple(bias) != BIASES[name]:
            raise ValueError("Bias configuration mismatch")
        groups = {}
        for arm in GROUPS:
            key = f"{name}_{arm}" if "initializations" in task else arm
            i = task["groups"].index(key)
            ev = [e for e in events if e["row"] // 3 == i]
            train = summary["training"][key]
            evaluation = summary["evaluation"][key]
            bound = bounds[key]
            if (
                bound["always_crawl"]
                and any("trot" in gait for gait in evaluation["schedules"])
            ) or (
                bound["always_middle"]
                and any(
                    slot != 1
                    for row in eval_rows
                    if row["group"] == key
                    for slot in row["slots"]
                )
            ):
                raise ValueError("Physical rollout conflicts with logit bounds")
            peak = None
            if physical:
                ended = [e for e in physical["episodes"] if e["row"] // 3 == i]
                peak = max(physical["peak_mm"][3 * i : 3 * i + 3])
                for k, j in (
                    ("success", "success"),
                    ("failed", "failed"),
                    ("timeouts", "timeout"),
                ):
                    if train[k] != sum(e[j] for e in ended):
                        raise ValueError("Inconsistent training outcomes")
                if any(
                    e["success"]
                    and (e["stable"] < 50 or e["min_load"] <= 5 or e["error_mm"] > 4)
                    for e in ended
                ):
                    raise ValueError("Success violates physical gate")
            groups[arm] = dict(
                eval_slots=[r["slots"] for r in eval_rows if r["group"] == key],
                training=train,
                probe=command_probe(folder, key),
                training_peak_mm=peak,
                slot_histogram=[
                    sum(int(e["action"][2] + 1) == slot for e in ev)
                    for slot in range(3)
                ],
                evaluation=evaluation,
                always_crawl=bound["always_crawl"],
                always_middle=bound["always_middle"],
            )
        totals = {
            k: sum(g["training"][k] for g in groups.values())
            for k in ("effective", "trot", "success", "failed", "timeouts")
        }
        results = [g["evaluation"] for g in groups.values()]
        output[name] = dict(
            initial_trot=1 / (1 + math.exp(bias[0])),
            initial_middle=1 / (1 + 2 * math.exp(-bias[1])),
            training=totals,
            eval_arrivals=sum(r["arrivals"] for r in results),
            eval_peak_mm=max(r["peak_drift_mm"] for r in results),
            eval_mae_s=(
                mean(r["time_mae_s"] for r in results)
                if all(r["arrivals"] == 3 for r in results)
                else None
            ),
            eval_physical=all(r["physical_pass"] for r in results),
            groups=groups,
        )
    return output


def compare(folder):
    results = collect(folder)
    if "original" not in results:
        results = {**collect(ORIGINAL), **results}
    if set(results) != set(BIASES):
        raise ValueError("Supply weak and zero, optionally original")
    for name, r in results.items():
        print(name, {k: v for k, v in r.items() if k != "groups"})
        for arm, g in r["groups"].items():
            a = g["evaluation"]
            print(
                arm,
                g["training"]["trot"],
                g["slot_histogram"],
                g["training_peak_mm"],
                g["always_crawl"],
                g["always_middle"],
                a["schedules"],
                a["elapsed_s"],
                a["time_mae_s"],
            )
    (folder / "comparison.json").write_text(
        json.dumps(results, indent=2, allow_nan=False)
    )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    compare(p.parse_args().folder)
