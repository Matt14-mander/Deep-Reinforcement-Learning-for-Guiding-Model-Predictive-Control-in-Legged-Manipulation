"""Run the frozen policy and paired controls, or audit a completed run offline."""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(root):
    sample = read(root / "sample/summary.json")
    events = read(root / "sample/events.json")
    paired = read(root / "paired/summary.json")
    require(sample["historical_replay"] is False and sample["checkpoint_iteration"] == 12
            and sample["probe_iterations"] == [1, 4, 8, 12], "Wrong policy or probes")
    require(sample["transitions"] == 1536 and sample["advantage_block_steps"] == 96,
            "Expected eight environments, 192 steps, 96-step GAE blocks")
    require(len(events) == sample["effective_cycle_decisions"] > 0, "Missing cycle events")
    seen = set()
    groups = {"all": events, "above_30mm": [], "at_most_30mm": []}
    for event in events:
        key = tuple(event["identity"])
        require(key not in seen and key[0] == event["env"], "Duplicate or mismatched event")
        seen.add(key)
        require(event["gait"] in ("crawl", "trot") and event["period_slot"] in range(3),
                "Unexpected executed action")
        require(math.isfinite(event["normalized_advantage"]), "Invalid advantage")
        for i in ("1", "4", "8", "12"):
            probs = event["fixed_observation_probability"][i]
            for head, size in (("gait", 2), ("period", 3)):
                values = probs[head]
                require(len(values) == size and all(0 <= x <= 1 for x in values)
                        and abs(sum(values)-1) < 1e-5, "Invalid probabilities")
        groups["above_30mm" if event["remaining_mm"] > 30 else "at_most_30mm"].append(event)
    result = dict(frozen_iteration=12, historical_replay=False, transitions=sample["transitions"],
                  effective=len(events), effective_fraction=len(events)/sample["transitions"],
                  submitted_trot=sample["submitted_trot_count"], groups={})
    for name, rows in groups.items():
        if not rows:
            result["groups"][name] = {"n": 0}
            continue
        group = dict(n=len(rows), probes={}, executed={})
        for i in ("1", "4", "8", "12"):
            probs = [r["fixed_observation_probability"][i] for r in rows]
            group["probes"][i] = dict(trot=mean(p["gait"][1] for p in probs),
                period=[mean(p["period"][j] for p in probs) for j in range(3)])
        for gait in ("crawl", "trot"):
            selected = [r for r in rows if r["gait"] == gait]
            group["executed"][gait] = dict(n=len(selected),
                slots=[sum(r["period_slot"] == j for r in selected) for j in range(3)],
                mean_normalized_advantage=mean(r["normalized_advantage"] for r in selected) if selected else None)
        result["groups"][name] = group
    require(len(paired["episodes"]) == 6, "Missing paired episodes")
    result["crawl_minus_trot_then_crawl"] = []
    for goal in (32, 40, 48):
        arms = {r["controller"]: r for r in paired["episodes"] if r["target_mm"] == goal}
        a, b = arms["crawl_only"], arms["trot_then_crawl"]
        valid = all(r["arrived"] and not r["failed"] and not r["truncated"] for r in (a,b))
        delta = {k: v-b["discounted_components"][k] for k,v in a["discounted_components"].items()}
        gap = a["discounted_return"]-b["discounted_return"]
        require(abs(sum(delta.values())-gap) < 1e-4, "Reward components do not reconcile")
        result["crawl_minus_trot_then_crawl"].append(dict(goal_mm=goal, both_arrived=valid,
            extra_seconds=a["elapsed_s"]-b["elapsed_s"], discounted_gap=gap, components=delta))
    return result


def run(args):
    from go2_feedback_training import load_checkpoint
    from go2_feedback_ppo import FeedbackPolicy
    paths = []
    for i in (1, 4, 8, 12):
        path = args.run / f"feedback_{i:04d}.pt"
        state = load_checkpoint(path)
        require(state["iteration"] == i, f"Wrong iteration inside {path}")
        FeedbackPolicy().load_state_dict(state["policy"])
        if i > 1:
            require(state["training_task"]["rollout_steps"] == 96, "Unexpected rollout length")
        paths.append(str(path.resolve()))
        print("checkpoint OK", path, flush=True)
    args.output.mkdir(parents=True, exist_ok=False)
    for mode in ("sample", "paired"):
        command = [sys.executable, "-u", str(Path(__file__).with_name("diagnose_go2_feedback_ppo.py")),
                   "--mode", mode, "--headless", "--device", args.device, "--output", str(args.output/mode)]
        if mode == "sample":
            command.extend(["--steps", "192", "--checkpoints", *paths])
        started = time.monotonic()
        child = subprocess.Popen(command, env=dict(os.environ, PYTHONFAULTHANDLER="1"))
        print(f"Started {mode} PID={child.pid}", flush=True)
        while True:
            try:
                rc = child.wait(timeout=60)
                break
            except subprocess.TimeoutExpired:
                print(f"{mode} PID={child.pid} alive, elapsed={time.monotonic()-started:.0f}s", flush=True)
        require(rc == 0 and (args.output/mode/"summary.json").is_file(),
                f"{mode} exit={rc}, verify child log and summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if not args.report_only:
        if not args.run:
            parser.error("--run is required for sampling")
        run(args)
    report = json.dumps(audit(args.output), indent=2, allow_nan=False)
    if not args.report_only:
        (args.output/"diagnosis.json").write_text(report, encoding="utf-8")
    print(report)
