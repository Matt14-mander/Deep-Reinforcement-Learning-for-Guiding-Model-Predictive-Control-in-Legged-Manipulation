"""Validate checkpoint ownership, episode clocks and paired timing evaluations."""

from pathlib import Path
import argparse, json, math, csv
import torch
from compare_go2_initialization import command_probe
from report_go2_ablation import read, summarize
from probe_go2_ablation import inspect

MILESTONES = (1, 4, 8, 12)
PRIOR = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_init_2026-12-15"


def validate_events(events, results, task):
    seen = set()
    choices = [[] for _ in results]
    for e in events:
        row = e["row"]
        key = tuple(e["identity"])
        if not 0 <= row < len(results) or key in seen or key != (row, 0, e["step"]):
            raise ValueError("Unexpected identity in first evaluation episode")
        if not 0 <= e["step"] < task["hz"] * results[row][
            "elapsed"
        ] or not math.isclose(e["target"], task["times"][row % 3], abs_tol=1e-5):
            raise ValueError("Event outside target episode")
        a = e["action"]
        if a[0] not in (-1, 1) or a[2] not in (-1, 0, 1):
            raise ValueError("Invalid discrete action")
        choices[row].append(("trot" if a[0] > 0 else "crawl", int(a[2] + 1)))
        seen.add(key)
    for r, ev in zip(results, choices):
        if (
            len(r["slots"]) != len(r["gaits"])
            or list(zip(r["gaits"], r["slots"])) != ev
        ):
            raise ValueError("Schedule and event mismatch")


def evaluate(folder, iteration, task, ref):
    state = torch.tensor(
        read(folder / f"initial_{iteration}.json"), dtype=torch.float64
    )
    if state.shape != (3 * len(task["groups"]), 37):
        raise ValueError("Invalid initial state")
    torch.testing.assert_close(state, ref, atol=2e-6, rtol=0)
    rows = read(folder / f"evaluation_{iteration}.json")
    validate_events(read(folder / f"decisions_{iteration}.json"), rows, task)
    report = summarize(folder, iteration)
    for j, (name, g) in enumerate(report["evaluation"].items()):
        sub = rows[j * 3 : j * 3 + 3]
        times = g["elapsed_s"]
        g.update(
            slots=[r["slots"] for r in sub],
            endpoint_errors_mm=[r["error_mm"] for r in sub],
            drift_mm=[r["drift_mm"] for r in sub],
            stable_ticks=[r["stable"] for r in sub],
            time_errors_s=[r["time_error"] for r in sub],
            slow_minus_fast_s=times[0] - times[2] if g["physical_pass"] else None,
            ordered=g["physical_pass"] and times[0] > times[1] > times[2],
            matches_rule=[r["gaits"] for r in sub]
            == [["crawl"] * 2, ["trot", "crawl"], ["trot"] * 2],
        )
    return report


def report(folder):
    task = read(folder / "task.json")
    rounds = sorted(int(f.stem.split("_")[1]) for f in folder.glob("update_*.json"))
    if not rounds or rounds != list(range(1, len(rounds) + 1)):
        raise ValueError("No completed update or missing updates")
    bounds = {(r["iteration"], r["group"]): r for r in inspect(folder)}
    out = dict(task=task, updates=rounds[-1], training=[], probes={}, evaluations={})
    ref = None
    for k in rounds:
        stats = read(folder / f"update_{k}.json")
        phys = read(folder / f"physical_{k}.json")
        events = read(folder / f"events_{k}.json")
        if [g["group"] for g in stats["stats"]] != task["groups"]:
            raise ValueError("Wrong model order")
        for j, g in enumerate(stats["stats"]):
            ev = [e for e in events if e["row"] // 3 == j]
            ep = [e for e in phys["episodes"] if e["row"] // 3 == j]
            if g["effective"] != len(ev) or any(
                sum(x[field] for x in ep) != g[key]
                for key, field in (
                    ("success", "success"),
                    ("failed", "failed"),
                    ("timeouts", "timeout"),
                )
            ):
                raise ValueError("Counts do not match physical episodes")
            g.update(
                trot=sum(e["action"][0] > 0 for e in ev),
                slots=[sum(e["action"][2] == s for e in ev) for s in (-1, 0, 1)],
                peak_mm=max(phys["peak_mm"][3 * j : 3 * j + 3]),
            )
        out["training"].append(stats)
        if k not in MILESTONES:
            continue
        out["probes"][k] = {}
        for group in task["groups"]:
            probe = command_probe(folder, group, k)
            out["probes"][k][group] = {**bounds[k, group], **probe}
        if (folder / f"evaluation_{k}.json").exists():
            if ref is None:
                ref = torch.tensor(
                    read(folder / f"initial_{k}.json"), dtype=torch.float64
                )
            out["evaluations"][k] = evaluate(folder, k, task, ref)
    if task == read(PRIOR / "task.json"):
        out["first_round_exact_replay"] = read(folder / "events_1.json") == read(
            PRIOR / "events_1.json"
        )
        out["first_round_max_policy_difference"] = max(
            float(
                (
                    value
                    - torch.load(
                        PRIOR / f"{name}_0001.pt", map_location="cpu", weights_only=True
                    )["policy"][key]
                )
                .abs()
                .max()
            )
            for name in task["groups"]
            for key, value in torch.load(
                folder / f"{name}_0001.pt", map_location="cpu", weights_only=True
            )["policy"].items()
        )
    return out


def export(folder, out):
    (folder / "milestones.json").write_text(json.dumps(out, allow_nan=False, indent=2))
    print("updates", out["updates"], "evaluated", list(out["evaluations"]))
    print(
        "first update replay",
        out.get("first_round_exact_replay"),
        out.get("first_round_max_policy_difference"),
    )
    with (folder / "comparison.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "iteration",
                "group",
                "slow_s",
                "medium_s",
                "fast_s",
                "time_mae_s",
                "physical",
                "slow_minus_fast_s",
                "gaits",
                "slots",
                "peak_drift_mm",
                "mean_error_mm",
                "trot_fast_minus_slow_pp",
            ]
        )
        for k, r in out["evaluations"].items():
            for name, g in r["evaluation"].items():
                codes = [
                    "".join("T" if x == "trot" else "C" for x in seq.split("/") if x)
                    for seq in g["schedules"]
                ]
                slots = ["".join(str(x) for x in seq) for seq in g["slots"]]
                line = [
                    k,
                    name,
                    *g["elapsed_s"],
                    g["time_mae_s"],
                    g["physical_pass"],
                    g["slow_minus_fast_s"],
                    " ".join(codes),
                    " ".join(slots),
                    g["peak_drift_mm"],
                    g["mean_error_mm"],
                    out["probes"][k][name]["fast_minus_slow_pp"],
                ]
                writer.writerow(line)
                print(*[round(v, 3) if isinstance(v, float) else v for v in line])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--require-complete", action="store_true")
    args = p.parse_args()
    data = report(args.folder)
    export(args.folder, data)
    if args.require_complete and set(data["evaluations"]) != set(MILESTONES):
        raise SystemExit("Missing deterministic episodes")
