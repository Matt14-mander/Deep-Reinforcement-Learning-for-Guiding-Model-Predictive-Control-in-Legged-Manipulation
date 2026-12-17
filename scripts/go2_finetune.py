"""Matched initialization and deterministic retention checks for B6-B9."""

from pathlib import Path
import json
import torch
from go2_ablation import Policy, TIMES
from go2_bc import RULE, Encoded

ARMS = ("B6", "B7", "B8", "B9")
BC = Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_bc_2026-12-16"


def policy(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(37)
        m = Policy("zero")
        name = "original"
        if arm in ("B7", "B9"):
            m.actor = Encoded(m.actor)
            name = "encoded"
        if arm in ("B8", "B9"):
            m.actor.load_state_dict(
                torch.load(BC / f"{name}_37.pt", weights_only=True, map_location="cpu")
            )
        return m


def assess(rows, arms=ARMS, times=TIMES):
    if len(rows) != 12:
        raise ValueError("Missing trial")
    out = []
    for i, e in enumerate(rows):
        seq, slot = RULE[i % 3]
        if (
            e["row"] != i
            or e["arm"] != arms[i // 3]
            or abs(e["target"] - times[i % 3]) > 1e-5
        ):
            raise ValueError("Wrong trial")
        expected = [[int(g == "T"), slot] for g in seq]
        out.append(
            dict(
                arm=e["arm"],
                target=e["target"],
                seconds=e["elapsed"],
                schedule="".join("CT"[int(g)] + str(int(p)) for g, p in e["actions"]),
                exact=e["actions"] == expected,
                physical=e["success"]
                and not e["timeout"]
                and e["stable"] >= 50
                and e["load"] > 5
                and e["error"] <= 4
                and e["drift"] <= 10,
            )
        )
    return out


def gate(path, arms=ARMS):
    read = lambda name: json.loads((path / name).read_text())
    ref = torch.tensor(read("initial_0.json"), dtype=torch.float64)
    torch.testing.assert_close(
        ref,
        torch.tensor(read("initial_1.json"), dtype=torch.float64),
        atol=2e-6,
        rtol=0,
    )
    for it in [0, 1]:
        rows = assess(read(f"eval_{it}.json"), arms)
        if not all(
            e["physical"] and ((arms == ARMS and i < 6) or e["exact"])
            for i, e in enumerate(rows)
        ):
            raise ValueError("Deterministic retention gate rejected")
    u = read("update_1.json")
    if [s["arm"] for s in u["stats"]] != list(arms) or not all(
        s["cut_events"] == 0 and s["descent_dot"] > 0 and s["probability_delta"] > 1e-7
        for s in u["stats"]
    ):
        raise ValueError("First update rejected")
    print("PASS deterministic retention gate", flush=True)
