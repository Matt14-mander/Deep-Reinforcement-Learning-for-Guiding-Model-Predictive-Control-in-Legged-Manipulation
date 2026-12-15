"""Conservative upper bounds on the deterministic gait/slot switches."""

import argparse
from pathlib import Path
import json
import torch
from go2_ablation import Policy


def difference_bound(layer, challenger, incumbent):
    # Hidden tanh coordinates lie in [-1,1]. This relaxation may not be tight.
    w = layer.weight.double()
    b = layer.bias.double()
    return float(
        b[challenger] - b[incumbent] + (w[challenger] - w[incumbent]).abs().sum()
    )


@torch.no_grad()
def inspect(folder):
    report = []
    task = json.loads((folder / "task.json").read_text())
    for update in sorted(
        folder.glob("update_*.json"), key=lambda p: int(p.stem.split("_")[1])
    ):
        iteration = int(update.stem.split("_")[1])
        for name in task["groups"]:
            state = torch.load(
                folder / f"{name}_{iteration:04d}.pt",
                map_location="cpu",
                weights_only=True,
            )
            if (
                state["group"] != name
                or state["iteration"] != iteration
                or json.loads(json.dumps(state["task"])) != task
            ):
                raise ValueError("Checkpoint mismatch")
            model = Policy()
            model.load_state_dict(state["policy"])
            if not isinstance(model.actor[-2], torch.nn.Tanh):
                raise ValueError("Expected bounded hidden features")
            layer = model.actor[-1]
            gait = difference_bound(layer, 1, 0)
            period = max(difference_bound(layer, i, 3) for i in (2, 4))
            report.append(
                dict(
                    group=name,
                    iteration=iteration,
                    trot_minus_crawl_upper=gait,
                    alternative_minus_middle_upper=period,
                    always_crawl=gait < 0,
                    always_middle=period < 0,
                )
            )
    if not report:
        raise ValueError("No complete update")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    output = json.dumps(inspect(folder), indent=2, allow_nan=False)
    (folder / "bounds.json").write_text(output)
    print(output)
