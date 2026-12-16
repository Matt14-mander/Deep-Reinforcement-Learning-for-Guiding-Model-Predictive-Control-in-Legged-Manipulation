"""Change only time remaining in the first real decision states."""

import argparse
from pathlib import Path
import torch
from go2_ablation import TIMES, Policy
from go2_feedback_training import save_json


@torch.no_grad()
def probe(folder):
    x, z, *_ = torch.load(
        folder / "gate_batch.pt", map_location="cpu", weights_only=True
    )
    if z[:4, :, 4].any() or not z[4, :, 4].all():
        raise ValueError("Unexpected first event")
    states = x[4].repeat(3, 1)
    states[:, 1] = ((torch.tensor(TIMES) - 1) / 10).repeat_interleave(9)
    rows = []
    for arm in ("B4", "B5", "B6"):
        for it in (1, 4, 8, 12):
            m = Policy()
            m.load_state_dict(
                torch.load(
                    folder / f"{arm}_{it:02d}.pt", map_location="cpu", weights_only=True
                )["policy"]
            )
            g, p, _ = m.distributions(states)
            a = g.probs[:, 1].view(3, 9).mean(1)
            b = p.probs[:, 2].view(3, 9).mean(1)
            rows.append(
                dict(
                    arm=arm,
                    it=it,
                    trot=a.tolist(),
                    fast_slot=b.tolist(),
                    trot_delta_pp=float(100 * (a[2] - a[0])),
                    fast_delta_pp=float(100 * (b[2] - b[0])),
                )
            )
            print(
                arm,
                it,
                round(rows[-1]["trot_delta_pp"], 3),
                round(rows[-1]["fast_delta_pp"], 3),
            )
    save_json(folder / "command_probe.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    probe(p.parse_args().folder)
