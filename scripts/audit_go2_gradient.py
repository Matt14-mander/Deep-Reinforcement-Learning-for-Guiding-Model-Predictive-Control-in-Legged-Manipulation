"""Decompose the first PPO surrogate gradient at the behavior policy."""

import argparse
import copy
import json
from pathlib import Path
import torch
from go2_feedback_ppo import FeedbackPolicy, update


def decompose(folder, checkpoint):
    data = torch.load(folder / "transitions.pt", map_location="cpu", weights_only=True)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    summary = json.loads((folder / "summary.json").read_text())
    if state["iteration"] != summary["checkpoint_iteration"]:
        raise ValueError("Wrong behavior iteration")
    policy = FeedbackPolicy()
    policy.load_state_dict(state["policy"])
    obs = data["observations"].flatten(0, 1)
    latent = data["latent"].flatten(0, 1)
    adv = data["normalized_advantage"].flatten()
    mask = torch.zeros_like(data["advantage"], dtype=torch.bool)
    events = json.loads((folder / "events.json").read_text())
    for e in events:
        t, b = e["step"], e["env"]
        if mask[t, b] or data["identity"][t, b].tolist() != e["identity"]:
            raise ValueError("Event ownership mismatch")
        mask[t, b] = True
    if not (
        torch.isfinite(adv).all()
        and len(events) == summary["effective_cycle_decisions"]
    ):
        raise ValueError("Incomplete events or nonfinite advantage")
    window = summary["advantage_block_steps"]
    spans = []
    for start in range(0, len(mask), window):
        selector = torch.zeros_like(mask)
        selector[start : start + window] = True
        block = data["advantage"][selector]
        normalized = (block - block.mean()) / block.std(unbiased=False).clamp_min(1e-6)
        if not torch.allclose(
            normalized, data["normalized_advantage"][selector], atol=1e-5
        ):
            raise ValueError("Advantage normalization mismatch")
        spans.append((start, selector.flatten()))
    mask = mask.flatten()
    if not torch.allclose(
        policy.log_prob(obs, latent), data["log_prob"].flatten(), atol=2e-5, rtol=0
    ):
        raise ValueError("Not the sampled policy")
    gait, period, normal = policy.distributions(obs)
    report = dict(
        iteration=state["iteration"],
        environments=obs.shape[0] // len(data["advantage"]),
        requests=len(mask),
        effective=int(mask.sum()),
        heads={},
    )
    parameters = list(policy.actor.parameters()) + [policy.log_std]
    for name, log in (
        ("gait", gait.log_prob(latent[:, 0])),
        ("period", period.log_prob(latent[:, 1])),
        ("stride", normal.log_prob(latent[:, 2:])[:, 0]),
    ):
        # At ratio=1 the clip is inactive. Same denominator in all terms.
        def gradient(select):
            grads = torch.autograd.grad(
                (log * adv * select).mean(),
                parameters,
                retain_graph=True,
                allow_unused=True,
            )
            return torch.cat(
                [
                    (torch.zeros_like(p) if g is None else g).flatten()
                    for p, g in zip(parameters, grads)
                ]
            )

        def cosine(x, y):
            return (
                torch.nn.functional.cosine_similarity(x, y, dim=0).item()
                if x.norm() * y.norm() > 0
                else None
            )

        def measure(selector):
            scale = selector.numel() / selector.sum()
            applied = scale * gradient(mask & selector)
            other = scale * gradient(~mask & selector)
            full = scale * gradient(selector)
            if not torch.allclose(applied + other, full, atol=1e-6, rtol=1e-5):
                raise ValueError("Gradient reconstruction failed")
            return dict(
                effective_norm=applied.norm().item(),
                other_norm=other.norm().item(),
                total_norm=full.norm().item(),
                cosine_effective_other=cosine(applied, other),
                cosine_effective_total=cosine(applied, full),
            )

        report["heads"][name] = measure(torch.ones_like(mask))
        report["heads"][name]["blocks"] = [
            dict(
                start=start,
                requests=int(sel.sum()),
                effective=int((mask & sel).sum()),
                **measure(sel)
            )
            for start, sel in spans
        ]
    # Each probe starts from identical Adam moments. Keep the joint ratio,
    # critic and CoM residual intact. Only mask direct actor output gradients.
    if not mask.any():
        raise ValueError("No effective probes")
    report["replay"] = []
    probe = obs[mask]

    def probability(model):
        with torch.no_grad():
            return model.distributions(probe)[0].probs[:, 1].mean().item()

    class ProbePolicy(FeedbackPolicy):
        def log_prob(self, obs, latent):
            # Preserve the exact joint likelihood (including tanh Jacobian).
            # Omit only the unwanted score gradients, including stride log_std.
            if not self.blocked.any():
                return super().log_prob(obs, latent)
            joint = super().log_prob(obs, latent).detach()
            gait, period, normal = self.distributions(obs)
            cycle = (
                gait.log_prob(latent[:, 0])
                + period.log_prob(latent[:, 1])
                + normal.log_prob(latent[:, 2:])[:, 0]
            )
            residual = normal.log_prob(latent[:, 2:])[:, 1]
            return (
                joint
                + torch.where(self.blocked, 0.0, cycle - cycle.detach())
                + (residual - residual.detach())
            )

    for start, sel in spans:
        batch = (
            obs[sel],
            latent[sel],
            data["log_prob"].flatten()[sel],
            data["advantage"].flatten()[sel],
            data["returns"].flatten()[sel],
        )
        result = dict(
            start=start, effective=int(mask[sel].sum()), before=probability(policy)
        )
        for restored in (True, False):
            scores = {}
            for mode in ("joint", "boundary", "no_cycle_gradient"):
                clone = ProbePolicy()
                clone.load_state_dict(state["policy"])
                clone.blocked = {
                    "joint": torch.zeros_like(mask[sel]),
                    "boundary": ~mask[sel],
                    "no_cycle_gradient": torch.ones_like(mask[sel]),
                }[mode]
                optimizer = torch.optim.Adam(
                    clone.parameters(), lr=state["optimizer"]["param_groups"][0]["lr"]
                )
                if restored:
                    optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
                update(clone, optimizer, batch)
                scores[mode] = probability(clone)
            if (
                not result["effective"]
                and scores["boundary"] != scores["no_cycle_gradient"]
            ):
                raise ValueError("Gradient leaked from a non-boundary request")
            result["restored" if restored else "fresh"] = scores
        report["replay"].append(result)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sample", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(decompose(args.sample, args.checkpoint), indent=2, allow_nan=False)
    )
