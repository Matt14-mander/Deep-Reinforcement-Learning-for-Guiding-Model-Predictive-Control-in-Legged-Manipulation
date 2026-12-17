"""Discrete exploration only. Keep continuous distributions and critic unchanged."""

import torch
from torch.distributions import Categorical, kl_divergence
from go2_ablation import Policy
from go2_finetune import policy as initialize

ARMS = ("B9", "B10", "B11", "B12")
NOVEL = (13.75, 11.0, 7.25)


class Explore(Policy):
    def distributions(self, obs):
        g, p, n = super().distributions(obs)
        return (
            Categorical(logits=g.logits / self.temperature),
            Categorical(logits=p.logits / self.temperature),
            n,
        )

    def regularizer(self, obs):
        g, p, _ = self.distributions(obs)
        if self.arm == "B11":
            return -0.01 * (g.entropy() + p.entropy()).mean()
        if self.arm == "B12":
            with torch.no_grad():
                y = self.teacher(obs)
                a, b = [
                    Categorical(logits=v / self.temperature)
                    for v in (y[:, :2], y[:, 2:5])
                ]
            return 0.1 * (kl_divergence(a, g) + kl_divergence(b, p)).mean()
        return obs.new_zeros(())


def policy(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    base = initialize("B9")
    m = Explore("zero")
    m.actor = base.actor
    m.load_state_dict(base.state_dict())
    m.arm = arm
    m.temperature = 3.0 if arm in ("B10", "B12") else 1.0
    if arm == "B12":
        m.teacher = initialize("B9").actor.requires_grad_(False)
    return m
