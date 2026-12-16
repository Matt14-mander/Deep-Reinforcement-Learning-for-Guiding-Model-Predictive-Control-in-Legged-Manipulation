"""Two categorical heads, fixed continuous actions, identical 57-D input."""

import torch
from torch import nn
from go2_ablation import Policy, TIMES

RULE = (("CC", 1), ("TC", 2), ("TT", 1))
TRAIN = (-0.6, -0.3, 0.0, 0.3, 0.6)
TEST = (-0.45, 0.45)


class Encoded(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(1, 8), nn.Tanh())
        self.state = nn.Linear(56, 57)
        self.fuse = nn.Linear(8, 57, bias=False)
        self.head = nn.Linear(57, 7)
        with torch.no_grad():
            self.state.weight.copy_(
                torch.cat((base[0].weight[:57, :1], base[0].weight[:57, 2:]), 1)
            )
            self.state.bias.copy_(base[0].bias[:57])
            self.head.weight.zero_()
            self.head.bias.zero_()

    def forward(self, x):
        h = self.state(torch.cat((x[..., :1], x[..., 2:]), -1))
        return self.head(torch.tanh(h + self.fuse(self.time(x[..., 1:2]))))


def model(arm):
    base = Policy("zero").actor
    if arm == "original":
        return base
    if arm == "encoded":
        return Encoded(base)
    raise ValueError(arm)
