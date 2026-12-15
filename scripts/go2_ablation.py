"""B1-B4 policy. The last latent column indicates a sampled cycle request."""

import torch

import torch.nn.functional as F
from go2_feedback_ppo import FeedbackPolicy

GROUPS = ("B1", "B2", "B3", "B4")
TIMES = (2 + 40 / 3, 10.0, 2 + 40 / 9)


BIASES = {"original": (1.5, 2.0), "weak": (0.2, 0.2), "zero": (0.0, 0.0)}


class Policy(FeedbackPolicy):
    def __init__(self, initialization="original"):
        super().__init__()
        self.set_bias(initialization)

    @torch.no_grad()
    def set_bias(self, name):
        gait, period = BIASES[name]
        self.actor[-1].bias[0] = gait
        self.actor[-1].bias[3] = period

    def act(self, obs, deterministic=False):
        raise RuntimeError("Use Requests.begin and dispatch for event-aware rollouts")

    def log_prob(self, obs, latent):
        gait, period, normal = self.distributions(obs)
        z = latent[:, 2:4]
        lp = normal.log_prob(z) - 2 * (0.6931471805599453 - z - F.softplus(-2 * z))
        cycle = (
            gait.log_prob(latent[:, 0].long())
            + period.log_prob(latent[:, 1].long())
            + lp[:, 0]
        )
        return lp[:, 1] + latent[:, 4] * cycle


def cycle_sample(policy, obs, generator, det):
    g, p, n = policy.distributions(obs)

    def category(d):
        return (
            d.logits.argmax(-1)
            if det
            else torch.multinomial(d.probs, 1, generator=generator).squeeze(-1)
        )

    a, b = category(g), category(p)
    z = n.loc[:, 0]
    if not det:
        z = z + n.scale[:, 0] * torch.randn(
            z.shape, device=z.device, generator=generator
        )
    return torch.stack((2 * a - 1, z.tanh(), b - 1), 1), torch.stack((a, b, z), 1)


class Requests:
    def __init__(self, policies, device, seed):
        self.models = policies
        self.streams = [
            [
                torch.Generator(device=device).manual_seed(seed + offset)
                for offset in (100, 200)
            ]
            for _ in policies
        ]

    def begin(self, obs, held, det):
        self.obs = obs.clone()
        self.det = det
        self.latent = obs.new_zeros(len(obs), 5)
        actions = held.clone()
        for i, model in enumerate(self.models):
            sl = slice(i * 3, i * 3 + 3)
            n = model.distributions(obs[sl])[2]
            z = n.loc[:, 1]
            if not det:
                z = z + n.scale[:, 1] * torch.randn(
                    z.shape, device=z.device, generator=self.streams[i][0]
                )
            self.latent[sl, 3] = z
            actions[sl, 3] = z.tanh()
            if i % 4 < 2:
                actions[sl, :3], self.latent[sl, :3] = cycle_sample(
                    model, obs[sl], self.streams[i][1], det
                )
                self.latent[sl, 4] = 1
        return actions

    def dispatch(self, row, actions):
        # Called inside CycleClock.prepare only after contact and finish checks.
        if row % 12 < 6:
            return
        if self.latent[row, 4]:
            raise RuntimeError("Duplicate cycle within policy interval")
        i = row // 3
        action, latent = cycle_sample(
            self.models[i], self.obs[row : row + 1], self.streams[i][1], self.det
        )
        actions[row, :3] = action[0]
        self.latent[row, :3] = latent[0]
        self.latent[row, 4] = 1

    def check(self, transition):
        applied = (transition["identity"] == transition["applied_cycle_request"]).all(
            -1
        )
        if not torch.equal(
            applied.view(-1, 12)[:, 6:], self.latent[:, 4].reshape(-1, 12)[:, 6:].bool()
        ):
            raise RuntimeError("Event and PPO mask disagree")
        if not torch.equal(
            transition["identity"][:, 0],
            torch.arange(len(applied), device=applied.device),
        ):
            raise RuntimeError("Invalid row")
        return applied
