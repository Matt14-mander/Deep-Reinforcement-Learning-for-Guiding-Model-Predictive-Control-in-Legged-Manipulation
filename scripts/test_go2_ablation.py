"""CPU regression tests for matched B1-B4 sampling and PPO likelihoods."""

import copy
import torch
import unittest
from go2_ablation import Policy, Requests
from go2_feedback_ppo import FeedbackPolicy, update


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(9)
        model = Policy()
        self.models = [copy.deepcopy(model) for _ in range(4)]
        self.obs = torch.randn(3, 57).repeat(4, 1)
        self.req = Requests(self.models, "cpu", 37)

    def test_pairing_and_ownership(self):
        held = torch.rand(12, 4)
        action = self.req.begin(self.obs, held, False)
        torch.testing.assert_close(action[:3], action[3:6])
        torch.testing.assert_close(action[6:, :3], held[6:, :3])
        torch.testing.assert_close(action[:, 3], action[:3, 3].repeat(4))
        ids = torch.stack(
            (
                torch.arange(12),
                torch.ones(12, dtype=torch.long),
                torch.zeros(12, dtype=torch.long),
            ),
            1,
        )
        applied = torch.full_like(ids, -1)
        for row in (6, 9):
            self.req.dispatch(row, action)
            applied[row] = ids[row]
        torch.testing.assert_close(action[6], action[9])
        with self.assertRaises(RuntimeError):
            self.req.dispatch(6, action)
        t = dict(identity=ids, applied_cycle_request=applied)
        self.assertEqual(self.req.check(t).sum(), 2)
        applied[6, 1] -= 1
        with self.assertRaises(RuntimeError):
            self.req.check(t)

    def test_bound_and_event_reset(self):
        from probe_go2_ablation import difference_bound

        model = self.models[0]
        with torch.no_grad():
            model.actor[-1].weight.normal_()
            h = torch.rand(100, 64) * 2 - 1
            logits = model.actor[-1](h)
            self.assertLessEqual(
                float((logits[:, 1] - logits[:, 0]).max()),
                difference_bound(model.actor[-1], 1, 0),
            )
            a = self.req.begin(self.obs, torch.zeros(12, 4), True)
            self.req.dispatch(6, a)
            b = self.req.begin(self.obs, a, True)
            self.assertEqual(self.req.latent[6, 4], 0)
            torch.testing.assert_close(b[6, :3], a[6, :3])

    def test_likelihood(self):
        model = self.models[0]
        self.req.begin(self.obs, torch.zeros(12, 4), False)
        z = self.req.latent.detach()
        actual = model.log_prob(self.obs, z)
        torch.testing.assert_close(
            actual[:6], FeedbackPolicy.log_prob(model, self.obs[:6], z[:6, :4])
        )
        actual[6:].sum().backward()
        self.assertEqual(model.actor[-1].weight.grad[:6].abs().sum(), 0)
        self.assertEqual(model.log_std.grad[0], 0)
        self.assertNotEqual(model.log_std.grad[1], 0)

    def test_update_independence(self):
        model = self.models[2]
        with torch.no_grad():
            action = self.req.begin(self.obs, torch.zeros(12, 4), False)
            self.req.dispatch(7, action)
            obs = self.obs[6:9]
            z = self.req.latent[6:9]
            log = model.log_prob(obs, z)
        other = copy.deepcopy(self.models[3].state_dict())
        update(
            model,
            torch.optim.Adam(model.parameters()),
            (obs, z, log, torch.arange(3.0), torch.zeros(3)),
        )
        for key, v in other.items():
            torch.testing.assert_close(v, self.models[3].state_dict()[key])
        self.assertFalse(
            torch.equal(model.actor[-1].weight, self.models[3].actor[-1].weight)
        )

    def test_deterministic_no_rng(self):
        before = [g.get_state() for pair in self.req.streams for g in pair]
        a = self.req.begin(self.obs, torch.zeros(12, 4), True)
        self.req.dispatch(6, a)
        torch.testing.assert_close(a[6], a[0])
        for old, g in zip(before, [g for pair in self.req.streams for g in pair]):
            self.assertTrue(torch.equal(old, g.get_state()))


if __name__ == "__main__":
    unittest.main()
