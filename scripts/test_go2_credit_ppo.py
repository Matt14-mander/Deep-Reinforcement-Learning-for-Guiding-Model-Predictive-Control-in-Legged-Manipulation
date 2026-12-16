import unittest
import torch
from go2_credit_ppo import credit, update
from go2_ablation import Policy
from test_go2_feedback import feedback


class Tests(unittest.TestCase):
    def setUp(self):
        ids = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1]])[:, None]
        d = torch.tensor([0, 1, 0, 0]).bool()[:, None]
        t = torch.zeros_like(d)
        r = torch.tensor([1.0, 2.0, 30.0, 40.0])[:, None]
        self.batch = [ids, d, t, ~t, r, r * 0, r * 0 + 10, r * 0]

    def test_owner(self):
        a, events = credit(self.batch, False)
        self.assertAlmostEqual(float(a[0]), 1 + 0.99 * 0.95 * 2, places=5)
        self.assertAlmostEqual(float(a[1]), 2.0)
        self.assertAlmostEqual(float(a[-1]), 49.9, places=5)
        self.assertTrue(events[-1]["cut"])
        with self.assertRaises(ValueError):
            credit(self.batch, True)
        self.batch[2][-1] = True
        b, _ = credit(self.batch, True)
        torch.testing.assert_close(a, b)

    def test_wrong_episode_or_target(self):
        for k in [0, 7]:
            batch = [a.clone() for a in self.batch]
            batch[k][1] += 1
            with self.assertRaises(ValueError):
                credit(batch, False)

    def test_padding_independence(self):
        torch.manual_seed(37)
        import copy

        ref = Policy("zero")
        x = torch.randn(6, 3, 57)
        z = torch.zeros(6, 3, 5)
        z[1:4, :, 4] = 1
        r = torch.randn(6, 3)
        d = torch.zeros_like(r, dtype=torch.bool)
        ids = torch.tensor([[[j, 0, i] for j in range(3)] for i in range(6)])
        mask = ids[:, :, 2] < 4
        old = ref.log_prob(x.flatten(0, 1), z.flatten(0, 1)).detach().reshape_as(r)
        for arm in ("B4", "B5"):
            out = []
            for shift in (0.0, 100.0):
                m = copy.deepcopy(ref)
                batch = x, z, r + (~mask) * shift, d, d, x, ids, r * 0, mask, old
                out.append(
                    update(
                        m,
                        torch.optim.Adam(m.parameters(), lr=0.0003),
                        arm,
                        batch,
                        feedback.generalized_advantage,
                        True,
                    )
                )
            self.assertEqual(out[0], out[1])
