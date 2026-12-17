import unittest
import torch
from go2_explore import policy, ARMS
from go2_finetune import policy as original
from go2_ablation import cycle_sample


class Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.x = torch.randn(24, 57)

    def test_distributions(self):
        ref = original("B9")
        g, p, n = ref.distributions(self.x)
        for arm in ARMS:
            m = policy(arm)
            a, b, c = m.distributions(self.x)
            for old, new in ((g, a), (p, b)):
                torch.testing.assert_close(
                    (old.logits / m.temperature).softmax(-1), new.probs
                )
                self.assertTrue(torch.equal(old.probs.argmax(-1), new.probs.argmax(-1)))
            torch.testing.assert_close(c.loc, n.loc)
            torch.testing.assert_close(c.scale, n.scale)
            torch.testing.assert_close(m.value(self.x), ref.value(self.x))

    def test_kl(self):
        m = policy("B12")
        self.assertLess(abs(m.regularizer(self.x).item()), 1e-6)
        with torch.no_grad():
            m.actor.head.bias[0] += 1
        loss = m.regularizer(self.x)
        self.assertGreater(loss.item(), 0)
        loss.backward()
        self.assertGreater(m.actor.head.bias.grad[0], 0)
        self.assertTrue(
            all(not v.requires_grad and v.grad is None for v in m.teacher.parameters())
        )

    def test_entropy(self):
        m = policy("B11")
        self.assertLess(m.regularizer(self.x).item(), 0)
        self.assertEqual(policy("B10").regularizer(self.x).item(), 0)

    def test_log_probability(self):
        m = policy("B10")
        g, p, n = m.distributions(self.x)
        _, a = cycle_sample(m, self.x, torch.Generator().manual_seed(43), False)
        z = torch.cat((a, torch.zeros(len(a), 1), torch.ones(len(a), 1)), 1)
        off = z.clone()
        off[:, 4] = 0
        expected = (
            g.log_prob(z[:, 0])
            + p.log_prob(z[:, 1])
            + n.log_prob(z[:, 2:4])[:, 0]
            - torch.log1p(-z[:, 2].tanh().square())
        )
        torch.testing.assert_close(
            m.log_prob(self.x, z) - m.log_prob(self.x, off),
            expected,
            atol=2e-5,
            rtol=1e-5,
        )
