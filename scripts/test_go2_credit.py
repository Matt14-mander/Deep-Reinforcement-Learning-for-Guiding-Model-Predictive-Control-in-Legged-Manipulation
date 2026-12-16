import unittest
import torch
import sys
from pathlib import Path
from report_go2_credit import advantage, validate

sys.path.insert(
    0,
    str(
        Path(__file__).resolve().parents[1] / "source/RL_Bezier_MPC/RL_Bezier_MPC/envs"
    ),
)
from go2_feedback import generalized_advantage


class CreditTests(unittest.TestCase):
    def test_step_matches_trainer(self):
        r = torch.tensor([1.0, -2.0, 3.0, 0.0, 5.0])
        v = torch.tensor([2.0, 3.0, -1.0, 0.0, 0.4])
        term = torch.arange(5) == 4
        ref, _ = generalized_advantage(r, v, v.roll(-1), term, torch.zeros_like(term))
        torch.testing.assert_close(
            torch.tensor(advantage(r.tolist(), v.tolist(), list(range(5)))), ref
        )

    def test_segment_discount_and_terminal(self):
        r = [100.0, 1.0, 2.0, 3.0, 4.0]
        v = [1.0, 2.0, 30.0, 10.0, 40.0]
        a, b = advantage(r, v, [1, 3], gamma=0.5, lam=0.8)
        self.assertAlmostEqual(b, 3 + 2 - 10)
        self.assertAlmostEqual(a, 1 + 1 - 2 + 0.25 * (10 + 0.8 * b))
        self.assertAlmostEqual(
            advantage(r, v, [1, 3], gamma=0.5, lam=1)[0], 1 + 1 + 0.75 + 0.5 - 2
        )

    def test_delayed_reward(self):
        r = [0.0] * 59 + [1.0]
        self.assertAlmostEqual(
            advantage(r, [0.0] * 60, list(range(60)))[0], (0.99 * 0.95) ** 59
        )
        self.assertAlmostEqual(advantage(r, [0.0] * 60, [0, 30])[0], 0.99**59 * 0.95)

    def test_invalid_events(self):
        for seq in ([], [0, 0], [1, 0], [-1], [2]):
            with self.assertRaises(ValueError):
                advantage([1.0, 1.0], [0.0, 0.0], seq)

    def test_missing_cell(self):
        with self.assertRaises(ValueError):
            validate(dict(initial=torch.zeros(36, 2), episodes=[]))
