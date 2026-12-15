"""CPU tests. No simulation runtime required."""

import importlib.util
from pathlib import Path
import json
import unittest
import torch
from report_go2_timed import assess

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "feedback", root / "source/RL_Bezier_MPC/RL_Bezier_MPC/envs/go2_feedback.py"
)
fb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fb)


class TimeTests(unittest.TestCase):
    def test_symmetric_and_no_alive_bonus(self):
        t = torch.tensor([6.0, 8.0, 10.0, 12.0, 14.0])
        failed = torch.tensor([False] * 4 + [True])
        arrived = torch.tensor([True] * 3 + [False, False])
        actual = fb.timed_reward(
            torch.zeros_like(t),
            torch.zeros(5, 12),
            torch.zeros(5, 4),
            failed,
            arrived,
            t,
            torch.full_like(t, 8.0),
            0.25,
        ) * (0.99 ** (t / 0.25 - 1))
        self.assertAlmostEqual(float(actual[0]), float(actual[2]), places=5)
        self.assertGreater(actual[1], actual[2])
        torch.testing.assert_close(actual[[1, 3, 4]], torch.tensor([10.0, 0.0, -10.0]))

    def test_partial_reset_clock(self):
        ledger = fb.EpisodeLedger(3, "cpu")
        ledger.reset(torch.arange(3))
        ledger.begin()
        ledger.begin()
        ledger.reset(torch.tensor([1]))
        self.assertEqual(ledger.decision.tolist(), [2, 0, 2])
        self.assertEqual(ledger.episode.tolist(), [0, 1, 0])

    def test_relabel_matches_new_rollout(self):
        folder = root / "docs/benchmarks/go2_timed40_2026-12-15"
        baseline = assess(json.loads((folder / "episodes.json").read_text()))
        second = json.loads((folder / "medium10" / "episodes.json").read_text())
        self.assertEqual(second["reward_mode"], "legacy")
        revised = assess(second)
        self.assertTrue(revised["robust_pass"])
        for old, new in zip(baseline["rankings"], revised["rankings"]):
            self.assertAlmostEqual(old["offline_margin"], new["margin"], delta=0.02)
        for old, new in zip(baseline["rows"], revised["rows"]):
            self.assertEqual(old["elapsed_s"], new["elapsed_s"])
            self.assertAlmostEqual(old["dx_mm"], new["dx_mm"], delta=0.1)
            self.assertAlmostEqual(old["max_drift_mm"], new["max_drift_mm"], delta=0.1)

    def test_physical_gates(self):
        data = json.loads(
            (root / "docs/benchmarks/go2_timed40_2026-12-15/episodes.json").read_text()
        )
        report = assess(data)
        self.assertTrue(report["nominal_pass"])
        self.assertFalse(report["robust_pass"])
        e = next(x for x in data["episodes"] if x["row"] == 0)
        for key, bad in (
            ("stable_ticks", 49),
            ("drift_mm", [11] * 4),
            ("loads_N", [0] * 4),
            ("dx_mm", 44.1),
            ("failed", True),
            ("gaits", ["trot"]),
        ):
            old = e[key]
            e[key] = bad
            self.assertFalse(assess(data)["nominal_pass"], key)
            e[key] = old
        e["trace"].pop()
        with self.assertRaises(ValueError):
            assess(data)


if __name__ == "__main__":
    unittest.main()
