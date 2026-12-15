"""Regression checks using archived CPU fixtures, no Isaac Sim required."""

import json
from pathlib import Path
import tempfile
import unittest

from audit_go2_gradient import decompose
from audit_go2_rewards import audit, discounted

ROOT = (
    Path(__file__).resolve().parents[1] / "docs/benchmarks/go2_reward_audit_2026-12-15"
)


class AuditTest(unittest.TestCase):
    def test_replay(self):
        sample = ROOT / "sample"
        result = decompose(sample, sample / "probe.pt")
        self.assertEqual((result["requests"], result["effective"]), (256, 15))
        self.assertEqual([x["effective"] for x in result["replay"]], [8, 2, 0, 5])
        empty = result["replay"][2]
        for state in ("fresh", "restored"):
            self.assertAlmostEqual(
                empty[state]["boundary"], empty[state]["no_cycle_gradient"]
            )
        self.assertLess(empty["restored"]["joint"], empty["restored"]["boundary"])
        self.assertIsNone(
            result["heads"]["period"]["blocks"][2]["cosine_effective_total"]
        )

    def test_reconstruction(self):
        rows, results = audit(ROOT)
        self.assertEqual(len(rows), 12)
        for row in rows:
            self.assertAlmostEqual(row["old"], row["old_6mmps"], places=4)
        for comparison in results:
            arms = {r["arm"]: r for r in rows if r["goal"] == comparison["goal"]}
            rate = comparison["break_even_per_s"]

            def score(name):
                r = arms[name]
                return r["old"] - rate * r["discounted_seconds"]

            self.assertAlmostEqual(score("crawl_only"), score("trot_then_crawl"))

    def test_prefix_failure(self):
        rows, _ = audit(ROOT)
        traces = json.loads((ROOT / "physical_traces.json").read_text())
        summary = json.loads((ROOT / "summary.json").read_text())
        for row, ep in zip(rows, summary["episodes"]):
            trace = traces["rows"][ep["row"]]
            base = [sum(x[:4]) - 0.8 * traces["dt"] for x in trace]
            for key, penalty in (("abort_080", 1), ("abort_candidate", 20)):
                best = max(
                    discounted(base[:i] + [v - penalty], traces["gamma"])
                    for i, v in enumerate(base)
                )
                self.assertAlmostEqual(best, row[key])

    def test_truncated_trace_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "events.json").write_bytes((ROOT / "events.json").read_bytes())
            (path / "summary.json").write_bytes((ROOT / "summary.json").read_bytes())
            data = json.loads((ROOT / "physical_traces.json").read_text())
            data["rows"][0].pop()
            (path / "physical_traces.json").write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Incomplete episode"):
                audit(path)


if __name__ == "__main__":
    unittest.main()
