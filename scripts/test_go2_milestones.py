import unittest
from report_go2_milestones import validate_events, PRIOR
from report_go2_ablation import summarize, read
from unittest.mock import patch


class Tests(unittest.TestCase):
    def setUp(self):
        self.e = dict(
            row=0, identity=[0, 0, 4], step=4, target=10.0, action=[1.0, 0.0, -1.0, 0.0]
        )
        self.row = dict(elapsed=6.0, gaits=["trot"], slots=[0])

    def check(self, events):
        validate_events(events, [self.row], dict(times=[10.0], hz=4))

    def test_valid(self):
        self.check([self.e])
        for change in (
            dict(target=8.0),
            dict(row=1),
            dict(identity=[0, 1, 4]),
            dict(action=[-1.0, 0.0, -1.0, 0.0]),
            dict(identity=[0, 0, 24], step=24),
        ):
            with self.assertRaises(ValueError):
                self.check([{**self.e, **change}])
        with self.assertRaises(ValueError):
            self.check([self.e, self.e])

    def test_previous_checkpoints_are_isolated(self):
        def lookup(p):
            if p.name == "evaluation_1.json":
                return read(PRIOR / "evaluation.json")
            return read(p)

        with patch("report_go2_ablation.read", side_effect=lookup):
            self.assertEqual(summarize(PRIOR, 1), summarize(PRIOR))
            with self.assertRaises(ValueError):
                summarize(PRIOR, 4)


if __name__ == "__main__":
    unittest.main()
