import unittest, torch
from go2_finetune import ARMS, BC, RULE, TIMES, assess, policy
from train_go2_bc import samples, measure


class Tests(unittest.TestCase):
    def test_initialization(self):
        test = samples(
            torch.load(BC / "demo.pt", weights_only=True, map_location="cpu")
        )["test"]
        ref = policy("B6")
        for arm in ARMS:
            m = policy(arm)
            torch.testing.assert_close(m.value(test[0]), ref.value(test[0]))
            torch.testing.assert_close(m.log_std, ref.log_std)
            y = m.actor(test[0])
            torch.testing.assert_close(y[:, 5:], torch.zeros_like(y[:, 5:]))
            if arm in ("B8", "B9"):
                self.assertEqual(measure(m.actor, test)["joint"], 12)
            else:
                torch.testing.assert_close(y, torch.zeros_like(y))

    def test_wrong_action_or_row(self):
        rows = [
            dict(
                row=i,
                arm=ARMS[i // 3],
                target=TIMES[i % 3],
                elapsed=10.0,
                success=True,
                timeout=False,
                error=0.0,
                drift=1.0,
                stable=50,
                load=20.0,
                actions=[[int(g == "T"), RULE[i % 3][1]] for g in RULE[i % 3][0]],
            )
            for i in range(12)
        ]
        self.assertTrue(all(e["exact"] and e["physical"] for e in assess(rows)))
        rows[7]["actions"][1][1] = 0
        rows[8]["stable"] = 49
        self.assertFalse(assess(rows)[7]["exact"])
        self.assertFalse(assess(rows)[8]["physical"])
        rows.reverse()
        with self.assertRaises(ValueError):
            assess(rows)
