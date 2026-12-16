import unittest
import torch
from go2_bc import model, TRAIN, TEST, TIMES, RULE
from train_go2_bc import samples, objective, probe


class Tests(unittest.TestCase):
    def data(self):
        episodes = []
        events = []
        for s in (*TRAIN, *TEST):
            for j, (seq, p) in enumerate(RULE):
                episodes.append(
                    dict(
                        arm="rule",
                        stride=s,
                        command=j,
                        target=TIMES[j],
                        seq=seq,
                        slots=[p, p],
                        success=True,
                        error=0.0,
                        drift=0.0,
                        load=30.0,
                        stable=55,
                    )
                )
                events.append([])
                for k, g in enumerate(seq):
                    x = torch.zeros(57)
                    x[1] = (TIMES[j] - (4 + 10 * k) * 0.25) / 10
                    events[-1].append(dict(step=4 + 10 * k, x=x, g=int(g == "T"), p=p))
        return dict(events=events, episodes=episodes)

    def test_split(self):
        s = samples(self.data())
        self.assertEqual(len(s["train"][0]), 30)
        self.assertEqual(len(s["test"][0]), 12)
        self.assertFalse(set(TRAIN) & set(TEST))
        self.assertEqual(probe(model("original"), s["test"])["total"], 18)

    def test_reject(self):
        for key in ("step", "p", "g"):
            d = self.data()
            d["events"][0][0][key] += 1
            with self.assertRaises(ValueError):
                samples(d)
        d = self.data()
        d["episodes"][-1] = d["episodes"][0]
        with self.assertRaises(ValueError):
            samples(d)

    def test_matched(self):
        counts = []
        x, t = samples(self.data())["train"]
        for arm in ("original", "encoded"):
            m = model(arm)
            counts.append(sum(a.numel() for a in m.parameters()))
            torch.testing.assert_close(m(x), torch.zeros(len(x), 7))
            opt = torch.optim.Adam(m.parameters(), lr=0.003)
            for _ in range(3):
                opt.zero_grad()
                objective(m(x), t).backward()
                opt.step()
            torch.testing.assert_close(m(x)[:, 5:], torch.zeros(len(x), 2))
            if arm == "encoded":
                self.assertGreater(m.time[0].weight.grad.abs().sum().item(), 0.0)
        self.assertLess(abs(counts[0] - counts[1]) / counts[0], 0.01)
