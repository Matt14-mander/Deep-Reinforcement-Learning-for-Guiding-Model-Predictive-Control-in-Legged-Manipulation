"""Matched interventions on two cycle events, all three commands and period slots."""

import argparse
from pathlib import Path
import sys
import traceback
from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_ablation import TIMES
    from go2_feedback_training import save_checkpoint

    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "source/RL_Bezier_MPC")
    )
    from RL_Bezier_MPC.envs import Go2AugMPCEnv, Go2AugMPCEnvCfg

    design = [
        (seq, slot, t)
        for seq in ("CC", "CT", "TC", "TT")
        for slot in range(3)
        for t in TIMES
    ]
    events = [[] for _ in design]

    class Probe(Go2AugMPCEnv):
        def _choose_cycle(self, clock, obs, remaining):
            i = clock.row_id
            if self.ledger.episode[i] == 0:
                seq, slot, _ = design[i]
                gait = seq[len(events[i])]
                self.actions[i, 0] = 1 if gait == "T" else -1
                self.actions[i, 2] = slot - 1
                events[i].append(int(self.transition_identity[i, 2]))
            return super()._choose_cycle(clock, obs, remaining)

        def _get_rewards(self):
            reward = super()._get_rewards()
            self.snapshot = (
                self._state()[:, 0].clone(),
                self.drift.amax(-1),
                [c.stable for c in self.clocks],
                self._loads().amin(-1),
                [[g[0].upper() for g, _ in c.schedule] for c in self.clocks],
            )
            return reward

    cfg = Go2AugMPCEnvCfg()
    cfg.seed = 37
    cfg.sim.device = args.device
    cfg.scene.num_envs = len(design)
    cfg.timed_task = True
    cfg.reward_mode = "timed"
    cfg.completion_times_s = TIMES
    cfg.episode_length_s = 20.0
    args.output.mkdir(parents=True, exist_ok=False)
    env = Probe(cfg)
    try:
        with torch.no_grad():
            obs = env.reset(seed=37)[0]["policy"]
            initial = env._state().clone()
            torch.testing.assert_close(
                initial, initial[:1].expand_as(initial), atol=2e-6, rtol=0
            )
            traces = [[] for _ in design]
            finished = {}
            for k in range(env.max_episode_length):
                before = obs.clone()
                following, r, term, trunc, info = env.step(env.actions.clone())
                obs = following["policy"]
                trans = info["transition"]
                x, drift, stable, load, gaits = env.snapshot
                timing = info["timing"]
                torch.testing.assert_close(r, timing["timed"])
                for i, (seq, slot, target) in enumerate(design):
                    if i in finished:
                        continue
                    if (
                        trans["identity"][i].tolist() != [i, 0, k]
                        or abs(float(timing["target_s"][i]) - target) > 1e-5
                    ):
                        raise RuntimeError("Mismatched episode or command")
                    traces[i].append(
                        torch.cat(
                            (before[i], r[i : i + 1], timing["legacy"][i : i + 1])
                        ).cpu()
                    )
                    if term[i] or trunc[i]:
                        finished[i] = dict(
                            seq=seq,
                            slot=slot,
                            target=target,
                            events=events[i],
                            actual="".join(gaits[i]),
                            trace=torch.stack(traces[i]),
                            success=bool(
                                trans["terminated_success"][i] and not trunc[i]
                            ),
                            stable=stable[i],
                            load=float(load[i]),
                            drift=float(drift[i]) * 1000,
                            error=abs(float(x[i] - initial[i, 0]) * 1000 - 40),
                        )
                if k % 8 == 0:
                    print("step", k, "complete", len(finished), flush=True)
                if len(finished) == len(design):
                    break
            save_checkpoint(
                args.output / "matched.pt",
                dict(
                    initial=initial.cpu(),
                    episodes=[finished[i] for i in range(len(design))],
                ),
            )
            print("COMPLETE", len(finished), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
    app = AppLauncher(args).app
    try:
        run(args)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()
