"""Matched 40 mm completion-time task with three motion rules and a hold control."""

import argparse
from pathlib import Path
import sys
import traceback
from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_feedback_training import save_json

    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "source/RL_Bezier_MPC")
    )
    from RL_Bezier_MPC.envs import Go2AugMPCEnv, Go2AugMPCEnvCfg
    from RL_Bezier_MPC.envs.go2_feedback import TIMES_S

    class Probe(Go2AugMPCEnv):
        def _get_rewards(self):
            reward = super()._get_rewards()
            self.snapshot = (
                self._state().clone(),
                self.drift.clone(),
                [c.stable for c in self.clocks],
                [[g for g, s in c.schedule] for c in self.clocks],
                self._loads().clone(),
            )
            return reward

    args.output.mkdir(parents=True, exist_ok=False)
    cfg = Go2AugMPCEnvCfg()
    cfg.timed_task = True
    cfg.reward_mode = args.reward_mode
    if args.medium_10:
        cfg.completion_times_s = (TIMES_S[0], 10.0, TIMES_S[2])
    cfg.seed = 37
    cfg.sim.device = args.device
    cfg.scene.num_envs = 12
    cfg.episode_length_s = 20.0
    env = Probe(cfg)
    try:
        obs, _ = env.reset(seed=37)
        initial = env._state().clone()
        torch.testing.assert_close(
            initial, initial[:1].expand_as(initial), atol=2e-6, rtol=0
        )
        targets = torch.tensor(cfg.completion_times_s, device=env.device).repeat(4)
        torch.testing.assert_close(obs["policy"][:, 1] * 10, targets)
        for c in env.clocks[9:]:
            c.tick = -int(cfg.episode_length_s / cfg.mpc_dt) - 1
        traces = [[] for _ in range(12)]
        completed = {}
        with torch.no_grad():
            for step in range(env.max_episode_length):
                actions = torch.zeros(12, 4, device=env.device)
                actions[:, 0] = -1
                actions[3:6, 0] = torch.where(
                    env.commands[3:6, 0] - env._state()[3:6, 0] > 0.03, 1.0, -1.0
                )
                actions[6:9, 0] = 1
                obs, r, term, trunc, info = env.step(actions)
                state, drift, stable, gaits, loads = env.snapshot
                t = info["timing"]
                trans = info["transition"]
                torch.testing.assert_close(t[args.reward_mode], r)
                torch.testing.assert_close(
                    trans["bootstrap_observation"][:, 1] * 10,
                    t["target_s"] - t["elapsed_s"],
                    atol=2e-5,
                    rtol=0,
                )
                torch.testing.assert_close(
                    obs["policy"][:, 1] * 10,
                    env.target_time - env.ledger.decision * env.step_dt,
                    atol=2e-5,
                    rtol=0,
                )
                for row in range(12):
                    if row in completed:
                        continue
                    if (
                        t["target_s"][row] != targets[row]
                        or t["elapsed_s"][row] != (step + 1) * env.step_dt
                    ):
                        raise RuntimeError("Clock mismatch")
                    traces[row].append(
                        [float(t[k][row]) for k in ("elapsed_s", "legacy", "timed")]
                        + [float(state[row, 0]) * 1000]
                    )
                    if term[row] or trunc[row]:
                        completed[row] = dict(
                            row=row,
                            target_s=float(targets[row]),
                            gaits=gaits[row],
                            elapsed_s=(step + 1) * env.step_dt,
                            arrived=bool(trans["terminated_success"][row]),
                            failed=bool(trans["terminated_failure"][row]),
                            timeout=bool(trunc[row]),
                            stable_ticks=stable[row],
                            loads_N=loads[row].tolist(),
                            dx_mm=float(state[row, 0] - initial[row, 0]) * 1000,
                            drift_mm=(drift[row] * 1000).tolist(),
                            trace=traces[row],
                        )
                if (step + 1) % 8 == 0:
                    print("progress", step + 1, len(completed), flush=True)
                if len(completed) == 12:
                    break
        save_json(
            args.output / "episodes.json",
            dict(
                reward_mode=args.reward_mode,
                times_s=cfg.completion_times_s,
                seed=37,
                dt=env.step_dt,
                gamma=0.99,
                columns=["elapsed_s", "legacy", "timed", "x_mm"],
                episodes=list(completed.values()),
            ),
        )
        print("COMPLETE: timed rollout")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--medium-10", action="store_true")
    parser.add_argument("--reward-mode", choices=["timed", "legacy"], default="timed")
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    app = AppLauncher(args).app
    ok = False
    try:
        run(args)
        ok = True
    except Exception:
        traceback.print_exc()
    finally:
        app.close()
    if not ok:
        raise SystemExit(1)
