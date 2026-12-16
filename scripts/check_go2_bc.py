"""Collect rule demonstrations or evaluate frozen classifiers in a fresh scene."""

import argparse, sys, traceback
from pathlib import Path
from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_ablation import TIMES
    from go2_bc import RULE, TRAIN, TEST, model
    from go2_feedback_training import save_checkpoint, save_json

    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "source/RL_Bezier_MPC")
    )
    from RL_Bezier_MPC.envs import Go2AugMPCEnv, Go2AugMPCEnvCfg

    policies = {}
    if args.evaluate:
        for arm in ("original", "encoded"):
            m = model(arm)
            m.load_state_dict(
                torch.load(
                    args.output / f"{arm}_37.pt", map_location="cpu", weights_only=True
                )
            )
            policies[arm] = m.eval()
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    design = [
        (arm, stride, j)
        for arm in (list(policies) or ["rule"])
        for stride in ((0.0, *TEST) if args.evaluate else (*TRAIN, *TEST))
        for j in range(3)
    ]
    events = [[] for _ in design]

    class Probe(Go2AugMPCEnv):
        def _choose_cycle(self, clock, obs, remaining):
            i = clock.row_id
            if self.ledger.episode[i] == 0:
                arm, stride, j = design[i]
                k = len(events[i])
                x = self.before[i].cpu().clone()
                if args.evaluate:
                    logits = policies[arm](x)
                    g = int(logits[:2].argmax())
                    p = int(logits[2:5].argmax())
                else:
                    g = int(RULE[j][0][k] == "T")
                    p = RULE[j][1]
                self.actions[i, 0] = 2 * g - 1
                self.actions[i, 1] = stride
                self.actions[i, 2] = p - 1
                events[i].append(
                    dict(x=x, step=int(self.transition_identity[i, 2]), g=g, p=p)
                )
            return super()._choose_cycle(clock, obs, remaining)

        def _get_rewards(self):
            reward = super()._get_rewards()
            self.end = (
                self._state()[:, 0].clone(),
                self.drift.amax(-1),
                [c.stable for c in self.clocks],
                self._loads().amin(-1),
                ["".join(g[0].upper() for g, _ in c.schedule) for c in self.clocks],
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
    env = Probe(cfg)
    try:
        with torch.no_grad():
            obs = env.reset(seed=37)[0]["policy"]
            initial = env._state().clone()
            torch.testing.assert_close(
                initial, initial[:1].expand_as(initial), atol=2e-6, rtol=0
            )
            torch.testing.assert_close(
                obs[:, 1] * 10,
                torch.tensor(TIMES, device=env.device).repeat(len(design) // 3),
            )
            finished = {}
            for k in range(env.max_episode_length):
                env.before = obs.clone()
                nxt, r, d, t, info = env.step(env.actions.clone())
                obs = nxt["policy"]
                tr = info["transition"]
                x, drift, stable, load, gaits = env.end
                for i, (arm, stride, j) in enumerate(design):
                    if i in finished:
                        continue
                    if tr["identity"][i].tolist() != [i, 0, k]:
                        raise ValueError("Bad episode")
                    if events[i] and events[i][-1]["step"] == k:
                        a = events[i][-1]
                        torch.testing.assert_close(
                            tr["actions"][i].cpu(),
                            torch.tensor([2 * a["g"] - 1, stride, a["p"] - 1, 0.0]),
                        )
                        torch.testing.assert_close(
                            tr["applied_cycle_request"][i], tr["identity"][i]
                        )
                    if d[i] or t[i]:
                        if gaits[i] != "".join("CT"[a["g"]] for a in events[i]):
                            raise ValueError("Wrong applied gait")
                        finished[i] = dict(
                            arm=arm,
                            stride=stride,
                            command=j,
                            target=TIMES[j],
                            elapsed=(k + 1) * env.step_dt,
                            seq=gaits[i],
                            slots=[a["p"] for a in events[i]],
                            success=bool(tr["terminated_success"][i] and not t[i]),
                            stable=stable[i],
                            load=float(load[i]),
                            drift=1000 * float(drift[i]),
                            error=abs(1000 * float(x[i] - initial[i, 0]) - 40),
                        )
                if k % 10 == 0:
                    print("step", k, len(finished), flush=True)
                if len(finished) == len(design):
                    break
            name = "closed" if args.evaluate else "demo"
            data = [finished[i] for i in range(len(design))]
            save_checkpoint(
                args.output / f"{name}.pt",
                dict(initial=initial.cpu(), events=events, episodes=data),
            )
            save_json(args.output / f"{name}.json", data)
            print("COMPLETE", name, len(data), flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--evaluate", action="store_true")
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
