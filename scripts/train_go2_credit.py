"""Online 40 mm B4/B5/B6 pilot with a mandatory first-update gate."""

import argparse, sys, traceback, time
from pathlib import Path
from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_ablation import Policy, TIMES
    from go2_credit_ppo import Events, update
    from go2_feedback_training import save_checkpoint, save_json

    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "source/RL_Bezier_MPC")
    )
    from RL_Bezier_MPC.envs import Go2AugMPCEnv, Go2AugMPCEnvCfg
    from RL_Bezier_MPC.envs.go2_feedback import generalized_advantage

    from go2_finetune import ARMS, policy, gate

    ft = args.finetune or args.explore
    if args.explore:
        from go2_explore import ARMS, policy, NOVEL
    if args.novel:
        if not args.explore or args.evaluate not in (0, 12):
            raise ValueError("Novel commands are evaluation only")
        TIMES = NOVEL
    prefix = "novel_" if args.novel else ""
    arms = ARMS if ft else ("B4", "B5", "B6")
    count = 3 * len(arms)
    resume = ft and args.evaluate is None and args.updates == 12
    if not ft and args.evaluate == 0:
        raise ValueError("Use --finetune for round zero")
    path = args.output
    if resume:
        gate(path, arms)
        if (path / "update_2.json").exists():
            raise ValueError("Continuation already exists")
    elif not args.novel and (
        (args.evaluate is None and not ft) or (ft and args.evaluate == 0)
    ):
        path.mkdir(parents=True, exist_ok=False)

    if ft and args.evaluate is None and not resume:
        if (path / "update_1.json").exists():
            raise ValueError("First update already exists")
        from go2_finetune import assess
        import json

        baseline = assess(json.loads((path / "eval_0.json").read_text()), arms)
        if not all(
            e["physical"] and e["exact"] for e in baseline[0 if args.explore else 6 :]
        ):
            raise ValueError("Invalid BC baseline")

    class Env(Go2AugMPCEnv):
        evaluating = False

        def _reset_idx(self, ids):
            super()._reset_idx(ids)
            if self.feedback_ready and self.evaluating:
                self.target_time[ids] = torch.tensor(TIMES, device=self.device)[ids % 3]
                self.commands[ids, 1] = 0.04 / (self.target_time[ids] - 2)

        def _choose_cycle(self, clock, obs, remaining):
            req.dispatch(clock.row_id, self.actions)
            return super()._choose_cycle(clock, obs, remaining)

        def _get_rewards(self):
            reward = super()._get_rewards()
            self.snapshot = (
                self._state()[:, 0].clone(),
                self.drift.amax(-1),
                [c.stable for c in self.clocks],
                self._loads().amin(-1),
            )
            return reward

    cfg = Go2AugMPCEnvCfg()
    cfg.seed = 37
    cfg.sim.device = args.device
    cfg.scene.num_envs = count
    cfg.timed_task = True
    cfg.reward_mode = "timed"
    cfg.completion_times_s = TIMES
    cfg.episode_length_s = 20.0
    env = Env(cfg)
    try:
        dev = env.device
        torch.manual_seed(37)
        models = [Policy("zero").to(dev) for _ in arms]
        for m in models[1:]:
            m.load_state_dict(models[0].state_dict())
        if ft:
            models = [policy(a).to(dev) for a in arms]
        opts = [torch.optim.Adam(m.parameters(), lr=3e-4) for m in models]
        req = Events(models, dev, 37)
        if resume:
            for i, arm in enumerate(arms):
                state = torch.load(
                    path / f"{arm}_01.pt", weights_only=True, map_location=dev
                )
                if state["arm"] != arm or state["iteration"] != 1:
                    raise ValueError("Bad resume checkpoint")
                models[i].load_state_dict(state["policy"])
                opts[i].load_state_dict(state["optimizer"])
                for stream, rng in zip(req.streams[i], state["rng"]):
                    stream.set_state(rng.cpu())
            env.ledger.episode.copy_(state["episodes"])
        if args.evaluate is None:
            obs = env.reset(seed=37)[0]["policy"]
        previous = None

        @torch.no_grad()
        def step(obs, det):
            action = req.begin(obs, env.actions, det)
            nxt, r, d, t, info = env.step(action)
            tr = info["transition"]
            ids = tr["identity"]
            target = info["timing"]["target_s"]
            z = req.latent
            log = torch.cat(
                [
                    m.log_prob(req.obs[3 * i : 3 * i + 3], z[3 * i : 3 * i + 3])
                    for i, m in enumerate(models)
                ]
            )
            active = z[:, 4].bool()
            if not torch.equal(
                active, (tr["applied_cycle_request"] == ids).all(1)
            ) or not torch.equal(ids[:, 0], torch.arange(count, device=dev)):
                raise ValueError("Wrong executed event")
            torch.testing.assert_close(
                tr["actions"][active, :3],
                torch.stack(
                    (2 * z[active, 0] - 1, z[active, 2].tanh(), z[active, 1] - 1), 1
                ),
            )
            torch.testing.assert_close(tr["actions"][:, 3], z[:, 3].tanh())
            torch.testing.assert_close(
                req.obs[:, 1] * 10, target - ids[:, 2] * 0.25, atol=2e-5, rtol=0
            )
            torch.testing.assert_close(r, info["timing"]["timed"])
            x, drift, stable, load = env.snapshot
            ended = []
            for i in (d | t).nonzero().flatten().tolist():
                ended.append(
                    dict(
                        row=i,
                        identity=ids[i].tolist(),
                        target=float(target[i]),
                        elapsed=(int(ids[i, 2]) + 1) * 0.25,
                        success=bool(tr["terminated_success"][i]),
                        timeout=bool(t[i]),
                        error=abs(float(x[i]) * 1000 - 40),
                        drift=float(drift[i]) * 1000,
                        stable=stable[i],
                        load=float(load[i]),
                    )
                )
            return (
                nxt["policy"],
                [
                    v.clone()
                    for v in (
                        req.obs,
                        z,
                        r,
                        d,
                        t,
                        tr["bootstrap_observation"],
                        ids,
                        target,
                        log,
                    )
                ],
                ended,
            )

        for it in range(
            2 if resume else 1, args.updates + 1 if args.evaluate is None else 1
        ):
            start = time.monotonic()
            rows = []
            episodes = []
            closed = torch.zeros(count, dtype=torch.bool, device=dev)
            for k in range(160):
                obs, batch, ended = step(obs, False)
                d, t, ids = batch[3], batch[4], batch[6]
                if previous is not None:
                    torch.testing.assert_close(ids, previous)
                previous = ids.clone()
                previous[:, 1] += (d | t).long()
                previous[:, 2] = torch.where(d | t, 0, ids[:, 2] + 1)
                mask = ~closed.clone()
                rows.append(batch[:-1] + [mask, batch[-1]])
                episodes.extend(e for e in ended if mask[e["row"]])
                if k >= 79:
                    closed |= d | t
                    if not ft:
                        closed[:6] = True
                if k % 16 == 0:
                    print("sampling", it, k, len(episodes), flush=True)
                if closed.all():
                    break
            if not closed.all():
                raise RuntimeError("Incomplete rollout")
            data = [torch.stack(col) for col in zip(*rows)]
            if it == 1:
                for a in data:
                    if a.is_floating_point() and not torch.isfinite(a).all():
                        raise RuntimeError("Nonfinite rollout")
                save_checkpoint(path / "gate_batch.pt", [u.cpu() for u in data])
                for j in () if args.explore else ((3,) if ft else (3, 6)):
                    torch.testing.assert_close(
                        data[1][:80, :3], data[1][:80, j : j + 3]
                    )
            stats = []
            for j, (arm, m, opt) in enumerate(zip(arms, models, opts)):
                batch = [a[:, 3 * j : 3 * j + 3] for a in data]
                stats.append(update(m, opt, arm, batch, generalized_advantage, it == 1))
                ck = path / f"{arm}_{it:02d}.pt"
                save_checkpoint(
                    ck,
                    dict(
                        arm=arm,
                        iteration=it,
                        policy=m.state_dict(),
                        optimizer=opt.state_dict(),
                        rng=[g.get_state() for g in req.streams[j]],
                        episodes=env.ledger.episode.clone(),
                    ),
                )
                state = torch.load(ck, weights_only=True, map_location=dev)
                clone = (policy(arm) if ft else Policy()).to(dev)
                clone.load_state_dict(state["policy"])
                torch.testing.assert_close(clone.actor(obs), m.actor(obs))
                opt.load_state_dict(state["optimizer"])
            if it == 1 and (
                any(s["cut_events"] for s in (stats if ft else stats[2:]))
                or any(
                    not e["success"]
                    or e["timeout"]
                    or e["error"] > 4
                    or e["stable"] < 50
                    or e["drift"] > 10
                    or e["load"] <= 5
                    for e in episodes
                )
            ):
                raise RuntimeError("Gate rejected")
            save_json(
                path / f"update_{it}.json",
                dict(
                    it=it,
                    stats=stats,
                    episodes=episodes,
                    steps=len(rows),
                    wall=time.monotonic() - start,
                ),
            )
            print(
                "PASS gate" if it == 1 else "updated",
                it,
                [
                    (s["samples"], len(s["events"]), s["cut_events"], s["descent_dot"])
                    for s in stats
                ],
                flush=True,
            )
            if it < args.updates:
                # B4/B5 must not skip padding. Reset all three arms for fresh aligned windows.
                obs = env.reset()[0]["policy"]
                previous = None
        if args.evaluate is None:
            print("COMPLETE training", flush=True)
            return
        env.evaluating = True
        for it in [args.evaluate]:
            for arm, m in zip(arms, models):
                if it == 0:
                    m.eval()
                    continue
                state = torch.load(
                    path / f"{arm}_{it:02d}.pt", weights_only=True, map_location=dev
                )
                if state["arm"] != arm or state["iteration"] != it:
                    raise RuntimeError("Checkpoint mismatch")
                m.load_state_dict(state["policy"])
                m.eval()
            obs = env.reset(seed=37)[0]["policy"]
            initial = env._state().clone()
            save_json(path / f"{prefix}initial_{it}.json", initial.tolist())
            torch.testing.assert_close(
                initial, initial[:1].expand_as(initial), atol=2e-6, rtol=0
            )
            torch.testing.assert_close(
                obs[:, 1] * 10, torch.tensor(TIMES, device=dev).repeat(len(arms))
            )
            results = {}
            actions = [[] for _ in range(count)]
            for k in range(80):
                obs, batch, ended = step(obs, True)
                for i in batch[1][:, 4].nonzero().flatten().tolist():
                    if i not in results:
                        actions[i].append(batch[1][i, :2].tolist())
                for e in ended:
                    i = e["row"]
                    if i not in results:
                        results[i] = dict(**e, arm=arms[i // 3], actions=actions[i])
                if len(results) == count:
                    break
            save_json(
                path / f"{prefix}eval_{it}.json", [results[i] for i in range(count)]
            )
            print(
                "evaluated",
                it,
                [results[i]["elapsed"] for i in range(count)],
                flush=True,
            )
        print("COMPLETE", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--updates", type=int, choices=(1, 12), default=1)
    p.add_argument("--evaluate", type=int, choices=(0, 1, 4, 8, 12))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--finetune", action="store_true")
    mode.add_argument("--explore", action="store_true")
    p.add_argument("--novel", action="store_true")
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
