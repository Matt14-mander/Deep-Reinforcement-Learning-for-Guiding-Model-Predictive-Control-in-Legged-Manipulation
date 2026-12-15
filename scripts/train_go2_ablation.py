"""Run a matched timed PPO factorial pilot, followed by deterministic episodes."""

import argparse, sys, traceback, time
from pathlib import Path
from isaaclab.app import AppLauncher


def run(args):
    import torch
    from go2_ablation import Policy, Requests, GROUPS as arms, TIMES, BIASES

    if len(set(args.init)) != len(args.init) or not set(args.init) <= BIASES.keys():
        raise ValueError("Invalid initialization set")
    GROUPS = (
        arms
        if args.init == ["original"]
        else tuple(f"{name}_{arm}" for name in args.init for arm in arms)
    )
    count = 3 * len(GROUPS)
    from go2_feedback_ppo import update
    from go2_feedback_training import save_json, save_checkpoint

    sys.path.insert(
        0, str(Path(__file__).resolve().parents[1] / "source/RL_Bezier_MPC")
    )
    from RL_Bezier_MPC.envs import Go2AugMPCEnv, Go2AugMPCEnvCfg
    from RL_Bezier_MPC.envs.go2_feedback import generalized_advantage

    if args.milestone and not args.evaluate:
        raise ValueError("--milestone requires --evaluate")
    if args.steps < 8 or args.updates < 1:
        raise ValueError("Invalid budget")
    if not args.evaluate:
        args.output.mkdir(exist_ok=False, parents=True)

    class Experiment(Go2AugMPCEnv):
        evaluating = False

        def _reset_idx(self, ids):
            super()._reset_idx(ids)
            if self.feedback_ready and self.evaluating:
                self.target_time[ids] = torch.tensor(TIMES, device=self.device)[ids % 3]
                self.commands[ids, 1] = 0.04 / (self.target_time[ids] - 2)

        def _choose_cycle(self, clock, obs, remaining):
            self.requests.dispatch(clock.row_id, self.actions)
            return super()._choose_cycle(clock, obs, remaining)

        def _get_rewards(self):
            super()._get_rewards()
            t = self.extras["timing"]
            reward = torch.where(
                torch.arange(count, device=self.device) % 6 >= 3,
                t["timed"],
                t["legacy"],
            )
            self.extras["transition"]["reward"] = reward.clone()
            self.end = (
                self._state()[:, 0].clone(),
                self.drift.amax(-1),
                [c.stable for c in self.clocks],
                self._loads().amin(-1),
            )
            return reward

    cfg = Go2AugMPCEnvCfg()
    cfg.seed = args.seed
    cfg.sim.device = args.device
    cfg.scene.num_envs = count
    cfg.timed_task = True
    cfg.completion_times_s = TIMES
    cfg.episode_length_s = 20.0
    env = Experiment(cfg)
    try:
        dev = env.device
        torch.manual_seed(args.seed)
        models = [Policy().to(dev) for _ in GROUPS]
        for model in models[1:]:
            model.load_state_dict(models[0].state_dict())
        for i, model in enumerate(models):
            model.set_bias(args.init[i // 4])
        opts = [torch.optim.Adam(m.parameters(), lr=3e-4) for m in models]
        req = Requests(models, dev, args.seed)
        env.requests = req
        task = dict(
            times=TIMES,
            seed=args.seed,
            steps=args.steps,
            goal_mm=40,
            gamma=0.99,
            hz=4,
            groups=GROUPS,
        )
        if args.init != ["original"]:
            task["initializations"] = {name: BIASES[name] for name in args.init}
        if args.evaluate:
            import json

            if json.loads((args.output / "task.json").read_text()) != json.loads(
                json.dumps(task)
            ):
                raise ValueError("Task mismatch")
            if (
                not args.milestone
                and (args.output / f"update_{args.updates+1}.json").exists()
            ):
                raise ValueError("Evaluate the final update in this run directory")
            if not (args.output / f"update_{args.updates}.json").exists():
                raise ValueError("Missing completed update")
            for model, name in zip(models, GROUPS):
                state = torch.load(
                    args.output / f"{name}_{args.updates:04d}.pt",
                    map_location=dev,
                    weights_only=True,
                )
                if (
                    state["task"] != task
                    or state["iteration"] != args.updates
                    or state["group"] != name
                ):
                    raise ValueError("Wrong checkpoint")
                model.load_state_dict(state["policy"])
                model.eval()
            env.evaluating = True
        else:
            save_json(args.output / "task.json", task)
        obs = env.reset(seed=args.seed)[0]["policy"]
        initial = env._state()
        torch.testing.assert_close(
            initial, initial[:1].expand_as(initial), atol=2e-6, rtol=0
        )
        torch.testing.assert_close(
            obs[:, 1] * 10, torch.tensor(TIMES, device=dev).repeat(len(GROUPS))
        )
        if args.evaluate and args.milestone:
            save_json(
                args.output / f"initial_{args.updates}.json", initial.cpu().tolist()
            )
        events = []

        def step(obs, det, index):
            action = req.begin(obs, env.actions, det)
            following, r, term, trunc, info = env.step(action)
            t = info["transition"]
            applied = req.check(t)
            timing = info["timing"]
            for i, key in enumerate(("legacy", "timed") * (len(GROUPS) // 2)):
                sl = slice(3 * i, 3 * i + 3)
                torch.testing.assert_close(r[sl], timing[key][sl])
            torch.testing.assert_close(
                timing["elapsed_s"], (1 + t["identity"][:, 2]).float() * env.step_dt
            )
            torch.testing.assert_close(
                obs[:, 1] * 10,
                timing["target_s"] - timing["elapsed_s"] + env.step_dt,
                atol=2e-5,
                rtol=0,
            )
            torch.testing.assert_close(t["actions"][:, 3], req.latent[:, 3].tanh())
            active = req.latent[:, 4].bool()
            torch.testing.assert_close(
                t["actions"][active, :3],
                torch.stack(
                    (
                        2 * req.latent[active, 0] - 1,
                        req.latent[active, 2].tanh(),
                        req.latent[active, 1] - 1,
                    ),
                    1,
                ),
            )
            for row in applied.nonzero().flatten().tolist():
                events.append(
                    dict(
                        step=index,
                        row=row,
                        identity=t["identity"][row].tolist(),
                        action=t["actions"][row].tolist(),
                        target=float(info["timing"]["target_s"][row]),
                    )
                )
            if not torch.equal(t["bootstrap_mask"], ~term) or not torch.equal(
                t["trace_mask"], ~(term | trunc)
            ):
                raise RuntimeError("Invalid terminal masks")
            if not all(
                torch.isfinite(x).all()
                for x in (
                    r,
                    following["policy"],
                    t["actions"],
                    t["bootstrap_observation"],
                    t["mpc_health"],
                )
            ):
                raise RuntimeError("Nonfinite transition")
            return following["policy"], r, term, trunc, info, applied

        for iteration in range(1, 1 if args.evaluate else args.updates + 1):
            rows = []
            episodes = []
            peak = torch.zeros(count, device=dev)
            events.clear()
            begin = time.monotonic()
            with torch.no_grad():
                for k in range(args.steps):
                    nxt, r, term, trunc, info, applied = step(obs, False, k)
                    t = info["transition"]
                    x, drift, stable, load = env.end
                    peak = torch.maximum(peak, drift.float())
                    for row in (term | trunc).nonzero().flatten().tolist():
                        episodes.append(
                            dict(
                                row=row,
                                identity=t["identity"][row].tolist(),
                                elapsed=float(info["timing"]["elapsed_s"][row]),
                                target=float(info["timing"]["target_s"][row]),
                                success=bool(t["terminated_success"][row]),
                                failed=bool(t["terminated_failure"][row]),
                                timeout=bool(trunc[row]),
                                stable=stable[row],
                                min_load=float(load[row]),
                                drift_mm=float(drift[row]) * 1000,
                                error_mm=abs(40 - float(x[row]) * 1000),
                            )
                        )
                    rows.append(
                        tuple(
                            v.clone()
                            for v in (
                                obs,
                                req.latent,
                                r,
                                term,
                                trunc,
                                t["bootstrap_observation"],
                                applied,
                                t["identity"],
                                t["terminated_success"],
                                t["terminated_failure"],
                            )
                        )
                    )
                    obs = nxt
                    if (k + 1) % 8 == 0:
                        print("training", iteration, k + 1, len(events), flush=True)
            wall = time.monotonic() - begin
            save_json(args.output / f"events_{iteration}.json", events)
            save_json(
                args.output / f"physical_{iteration}.json",
                dict(episodes=episodes, peak_mm=(peak * 1000).tolist()),
            )
            stats = []
            for i, (model, opt, name) in enumerate(zip(models, opts, GROUPS)):
                x, z, rewards, term, trunc, b, applied, ids, success, failure = [
                    torch.stack(v)[:, 3 * i : 3 * i + 3] for v in zip(*rows)
                ]
                if not torch.equal(
                    ids[1:, :, 1], ids[:-1, :, 1] + (term | trunc)[:-1].long()
                ):
                    raise RuntimeError("Episode discontinuity")
                with torch.no_grad():
                    adv, returns = generalized_advantage(
                        rewards, model.value(x), model.value(b), term, trunc
                    )
                    x, z = x.flatten(0, 1), z.flatten(0, 1)
                    old = model.log_prob(x, z)
                result = update(
                    model, opt, (x, z, old, adv.flatten(), returns.flatten())
                )
                path = args.output / f"{name}_{iteration:04d}.pt"
                save_checkpoint(
                    path,
                    dict(
                        task=task,
                        group=name,
                        iteration=iteration,
                        policy=model.state_dict(),
                        optimizer=opt.state_dict(),
                    ),
                )
                state = torch.load(path, map_location=dev, weights_only=True)
                restored = Policy().to(dev)
                restored.load_state_dict(state["policy"])
                optimizer = torch.optim.Adam(restored.parameters())
                optimizer.load_state_dict(state["optimizer"])
                with torch.no_grad():
                    torch.testing.assert_close(restored.actor(x), model.actor(x))
                    torch.testing.assert_close(restored.value(x), model.value(x))
                    torch.testing.assert_close(
                        restored.log_prob(x, z), model.log_prob(x, z)
                    )
                models[i], opts[i] = restored, optimizer
                stats.append(
                    dict(
                        group=name,
                        iteration=iteration,
                        samples=len(x),
                        requests=int(z[:, 4].sum()),
                        effective=int(applied.sum()),
                        success=int(success.sum()),
                        failed=int(failure.sum()),
                        timeouts=int(trunc.sum()),
                        **result,
                    )
                )
            save_json(
                args.output / f"update_{iteration}.json", dict(wall_s=wall, stats=stats)
            )
            print("updated", stats, flush=True)

        if not args.evaluate:
            print("COMPLETE: training. Use --evaluate in a fresh process.", flush=True)
            return
        events.clear()
        results = {}
        with torch.no_grad():
            for k in range(env.max_episode_length):
                obs, r, term, trunc, info, applied = step(obs, True, k)
                x, drift, stable, load = env.end
                for row in (term | trunc).nonzero().flatten().tolist():
                    if row in results:
                        continue
                    t = info["transition"]
                    target = TIMES[row % 3]
                    elapsed = (k + 1) * env.step_dt
                    dx = 1000 * float(x[row] - initial[row, 0])
                    success = bool(t["terminated_success"][row])
                    choices = [e["action"] for e in events if e["row"] == row]
                    results[row] = dict(
                        group=GROUPS[row // 3],
                        target=target,
                        elapsed=elapsed,
                        time_error=abs(elapsed - target) if success else None,
                        dx_mm=dx,
                        error_mm=abs(dx - 40),
                        drift_mm=1000 * float(drift[row]),
                        stable=stable[row],
                        min_load=float(load[row]),
                        success=success,
                        failed=bool(t["terminated_failure"][row]),
                        timeout=bool(trunc[row]),
                        gaits=["trot" if a[0] > 0 else "crawl" for a in choices],
                        slots=[int(a[2] + 1) for a in choices],
                    )
                if (k + 1) % 8 == 0:
                    print("evaluation", k + 1, len(results), flush=True)
                if len(results) == count:
                    break
        if args.milestone:
            save_json(
                args.output / f"decisions_{args.updates}.json",
                [
                    e
                    for e in events
                    if e["step"] < round(results[e["row"]]["elapsed"] / env.step_dt)
                ],
            )
            save_json(
                args.output / f"evaluation_{args.updates}.json",
                [results[i] for i in range(count)],
            )
            print("COMPLETE: milestone", args.updates, flush=True)
            return
        save_json(args.output / "evaluation.json", [results[i] for i in range(count)])
        save_json(
            args.output / "evaluated_iteration.json", dict(iteration=args.updates)
        )
        print("COMPLETE: deterministic evaluation", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--init", nargs="+", choices=["original", "weak", "zero"], default=["original"]
    )
    p.add_argument("--evaluate", action="store_true")
    p.add_argument(
        "--milestone",
        action="store_true",
        help="Evaluate --updates checkpoint in isolation without changing final evaluation",
    )
    p.add_argument("--seed", type=int, default=37)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--updates", type=int, default=1)
    AppLauncher.add_app_launcher_args(p)
    args = p.parse_args()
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
