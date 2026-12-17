"""Time-aware PPO credit at executed gait boundaries."""

import torch
from go2_ablation import Requests, cycle_sample
from report_go2_credit import advantage


class Events(Requests):
    def begin(self, obs, held, det):
        self.obs, self.det = obs.clone(), det
        self.latent = obs.new_zeros(len(obs), 5)
        actions = held.clone()
        for i, model in enumerate(self.models):
            sl = slice(3 * i, 3 * i + 3)
            n = model.distributions(obs[sl])[2]
            z = n.loc[:, 1]
            if not det:
                z = z + n.scale[:, 1] * torch.randn(
                    z.shape, device=z.device, generator=self.streams[i][0]
                )
            actions[sl, 3] = z.tanh()
            self.latent[sl, 3] = z
        return actions

    def dispatch(self, row, actions):
        if self.latent[row, 4]:
            raise RuntimeError("Duplicate request")
        i = row // 3
        a, z = cycle_sample(
            self.models[i], self.obs[row : row + 1], self.streams[i][1], self.det
        )
        actions[row, :3] = a[0]
        self.latent[row, :3] = z[0]
        self.latent[row, 4] = 1


def credit(data, complete):
    # Rows contain one policy version. End each segment before reset or batch cut.
    ids, done, trunc, active, rewards, values, boot, targets = data
    out = torch.zeros_like(values)
    records = []
    for j in range(ids.shape[1]):
        start = 0
        for end in range(len(ids)):
            if not (done[end, j] or trunc[end, j] or end == len(ids) - 1):
                continue
            sl = slice(start, end + 1)
            group = ids[sl, j]
            if (
                not (group[:, :2] == group[0, :2]).all()
                or not (group[:, 2] == torch.arange(len(group)) + group[0, 2]).all()
                or not (targets[sl, j] == targets[start, j]).all()
                or (
                    start
                    and (group[0, 2] != 0 or group[0, 1] != ids[start - 1, j, 1] + 1)
                )
            ):
                raise ValueError("Broken trajectory ownership")
            cut = not bool(done[end, j] or trunc[end, j])
            if complete and (group[0, 2] != 0 or cut):
                raise ValueError("Incomplete B6 episode")
            events = active[sl, j].nonzero().flatten().tolist()
            if events:
                r = rewards[sl, j].tolist()
                if not done[end, j]:
                    r[-1] += 0.99 * float(boot[end, j])
                a = advantage(r, values[sl, j].tolist(), events)
                for k, b, adv in zip(events, events[1:] + [len(r)], a):
                    tick = start + k
                    out[tick, j] = adv
                    records.append(
                        dict(
                            identity=ids[tick, j].tolist(),
                            event_step=tick,
                            row=j,
                            end_step=start + b - 1,
                            episode_end_step=end,
                            cut=cut,
                            truncated=bool(trunc[end, j]),
                            target=float(targets[tick, j]),
                            cycle_adv=adv,
                        )
                    )
            start = end + 1
    return out, records


def parts(m, x, z):
    residual = m.log_prob(x, torch.cat((z[:, :4], torch.zeros_like(z[:, 4:])), 1))
    return m.log_prob(x, z) - residual, residual


def probs(m, x):
    g, p, _ = m.distributions(x)
    return torch.cat((g.probs, p.probs), 1)


def update(m, opt, arm, batch, gae, first):
    x, z, r, d, t, b, ids, targets, valid, oldlp = batch
    with torch.no_grad():
        v, vb = m.value(x), m.value(b)
        # Mask B6 padding after each row's last terminal.
        boundary = valid & ~torch.cat((valid[1:], torch.zeros_like(valid[:1])))
        adv, ret = gae(r, v, vb, d, t | (boundary & ~d))
        cycle = torch.zeros_like(adv)
        records = []
        for j in range(3):
            n = int(valid[:, j].sum())
            if (
                not n
                or not valid[:n, j].all()
                or not (ids[:, j, 0] == ids[0, 0, 0] + j).all()
            ):
                raise ValueError("Invalid owner or padding")
            a, rec = credit(
                [
                    w[:n, j : j + 1].cpu()
                    for w in (ids, d, t, z[:, :, 4].bool(), r, v, vb, targets)
                ],
                arm in ("B6", "B7", "B8", "B9", "B10", "B11", "B12"),
            )
            cycle[:n, j] = a[:, 0].to(x.device)
            for e in rec:
                e["row"] = j
                records.append(e)
        x, z, ret, adv, cycle, oldlp = [
            u[valid] for u in (x, z, ret, adv, cycle, oldlp)
        ]
        active = z[:, 4].bool()
        if len(records) != int(active.sum()) or len(records) < 3:
            raise ValueError("Lost cycle")
        oldc, oldr = parts(m, x, z)
        torch.testing.assert_close(oldc + oldr, oldlp, atol=1e-5, rtol=0)
        before = probs(m, x)
        scale = adv.std(unbiased=False).clamp_min(1e-6)
        step = (adv - adv.mean()) / scale
        ca = step if arm == "B4" else (cycle - adv.mean()) / scale
        if not torch.isfinite(ca[active]).all() or ca[active].std() < 1e-6:
            raise ValueError("Degenerate advantage")
        head = m.actor.head if hasattr(m.actor, "head") else m.actor[-1]
        oldparams = head.weight[:5].clone()

    def surrogate(ratio, a):
        return torch.minimum(ratio * a, ratio.clamp(0.8, 1.2) * a)

    for epoch in range(4):
        lc, lr = parts(m, x, z)
        if arm == "B4":
            actor = -surrogate((lc + lr - oldlp).exp(), step).mean()
        else:
            actor = -(
                surrogate((lr - oldr).exp(), step)
                + active * surrogate((lc - oldc).exp(), ca)
            ).mean()
        reg = m.regularizer(x[active]) if hasattr(m, "regularizer") else x.new_zeros(())
        if not epoch:
            reg_grad = (
                torch.autograd.grad(reg, head.bias, retain_graph=True)[0][:5]
                if reg.requires_grad
                else x.new_zeros(5)
            )
        loss = actor + reg + 0.25 * (m.value(x) - ret).square().mean()
        opt.zero_grad()
        loss.backward()
        if not epoch:
            grad = head.weight.grad[:5].clone()
            # Analytical categorical score, only applied events may contribute.
            expected = []
            for offset, size, idx in [(0, 2, 0), (2, 3, 1)]:
                one = torch.nn.functional.one_hot(z[:, idx].long(), size)
                expected.append(
                    (
                        (before[:, offset : offset + size] - one)
                        * (active * ca)[:, None]
                    ).mean(0)
                )
            torch.testing.assert_close(
                head.bias.grad[:5],
                torch.cat(expected) / getattr(m, "temperature", 1.0) + reg_grad,
                atol=2e-6,
                rtol=1e-4,
            )
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
    with torch.no_grad():
        after = probs(m, x)
        direction = float(((oldparams - head.weight[:5]) * grad).sum())
        change = float((after - before)[active].abs().max())
        if (
            not torch.isfinite(after).all()
            or not torch.isfinite(loss)
            or (first and (direction <= 0 or change <= 1e-7))
        ):
            raise RuntimeError("Invalid PPO direction or probabilities")
        index = valid.long().flatten().cumsum(0).reshape_as(valid) - 1
        for e in records:
            i = index[e["event_step"], e["row"]]
            e.update(
                step_adv=float(adv[i]),
                actor_adv=float(ca[i]),
                latent=z[i].tolist(),
                before=before[i].tolist(),
                after=after[i].tolist(),
            )
        return dict(
            arm=arm,
            samples=len(x),
            events=records,
            loss=float(loss),
            descent_dot=direction,
            probability_delta=change,
            regularizer=float(reg),
            temperature=getattr(m, "temperature", 1.0),
            episodes=int(((d | t) & valid).sum()),
            cut_events=sum(e["cut"] for e in records),
        )
