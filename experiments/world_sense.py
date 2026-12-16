"""Parts for the sensing study: flight history, other gliders, centring help and memory networks.

Everything a pilot reads here comes from its own instruments or from what another glider could report.
"""

import json
import math

import numpy as np
import pandas as pd
import torch
from numba import njit, prange
from torch import nn

from soaring_rl.world import air, cockpit, feeds, fleet, lift
from soaring_rl.world import flight as f
from soaring_rl.world.classic import classic
from soaring_rl.world.policy import Pilot, plans

SECONDS = 10
KEEP = 32  # decisions of history for the window networks
SUB = "agl te30 net30 is_left is_right mode_time turn_avg margin1 wst height_frac along cross since best_climb".split()
SUB_AT = [cockpit.NAMES.index(k) for k in SUB]
RAW = 4 * SECONDS
TOKEN = RAW + 2 + len(SUB)
MATE = 13  # inputs per reported glider
REPORT_RANGE = 30_000.0


class Air(fleet.Fleet):
    """A fleet that can also record each second, fly other gliders in the same sky and correct the circling centre."""

    def __init__(self, n, *a, centre=None, mates=0, same=0.5, alone=False, record=False, **kw):
        self.centre, self.club = centre, None
        record = record or getattr(centre, "needs_record", False)
        super().__init__(n, *a, record=record, **kw)
        self.fresh(np.arange(n))
        if mates:
            self.club = Club(self, mates, same)
            self.club.silent = alone
        self.recentre()

    def fresh(self, idx):
        """A new flight's record starts where it stands."""
        if self.log.shape[1]:
            s = self.st[idx]
            self.log[idx] = 0.0
            self.log[idx, :, 0], self.log[idx, :, 1] = s[:, f.S["gx"], None], s[:, f.S["gy"], None]

    def observe(self):
        o = super().observe()
        return o if self.club is None else np.concatenate((o, self.club.inputs()), 1)

    def step(self, kind, act):
        out = super().step(kind, act)
        if self.club is not None:
            self.club.step()
        return out

    def finish(self):
        idx = np.flatnonzero(self.ended)
        rows = super().finish()
        self.fresh(idx)
        if self.club is not None and len(idx):
            self.club.reset(idx)
        if hasattr(self.centre, "push"):
            self.centre.push(self, idx)
        self.recentre()
        return rows

    def recentre(self):
        if self.centre is None:
            return
        s = self.st
        m = s[:, f.S["mode"]]
        due = np.flatnonzero((s[:, f.S["done"]] < 0.5) & ((m == f.LEFT) | (m == f.RIGHT)))
        if not len(due):
            return
        ex, ey, w = self.centre(self, due).T
        # Keep the filter's own guess where there is no lift to circle in.
        ok = w > 0.3
        i = due[ok]
        s[i, f.S["ex"]], s[i, f.S["ey"]], s[i, f.S["ew"]] = ex[ok], ey[ok], np.clip(w[ok], 0.2, 9.0)

    def course(self):
        """Unit vector east and north to the next point."""
        s, r = self.st, np.arange(self.n)
        k = s[:, f.S["idx"]].astype(int)
        dx, dy = self.wx[r, k] - s[:, f.S["gx"]], self.wy[r, k] - s[:, f.S["gy"]]
        d = np.hypot(dx, dy) + 1e-6
        return np.stack((dx / d, dy / d), 1)

    def tokens(self, obs):
        """The last ten seconds, the course and a few cockpit values, for the memory networks."""
        return np.concatenate((self.log.reshape(self.n, RAW), self.course(), obs[:, SUB_AT]), 1).astype(np.float32)


def true_centres(flt, due):
    out = np.zeros((len(due), 3))
    feeds.cores(np.asarray(due, np.int64), flt.st, flt.sky, flt.vol, flt.meta, out)
    return out


# Other gliders


@njit(parallel=True, cache=True)
def reports(ego, sky, way, mates, climbs, per, out):
    """What each pilot hears about the others. `mates` is ten seconds old.

    Each glider's simulated air drifts with the wind where it is, so positions are carried over through the
    drifting frame that holds the thermals. That puts a reported climb where this pilot would find it.
    """
    for i in prange(len(ego)):
        s, o = ego[i], out[i]
        o[:] = 0.0
        if s[f.S_DONE] > 0.5:
            continue
        x, y = s[f.S_GX], s[f.S_GY]
        dx, dy = way[i, 0] - x, way[i, 1] - y
        d = math.hypot(dx, dy) + 1e-6
        ax, ay = dx / d, dy / d
        dist = np.full(per, 1e9)
        for k in range(per):
            m = mates[i * per + k]
            lost = air.unit(air.key(sky[i, air.SEED], int(s[f.S_T] / 10.0), k, 91), 0) < 0.1
            if m[f.S_DONE] < 0.5 and not lost:
                q = math.hypot(m[f.S_GX] - m[f.S_DX] + s[f.S_DX] - x, m[f.S_GY] - m[f.S_DY] + s[f.S_DY] - y)
                dist[k] = q if q < REPORT_RANGE else 1e9
        for c, k in enumerate(np.argsort(dist)):
            if dist[k] > 1e8:
                break
            m, r = mates[i * per + k], climbs[i * per + k, 0]
            u = m[f.S_GX] - m[f.S_DX] + s[f.S_DX] - x
            v = m[f.S_GY] - m[f.S_DY] + s[f.S_DY] - y
            turning = m[f.S_MODE] == f.LEFT or m[f.S_MODE] == f.RIGHT
            b = c * MATE
            o[b] = 1.0
            o[b + 1], o[b + 2] = math.tanh((u * ax + v * ay) / 8000.0), math.tanh((u * ay - v * ax) / 8000.0)
            o[b + 3] = 1.0 / (1.0 + dist[k] / 3000.0)
            o[b + 4], o[b + 5] = (m[f.S_TE30] / 3.0 if turning else 0.0), 1.0 * turning
            o[b + 6] = math.tanh((m[f.S_GH] - s[f.S_GH]) / 500.0)
            if r[3] > 0.0:
                u, v = r[0] - m[f.S_DX] + s[f.S_DX] - x, r[1] - m[f.S_DY] + s[f.S_DY] - y
                o[b + 7] = 1.0
                o[b + 8], o[b + 9] = math.tanh((u * ax + v * ay) / 8000.0), math.tanh((u * ay - v * ax) / 8000.0)
                o[b + 10] = 1.0 / (1.0 + math.hypot(u, v) / 3000.0)
                o[b + 11], o[b + 12] = r[2] / 3.0, min(r[3] / 1800.0, 3.0)


class Club:
    """Other gliders in each pilot's sky, flown by the conventional pilot on the same or a rotated task."""

    def __init__(self, ego, per, same):
        self.ego, self.per, self.same = ego, per, same
        self.fleet = fleet.Fleet(ego.n * per, queue=[], reward=dict(fleet.REWARD), volumes=(ego.vol, ego.meta), seconds=ego.seconds)
        self.params = json.loads((fleet.ROOT / "docs/world/classic.json").read_text())["without_map"]["params"]
        self.old = self.fleet.st.copy()
        self.old_climbs = self.fleet.climbs.copy()
        self.out = np.zeros((ego.n, per * MATE), np.float32)
        self.reset(np.arange(ego.n))

    def reset(self, idx):
        e, m = self.ego, self.fleet
        for i in idx:
            rows = np.arange(i * self.per, (i + 1) * self.per)
            if e.names[i] is None:
                m.st[rows, f.S["done"]] = 1.0
                self.old[rows] = m.st[rows]
                continue
            seed = e.names[i]["seed"]
            r = np.random.default_rng([seed, 4411])
            turn = 0.0 if r.random() < self.same else r.uniform(math.pi / 3, 5 * math.pi / 3)
            c, s = math.cos(turn), math.sin(turn)
            for j in rows:
                m.st[j], m.pr[j], m.sky[j] = e.st[i], e.pr[i], e.sky[i]
                m.wx[j], m.wy[j] = c * e.wx[i] - s * e.wy[i], s * e.wx[i] + c * e.wy[i]
                m.climbs[j] = 0.0
                m.climbs[j, :, 3] = -1e9
                m.rng[j] = np.uint64(r.integers(1, 1 << 62))
                m.names[j] = e.names[i]
                for a, lim in (("x", 1500.0), ("y", 1500.0), ("h", 150.0)):
                    q = r.uniform(-lim, lim)
                    m.st[j, f.S[a]] += q
                    m.st[j, f.S["g" + a]] += q
                m.st[j, f.S["psi"]] = r.uniform(-math.pi, math.pi)
            self.old[rows], self.old_climbs[rows] = m.st[rows], m.climbs[rows]

    def step(self):
        m = self.fleet
        self.old[:], self.old_climbs[:] = m.st, m.climbs
        m.step(*classic(m.observe(), self.params, False))

    def inputs(self):
        e = self.ego
        if self.silent:
            return self.out * 0
        r, k = np.arange(e.n), e.st[:, f.S["idx"]].astype(int)
        reports(e.st, e.sky, np.stack((e.wx[r, k], e.wy[r, k]), 1), self.old, self.old_climbs, self.per, self.out)
        return self.out


# What the memory networks read


def features(tok, at, course):
    """Tokens to network inputs. `at`: position to measure from, east and north. `course`: unit vector of the route."""
    p = tok[..., :RAW].unflatten(-1, (SECONDS, 4))
    x, y = p[..., 0] - at[..., None, 0], p[..., 1] - at[..., None, 1]
    ax, ay = course[..., None, 0], course[..., None, 1]
    ahead, right = x * ax + y * ay, x * ay - y * ax
    return torch.cat((
        torch.tanh(ahead / 200), torch.tanh(right / 200), ahead[..., -1:] / 3000, right[..., -1:] / 3000,
        (p[..., 2] / 3).clamp(-2, 3), p[..., 3], tok[..., RAW + 2 :].clamp(-5, 5),
    ), -1)  # fmt: skip


FEATURES = 4 * SECONDS + 2 + len(SUB)


class Layer(nn.Module):
    """Pre-norm attention and a small feed-forward block."""

    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))

    def forward(self, x, past, mask):
        """x: (n, T, d). past: (n, S, d), everything that may be attended to. mask: added to the scores."""
        def split(a):
            return a.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        k, v = self.kv(self.n1(past)).chunk(2, -1)
        a = nn.functional.scaled_dot_product_attention(split(self.q(self.n1(x))), split(k), split(v), attn_mask=mask)
        x = x + self.o(a.transpose(1, 2).flatten(2))
        return x + self.ff(self.n2(x))


class Window(nn.Module):
    """The last KEEP decisions, read afresh each time by a plain network or a transformer."""

    carried = False

    def __init__(self, former, d=64, heads=4, layers=2, out=128):
        super().__init__()
        self.former, self.out = former, out if not former else d
        if former:
            self.inp = nn.Linear(FEATURES, d)
            self.place = nn.Parameter(0.02 * torch.randn(KEEP, d))
            self.layers = nn.ModuleList(Layer(d, heads) for _ in range(layers))
            self.end = nn.LayerNorm(d)
        else:
            self.net = nn.Sequential(nn.Linear(KEEP * FEATURES, 192), nn.SiLU(), nn.Linear(192, out), nn.SiLU())

    def embed(self, win, ok):
        """win: (b, KEEP, TOKEN), newest last. ok: which of them belong to this flight."""
        now = win[:, -1:]
        x = features(win, now[..., RAW - 4 : RAW - 2], now[..., RAW : RAW + 2])
        if not self.former:
            return self.net((x * ok[..., None]).flatten(1))
        x = self.inp(x) + self.place
        mask = torch.zeros(len(x), 1, 1, KEEP, device=x.device).masked_fill(~ok[:, None, None], -torch.inf)
        for layer in self.layers[:-1]:
            x = layer(x, x, mask)
        return self.end(self.layers[-1](x[:, -1:], x, mask)).squeeze(1)

    def start(self, n, device):
        return torch.zeros(n, KEEP, TOKEN, device=device), torch.zeros(n, KEEP, dtype=torch.bool, device=device)

    def push(self, tok, ctx):
        win, ok = ctx
        return torch.cat((win[:, 1:], tok[:, None]), 1), torch.cat((ok[:, 1:], torch.ones_like(ok[:, :1])), 1)

    def step(self, tok, ctx):
        ctx = self.push(tok, ctx)
        return self.embed(*ctx), ctx

    def reset(self, ctx, ended):
        return ctx[0], ctx[1] & ~ended[:, None]


def own(tok):
    """Features measured from where the glider was at the end of each token."""
    return features(tok, tok[..., RAW - 4 : RAW - 2], tok[..., RAW : RAW + 2])


class Gru(nn.Module):
    carried = True

    def __init__(self, d=128):
        super().__init__()
        self.out = d
        self.inp, self.cell = nn.Sequential(nn.Linear(FEATURES, 64), nn.SiLU()), nn.GRUCell(64, d)

    def start(self, n, device):
        return (torch.zeros(n, self.out, device=device),)

    def step(self, tok, ctx):
        h = self.cell(self.inp(own(tok)), ctx[0])
        return h, (h,)

    def reset(self, ctx, ended):
        return (ctx[0] * ~ended[:, None],)

    def sequence(self, tok, ctx, ended):
        """tok: (T, n, TOKEN). ended: (T, n), true where the flight ended after that decision."""
        x, h, out = self.inp(own(tok)), ctx[0], []
        for t in range(len(tok)):
            h = self.cell(x[t], h)
            out.append(h)
            h = h * ~ended[t][:, None]
        return torch.stack(out)


class XL(nn.Module):
    """Transformer-XL: attends to its own stored activations from the last `past` decisions, layer by layer."""

    carried = True

    def __init__(self, d=64, heads=4, layers=2, past=64):
        super().__init__()
        self.out, self.past = d, past
        self.inp = nn.Linear(FEATURES, d)
        self.layers = nn.ModuleList(Layer(d, heads) for _ in range(layers))
        self.bias = nn.Parameter(torch.zeros(layers, heads, past + 1))
        self.end = nn.LayerNorm(d)

    def start(self, n, device):
        mem = torch.zeros(len(self.layers), n, self.past, self.out, device=device)
        return mem.transpose(0, 1), torch.zeros(n, self.past, dtype=torch.bool, device=device)

    def reset(self, ctx, ended):
        return ctx[0], ctx[1] & ~ended[:, None]

    def run(self, tok, ctx, flight):
        """flight: (T, n) count of flights already ended in this stretch."""
        mem, ok = ctx
        T, L = len(tok), self.past
        x = self.inp(own(tok)).transpose(0, 1)
        t = torch.arange(T, device=x.device)
        gap = t[:, None] - torch.arange(-L, T, device=x.device)[None]
        e = flight.T
        same = torch.cat((ok[:, None] & (e == 0)[..., None], e[:, :, None] == e[:, None]), 2)
        block = ~(same & (gap >= 0) & (gap <= L))
        keep = []
        for k, layer in enumerate(self.layers):
            past = torch.cat((mem[:, k], x), 1)
            keep.append(past[:, -L:])
            x = layer(x, past, self.bias[k][:, gap.clamp(0, L)][None].masked_fill(block[:, None], -torch.inf))
        return self.end(x).transpose(0, 1), torch.stack(keep, 1)

    def step(self, tok, ctx):
        x, mem = self.run(tok[None], ctx, torch.zeros(1, len(tok), dtype=torch.long, device=tok.device))
        return x[0], (mem, torch.cat((ctx[1][:, 1:], torch.ones_like(ctx[1][:, :1])), 1))

    def sequence(self, tok, ctx, ended):
        flight = torch.cat((torch.zeros_like(ended[:1], dtype=torch.long), ended[:-1].long().cumsum(0)))
        return self.run(tok, ctx, flight)[0]


MEMORY = dict(window=lambda: Window(False), former=lambda: Window(True), gru=Gru, xl=XL)


def widen(pilot, extra):
    """The same pilot with `extra` more inputs at the end, which have no effect until trained."""
    if not extra:
        return pilot
    c, w = pilot.config, pilot.config["width"]
    new = Pilot(**{**c, "width": w + extra}).to(pilot.mean.device)
    old, state = pilot.state_dict(), new.state_dict()
    for k, v in old.items():
        if k in ("mean", "std", "mask"):
            state[k][:w] = v
        elif k in ("actor.0.weight", "critic.0.weight"):
            state[k].zero_()
            state[k][:, :w] = v[:, :w]
            if k.startswith("critic"):
                state[k][:, w + extra :] = v[:, w:]
        else:
            state[k] = v
    new.load_state_dict(state)
    return new


class Thinker(nn.Module):
    """A pilot with an optional memory network feeding its first layer. It starts with no effect."""

    def __init__(self, base, memory=""):
        super().__init__()
        self.base, self.kind = base, memory
        self.memory = MEMORY[memory]() if memory else None
        if memory:
            self.join = nn.Linear(self.memory.out, base.actor[0].out_features)
            nn.init.zeros_(self.join.weight)
            nn.init.zeros_(self.join.bias)

    def heads(self, obs, m=None):
        z = self.base.actor[0](self.base.normal(obs))
        if m is not None:
            z = z + self.join(m)
        out = self.base.actor[1:](z)
        return out[..., :4], out[..., 4:]


def save(p, path, run):
    from soaring_rl.world.policy import plain

    torch.save(dict(config=p.base.config, memory=p.kind, weights={k: v.cpu() for k, v in p.state_dict().items()}, run=plain(run)), path)


def load(path, device="cuda"):
    z = torch.load(path, map_location=device, weights_only=True)
    p = Thinker(Pilot(**z["config"]), z["memory"])
    p.load_state_dict(z["weights"])
    return p.to(device).eval(), z["run"]


class Flyer:
    """Fly a Thinker over a fleet, carrying each flight's memory."""

    def __init__(self, pilot, device="cuda"):
        self.pilot, self.device, self.ctx = pilot.to(device).eval(), device, None

    @torch.no_grad()
    def __call__(self, obs, flt):
        m = None
        if self.pilot.memory is not None:
            if self.ctx is None:
                self.ctx = self.pilot.memory.start(flt.n, self.device)
            m, self.ctx = self.pilot.memory.step(torch.as_tensor(flt.tokens(obs), device=self.device), self.ctx)
        logits, mu = self.pilot.heads(torch.as_tensor(obs, device=self.device), m)
        return plans(logits.argmax(-1).cpu().numpy(), mu.cpu().numpy(), flt)

    def reset(self, ended):
        if self.ctx is not None:
            self.ctx = self.pilot.memory.reset(self.ctx, torch.as_tensor(ended, device=self.device))


class Rules:
    def __init__(self):
        self.params = json.loads((fleet.ROOT / "docs/world/classic.json").read_text())["without_map"]["params"]

    def __call__(self, obs, flt):
        return classic(obs[:, : cockpit.WIDTH], self.params, False)

    def reset(self, ended):
        pass


def fly(pilot, seeds, n=1536, **kw):
    """Fly every seed once. One row per flight, in seed order."""
    seeds = list(seeds)
    flt = Air(min(n, len(seeds)), queue=seeds, reward=dict(fleet.REWARD), seconds=SECONDS, **kw)
    rows = []
    while any(x is not None for x in flt.names):
        _, ended = flt.step(*pilot(flt.observe(), flt))
        ended = ended.copy()
        rows += flt.finish()
        pilot.reset(ended)
    return pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)


class Limited:
    """The true lift map within `radius` metres and our own estimate beyond it. For measuring information only."""

    needs_truth = True

    def __init__(self, radius):
        self.learned = lift.load()
        c = (np.arange(feeds.N) + 0.5 - 0.5 * feeds.N) * feeds.D
        self.near = np.hypot(c[:, None], c[None]) <= radius

    def __call__(self, flt, due=slice(None)):
        true = lift.scaled(flt.truth[due])
        return true if self.near.all() else np.where(self.near, true, self.learned(flt, due))
