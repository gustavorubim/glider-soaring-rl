# ruff: noqa: E402, F821  (column numbers such as S_T come from the flight module)
"""Fly today's default pilot (models/autonomous_pilot) in the batched world, as a baseline.

Usage: world_old.py check | score [first] [count] [split]

The pilot keeps its own 88 channels x 8 frames and its 1 Hz bank and speed commands. Its 7 x 7 cloud
map is built from the true thermals, as in its training, so it gets a hint no honest pilot has. Its
heights are above the local ground and its 150 m floor is this world's 200 m floor. Its speed
command is taken as indicated airspeed, because its training simulator used sea-level density.
"""

import json
import math
import os
import sys

os.environ.setdefault("NUMBA_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import torch
from numba import njit, prange

from soaring_rl.world import air, fleet
from soaring_rl.world import flight as f
from soaring_rl.world.air import smooth, unit

S, Q = f.S, f.Q
globals().update({"S_" + k.upper(): v for k, v in S.items()})
globals().update({"P_" + k.upper(): v for k, v in Q.items()})
WIDTH, STACK, ACTIVE = 88, 8, 63
CUES = 2048
CELL, KERNEL, SIDE = 1500.0, 600.0, 7
REACH = math.hypot(3 * CELL + 3 * KERNEL, 5 * CELL + 3 * KERNEL)
GROUPS = {"course": range(0, 4), "height": [4], "vario": [5, 6], "airspeed": [7], "attitude": [8, 9], "clock": [10, 11], "wind": [12, 13], "clouds": range(14, 63), "unused": range(63, 88)}
J = dict(cache=False, fastmath=True, error_model="numpy")


@njit(**J)
def frame(o, x, y, h, tas, hdg, bank, yaw, gross, netto, we, wn, wx, wy, k, n, total, used, limit, cues, count):
    """One 88-channel frame. h is height above the landing-out floor."""
    o[:] = 0.0
    dx, dy = wx[k] - x, wy[k] - y
    d = math.hypot(dx, dy)
    b = math.atan2(dx, dy)
    left = max(d - (3000.0 if k == n - 1 else 500.0), 0.0)
    for q in range(k, n - 1):
        left += math.hypot(wx[q + 1] - wx[q], wy[q + 1] - wy[q])
    sb, cb = math.sin(b), math.cos(b)
    o[0], o[1] = math.sin(b - hdg), math.cos(b - hdg)
    o[2], o[3], o[4] = min(10.0, d / 10000.0), left / max(1.0, total), h / 1000.0
    o[5], o[6], o[7] = gross / 3, netto / 3, tas / 30 - 1
    o[8], o[9] = bank / math.radians(60), yaw / 0.3
    o[10], o[11] = 1 - used / limit, 1.0
    o[12], o[13] = (we * sb + wn * cb) / 10, (we * cb - wn * sb) / 10
    sh, ch = math.sin(hdg), math.cos(hdg)
    side = np.zeros(SIDE)
    for c in range(count):
        ex, ey = cues[c, 0] - x, cues[c, 1] - y
        fw, rt = ex * sh + ey * ch, ex * ch - ey * sh
        if abs(rt) >= 3 * CELL + 3 * KERNEL or fw <= -CELL - 3 * KERNEL or fw >= 5 * CELL + 3 * KERNEL:
            continue
        # Beyond 4.5 standard deviations a cloud adds less than 0.0001 to a cell.
        a0, a1 = max(0, math.ceil((fw + CELL - 2700.0) / CELL)), min(SIDE - 1, math.floor((fw + CELL + 2700.0) / CELL))
        e0, e1 = max(0, math.ceil((rt + 3 * CELL - 2700.0) / CELL)), min(SIDE - 1, math.floor((rt + 3 * CELL + 2700.0) / CELL))
        for e in range(e0, e1 + 1):
            side[e] = math.exp(-((rt - (e - 3) * CELL) ** 2) / (2 * KERNEL**2))
        for a in range(a0, a1 + 1):
            va = math.exp(-((fw + CELL - a * CELL) ** 2) / (2 * KERNEL**2)) * cues[c, 2]
            for e in range(e0, e1 + 1):
                if va * side[e] > o[14 + a * SIDE + e]:
                    o[14 + a * SIDE + e] = va * side[e]
    for q in range(14, 63):
        o[q] = math.tanh(o[q] / 2.0)
    for q in range(WIDTH):
        o[q] = min(max(o[q], -10.0), 10.0)


@njit(**J)
def normal(h):
    """Two standard normal deviates from a hash."""
    r = math.sqrt(-2 * math.log(1.0 - unit(h, 0) * 0.99998))
    a = 2 * math.pi * unit(h, 1)
    return r * math.cos(a), r * math.sin(a)


@njit(**J)
def clouds(sky, vol, meta, s, q, cues, weakest):
    """Cloud cues around the glider from the true thermals, with the original misses, errors and dead clouds.

    q: share of thermals seen, position error (m), dead clouds per thermal.
    """
    n, near = 0, 0
    x, y, t, dx, dy = s[S_X], s[S_Y], s[S_T], s[S_DX], s[S_DY]
    wst, top = s[S_WST], s[S_TOP]
    seed = int(sky[air.SEED])
    if sky[air.KIND] > 0.5:
        # Recorded sky: local peaks of the true updraft at mid height, on a 300 m grid.
        m, st = 75, 300.0
        g = np.zeros((m, m))
        k = int(sky[air.VOL])
        x0, y0 = math.floor((x - dx) / st) * st + dx, math.floor((y - dy) / st) * st + dy
        for a in range(m):
            for b in range(m):
                g[a, b] = air.recorded(vol, meta, k, x0 + (a - m // 2) * st + sky[air.OX], y0 + (b - m // 2) * st + sky[air.OY], 0.5 * top, t, dx, dy, wst / meta[k, 4], top)
        for a in range(1, m - 1):
            for b in range(1, m - 1):
                v = g[a, b]
                if v < max(weakest, 0.5) or v < g[a - 1 : a + 2, b - 1 : b + 2].max():
                    continue
                h = air.key(seed, int((x0 - dx) / st) + a, int((y0 - dy) / st) + b, int(t / 600.0))
                n, near = cue(cues, n, near, h, x0 + (a - m // 2) * st, y0 + (b - m // 2) * st, v, q)
        return n
    cell = sky[air.CELL]
    peak = sky[air.KW] * wst * air.updraft_profile(0.5 * top, top)
    i0, i1 = math.floor((x - dx - REACH) / cell), math.floor((x - dx + REACH) / cell)
    j0, j1 = math.floor((y - dy - REACH) / cell), math.floor((y - dy + REACH) / cell)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            r = air.slot(sky, i, j, t, dx, dy)
            tx, ty, age, v = r[0], r[1], r[2], r[3] * peak
            if v < max(weakest, 0.05) or smooth(age / 0.18) * (1.0 - smooth((age - 0.72) / 0.28)) < 0.25:
                continue
            h = air.key(seed, int(tx * 8), int(ty * 8), 77)
            n, near = cue(cues, n, near, h, tx + dx, ty + dy, v, q)
    return n


@njit(**J)
def cue(cues, n, near, h, x, y, v, q):
    h2, h3 = air.mix(h), air.mix(h + np.uint64(99))
    if unit(h, 2) < q[0] and n < CUES:
        a, b = normal(h)
        c, _ = normal(h2)
        cues[n, 0], cues[n, 1], cues[n, 2] = x + q[1] * a, y + q[1] * b, v * math.exp(0.5 * c)
        n += 1
    if unit(h3, 2) < q[2] and n < CUES:
        # A dead cloud somewhere within 3 km, with an ordinary strength guess.
        c, d = normal(h3)
        cues[n, 0], cues[n, 1] = x + 6000 * (unit(h2, 2) - 0.5), y + 6000 * (unit(h2, 3) - 0.5)
        cues[n, 2] = min(max(1.2 * math.exp(0.4 * c), 0.2), 2.4) * math.exp(0.5 * d)
        n += 1
    return n, near + 1


@njit(parallel=True, **J)
def look(st, pr, sky, vol, meta, wx, wy, cues, count, see, tick, yaw, total, rng, weakest, indicated, out):
    """Write the newest frame of every live flight. Cues are redrawn every 10 s and drift in between."""
    for i in prange(len(st)):
        s, p = st[i], pr[i]
        if s[S_DONE] > 0.5:
            out[i] = 0.0
            continue
        if tick[i] % 10 == 0:
            count[i] = clouds(sky[i], vol, meta, s, see[i], cues[i], weakest)
        frame(
            out[i], s[S_GX], s[S_GY], s[S_GH] - s[S_AGL_GND] - f.FLOOR, s[S_IAS] if indicated else s[S_TAS], s[S_HDG], s[S_BANK],
            yaw[i] + 0.009 * f.gauss(rng, i), s[S_TE], s[S_NETTO], s[S_WE], s[S_WN], wx[i], wy[i], int(s[S_IDX]), int(p[P_N_WP]),
            total[i], s[S_T] - p[P_T0], p[P_LIMIT], cues[i], count[i],
        )  # fmt: skip


@njit(parallel=True, **J)
def fly_second(st, pr, sky, W, vol, meta, climbs, wx, wy, act, tick, yaw, spin, held, cues, count, reward, rew, rng, indicated):
    """One second for every flight, with the task and outcome rules of flight.advance."""
    for i in prange(len(st)):
        s, p = st[i], pr[i]
        rew[i] = 0.0
        if s[S_DONE] > 0.5:
            continue
        if tick[i] % 10 == 0:
            f.refresh(s, p, sky[i], W)
            s[S_AGL_GND] = s[S_GND]
        before = f.potential(s, p, wx[i], wy[i], reward)
        cmd, best = np.zeros(2), np.zeros((3, 4))
        cmd[0] = min(max(act[i, 0], -1.0), 1.0) * math.radians(60)
        cmd[1] = min(max(24.0 + 10.0 * min(max(act[i, 1], -1.0), 1.0), 20.0), 45.0)
        if not indicated:
            cmd[1] *= math.sqrt(f.density(s[S_GH]) / 1.225)
        psi = s[S_PSI]
        f.second(s, p, sky[i], vol, meta, climbs[i], rng, i, cmd)
        yaw[i] = f.angle(s[S_PSI] - psi)
        for c in range(count[i]):
            cues[i, c, 0] += sky[i, air.DU]
            cues[i, c, 1] += sky[i, air.DV]
        tick[i] += 1
        # Circling, for the statistics: a steady turn of at least 5 degrees a second.
        spin[i] += (yaw[i] - spin[i]) / 12.0
        if abs(spin[i]) > 0.087:
            held[i] += 1.0
            s[S_CIRCLE_S] += 1.0
            s[S_CRUISE_S] -= 1.0
            if held[i] == 40.0:
                s[S_CIRCLES] += 1.0
        else:
            held[i] = 0.0
        gain, agl = -reward[5] / p[P_LIMIT], s[S_H] - s[S_GND]
        s[S_LOW] = min(s[S_LOW], agl)
        if agl < f.RESERVE:
            s[S_LOW_S] += 1.0
            gain -= reward[6] * (f.RESERVE - agl) / 100.0
        k, n = int(s[S_IDX]), int(p[P_N_WP])
        near = math.hypot(wx[i, k] - s[S_X], wy[i, k] - s[S_Y])
        if k < n - 1 and near < 500.0:
            s[S_IDX] += 1
            s[S_SCORE_IDX] = s[S_IDX]  # This historical adapter uses the same leg for both.
        elif k == n - 1 and near < 3000.0:
            s[S_DONE], s[S_OUTCOME] = 1.0, f.FINISHED
            gain += reward[2] + reward[3] * (1.0 - (s[S_T] - p[P_T0]) / p[P_LIMIT])
            if s[S_LOW] >= f.RESERVE:
                gain += reward[7]
        if s[S_DONE] < 0.5 and agl < f.FLOOR:
            f.fields(s, p, best)
            safe = best[0, 2] < 10.0 * (agl - 50.0)
            s[S_DONE], s[S_OUTCOME] = 1.0, (f.FIELD if safe else f.CRASHED)
            gain -= reward[4] if safe else reward[8]
        elif s[S_DONE] < 0.5 and (s[S_T] - p[P_T0] >= p[P_LIMIT] or abs(s[S_X]) > f.HALF or abs(s[S_Y]) > f.HALF):
            s[S_DONE], s[S_OUTCOME] = 1.0, f.TIMEOUT
            gain -= reward[4]
        if s[S_DONE] > 0.5 and s[S_OUTCOME] != f.FINISHED:
            d, _ = f.to_go(s, p, wx[i], wy[i], int(s[S_IDX]), 1.0)
            gain -= reward[5] * (1.0 - (s[S_T] - p[P_T0]) / p[P_LIMIT])
            gain += reward[9] * max(0.0, 1.0 - d / 1000.0 / p[P_KM])
        after = 0.0 if s[S_DONE] > 0.5 else f.potential(s, p, wx[i], wy[i], reward)
        rew[i] = gain + reward[10] ** 0.1 * after - before


def network(device):
    """The frozen actor as a plain torch module, checked against its recorded digest."""
    import hashlib

    from stable_baselines3 import PPO

    folder = fleet.ROOT / "models/autonomous_pilot"
    run = json.loads((folder / "run.json").read_text())
    if hashlib.sha256((folder / "model.zip").read_bytes()).hexdigest() != run["sha256"]:
        raise ValueError("Checkpoint mismatch")
    p = PPO.load(folder / "model.zip", device="cpu").policy
    return torch.nn.Sequential(p.mlp_extractor.policy_net, p.action_net).to(device).eval()


def fly_old(seeds, n=512, weakest=3.0, indicated=True, device="cpu", watch=None, reward=None, **draw):
    """Same result rows as world_tools.fly, for the same seeds and draw settings.

    weakest: thermals below this peak updraft (m/s) show no cloud. 3.0 and indicated speed scored best of
    the four settings tried on 384 training-day flights.
    """
    seeds = list(seeds)
    torch.set_num_threads(4)
    reward = reward or dict(fleet.REWARD)
    flt = fleet.Fleet(min(n, len(seeds)), queue=seeds, reward=reward, every=10**9, **draw)
    n = flt.n
    net = network(device)
    stack = np.zeros((n, STACK, WIDTH), np.float32)
    cues, count = np.zeros((n, CUES, 3)), np.zeros(n, np.int64)
    tick = np.zeros(n, np.int64)
    yaw, spin, held, total, gain = (np.zeros(n) for _ in range(5))
    see = np.zeros((n, 3))

    def fresh(idx):
        for i in idx:
            stack[i] = 0.0
            tick[i] = count[i] = 0
            yaw[i] = spin[i] = held[i] = gain[i] = 0.0
            if flt.names[i] is None:
                continue
            # Cloud quality drawn as in the pilot's "changing" skies.
            q = np.random.default_rng([flt.names[i]["seed"], 4471])
            see[i] = q.uniform(0.55, 0.85), q.uniform(350, 650), q.uniform(0.18, 0.46)
            k = int(flt.pr[i, Q["n_wp"]])
            total[i] = np.hypot(np.diff(flt.wx[i, :k], prepend=0.0), np.diff(flt.wy[i, :k], prepend=0.0)).sum()

    fresh(range(n))
    rows, frames = [], np.zeros((n, WIDTH), np.float32)
    while any(x is not None for x in flt.names):
        look(flt.st, flt.pr, flt.sky, flt.vol, flt.meta, flt.wx, flt.wy, cues, count, see, tick, yaw, total, flt.rng, weakest, indicated, frames)
        stack[:, :-1] = stack[:, 1:]
        stack[:, -1] = frames
        with torch.inference_mode():
            act = net(torch.as_tensor(stack.reshape(n, -1), device=device)).cpu().numpy().astype(float)
        fly_second(
            flt.st, flt.pr, flt.sky, flt.book.W, flt.vol, flt.meta, flt.climbs, flt.wx, flt.wy, act, tick, yaw, spin, held, cues, count,
            flt.reward, flt.rew, flt.rng, indicated,
        )  # fmt: skip
        live = np.array([x is not None for x in flt.names])
        gain += np.where(live, flt.rew, 0.0)
        if watch:
            watch(flt, act, spin)
        flt.ended = (flt.st[:, S_DONE] > 0.5) & live
        idx = np.flatnonzero(flt.ended)
        if len(idx):
            got = gain[idx].copy()
            rows += [{**r, "ret": g} for r, g in zip(flt.finish(), got, strict=True)]
            fresh(idx)
    return pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)


def check(flights=6, steps=900):
    """Replay the original simulator's states through this file's frame builder and compare every channel."""
    from autonomous import make_vec

    run = json.loads((fleet.ROOT / "models/autonomous_pilot/run.json").read_text())["settings"]
    net, worst = network("cpu"), np.zeros(WIDTH)
    command = 0.0
    from stable_baselines3 import PPO

    model = PPO.load(fleet.ROOT / "models/autonomous_pilot/model.zip", device="cpu")
    for k in range(flights):
        vec = make_vec(run, "night:ordinary", ["changing", "shifted", "streets"][k % 3])
        vec.seed(139_500_000 + k)
        obs = vec.reset()
        panel = vec.venv.venv.envs[0].env
        for _ in range(steps):
            a, e = panel.frame.panel, panel.env
            pts = e.task.waypoints
            i = e.task.current_waypoint_idx
            x0, y0 = e.field_xy(a.east, a.north)
            # The original sky wraps round. Unwrap its clouds about the glider.
            bx, by = e.thermals.bounds[2] - e.thermals.bounds[0], e.thermals.bounds[3] - e.thermals.bounds[1]
            cx = (e.cues.x - x0 + bx / 2) % bx - bx / 2 + a.east
            cy = (e.cues.y - y0 + by / 2) % by - by / 2 + a.north
            cu = np.stack([cx, cy, e.cues.s], 1)
            wx, wy = np.array([p.x for p in pts[1:]]), np.array([p.y for p in pts[1:]])
            if i > 0:
                o = np.zeros(WIDTH, np.float32)
                frame(o, a.east, a.north, a.altitude - e.min_altitude, a.tas, a.heading, a.bank, a.yaw_rate, a.gross, a.netto, a.wind_e, a.wind_n,
                      wx, wy, i - 1, len(wx), e.task.total_distance, float(a.tick), e.max_time, cu, len(cu))  # fmt: skip
                worst = np.maximum(worst, abs(o - obs[0, -WIDTH:]))
            act = model.predict(obs, deterministic=True)[0]
            with torch.inference_mode():
                mine = net(torch.as_tensor(obs)).numpy().clip(-1, 1)
            command = max(command, float(abs(mine - act).max()))
            obs, _, done, _ = vec.step(act)
            if done[0]:
                break
        vec.close()
    for g, c in GROUPS.items():
        print(f"{g:10s} largest difference {worst[list(c)].max():.2e}")
    print(f"network    largest difference {command:.2e}")


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    if sys.argv[1] == "check":
        check()
    else:
        from world_tools import by_condition

        first = int(sys.argv[2]) if len(sys.argv) > 2 else 930_000_000
        count = int(sys.argv[3]) if len(sys.argv) > 3 else 512
        split = sys.argv[4] if len(sys.argv) > 4 else "val"
        d = fly_old(range(first, first + count), split=split)
        out = fleet.ROOT / "experiments/results/world/old"
        out.mkdir(parents=True, exist_ok=True)
        d.to_csv(out / f"{split}-{first}-{count}.csv", index=False)
        print(by_condition(d).round(1).to_string())
        print("circles", round(d.circles.mean(), 1), "share circling", round((d.circle_s.sum() / d.seconds.sum()), 3))
