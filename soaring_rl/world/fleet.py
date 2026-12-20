"""Many flights at once. Draws days, skies, gliders and tasks, and hands pilots honest inputs."""

import math
from pathlib import Path

import numpy as np

from . import air, cockpit, feeds
from . import flight as f
from .gliders import TRAINING, coefficients, polar, sink, speed_to_fly

ROOT = Path(__file__).resolve().parents[2]
WEATHER = ROOT / "data/world/hrrr.npz"
# Reward, in the order `advance` reads it. Every value is explicit and recorded with a run.
REWARD = dict(
    glide=1.0,  # per km of height still needed to get home
    route=1.0,  # per tenth of the task covered
    finish=20.0,
    speed=6.0,  # times the share of the time limit left at the finish
    field=6.0,  # landing in a field, or running out of time
    clock=5.0,  # for the whole time limit
    low=0.003,  # per second and 100 m below the reserve
    reserve=6.0,  # finishing without going below the reserve
    crash=16.0,  # reaching the ground with no field in reach
    distance=5.0,  # share of the task covered when it fails
    gamma=0.9995,
)
KM_PER_H = 3.6


def prepare(path=WEATHER):
    """Turn raw forecast grids into the fields the world uses."""
    z = np.load(path)
    g, names = z["grid"], list(z["names"])

    def c(n):
        return g[:, :, :, names.index(n)]

    t2, td = c("TMP_2m_above_ground"), c("DPT_2m_above_ground")
    zi = np.clip(c("HPBL_surface"), 50, 4500)
    heat = np.clip(c("SHTFL_surface"), 0, 700)
    wst = (9.81 / t2 * heat / (1.15 * 1005) * zi) ** (1 / 3)
    lcl = np.clip(125 * (t2 - td), 100, 5000)
    out = [zi, wst, lcl, c("TCDC_entire_atmosphere")]
    for lev in ("10m_above_ground", "925mb", "850mb", "700mb"):
        out += [c("UGRD_" + lev), c("VGRD_" + lev)]
    out.append(np.broadcast_to(c("HGT_surface")[:, :1, :1], zi.shape))
    W = np.stack(out, 3).astype(np.float32)
    meta = {k: z[k] for k in ("region", "day", "split")}
    meta["season"] = np.array([math.cos(2 * math.pi * (int(d[4:6]) * 30.4 + int(d[6:]) - 200) / 365) for d in z["day"]])
    meta["low_cloud"] = c("LCDC_low_cloud_layer")[:, 0].mean((2, 3))
    return W, meta


class Book:
    """All weather days, with the mission-relevant summary of each forecast."""

    _cache = None

    def __init__(self, path=WEATHER):
        self.W, m = prepare(path)
        self.region, self.day, self.split, self.season = m["region"], m["day"], m["split"], m["season"]
        c = slice(8, 16)
        core = self.W[:, 0, :, :, c, c].mean((3, 4))
        self.zi, self.wst, self.lcl, self.cloud = (core[:, :, k] for k in range(4))
        self.top = np.minimum(self.zi, self.lcl)
        self.wind = np.hypot(core[:, :, f.U1], core[:, :, f.V1])
        self.low_cloud = m["low_cloud"]
        self.site = np.array([int(sum(ord(q) * 31**k for k, q in enumerate(r)) % 99991) for r in self.region])

    @classmethod
    def load(cls):
        if Book._cache is None:
            Book._cache = cls()
        return Book._cache

    def usable(self, i, h):
        """Is hour h (after 16 UTC) forecast to be soarable on day i?"""
        return self.wst[i, h] > 1.2 and self.top[i, h] > 650


def expected_speed(wst, top, wind, glider):
    """Rough cross-country speed (m/s) from a forecast: MacCready theory with a typical climb."""
    climb = max(0.25, 0.62 * wst * min(1.0, top / 1200) ** 0.5 - 0.35)
    s, m, c, k, vne, _ = polar(glider)
    a, b = coefficients(s, m, c, k, 1.12)
    v = speed_to_fly(a, b, climb, 18, 0.8 * vne)
    return v * climb / (climb + sink(a, b, v)) * max(0.55, 1 - (wind / v) ** 2)


CONDITIONS = ("weak", "blue", "cumulus", "streets", "windy", "fading", "highcloud")


def describe(book, i, h):
    """Condition name from the forecast only. The first that fits wins."""
    q = slice(h, min(h + 3, 10))
    wst, top, wind = book.wst[i, q].mean(), book.top[i, q].mean(), book.wind[i, q].mean()
    if book.wst[i, min(h + 2, 9)] < 0.62 * book.wst[i, h] or not book.usable(i, min(h + 2, 9)):
        return "fading"
    if wind > 9.5:
        return "windy"
    if book.cloud[i, q].mean() - book.low_cloud[i, q].mean() > 35 and book.cloud[i, q].mean() > 60:
        return "highcloud"
    if wst < 1.75 or top < 900:
        return "weak"
    if (book.zi[i, q] < book.lcl[i, q]).mean() > 0.6:
        return "blue"
    if wind > 5.5:
        return "streets"
    return "cumulus"


_STARTS = {}


def starts(split, regions=None, condition=None):
    """Every (day index, launch hour) in a split that a pilot would consider flyable."""
    k = (split, regions, condition)
    if k not in _STARTS:
        b = Book.load()
        out = []
        for i in np.flatnonzero(b.split == split):
            if regions and b.region[i] not in regions:
                continue
            for h in range(0, 8):
                if b.usable(i, h) and b.usable(i, h + 1) and (condition is None or describe(b, i, h) == condition):
                    out.append((i, h))
        _STARTS[k] = np.array(out)
    return _STARTS[k]


# Sky settings. Shapes and spacing are fitted to large-eddy skies (experiments/world_fit.py), and so are
# how long 1 km lift patterns last and how little moderate ground contrasts anchor them.
# Strength is then raised, and the number of thermals cut to keep the same total lift, to match climb
# rates in real flight logs (experiments/world_calibrate.py). `shift` moves them for the changed-simulator test.
TUNE = dict(cell=0.411, active=0.70, kw=2.2, radius=0.21, period=2.8, rough=1.0, sun=0.05, street=0.5, core2=0.527, stay=0.80)


def scenario(seed, split="train", regions=None, condition=None, gliders=TRAINING, size=None,
             shift=0.0, volumes=0, les=0.0, tune=None, guard=800.0, alt_bias=None, calibrate_sd=None,
             factor=None, drift_sd=0.0, centring=None):
    """One reproducible flight: weather, hidden sky, glider, instruments and task."""
    b = Book.load()
    q = np.random.default_rng([int(seed), 8151])
    pool = starts(split, regions, condition)
    i, h = pool[q.integers(len(pool))]
    tune = {**TUNE, **(tune or {})}
    t0 = 3600.0 * (h + q.random())
    g = int(gliders[q.integers(len(gliders))])
    if isinstance(shift, tuple):
        shift = shift[int(seed) % len(shift)]
    spread = 1.0 + 1.5 * shift
    p, k = np.zeros(f.NP), np.zeros(len(air.SKY))
    W = b.W
    at = (i, 1, min(h, 9))
    core = W[at][:, 8:16, 8:16].mean((1, 2))
    zi = float(core[f.ZI])
    zmul = float(np.exp(0.08 * spread * q.standard_normal()))
    wmul = float(np.exp(0.15 * spread * q.standard_normal() - 0.10 * shift))
    top = f.ceiling(zi * zmul, float(core[f.LCL]))
    # Some days have fewer, stronger thermals than others.
    few = float(np.clip(tune["active"] * np.exp(0.18 * spread * q.standard_normal()), 0.35, 0.98))
    cell = tune["cell"] * max(top, 500.0) * float(np.exp(0.10 * spread * q.standard_normal()))
    du, dv = (float(np.mean([core[f.U1], core[f.U2] if top > 1200 else core[f.U1]])), float(np.mean([core[f.V1], core[f.V2] if top > 1200 else core[f.V1]])))
    eu, ev = 0.8 * spread * q.standard_normal(2)
    du, dv = du + eu, dv + ev
    wind = math.hypot(du, dv)
    recorded = volumes > 0 and q.random() < les
    k[:] = (
        q.integers(1 << 40), cell, tune["period"] * max(top, 500.0) / max(0.8, float(core[f.WST])) * float(np.exp(0.2 * spread * q.standard_normal())), few,
        tune["kw"] * (tune["active"] / few) ** 0.7, tune["radius"] * float(np.exp(0.10 * spread * q.standard_normal() - 0.12 * shift)),
        tune["street"] * min(1.0, max(0.0, (wind - 3.5) / 5.0)) * q.random() ** 0.5, math.atan2(dv, du), 2.7 * top,
        q.random() * 6.283, b.site[i], tune["stay"], 0.5 * top, du, dv,
        (core[f.U2] - core[f.U0]) / 1500.0, (core[f.V2] - core[f.V0]) / 1500.0, float(recorded),
        q.integers(volumes) if volumes else 0, *(q.random(2) * 25600), tune["core2"], tune["sun"],
    )  # fmt: skip
    k[air.SDIR] = math.atan2(dv, du)
    s, m, c, kk, vne, clmax = polar(g)
    ballast = 0.0
    from .gliders import GLIDERS, NAMES

    if GLIDERS[NAMES[g]][6] and q.random() < 0.5:
        ballast = float(q.random() * GLIDERS[NAMES[g]][6])
    nominal = m + ballast
    v = dict(
        day=i, row=0, zmul=zmul, wmul=wmul, t_shift=float(900 * spread * q.standard_normal()), u_err=eu, v_err=ev,
        drag=float(1.0 + abs(0.06 * spread * q.standard_normal()) + 0.10 * shift), area=s,
        mass=nominal * float(1 + 0.04 * q.standard_normal()), cd0=c, k=kk, vne=vne, clmax=clmax,
        lag=float(q.uniform(1.0, 3.0 + shift)), te_noise=float(q.uniform(0.08, 0.25 * spread)),
        ias_bias=float(1 + 0.012 * spread * q.standard_normal()), alt_bias=float(12 * spread * q.standard_normal()),
        field_seed=b.site[i] + 7, field_prob=float({"florida": 0.45, "georgia": 0.5}.get(b.region[i], 0.8)),
        rough=tune["rough"] * spread, t0=t0, delay=float(q.uniform(360, 720)), sat_drop=float(q.choice([0.05, 0.3 + 0.4 * shift])),
        d_mass=nominal, d_cd0=c * 1.03, d_k=kk, roll=float(q.uniform(0.26, 0.42)), v_top=0.8 * vne,
    )  # fmt: skip
    # Time available: until the forecast says the day is nearly over.
    hours = 0.0
    while hours < 5.5 and h + hours < 9 and b.usable(i, int(min(h + hours, 9))):
        hours += 0.5
    frac = t0 / 3600 - h
    hours = max(1.0, hours - frac)
    avg = slice(h, min(h + max(1, int(hours)), 10))
    speed = expected_speed(b.wst[i, avg].mean(), b.top[i, avg].mean(), b.wind[i, avg].mean(), g)
    share = float(q.uniform(0.30, 0.85)) if size is None else size
    km = float(np.clip(speed * hours * 3.6 * share, 40, 400))
    v["limit"] = min(3600 * hours * 1.15 + 600, 6 * 3600)
    n = int(q.choice([1, 2, 3], p=[0.15, 0.5, 0.35])) if km < 170 else int(q.choice([2, 3, 4]))
    for _ in range(200):
        # Closed circuits with sensible legs that stay in the region.
        th = q.random() * 6.283
        turn = q.choice([-1, 1]) * (2 * math.pi / (n + 1)) * q.uniform(0.75, 1.2, n)
        pts = [np.zeros(2)]
        for r in range(n):
            pts.append(pts[-1] + np.array([math.sin(th), math.cos(th)]) * q.uniform(0.6, 1.4))
            th += turn[r]
        pts.append(np.zeros(2))
        a = np.array(pts)
        legs = np.hypot(*np.diff(a, axis=0).T)
        a *= km * 1000 / legs.sum()
        if np.abs(a).max() < 60000 and legs.min() / legs.sum() > 0.12:
            break
    else:
        # Too long for one lap inside the region: fly a triangle more than once.
        laps = int(math.ceil(km / 240))
        side = km * 1000 / laps / 3
        tri = np.array([[0, 0], [0, side], [side * 0.866, side * 0.5]]) if side < 60000 else np.array([[0, 0], [0, 58000], [50000, 29000]])
        a = np.array([*list(tri) * laps, [0, 0]])
        km = float(np.hypot(*np.diff(a, axis=0).T).sum() / 1000)
    a = a[1:]
    wp = np.zeros((2, 12))
    wp[:, : len(a)] = a.T
    v["n_wp"] = len(a)
    elev = float(core[f.ELEV])
    home = float(W[i, 1, 0, f.ELEV, 11:13, 11:13].mean())
    v.update(goal=home, km=km, margin=guard, cadence=10)
    # Intervene after all random weather/task draws, so the comparison is paired.
    if factor is not None:
        if shift or recorded:
            raise ValueError("Single-factor experiments require the normal procedural sky")
        if factor == "width":
            k[air.RADIUS] *= math.exp(-0.12)
        elif factor == "strength":
            v["wmul"] *= math.exp(-0.10)
        elif factor == "drag":
            v["drag"] += 0.10
        elif factor == "instruments":
            v["alt_bias"] *= 2.5
            v["ias_bias"] = 1 + 2.5 * (v["ias_bias"] - 1)
            v["te_noise"] = 0.08 + (v["te_noise"] - 0.08) * (0.625 - 0.08) / (0.25 - 0.08)
            v["lag"] = 1.0 + 1.5 * (v["lag"] - 1.0)
        elif factor == "latency":
            v["delay"] = 720.0  # longest supported delivery delay, same dropouts
        else:
            raise ValueError(f"Unknown factor: {factor}")
    if drift_sd:
        # Independent instrument stream, shared across calibrated/uncalibrated pairs.
        v["alt_drift"] = np.random.default_rng([int(seed), 7613]).normal(0, drift_sd)
    if alt_bias is not None:
        v["alt_bias"] = float(alt_bias)
    if calibrate_sd is not None:
        # Optional simulated ground check at a surveyed departure field. The
        # independent reference error includes drift since the ground check.
        noise = np.random.default_rng([int(seed), 7612]).normal(0.0, calibrate_sd)
        indicated_on_ground = home + v["alt_bias"] + noise
        v["alt_bias"] -= indicated_on_ground - home
    for key, val in (centring or {}).items():
        v["kf_" + key] = val
    for key, val in v.items():
        p[f.Q[key]] = val
    # Release from tow in the lower half of the working band.
    rel = float(np.clip(q.uniform(0.45, 0.8) * top, 450, 900))
    s0 = np.zeros(f.NS)
    st = dict(
        t=t0, x=float(q.uniform(-2500, 2500)), y=float(q.uniform(-2500, 2500)), h=home + rel,
        v=s0[0] + 28.0, psi=float(q.uniform(-3.14, 3.14)), low=rel, gnd=home, agl_gnd=home,
        we=float(W[i, 0, h, f.U1, 12, 12]), wn=float(W[i, 0, h, f.V1, 12, 12]), p00=2.0, p11=2.0,
        dist0=km, height0=rel, dx=float(q.random() * 1e5), dy=float(q.random() * 1e5),
    )  # fmt: skip
    for key, val in st.items():
        s0[f.S[key]] = val
    s0[f.S["gx"]], s0[f.S["gy"]], s0[f.S["gh"]] = st["x"], st["y"], st["h"]
    s0[f.S["gh"]] += v["alt_bias"]
    s0[f.S["hdg"]], s0[f.S["tas"]], s0[f.S["ias"]] = st["psi"], st["v"], st["v"]
    s0[f.S["gvx"]] = st["v"] * math.sin(st["psi"]) + st["we"]
    s0[f.S["gvy"]] = st["v"] * math.cos(st["psi"]) + st["wn"]
    name = dict(seed=int(seed), region=str(b.region[i]), day=str(b.day[i]), hour=int(h), condition=describe(b, i, h), glider=NAMES[g], km=km, les=bool(recorded), elev=elev)
    return s0, p, k, wp, name


class Fleet:
    """A batch of flights stepped together. With `queue`, flies a fixed list of seeds once each."""

    def __init__(self, n, seed=0, queue=None, reward=None, every=12, estimator=None, volumes=None,
                 seconds=10, keep_truth=False, leads=(0.0, 600.0), record=False, **draw):
        if reward is None or set(reward) != set(REWARD):
            raise ValueError("Pass every reward setting explicitly, for example dict(REWARD)")
        self.book = Book.load()
        self.n, self.seconds, self.every = n, seconds, every
        self.draw = draw
        self.reward = np.array([reward[k] for k in REWARD], float)
        self.vol, self.meta = volumes if volumes is not None else (np.zeros((1, 2, 2, 2, 2), np.int16), np.ones((1, 5)))
        self.draw.setdefault("volumes", 0 if volumes is None else len(self.vol))
        self.next = int(seed)
        self.queue = list(queue) if queue is not None else None
        self.estimator = estimator
        self.st, self.pr = np.zeros((n, f.NS)), np.zeros((n, f.NP))
        self.sky = np.zeros((n, len(air.SKY)))
        self.wx, self.wy = np.zeros((n, 12)), np.zeros((n, 12))
        self.climbs = np.zeros((n, f.CLIMBS, f.NC))
        self.trail = np.full((n, feeds.TRAIL, 4), -1.0)
        self.rng = np.zeros(n, np.uint64)
        self.feed_rng = np.zeros(n, np.uint64)
        self.names = [None] * n
        self.obs = np.zeros((n, cockpit.WIDTH), np.float32)
        self.rew = np.zeros(n)
        self.maps = np.zeros((n, feeds.CHANNELS, feeds.N, feeds.N), np.float32)
        self.truth = np.zeros((n, 2, feeds.N, feeds.N), np.float32)
        self.lift = np.zeros((n, 2, feeds.N, feeds.N), np.float32)
        self.lift_at = np.zeros((n, 3))
        self.leads = np.array(leads, float)
        self.log = np.zeros((n, seconds if record else 0, 4))
        self.tick = 0
        self.keep_truth = keep_truth
        self.ended = np.zeros(n, bool)
        self.st[:, f.S["done"]] = 1.0
        self.renew(np.arange(n))
        self.look()

    def renew(self, idx):
        for i in idx:
            if self.queue is None:
                seed, self.next = self.next, self.next + 1
            elif self.queue:
                seed = self.queue.pop(0)
            else:
                self.names[i] = None
                continue
            extra = {}
            if isinstance(seed, tuple):
                seed, extra = seed
            s, p, k, wp, name = scenario(seed, **{**self.draw, **extra})
            self.st[i], self.pr[i], self.sky[i] = s, p, k
            self.wx[i], self.wy[i] = wp
            self.climbs[i] = 0.0
            self.climbs[i, :, 3] = -1e9
            self.trail[i] = -1.0
            self.rng[i] = np.uint64((int(seed) * 2654435761 + 88172645463325252) % (1 << 63))
            self.feed_rng[i] = np.uint64((int(seed) * 1181783497 + 362436069362436069) % (1 << 63))
            self.maps[i], self.truth[i] = 0.0, 0.0
            self.names[i] = name
            f.refresh(self.st[i], self.pr[i], self.sky[i], self.book.W)
            f.init_scans(self.st[i], self.sky[i])
            # A new flight gets a neutral map until the next update.
            self.lift[i] = 0.0
            self.lift_at[i] = s[f.S["x"]], s[f.S["y"]], s[f.S["t"]]

    def look(self, due=None, truth=False):
        """Refresh the lift maps of the flights in `due` (all by default) from the feeds."""
        if self.estimator is None and not truth and not self.keep_truth:
            return
        due = np.arange(self.n) if due is None else np.asarray(due, np.int64)
        if not len(due):
            return
        truth = truth or getattr(self.estimator, "needs_truth", False) or self.keep_truth
        feeds.rasters(
            due, self.st, self.pr, self.sky, self.book.W, self.vol, self.meta, self.trail, self.feed_rng, self.maps, self.truth, truth, self.leads,
        )  # fmt: skip
        if self.estimator is not None:
            self.lift[due] = self.estimator(self, due)
        self.lift_at[due, 0], self.lift_at[due, 1] = self.st[due, f.S["gx"]], self.st[due, f.S["gy"]]
        self.lift_at[due, 2] = self.st[due, f.S["t"]]

    def observe(self):
        return cockpit.observe(self.st, self.pr, self.climbs, self.wx, self.wy, self.book.W, self.lift, self.lift_at, self.book.season, self.obs)

    def step(self, kind, act):
        """kind: cruise, circle left, circle right, go to a field. Returns reward, ended flags."""
        f.advance(
            self.st, self.pr, self.sky, self.book.W, self.vol, self.meta, self.climbs, self.wx, self.wy,
            np.asarray(act, float), np.asarray(kind, np.int64), self.reward, self.rew, self.rng, self.seconds, self.log,
        )  # fmt: skip
        self.tick += 1
        s = self.st
        k = self.tick % feeds.TRAIL
        self.trail[:, k, 0], self.trail[:, k, 1] = s[:, f.S["gx"]], s[:, f.S["gy"]]
        self.trail[:, k, 2], self.trail[:, k, 3] = s[:, f.S["net10"]], s[:, f.S["t"]]
        live = np.array([x is not None for x in self.names])
        self.ended = (s[:, f.S["done"]] > 0.5) & live
        self.rew[~live] = 0.0
        return self.rew, self.ended

    def finish(self):
        """Collect finished flights and start new ones in their place."""
        idx = np.flatnonzero(self.ended)
        out = []
        for i in idx:
            s, p = self.st[i], self.pr[i]
            out.append(
                dict(
                    self.names[i], outcome=int(s[f.S["outcome"]]), seconds=s[f.S["t"]] - p[f.Q["t0"]], limit=p[f.Q["limit"]],
                    low=s[f.S["low"]], circles=int(s[f.S["circles"]]), circle_s=s[f.S["circle_s"]], cruise_s=s[f.S["cruise_s"]],
                    low_s=s[f.S["low_s"]], done_km=self.progress(i), overrides=int(s[f.S["overrides"]]),
                )
            )  # fmt: skip
        self.renew(idx)
        # Each flight keeps its own update times, so results don't depend on who flies alongside.
        ticks = np.rint((self.st[:, f.S["t"]] - self.pr[:, f.Q["t0"]]) / self.seconds).astype(int)
        self.look(np.flatnonzero((ticks % self.every == 0) & (self.st[:, f.S["done"]] < 0.5)))
        return out

    def progress(self, i):
        k, n = int(self.st[i, f.S["score_idx"]]), int(self.pr[i, f.Q["n_wp"]])
        if self.st[i, f.S["outcome"]] == f.FINISHED:
            return self.pr[i, f.Q["km"]]
        x, y = self.st[i, f.S["x"]], self.st[i, f.S["y"]]
        left = 0.0
        for q in range(k, n):
            left += math.hypot(self.wx[i, q] - x, self.wy[i, q] - y)
            x, y = self.wx[i, q], self.wy[i, q]
        return max(0.0, self.pr[i, f.Q["km"]] - left / 1000)
