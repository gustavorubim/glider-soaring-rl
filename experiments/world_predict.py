"""How long do thermal positions stay forecastable? Twin runs of the large-eddy model.

A reference sky is copied, the copy is disturbed, and both run on for an hour. Where the copy still
has its updrafts in the same places, a numerical model started with that error could guide a pilot.

Usage: world_predict.py twins | aligned | grid | speed | report
"""

import copy
import json
import sys
import time

import numpy as np
import torch
from world_les import case

from soaring_rl.world import air, fleet
from soaring_rl.world import flight as f
from soaring_rl.world.les import LES, scale_velocity

OUT = fleet.ROOT / "docs/world"
FILE = OUT / "predictability.json"
N = 200
BLOCK = 10  # cells of 100 m in a 1 km square
EVERY = 120.0
HOUR = 3600.0
DAYS = (1, 4, 9)  # training cases, chosen before any run


def start(k, seed, n=N, dx=100.0, nz=64, patchy=0.35):
    """The same set-up as world_les.build, with a free grid."""
    _, i, h, c = case("train", k)
    b = fleet.Book.load()
    zi = float(np.clip(c[f.ZI], 700, 3200))
    heat = float(c[f.WST] ** 3 * 300 / 9.81 / zi * 1.15 * 1005)
    z = np.array([10, 780, 1480, 3050.0])

    def wind(x):
        return np.interp(x, z, c[[f.U0, f.U1, f.U2, f.U3]]), np.interp(
            x, z, c[[f.V0, f.V1, f.V2, f.V3]]
        )

    land = np.array(
        [[air.land(b.site[i] * 1.0, x * dx, y * dx) for x in range(n)] for y in range(n)]
    )
    r = np.clip(np.arange(n) - (n - 24), 0, 24) / 24
    land = land * (1 - r) + land[:, :1] * r
    land = land * (1 - r)[:, None] + land[:1] * r[:, None]
    sim = LES(
        n=n,
        dx=dx,
        nz=nz,
        zi=zi,
        heat=heat,
        moist=0.5 * heat,
        lcl=float(c[f.LCL]),
        wind=wind,
        land=land,
        seed=seed,
        patchy=patchy,
    )
    info = dict(
        case=k,
        day=str(b.day[i]),
        region=str(b.region[i]),
        hour_utc=16 + h,
        zi=zi,
        heat=heat,
        wind=float(np.hypot(c[f.U1], c[f.V1])),
    )
    return sim, info


def smooth(a, width, dx):
    """Gaussian blur sideways. `width` is the full width at half maximum in metres."""
    s = width / 2.355
    n = a.shape[-1]
    kx, ky = torch.fft.rfftfreq(n, dx, device=a.device), torch.fft.fftfreq(n, dx, device=a.device)
    g = torch.exp(-2 * (np.pi * s) ** 2 * (kx[None] ** 2 + ky[:, None] ** 2))
    return torch.fft.irfft2(torch.fft.rfft2(a) * g, s=(n, n))


def disturb(sim, how, g):
    t = copy.copy(sim)
    if how == "noise":
        t.th = t.th.clone()
        t.th[:20] += 0.01 * torch.randn(t.th[:20].shape, generator=g, device=t.dev)
    elif how == "forecast error":
        t.hf, t.qf = 1.15 * t.hf, 1.15 * t.qf
        t.ub, t.vb = t.ub + 0.7, t.vb - 0.7
        t.u, t.v = t.u + 0.7, t.v - 0.7
    elif how.startswith("blur"):
        w = 1000.0 * float(how.split()[1])
        t.u, t.v, t.w, t.th, t.q = (smooth(a, w, t.dx) for a in (t.u, t.v, t.w, t.th, t.q))
        t.project(t.u, t.v, t.w, 1.0)
    return t


def picture(sim, k, shift=(0, 0)):
    """Mean and strongest updraft in every 1 km square at mid depth."""
    w = torch.roll(0.5 * (sim.w[k] + sim.w[k + 1]), shift, (0, 1))
    m = w.shape[-1] // BLOCK
    b = w[: m * BLOCK, : m * BLOCK].reshape(m, BLOCK, m, BLOCK)
    return b.mean((1, 3)).cpu().numpy(), b.amax((1, 3)).cpu().numpy()


def film(sim, k, seconds, slip=(0.0, 0.0)):
    """Pictures every two minutes. `slip` takes out a known drift (m/s east, north)."""
    end, out = sim.time + seconds, [picture(sim, k)]
    for n in range(1, int(seconds / EVERY) + 1):
        goal = end - seconds + n * EVERY
        while sim.time < goal - 1e-3:
            sim.step(max(0.05, min(sim.stable_dt(), goal - sim.time)))
        out.append(
            picture(
                sim, k, (-round(slip[1] * n * EVERY / sim.dx), -round(slip[0] * n * EVERY / sim.dx))
            )
        )
    return np.array(out)  # time, (mean, peak), north, east


def skill(guess, truth):
    """Correlation, and how much of the best lift the guess would find (0 chance, 1 perfect)."""
    r, gain = [], []
    for a, b in zip(guess, truth, strict=True):
        a, b = a.ravel(), b.ravel()
        r.append(float(np.corrcoef(a, b)[0, 1]))
        m = max(5, len(a) // 20)
        gain.append(
            float((b[a.argsort()[-m:]].mean() - b.mean()) / (np.sort(b)[-m:].mean() - b.mean()))
        )
    return dict(r=r, gain=gain)


ARMS = ("noise", "forecast error", "blur 1", "blur 2", "blur 4")


def load():
    return json.loads(FILE.read_text()) if FILE.exists() else {}


def store(**kw):
    OUT.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps({**load(), **kw}, indent=1))


def twins():
    runs = []
    for c in DAYS:
        t0 = time.time()
        sim, info = start(c, seed=1000 + c)
        while sim.time < HOUR:
            sim.step(min(sim.stable_dt(), HOUR - sim.time))
        depth = sim.depth()
        k = int(0.5 * depth / sim.dz)
        info |= dict(depth=depth, wstar=scale_velocity(info["heat"], depth))
        info["turnover_min"] = depth / info["wstar"] / 60
        truth = film(copy.copy(sim), k, HOUR)
        np.save(fleet.ROOT / f"experiments/results/world/les/twin-{c}-truth.npy", truth)
        g = torch.Generator(device=sim.dev).manual_seed(c)
        arms = {"persistence": np.repeat(truth[:1], len(truth), 0)}
        for how in ARMS:
            arms[how] = film(disturb(sim, how, g), k, HOUR)
            np.save(
                fleet.ROOT / f"experiments/results/world/les/twin-{c}-{how.replace(' ', '-')}.npy",
                arms[how],
            )
        # Another sky over the same ground on the same day: what the land alone gives away.
        other, _ = start(c, seed=2000 + c)
        while other.time < HOUR:
            other.step(min(other.stable_dt(), HOUR - other.time))
        arms["same land, other sky"] = film(other, k, HOUR / 2)
        out = {}
        for name, a in arms.items():
            n = len(a)
            out[name] = {w: skill(a[:, q], truth[:n, q]) for q, w in enumerate(("mean", "peak"))}
        runs.append(dict(info, wall=time.time() - t0, arms=out))
        store(minutes=[q * EVERY / 60 for q in range(len(truth))], twins=runs)
        print(
            info,
            round(time.time() - t0),
            {a: np.round(v["mean"]["r"][::5], 2).tolist() for a, v in out.items()},
            flush=True,
        )
        torch.cuda.empty_cache()


def aligned():
    """The forecast-error twin again, with its wrong drift corrected as a glider measuring wind could."""
    d = load()
    for r in d["twins"]:
        c = r["case"]
        truth = np.load(fleet.ROOT / f"experiments/results/world/les/twin-{c}-truth.npy")
        sim, _ = start(c, seed=1000 + c)
        while sim.time < HOUR:
            sim.step(min(sim.stable_dt(), HOUR - sim.time))
        k = int(0.5 * sim.depth() / sim.dz)
        a = film(disturb(sim, "forecast error", None), k, HOUR, (0.7, -0.7))
        np.save(fleet.ROOT / f"experiments/results/world/les/twin-{c}-aligned.npy", a)
        same = float(np.corrcoef(a[0, 0].ravel(), truth[0, 0].ravel())[0, 1])
        r["arms"]["forecast error, drift corrected"] = {
            w: skill(a[:, q], truth[:, q]) for q, w in enumerate(("mean", "peak"))
        }
        print(
            "aligned",
            c,
            "same start",
            round(same, 4),
            np.round(r["arms"]["forecast error, drift corrected"]["mean"]["r"][::5], 2),
            flush=True,
        )
    store(twins=d["twins"])


def spin(n, dx, nz, seconds, ws=None):
    """One sky: timing plus mixed-layer statistics averaged over the last 20 minutes."""
    sim, info = start(4, seed=7, n=n, dx=dx, nz=nz)
    torch.cuda.synchronize()
    t, steps, rows = time.time(), 0, []
    nxt = seconds - 1200
    while sim.time < seconds:
        sim.step(sim.stable_dt())
        steps += 1
        if sim.time >= nxt:
            nxt += 120
            zi = sim.depth()
            w = 0.5 * (sim.w[1:] + sim.w[:-1])
            s = scale_velocity(info["heat"], zi)
            v = (w**2).mean((1, 2)) / s**2
            skew = (w**3).mean((1, 2)) / (w**2).mean((1, 2)) ** 1.5
            m = int(0.5 * zi / sim.dz)
            # Compare both grids at the same 100 m size.
            p = w[m][None, None]
            if dx < 100:
                p = torch.nn.functional.avg_pool2d(p, round(100 / dx))
            p = p / s
            pk = (
                p
                == torch.nn.functional.max_pool2d(
                    torch.nn.functional.pad(p, (3, 3, 3, 3), mode="circular"), 7, 1
                )
            ) & (p > 1.0)
            area = (n * dx / zi) ** 2
            rows.append([v.max().item(), skew[m].item(), (p > 0.5).float().mean().item(), (p > 1.0).float().mean().item(),
                         pk.sum().item() / area, p.max().item(), v[int(0.2 * zi / sim.dz)].item(), zi])  # fmt: skip
    torch.cuda.synchronize()
    wall = time.time() - t
    names = (
        "variance_max",
        "skew_mid",
        "area_over_0.5",
        "area_over_1",
        "peaks_per_zi2",
        "strongest",
        "variance_low",
        "depth",
    )
    return dict(zip(names, np.mean(rows, 0).tolist(), strict=True)) | dict(
        n=n, dx=dx, nz=nz, km=n * dx / 1000, dz=sim.dz, steps=steps, wall=wall, faster=seconds / wall,
        cells_per_s=n * n * nz * steps / wall, memory_gb=torch.cuda.max_memory_allocated() / 1e9,
    )  # fmt: skip


def grid():
    out = {}
    for name, n, dx, nz in (("100 m", 96, 100.0, 64), ("50 m", 192, 50.0, 128)):
        torch.cuda.reset_peak_memory_stats()
        out[name] = spin(n, dx, nz, 4800.0)
        print(name, {k: round(v, 3) for k, v in out[name].items()}, flush=True)
        torch.cuda.empty_cache()
        store(grid=out)


def speed():
    """Short timed bursts on a developed sky."""
    out = []
    for n, dx, nz in ((128, 100.0, 64), (256, 100.0, 64), (384, 100.0, 64), (256, 200.0, 48)):
        torch.cuda.reset_peak_memory_stats()
        sim, _ = start(4, seed=7, n=n, dx=dx, nz=nz)
        # A developed sky sets the time step, so use a typical one: 0.75 of the stable limit at 5 m/s updrafts.
        dt = min(8.0, 0.75 / (6.0 / dx * 1.4 + 6.5 / sim.dz))
        for _ in range(3):
            sim.step(dt)
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(40):
            sim.step(dt)
        torch.cuda.synchronize()
        w = (time.time() - t) / 40
        out.append(
            dict(
                n=n,
                dx=dx,
                nz=nz,
                km=n * dx / 1000,
                step_s=w,
                dt=dt,
                faster=dt / w,
                cells_per_s=n * n * nz / w,
                memory_gb=torch.cuda.max_memory_allocated() / 1e9,
            )
        )
        print({k: round(v, 3) for k, v in out[-1].items()}, flush=True)
        del sim
        torch.cuda.empty_cache()
        store(speed=out)


LABELS = {
    "noise": ("Tiny noise in a perfect start", "#1b7f4b", "-"),
    "forecast error": ("Perfect start, 15% heat and 1 m/s wind error", "#2a78c2", "-"),
    "forecast error, drift corrected": ("Same errors, with the drift corrected", "#6db3ea", "-"),
    "blur 1": ("Start known at 1 km", "#e0871b", "-"),
    "blur 2": ("Start known at 2 km", "#c9501c", "-"),
    "blur 4": ("Start known at 4 km", "#8c2d19", "-"),
    "persistence": ("No model: old picture moved with the wind", "#444444", "--"),
    "same land, other sky": ("Land pattern only", "#999999", ":"),
}


def average(d, arm, what, score):
    return np.mean([r["arms"][arm][what][score] for r in d["twins"]], 0)


def lasts(d, arm, level=0.5):
    """Minutes until the mean correlation first falls below a level."""
    r = average(d, arm, "mean", "r")
    low = np.flatnonzero(r < level)
    return float(d["minutes"][low[0]]) if len(low) else float(d["minutes"][-1])


def report():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = load()
    t = np.array(d["minutes"])
    store(average={a: {w: {s: average(d, a, w, s).tolist() for s in ("r", "gain")} for w in ("mean", "peak")} for a in LABELS},
          minutes_above_half={a: lasts(d, a) for a in LABELS})  # fmt: skip
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.6), sharex=True)
    for a, (name, color, style) in LABELS.items():
        for x, w, s in ((ax[0], "mean", "r"), (ax[1], "peak", "gain")):
            v = average(d, a, w, s)
            x.plot(t[: len(v)], v, style, color=color, lw=2, label=name)
    ax[0].set(
        title="Are the updrafts in the same places?",
        ylabel="Correlation of 1 km average updraft",
        xlabel="Minutes ahead",
        ylim=(-0.25, 1.02),
        xlim=(0, 60),
    )
    ax[1].set(
        title="Would flying to the best-looking 5% of squares pay?",
        ylabel="Share of the best lift found (0 = chance)",
        xlabel="Minutes ahead",
        ylim=(-0.25, 1.02),
    )
    for x in ax:
        x.grid(alpha=0.25)
        x.axhline(0, color="k", lw=0.6)
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(OUT / "predictability.png", dpi=130)
    for a in LABELS:
        print(
            a,
            lasts(d, a),
            np.round(average(d, a, "mean", "r")[::5], 2),
            np.round(average(d, a, "peak", "gain")[::5], 2),
        )


if __name__ == "__main__":
    dict(report=report, twins=twins, grid=grid, speed=speed, aligned=aligned)[sys.argv[1]]()
