"""Check that a pilot uses its inputs, what each input group is worth, and what it costs to run.

Usage: world_respond.py --pilot path.pt [--flights 1024] [--device cpu] [--skip-flights]

1. Records cockpit states from validation flights, changes one thing in each state (forecast, height,
   wind, glider, ...) and compares the plan before and after. The hidden sky is never touched.
2. Blanks one input group at a time (training average instead of the reading) over paired flights.
3. Counts parameters and times one decision on a single CPU thread.
Writes docs/world/behaviour.json, .md and .png.
"""

import argparse
import json
import math
import sys
import time

import numba
import numpy as np
import torch
from world_tools import Network, fly, paired, summary

from soaring_rl.world import cockpit, fleet, lift
from soaring_rl.world import flight as f
from soaring_rl.world.classic import classic
from soaring_rl.world.gliders import GLIDERS, coefficients, density, polar, speed_to_fly
from soaring_rl.world.gliders import NAMES as GLIDER_NAMES
from soaring_rl.world.policy import LOW, Pilot, load, plans

DOCS = fleet.ROOT / "docs/world"
IN = {n: i for i, n in enumerate(cockpit.NAMES)}
S, Q = f.S, f.Q
FIRST = 940_000_000
KEEP = ("st", "pr", "climbs", "wx", "wy", "lift", "lift_at")


# ---------------------------------------------------------------- recorded states


def record(pilot, device, n=1024, looks=10, gap=45):
    """Cockpit states spread over many validation flights, flown by the pilot itself."""
    flt = fleet.Fleet(
        n,
        seed=FIRST,
        split="val",
        reward=dict(fleet.REWARD),
        estimator=lift.load(device=device),
        every=24,
    )
    fly_it = Network(pilot, device=device)
    out = {k: [] for k in KEEP}
    for t in range(1, looks * gap + 1):
        _, ended = flt.step(*fly_it(flt.observe(), flt))
        ended = ended.copy()
        flt.finish()
        fly_it.reset(ended)
        if t % gap == 0:
            live = flt.st[:, S["done"]] < 0.5
            for k in KEEP:
                out[k].append(getattr(flt, k)[live].copy())
    return (
        {k: np.concatenate(v) for k, v in out.items()},
        flt.book,
        flt.maps[flt.st[:, S["done"]] < 0.5][:256].copy(),
    )


READING = (
    "Theory here is MacCready's: fly faster when you expect stronger climbs or have height to spare, and take weaker "
    "climbs when low. Between climbs, wind should not change the speed, because thermals drift with it. Climbing while "
    "a headwind carries you back does cost distance, so circling less then is sensible. The conventional pilot applies its tuned rules, "
    "which is why several of its answers do not move at all."
)


class Frozen:
    """A set of recorded states that can be edited and shown to a pilot again."""

    def __init__(self, data, book):
        self.__dict__.update({k: v.copy() for k, v in data.items()})
        self.book = book

    def pick(self, keep):
        return Frozen({k: getattr(self, k)[keep] for k in KEEP}, self.book)

    def observe(self):
        out = np.zeros((len(self.st), cockpit.WIDTH), np.float32)
        return cockpit.observe(
            self.st,
            self.pr,
            self.climbs,
            self.wx,
            self.wy,
            self.book.W,
            self.lift,
            self.lift_at,
            self.book.season,
            out,
        )


def mode(x):
    return x.st[:, S["mode"]].astype(int)


def answers(pilot, x, obs, conventional):
    """Chance of circling, speed setting, and heading offset for both pilots on the same inputs."""
    with torch.no_grad():
        logits, mu, _, _ = pilot.heads(torch.as_tensor(obs))
        p = torch.softmax(logits, -1).numpy()
        _, act = plans(p.argmax(1), mu.numpy(), x)
    k, a = classic(obs, conventional)
    q = np.eye(4)[k]
    return {
        "learned": dict(circle=p[:, 1] + p[:, 2], field=p[:, 3], mc=act[:, 1], head=act[:, 0]),
        "conventional": dict(circle=q[:, 1] + q[:, 2], field=q[:, 3], mc=a[:, 1], head=a[:, 0]),
    }


def cruise_speed(x, mc):
    """Airspeed (km/h) the autopilot flies through still air at a speed setting."""
    out = np.zeros(len(mc))
    for i, m in enumerate(mc):
        p, rho = x.pr[i], density(x.st[i, S["gh"]])
        a, b = coefficients(p[Q["area"]], p[Q["d_mass"]], p[Q["d_cd0"]], p[Q["d_k"]], rho)
        out[i] = 3.6 * speed_to_fly(a, b, m, 18.0, p[Q["v_top"]])
    return out


# ---------------------------------------------------------------- one change at a time


def towards(x):
    """Unit vector to the next turnpoint."""
    r, k = np.arange(len(x.st)), x.st[:, S["idx"]].astype(int)
    dx, dy = x.wx[r, k] - x.st[:, S["gx"]], x.wy[r, k] - x.st[:, S["gy"]]
    d = np.hypot(dx, dy) + 1e-6
    return dx / d, dy / d


def with_forecast(x, factor):
    """Thermal strength in the forecast run only. The true run stays as it was."""
    w = x.book.W[:, 0, :, f.WST]
    saved = w.copy()
    w *= factor
    obs = x.observe()
    w[:] = saved
    return obs


def with_climbs(x, rate):
    known = x.climbs[:, :, 3] > 0
    x.climbs[:, :, 2] = np.where(known, rate, x.climbs[:, :, 2])
    x.st[:, S["last_climb"]] = rate
    return x.observe()


def with_height(x, up):
    for k in ("h", "gh", "mode_h"):
        x.st[:, S[k]] += up
    return x.observe()


def with_wind(x, along):
    """Same wind on board and in the forecast, straight along the line to the next point."""
    ax, ay = towards(x)
    x.st[:, S["we"]], x.st[:, S["wn"]] = along * ax, along * ay
    obs = x.observe()
    obs[:, IN["wind_up_along"]], obs[:, IN["wind_up_cross"]] = along / 8, 0.0
    return obs


def with_glider(x, name):
    s, m, c, k, vne, clmax = polar(GLIDER_NAMES.index(name))
    for n, v in dict(
        area=s, d_mass=m, d_cd0=1.03 * c, d_k=k, vne=vne, clmax=clmax, v_top=0.8 * vne
    ).items():
        x.pr[:, Q[n]] = v
    return x.observe()


def with_time(x, share):
    """Time left as a multiple of what a 20 m/s (72 km/h) average needs for the rest of the task."""
    left = (
        np.array(
            [
                f.to_go(s, p, a, b, int(s[S["idx"]]), 1.0)[0]
                for s, p, a, b in zip(x.st, x.pr, x.wx, x.wy, strict=True)
            ]
        )
        / 20.0
        * share
    )
    x.pr[:, Q["limit"]] = x.st[:, S["t"]] - x.pr[:, Q["t0"]] + left
    return x.observe()


def with_fields(x, share):
    x.pr[:, Q["field_prob"]] = share
    return x.observe()


def with_lift_at(x, ray):
    """Turn the lift map so its best direction within reach lies `ray` steps (22.5 degrees) to the right."""
    obs = x.observe()
    a = IN["lift_0_0"]
    rays = obs[:, a : a + 96].reshape(-1, 6, 16)
    best = rays[:, 1:4].mean(1).argmax(1)
    for i, b in enumerate(best):
        rays[i] = np.roll(rays[i], ray - b, axis=1)
    obs[:, a : a + 96] = rays.reshape(-1, 96)
    return obs


def respond(pilot, x, conventional):
    """Low and high setting of each test, with what soaring theory expects from low to high."""
    agl = x.st[:, S["gh"]] - x.st[:, S["agl_gnd"]]
    room = (agl > 620) & (x.observe()[:, IN["height_frac"]] < 0.85)
    final = x.observe()[:, IN["margin1"]] > 0
    noted = x.climbs[:, 0, 3] > 0
    tests = {
        "Forecast thermals 40% weaker → 40% stronger": (np.ones(len(agl), bool), lambda y: with_forecast(y, 0.6), lambda y: with_forecast(y, 1.4), "+ speed"),
        "Remembered climbs 0.5 → 3 m/s": (noted, lambda y: with_climbs(y, 0.5), lambda y: with_climbs(y, 3.0), "+ speed, − circling"),
        "Height 300 m lower → 300 m higher": (room, lambda y: with_height(y, -300.0), lambda y: with_height(y, 300.0), "+ speed, − circling"),
        "Tailwind 8 m/s → headwind 8 m/s": (~final, lambda y: with_wind(y, 8.0), lambda y: with_wind(y, -8.0), "0 between climbs"),
        "Same, on final glide": (final, lambda y: with_wind(y, 8.0), lambda y: with_wind(y, -8.0), "+ speed if height allows"),
        "Glider: ASK-21 → ASG 29": (np.ones(len(agl), bool), lambda y: with_glider(y, "ASK-21"), lambda y: with_glider(y, "ASG 29-18"), "+ speed (mostly by the autopilot)"),
        "Time left: plenty (3×) → tight (1×)": (np.ones(len(agl), bool), lambda y: with_time(y, 3.0), lambda y: with_time(y, 1.0), "+ speed or no change"),
        "Landing fields everywhere → none near (below 600 m)": (agl < 600, lambda y: with_fields(y, 1.0), lambda y: with_fields(y, 0.02), "+ circling"),
        "Best mapped lift 45° left → 45° right": (~final, lambda y: with_lift_at(y, -2), lambda y: with_lift_at(y, 2), "heading moves right"),
    }  # fmt: skip
    out = {}
    for name, (keep, low, high, theory) in tests.items():
        y = x.pick(keep)
        a, b = (answers(pilot, y, go(y.pick(slice(None))), conventional) for go in (low, high))
        glide, turn = mode(y) == f.CRUISE, (mode(y) == f.LEFT) | (mode(y) == f.RIGHT)
        row = dict(theory=theory, cruising=int(glide.sum()), circling=int(turn.sum()))
        sides = (with_glider, ("ASK-21", "ASG 29-18")) if name.startswith("Glider") else None
        for who in a:
            r, t = a[who], b[who]
            lo, hi = y.pick(glide), y.pick(glide)
            if sides:
                sides[0](lo, sides[1][0])
                sides[0](hi, sides[1][1])
            row[who] = dict(
                mc=[float(r["mc"][glide].mean()), float(t["mc"][glide].mean())],
                kmh=[
                    float(cruise_speed(lo, r["mc"][glide]).mean()),
                    float(cruise_speed(hi, t["mc"][glide]).mean()),
                ],
                start=[
                    float(100 * r["circle"][glide].mean()),
                    float(100 * t["circle"][glide].mean()),
                ],
                leave=[
                    float(100 * (1 - r["circle"][turn]).mean()),
                    float(100 * (1 - t["circle"][turn]).mean()),
                ]
                if turn.any()
                else None,
                heading=[
                    float(np.degrees(r["head"][glide]).mean()),
                    float(np.degrees(t["head"][glide]).mean()),
                ],
            )
        out[name] = row
        print(
            name,
            {w: {k: np.round(v, 2).tolist() for k, v in row[w].items() if v} for w in a},
            flush=True,
        )
    return out


# ---------------------------------------------------------------- what each input group is worth


class Blanked(Network):
    """The pilot with one input group held at its training average."""

    def __init__(self, pilot, group, device):
        super().__init__(pilot, device=device)
        self.cut, self.fill = cockpit.SLICES[group], pilot.mean[cockpit.SLICES[group]].cpu().numpy()

    def __call__(self, obs, flt):
        obs = obs.copy()
        obs[:, self.cut] = self.fill
        return super().__call__(obs, flt)


def worth(pilot, n, device):
    seeds = range(FIRST + 1_000_000, FIRST + 1_000_000 + n)
    kw = dict(n=512, split="val", estimator=lift.load(device=device), every=24)
    base = fly(Network(pilot, device=device), seeds, **kw)
    out = {"everything": summary(base).to_dict()}
    print("everything", summary(base).round(1).to_dict(), flush=True)
    for group in cockpit.GROUPS:
        d = fly(Blanked(pilot, group, device), seeds, **kw)
        out[group] = summary(d).to_dict() | {
            "loss": [-v for v in paired(d, base)],
            "loss_reserve": [-v for v in paired(d, base, "reserve")],
        }
        out[group]["loss"][1:] = sorted(out[group]["loss"][1:])
        out[group]["loss_reserve"][1:] = sorted(out[group]["loss_reserve"][1:])
        print(
            group,
            "finish",
            round(out[group]["finish"], 1),
            "loss",
            np.round(out[group]["loss"], 1).tolist(),
            flush=True,
        )
    return out


# ---------------------------------------------------------------- can a small computer run it?


def rounded(model):
    """Copy with weights rounded to 8 bits per output channel."""
    import copy

    m = copy.deepcopy(model)
    for w in m.parameters():
        if w.ndim > 1:
            top = (
                w.detach()
                .abs()
                .flatten(1)
                .max(1)
                .values.clamp(min=1e-9)
                .reshape(-1, *[1] * (w.ndim - 1))
                / 127
            )
            w.data = (w / top).round() * top
    return m


def clock(go, repeat=300):
    for _ in range(20):
        go()
    t = []
    for _ in range(repeat):
        a = time.perf_counter()
        go()
        t.append(time.perf_counter() - a)
    return 1000 * float(np.median(t))


def cost(pilot, x, pictures):
    threads, numbas = torch.get_num_threads(), numba.get_num_threads()
    torch.set_num_threads(1)
    numba.set_num_threads(1)
    est = lift.load(device="cpu")
    obs = x.observe()
    one = torch.as_tensor(obs[:1])
    y = x.pick(slice(0, 1))
    flown = sum(
        p.numel()
        for n, p in pilot.named_parameters()
        if not n.startswith(("critic", "aux", "log_std"))
    )
    maps = pictures[:1]
    out = dict(
        pilot_parameters=flown, pilot_kb_float32=flown * 4 / 1024, pilot_kb_int8=flown / 1024,
        lift_parameters=sum(p.numel() for p in est.model.parameters()),
    )  # fmt: skip
    with torch.no_grad():
        out["pilot_ms"] = clock(lambda: pilot.heads(one))
        out["lift_ms"] = clock(lambda: est.model(torch.as_tensor(maps)), 100)
        out["inputs_ms"] = clock(y.observe)
        real = pilot.heads(torch.as_tensor(obs))
        tests = {"weights rounded to 8 bits": rounded(pilot)}
        if not pilot.memory:
            tests["8-bit integer arithmetic"] = torch.ao.quantization.quantize_dynamic(
                pilot, {torch.nn.Linear}, dtype=torch.qint8
            )
        for name, m in tests.items():
            got = m.heads(torch.as_tensor(obs))
            cruise = real[0].argmax(1) == 0
            out[name] = dict(
                same_plan=float(100 * (got[0].argmax(1) == real[0].argmax(1)).float().mean()),
                speed_setting_error=float(
                    1.2 * (got[1][cruise, 1] - real[1][cruise, 1]).abs().mean()
                ),
                heading_error_deg=float(
                    math.degrees(0.8) * (got[1][cruise, 0] - real[1][cruise, 0]).abs().mean()
                ),
            )
        if "8-bit integer arithmetic" in tests:
            out["pilot_int8_ms"] = clock(lambda: tests["8-bit integer arithmetic"].heads(one))
        real_map = est.model(torch.as_tensor(pictures))
        out["lift_int8_error"] = float(
            (rounded(est.model)(torch.as_tensor(pictures)) - real_map).abs().mean() / real_map.std()
        )
    out["onnx"] = "not installed, not tested"
    torch.set_num_threads(threads)
    numba.set_num_threads(numbas)
    return out


# ---------------------------------------------------------------- write-up


def figure(r):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, other, ink, soft, rule, paper = (
        "#257de0",
        "#f47230",
        "#191919",
        "#666666",
        "#e5e5e5",
        "#ffffff",
    )
    plt.rcParams.update(
        {
            "font.family": ["Segoe UI", "DejaVu Sans"],
            "font.size": 10,
            "text.color": ink,
            "axes.labelcolor": soft,
        }
    )
    both = bool(r["inputs"])
    fig, axes = plt.subplots(
        1,
        3 if both else 2,
        figsize=(15.5 if both else 11, 5.6),
        facecolor=paper,
        gridspec_kw=dict(width_ratios=[1, 1, 1][: 3 if both else 2]),
    )
    names = list(r["responses"])[:8]
    short = [
        "Stronger thermals\nforecast",
        "Better climbs\nso far",
        "Higher",
        "Headwind,\nbetween climbs",
        "Headwind,\nfinal glide",
        "Better glider",
        "Less time left",
        "No landing fields\n(low)",
    ]
    y = np.arange(len(names))[::-1]
    for ax, key, title, unit in (
        (axes[0], "mc", "Speed setting", "change in MacCready setting, m/s"),
        (
            axes[1],
            "start",
            "Chance of starting a climb",
            "change while cruising, percentage points",
        ),
    ):
        for who, c, dy in (("learned", blue, 0.19), ("conventional", other, -0.19)):
            v = [r["responses"][n][who][key][1] - r["responses"][n][who][key][0] for n in names]
            ax.barh(
                y + dy,
                v,
                0.34,
                color=c,
                label={"learned": "Learned pilot", "conventional": "Conventional pilot"}[who],
            )
        ax.axvline(0, color=soft, lw=1)
        ax.set_title(title, loc="left", fontweight="bold", fontsize=12, pad=26)
        ax.set_xlabel(unit)
        ax.set_yticks(y, short if ax is axes[0] else [""] * len(y))
    axes[0].legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.0),
        ncol=2,
        frameon=False,
        fontsize=9,
        handlelength=1,
        columnspacing=1.2,
        borderaxespad=0.2,
    )
    if both:
        ax = axes[2]
        label = dict(
            task="Route and time",
            flight="Height, speed, vario",
            circle="Climb in progress",
            wind="Wind",
            glider="Glider type",
            memory="Past climbs",
            forecast="Weather forecast",
            fields="Landing fields",
            map="Lift map",
        )
        rows = sorted(
            ((k, v["loss"]) for k, v in r["inputs"].items() if k != "everything"),
            key=lambda q: q[1][0],
        )
        for i, (_, v) in enumerate(rows):
            ax.plot(v[1:], [i, i], color=blue, lw=2, solid_capstyle="round")
            ax.plot(v[0], i, "o", ms=8, color=blue, mec=paper, mew=1.5)
        # One input can dwarf the rest. Cut the axis there and write its value instead.
        high = rows[-1][1]
        if len(rows) > 1 and high[0] > 3 * rows[-2][1][2]:
            edge = 1.35 * rows[-2][1][2]
            ax.set_xlim(min(v[1] for _, v in rows) - 1, edge)
            ax.lines[-1].set_visible(False)
            ax.lines[-2].set_visible(False)
            ax.annotate(
                f"{high[0]:.0f} points, off the scale",
                (edge, len(rows) - 1),
                (edge * 0.94, len(rows) - 1),
                ha="right",
                va="center",
                color=ink,
                arrowprops=dict(arrowstyle="->", color=blue, lw=2),
            )
        ax.axvline(0, color=soft, lw=1)
        ax.set_yticks(range(len(rows)), [label[k] for k, _ in rows])
        ax.set_title(
            "Finishes lost without each input", loc="left", fontweight="bold", fontsize=12, pad=26
        )
        ax.set_xlabel("percentage points, with 95% interval")
    for ax in axes:
        ax.set_facecolor(paper)
        ax.grid(axis="x", color=rule, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelcolor=ink)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout(w_pad=3)
    fig.savefig(DOCS / "behaviour.png", dpi=130, facecolor=paper)


def write(r):
    def two(v, d=1):
        return "–" if v is None else f"{v[0]:.{d}f} → {v[1]:.{d}f}"

    t = [
        "# Does the pilot use its inputs?",
        "",
        f"Written by `experiments/world_respond.py` for `{r['pilot']}`, from {r['states']:,} recorded validation states.",
        "",
        "![How the pilot responds to its inputs](behaviour.png)",
        "",
    ]
    t += [
        "## One change at a time",
        "",
        "Everything else in the cockpit stays the same. L is the learned pilot, C the conventional one.",
        "",
    ]
    t += [
        "| Change | Soaring theory | Speed setting L (m/s) | Speed setting C (m/s) | Cruise speed L (km/h) | Starts a climb L (%) | Starts a climb C (%) | Leaves a climb L (%) | Leaves a climb C (%) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for n, v in r["responses"].items():
        a, b = v["learned"], v["conventional"]
        t.append(
            f"| {n} | {v['theory']} | {two(a['mc'], 2)} | {two(b['mc'], 2)} | {two(a['kmh'], 0)} | {two(a['start'])} | {two(b['start'])} | {two(a['leave'])} | {two(b['leave'])} |"
        )
    v = list(r["responses"].values())[-1]
    t += [
        "",
        f"**Lift map.** Moving the best mapped lift from 45° left to 45° right of the route turns the learned pilot's heading from {two(v['learned']['heading'])}° and the conventional pilot's from {two(v['conventional']['heading'])}° (positive is right).",
        "",
    ]
    t += [READING, ""]
    if r["inputs"]:
        t += [
            "## What each input is worth",
            "",
            f"The same pilot, not retrained, with one group held at its training average over {int(r['inputs']['everything']['flights']):,} paired flights. A group the pilot leans on hurts more here than it would if the pilot had been trained without it.",
            "",
        ]
        t += [
            "| Input held at average | Finish (%) | Points lost (95% interval) | Points lost with 300 m reserve |",
            "|---|---:|---:|---:|",
            f"| nothing | {r['inputs']['everything']['finish']:.1f} | | |",
        ]
        for k, v in sorted(
            ((k, v) for k, v in r["inputs"].items() if k != "everything"),
            key=lambda q: -q[1]["loss"][0],
        ):
            t.append(
                f"| {k} | {v['finish']:.1f} | {v['loss'][0]:.1f} ({v['loss'][1]:.1f} to {v['loss'][2]:.1f}) | {v['loss_reserve'][0]:.1f} ({v['loss_reserve'][1]:.1f} to {v['loss_reserve'][2]:.1f}) |"
            )
        t.append("")
    c = r["cost"]
    t += [
        "## Can a small computer run it?",
        "",
        "Timed for one glider on one thread of a desktop CPU that was also training other pilots, so treat the times as upper limits for this machine. A Raspberry Pi was not tested.",
        "",
        "| Part | Parameters | Time |",
        "|---|---:|---:|",
    ]
    t += [
        f"| Pilot network, every decision | {c['pilot_parameters']:,} ({c['pilot_kb_float32']:.0f} kB, or {c['pilot_kb_int8']:.0f} kB in 8 bits) | {c['pilot_ms']:.2f} ms |",
        f"| Building its inputs, every decision | | {c['inputs_ms']:.2f} ms |",
        f"| Lift map, every few minutes | {c['lift_parameters']:,} | {c['lift_ms']:.1f} ms |",
        "",
    ]
    for k in ("weights rounded to 8 bits", "8-bit integer arithmetic"):
        if k in c:
            q = c[k]
            t.append(
                f"- With {k}, the pilot picks the same plan in {q['same_plan']:.2f}% of states. Its speed setting moves by {q['speed_setting_error']:.3f} m/s and its heading by {q['heading_error_deg']:.2f}° on average."
            )
    t.append(
        f"- Rounding the lift map's weights to 8 bits moves its output by {100 * c['lift_int8_error']:.1f}% of its normal spread."
    )
    t += ["- ONNX is not installed here, so export was not tested.", ""]
    (DOCS / "behaviour.md").write_text("\n".join(t), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", default="")
    p.add_argument(
        "--redraw", action="store_true", help="only rewrite the .md and .png from the .json"
    )
    p.add_argument("--flights", type=int, default=1024)
    p.add_argument("--device", default="cpu", help="where the networks run during flights")
    p.add_argument("--skip-flights", action="store_true")
    a = p.parse_args()
    if a.redraw:
        r = json.loads((DOCS / "behaviour.json").read_text())
        write(r)
        return figure(r)
    torch.set_num_threads(4)
    sys.stdout.reconfigure(encoding="utf-8")
    DOCS.mkdir(parents=True, exist_ok=True)
    pilot, run = load(a.pilot, "cpu")
    assert isinstance(pilot, Pilot) and len(LOW) == 5 and GLIDERS
    saved = DOCS / "classic.json"
    conventional = (
        json.loads(saved.read_text()).get("with_map", {}).get("params") if saved.exists() else None
    )
    data, book, maps = record(pilot.to(a.device), a.device)
    pilot = pilot.cpu()
    x = Frozen(data, book)
    r = dict(
        pilot=a.pilot.replace("\\", "/").split("/")[-1],
        trained_decisions=run.get("at"),
        states=len(x.st),
    )
    r["responses"] = respond(pilot, x, conventional)
    r["cost"] = cost(pilot, x, maps)
    print("cost", r["cost"], flush=True)
    r["inputs"] = {} if a.skip_flights else worth(pilot.to(a.device), a.flights, a.device)
    (DOCS / "behaviour.json").write_text(json.dumps(r, indent=1))
    write(r)
    figure(r)


if __name__ == "__main__":
    main()
