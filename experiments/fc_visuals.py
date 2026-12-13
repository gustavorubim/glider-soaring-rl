"""Figures and synchronized replay made exclusively from scored simulation traces."""

import json
import sys
from pathlib import Path

import imageio.v2 as iio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from roll_replays import scene

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/results/computer"
REPORT = ROOT / "docs/flight-computer"
INK = "#17334a"
TEAL = "#00776b"
GOLD = "#bc5423"
BLUE = "#2457ae"
GRAY = "#527083"
COLORS = [BLUE, TEAL, GOLD]
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": GRAY,
        "axes.edgecolor": "#d6e1e7",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "xtick.color": GRAY,
        "ytick.color": GRAY,
        "figure.facecolor": "#f6f9fb",
        "axes.facecolor": "#f6f9fb",
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.grid": True,
        "grid.color": "#dfe9ee",
        "axes.axisbelow": True,
        "axes.unicode_minus": False,
    }
)


def title(fig, caption, sub):
    fig.text(0.045, 0.92, caption, size=22, weight="bold")
    fig.text(0.045, 0.857, sub, size=12, color=GRAY)


def center():
    df = pd.read_csv(REPORT / "centering.csv")
    h = df[df.weather == "shear"].pivot(index="seed", columns="method", values="energy120")
    seed = (h.posterior - h.tracker).idxmax()
    fig, axs = plt.subplots(1, 3, figsize=(13.4, 5.8))
    fig.subplots_adjust(top=0.73, bottom=0.19, wspace=0.26, left=0.065, right=0.97)
    title(
        fig,
        "A core moving faster than the estimated wind",
        f"First 120 seconds   /   case {seed}   /   largest posterior gain in the shear drill   /   positions relative to the moving core",
    )
    tracks = [
        np.load(OUT / "cores" / f"{seed}-{m}.npz") for m in ["tracker", "sector", "posterior"]
    ]
    limit = (
        max(max(abs(z[k][:120] - z["core_" + k][:120])) for z in tracks for k in ("x", "y")) * 1.06
    )
    for ax, z, label, col in zip(
        axs,
        tracks,
        ["Current tracker", "Strongest sector", "Drifting-core estimate"],
        COLORS,
        strict=True,
    ):
        x = z["x"][:120] - z["core_x"][:120]
        y = z["y"][:120] - z["core_y"][:120]
        gain = z["alt"][119] - 800 + (z["speed"][119] ** 2 - 625) / 19.62
        ax.set_aspect("equal")
        ax.plot(x, y, c=col, lw=2)
        ax.scatter(x[-1], y[-1], s=70, color=col, zorder=4)
        ax.scatter(0, 0, color=INK, s=60, marker="+", zorder=5)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="East (m)")
        ax.set_title(f"{label}   {gain:+.0f} m", size=12)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    axs[0].set_ylabel("North (m)")
    fig.text(
        0.045,
        0.046,
        "Cross marks the simulated thermal center. Dots mark the end of each track. Gains include airspeed changes.",
        color=GRAY,
    )
    fig.savefig(REPORT / "centering.png", dpi=135)
    plt.close(fig)


def names():
    base, winner = json.loads((REPORT / "selection.json").read_text())[:2]
    return {
        "clean": "Route",
        base: "Extra training",
        winner: "Instrument PPO",
        "dark": "No cloud map",
        "cautious": "Risk-adjusted MC",
    }


def scorecard():
    h = pd.read_csv(REPORT / "confirm-paired.csv")
    h = h[(h.panel == "all") & (h.reference == "clean")].set_index("variant").loc[list(names())]
    fig, ax = plt.subplots(1, 3, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1, 1, 1.2]})
    fig.subplots_adjust(left=0.17, top=0.72, bottom=0.19, wspace=0.32, right=0.97)
    title(
        fig,
        "Which pilot finishes the course?",
        "120 matched starts   /   two weather panels   /   300 m reserve measured over the entire flight",
    )
    ys = np.arange(5)
    for i, (key, head) in enumerate(
        [
            ("finishes", "Finishes"),
            ("reserve", "Reserve finishes"),
            ("time_pct", "Time on shared finishes"),
        ]
    ):
        a = ax[i]
        a.set_title(head, size=12, pad=10)
        a.set_yticks(ys, list(names().values()) if i == 0 else [""] * 5)
        a.tick_params(axis="y", length=0, labelcolor=INK)
        a.set_ylim(4.6, -0.6)
        a.grid(axis="y", visible=False)
        for j, (_, r) in enumerate(h.iterrows()):
            color = [BLUE, TEAL, GOLD, "#7c5ea5", GRAY][j]
            if i < 2:
                a.barh(j, r[key], height=0.46, color=color)
                a.text(r[key] + 2, j, str(int(r[key])), va="center", weight="bold")
                a.set_xlim(0, h.finishes.max() + 14)
            elif j:
                a.plot([r.time_pct_lo, r.time_pct_hi], [j, j], c=color, lw=2.4)
                a.scatter(r.time_pct, j, color=color, s=60, zorder=5)
                a.text(r.time_pct, j - 0.25, f"{r.time_pct:+.1f}%", ha="center", fontsize=10)
            else:
                a.axvline(0, c=GRAY, ls="--")
                a.text(0, j, "Route reference", ha="center", va="center", fontsize=10)
    fig.text(
        0.045,
        0.052,
        "Negative time means faster. Lines show paired 95% bootstrap intervals. Shared finishes differ by comparison.",
        color=GRAY,
    )
    fig.savefig(REPORT / "scorecard.png", dpi=135)
    plt.close(fig)


def replay():
    variants = list(names())[:3]
    df = pd.read_csv(REPORT / "confirm.csv")
    frames = [df[df.variant == k].set_index("seed") for k in variants]
    ref, base, trained = frames
    diff = trained.seconds / ref.seconds - 1
    shared = (ref.finish * base.finish * trained.finish).astype(bool)
    harm = ref.finish > trained.finish
    gain = ref.finish < trained.finish
    cases = {"shared": int((diff[shared] - diff[shared].median()).abs().idxmin())}
    if harm.any():
        cases["lost"] = int(harm[harm].index.min())
    if gain.any():
        cases["gain"] = int(gain[gain].index.min())
    for name, seed in cases.items():
        tracks = []
        for df0 in frames:
            row = df0.loc[seed].to_dict()
            row.update(seed=seed, agent="Flight computer")
            with np.load(OUT / "confirm" / f"{seed}-{df0.loc[seed, 'agent']}-route.npz") as z:
                s = dict(zip(z["fields"], z["trace"].T, strict=True))
                for j, k in enumerate(["x", "y", "alt", "bank", "speed", "heading"]):
                    s[k] = np.r_[z["initial"][j], s[k]]
                assert json.loads(str(z["row"]))["fingerprint"] == row["fingerprint"]
                tracks.append(
                    dict(
                        row=row,
                        s=s,
                        way=z["waypoints"],
                        modes=np.array(["Policy", "Tracker", "Guidance", "Depart", "Plan"])[
                            z["planning"][:, 0].astype(int)
                        ],
                    )
                )
        draw, n = scene(tracks, labels=list(names().values())[:3])
        draw(n).save(REPORT / f"{name}.png")
        if name == "shared":
            with iio.get_writer(
                REPORT / "race.mp4",
                codec="libx264",
                fps=12,
                quality=8,
                ffmpeg_params=["-movflags", "+faststart", "-threads", "3"],
            ) as writer:
                for t in np.r_[np.linspace(0, n, 337), np.repeat(n, 24)]:
                    writer.append_data(np.asarray(draw(int(t))))
    (REPORT / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")


def branches():
    df = pd.read_csv(REPORT / "decisions.csv")
    df = df[df.split == "extension"]
    a = df[df.action == "normal"].set_index("seed")
    b = df[df.action == "leave"].set_index("seed")
    wins = (a.finish * b.finish).astype(bool)
    fast = (b.seconds - a.seconds)[wins].idxmin()
    harm = a.finish > b.finish
    slow = harm[harm].index.min() if harm.any() else (b.seconds - a.seconds)[wins].idxmax()
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    fig.subplots_adjust(top=0.76, left=0.085, bottom=0.14, hspace=0.65, wspace=0.2, right=0.97)
    title(
        fig,
        "The same departure cue can help or hurt",
        "Two simulated decisions   /   first five minutes after the fork   /   strongest shared time saving and a counterexample",
    )
    for j, seed in enumerate((fast, slow)):
        z = np.load(OUT / "forks" / f"{seed}.npz")
        end = (
            "finish lost"
            if harm.loc[seed]
            else f"{int(b.loc[seed, 'seconds'] - a.loc[seed, 'seconds']):+d} s to finish"
        )
        ax[0, j].set_title(f"Case {seed}    ·    Leave now    ·    {end}", size=12)
        for key, label, color in zip(
            ["normal", "leave", "orbit"],
            ["Route", "Leave now", "One more turn"],
            COLORS,
            strict=True,
        ):
            t = z[key][:300]
            ax[0, j].plot(
                t[:, 0] - z["normal"][0, 0],
                t[:, 1] - z["normal"][0, 1],
                lw=1.7,
                color=color,
                label=label,
            )
            ax[1, j].plot(np.arange(1, len(t) + 1), t[:, 2], lw=1.8, color=color)
        ax[0, j].set_xlabel("East displacement (m)")
        ax[1, j].set_xlabel("Time since decision (s)")
    ax[0, 0].set_ylabel("North displacement (m)")
    ax[1, 0].set_ylabel("Altitude (m)")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False)
    fig.savefig(REPORT / "branches.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    for item in sys.argv[1:]:
        {"center": center, "branches": branches, "replay": replay, "scorecard": scorecard}[item]()
