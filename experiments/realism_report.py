"""Rebuild the realism figures and held-out distribution checks, publishing aggregates only."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from realism_flights import ARCHIVE, REPORT, ROOT, WORK, digest, measured_day
from scipy.stats import wasserstein_distance

DISPLAY = {
    "climb_rate": ("Climb", "m/s"),
    "climb_duration": ("Duration", "s"),
    "circle_radius": ("Turn radius", "m"),
    "gap_km": ("Between climbs", "km"),
    "speed": ("Ground speed", "m/s"),
    "loss_per_km": ("Cruise loss", "m/km"),
    "height_acf": ("Vertical speed", "5 s correlation"),
    "climb_fraction": ("Climbing", "fraction"),
}


def overhead(d):
    """Retrospective climb events in non-overlapping 60 s windows along flown paths."""
    d = d.sort_values("utc")
    t = (d.utc - d.utc.iloc[0].normalize()).dt.total_seconds().to_numpy()
    z = d.alt_m.to_numpy()
    active = np.flatnonzero(z > 250.0)
    if not len(active):
        return []
    cloud = d.goes_cloud.to_numpy()
    age = d.goes_scan_age_s.to_numpy()
    out = []
    for start in range(18 * 3600, 18 * 3600 + 1800, 60):
        i, j = np.searchsorted(t, [start, start + 60])
        if j >= len(t) or t[i] < t[active[0]] + 300 or t[i] - start > 8 or t[j] - start - 60 > 8:
            continue
        if not np.isfinite(cloud[i]) or not np.isfinite(age[i]) or age[i] < 0:
            continue
        times = t[i : j + 1]
        alt = z[i : j + 1]
        if (
            np.max(np.diff(times)) > 10
            or min(alt) <= 250
            or (abs(np.diff(alt) / np.diff(times)) > 10).any()
        ):
            continue
        out.append(
            dict(cloud=int(cloud[i]), scan_age_s=age[i], gain_rate=(z[j] - z[i]) / (t[j] - t[i]))
        )
    return out


def observed_windows(ref):
    samples = []
    clouds = []
    raw = pd.read_csv(
        ARCHIVE / "fixes.csv",
        usecols=["flight_id", "utc", "lat", "lon", "alt_m", "goes_cloud", "goes_scan_age_s"],
    )
    raw["utc"] = pd.to_datetime(raw.utc, utc=True)
    for _, flight in raw.groupby("flight_id"):
        day = flight.utc.iloc[0].strftime("%Y-%m-%d")
        if day not in ref.index:
            continue
        clouds.extend(dict(day=day, **c) for c in overhead(flight))
        try:
            m = measured_day(flight)
        except ValueError as exc:
            if str(exc) != "No usable tracks in this sample":
                raise
            continue
        samples.append(dict(day=day, method="observed", **m))
    frame = pd.DataFrame(samples)
    for date, g in frame.groupby("day"):
        assert len(g) == ref.loc[date, "windows"]
        for k in DISPLAY:
            np.testing.assert_allclose(g[k].mean(), ref.loc[date, k], equal_nan=True)
    cloud = pd.DataFrame(clouds)
    cloud["hit"] = cloud.gain_rate.ge(0.5)
    cloud.groupby(["day", "cloud"]).agg(
        windows=("hit", "size"),
        climb_fraction=("hit", "mean"),
        mean_climb=("gain_rate", "mean"),
        median_scan_age_s=("scan_age_s", "median"),
    ).to_csv(REPORT / "cloud-exposure.csv")
    return frame


def distributions(check, ref):
    obs = observed_windows(ref)
    generated = []
    for row in check.itertuples():
        cache = list(WORK.glob(f"{row.day}-{row.method}-*.json"))
        assert len(cache) == row.launches
        for f in sorted(cache):
            rec, _ = json.loads(f.read_text())
            if rec is not None:
                generated.append(dict(day=row.day, method=row.method, **rec))
    g = pd.concat([obs, pd.DataFrame(generated)], ignore_index=True)
    rows = []
    for (day, name), part in g.groupby(["day", "method"]):
        for k in DISPLAY:
            values = part[k].dropna()
            target = obs.loc[obs.day.eq(day), k].dropna()
            distance = (
                wasserstein_distance(values, target) if len(values) and len(target) else np.nan
            )
            rows.append(
                dict(
                    day=day,
                    method=name,
                    metric=k,
                    n=len(values),
                    p25=values.quantile(0.25),
                    median=values.median(),
                    p75=values.quantile(0.75),
                    mean=values.mean(),
                    distance=distance,
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(REPORT / "distributions.csv", index=False)
    return table


def scores(check, obs):
    prior = obs[obs.split == "development"].encounter.mean()
    records = []
    for (day, method), g in check.groupby(["day", "method"]):
        p = obs.loc[day, "encounter"]
        q = g.encounter.iloc[0]
        b = g.brier.iloc[0]
        records.append(
            dict(
                day=day,
                split=obs.loc[day, "split"],
                method=method,
                event_fraction=p,
                ensemble_fraction=q,
                development_fraction=prior,
                brier=b,
                reference_brier=p * (1 - prior) ** 2 + (1 - p) * prior**2,
            )
        )
    pd.DataFrame(records).to_csv(REPORT / "encounters.csv", index=False)


def plot_profile(table):
    import matplotlib.pyplot as plt

    methods = {
        "observed": ("Observed tracks", "#17324c"),
        "shifted": ("Original sky", "#9a5426"),
        "conditioned": ("Weather only", "#00796c"),
        "calibrated": ("After fitting", "#6d53ab"),
    }
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 7.5))
    fig.subplots_adjust(top=0.735, bottom=0.18, hspace=0.6, wspace=0.38, left=0.06, right=0.976)
    fig.text(
        0.04, 0.927, "How close are the simulated flights?", size=20, weight="bold", color="#17324c"
    )
    fig.text(
        0.04,
        0.87,
        "Florida contest days, March 18 and 20, 2026    /    18:00–18:30 UTC    /    averages of per-flight telemetry proxies",
        size=12,
        color="#355269",
    )
    days = sorted(table.day.unique())
    for (name, (title, unit)), ax in zip(DISPLAY.items(), axes.flatten(), strict=True):
        sub = table[table.metric == name]
        for i, (key, (label, color)) in enumerate(methods.items()):
            g = sub[sub.method == key].set_index("day")
            if g.empty:
                continue
            ax.bar(
                np.arange(len(days)) - 0.27 + 0.18 * i,
                g.loc[days, "mean"],
                width=0.157,
                label=label,
                color=color,
            )
        ax.set_title(f"{title}  ·  {unit}", loc="left", size=11, color="#17324c", weight="semibold")
        ax.set_xticks([0, 1], ["Mar 18", "Mar 20"])
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(axis="both", colors="#445864", labelsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper left",
        bbox_to_anchor=(0.033, 0.847),
        ncols=len(labels),
        frameon=False,
        fontsize=11,
    )
    fig.text(
        0.04,
        0.079,
        "Two days only. Each simulated arm has eight launches per day. Aircraft, pilot behavior and routes differ from the contest tracks.",
        color="#36556f",
        size=11,
    )
    fig.text(
        0.04,
        0.039,
        "Missing metrics have no eligible segment. GNSS-derived vertical speed mixes glider sink, air motion and speed changes.",
        color="#36556f",
        size=10,
    )
    fig.savefig(REPORT / "flight-comparison.png", dpi=130)
    plt.close(fig)


def plot_sky():
    """A simulated field, in the ground frame, under one archived launch forecast."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from realism_flights import BASE, background

    from soaring_rl.envs.realism import RealisticSoaringEnv

    launch = pd.read_csv(ARCHIVE / "launch.csv")
    row = launch[launch.utc.str.startswith("2024-03-12T18:")].iloc[0]
    env = RealisticSoaringEnv(background(row), task_distance_km=25.0)
    env.reset(seed=BASE + 100)
    field = env.thermals
    east, north = env.wind.get_wind_at_altitude(1000.0)
    x0, y0 = env.state.x, env.state.y
    x = np.linspace(-4000.0, 4000.0, 155)
    y = np.linspace(-3000.0, 3000.0, 117)
    cmap = LinearSegmentedColormap.from_list(
        "air", ["#b54424", "#f4d3bd", "#f6f8f9", "#46a8a4", "#153862"]
    )
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 8.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.1, top=0.82, right=0.84, bottom=0.15, hspace=0.13, wspace=0.08)
    fig.text(
        0.055,
        0.927,
        "The same simulated sky at two heights",
        size=20,
        weight="bold",
        color="#17324c",
    )
    fig.text(
        0.055,
        0.88,
        "Florida, March 12, 2024   /   HRRR background at 18 UTC   /   synthetic thermals and cloud cues",
        size=11,
        color="#355269",
    )
    for i, alt in enumerate((1000.0, 400.0)):
        for j, t in enumerate((0.0, 480.0)):
            field.update(t)
            ax = axes[i, j]
            u, v = x0 - t * east, y0 - t * north
            lift = np.array([[field.get_lift(xx, yy, alt) for xx in x + u] for yy in y + v])
            plot = ax.imshow(
                lift,
                extent=(-4, 4, -3, 3),
                origin="lower",
                cmap=cmap,
                norm=TwoSlopeNorm(0, vmin=-1.25, vmax=3.25),
            )
            dx = (env.cues.x - u + field.period[0] / 2) % field.period[0] - field.period[0] / 2
            dy = (env.cues.y - v + field.period[1] / 2) % field.period[1] - field.period[1] / 2
            mask = (env.cues.s >= 0.25) & (abs(dx) < 3900) & (abs(dy) < 2900)
            ax.scatter(
                dx[mask] / 1000,
                dy[mask] / 1000,
                s=64,
                facecolors="none",
                edgecolors="#192c45",
                linewidths=1.2,
            )
            ax.set_xlim(-4, 4)
            ax.set_ylim(-3, 3)
            if i == 0:
                ax.set_title(["At launch", "Eight minutes later"][j], color="#17324c", size=12)
            else:
                ax.set_xlabel("East of launch (km)")
            if j == 0:
                ax.set_ylabel(f"{alt:,.0f} m AGL\nNorth of launch (km)")
    fig.colorbar(
        plot,
        cax=fig.add_axes([0.86, 0.265, 0.016, 0.44]),
        label="Simulated vertical air motion (m/s)",
        extend="both",
    )
    fig.text(
        0.055,
        0.046,
        "Rings mark noisy cloud cues. Blue indicates lift and orange indicates sink. The pilot never sees the underlying field.",
        size=10,
        color="#355269",
    )
    fig.savefig(REPORT / "sky.png", dpi=130)
    plt.close(fig)
    env.close()


def manifest():
    paths = sorted(
        [
            *Path(__file__).parent.glob("realism*.py"),
            ROOT / "soaring_rl/envs/realism.py",
            ROOT / "soaring_rl/envs/data/tampa-winds-2026.json",
            ROOT / "tests/test_realism.py",
            *[
                p
                for p in REPORT.iterdir()
                if p.suffix in (".csv", ".png", ".json") and p.name != "manifest.json"
            ],
        ]
    )
    meta = {
        "files": {p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
        "fixes_sha256": digest(ARCHIVE / "fixes.csv"),
    }
    (REPORT / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    obs = pd.read_csv(REPORT / "observed.csv").set_index("day")
    check = pd.read_csv(REPORT / "held-out.csv")
    data = distributions(check, obs[obs.split != "development"])
    scores(check, obs)
    plot_profile(data[data.day.isin(obs[obs.split == "test"].index)])
    plot_sky()
    manifest()
