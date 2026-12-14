"""Flight-day diagnostics for the opt-in sky. No raw track is written to docs."""

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_closing

from soaring_rl.envs.realism import Background, RealisticSoaringEnv
from soaring_rl.envs.soaring_env import SoaringEnv

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/realism"
ARCHIVE = ROOT / "experiments/results/flight-archive"
WORK = ROOT / "experiments/results/realism-audit"
PILOT = ROOT / "models/autonomous_pilot"
WINDOW = 1800
BASE = 182230000
SCALES = (0.7, 1.0, 1.45, 2.0)
FIELDS = (
    "fixes",
    "climb_count",
    "climb_rate",
    "climb_duration",
    "circle_radius",
    "gap_km",
    "speed",
    "loss_per_km",
    "height_acf",
    "climb_fraction",
    "encounter",
)
COST_WEIGHTS = {
    "climb_rate": 1.0,
    "climb_duration": 120.0,
    "climb_fraction": 0.25,
    "encounter": 1.0,
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def segments(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def median(x):
    return float(np.median(x)) if len(x) else np.nan


def metrics(t, x, y, z):
    """Extract ground-track proxies at 5 s cadence. Preserve gaps and reject spikes."""
    t, x, y, z = map(lambda a: np.asarray(a, float), (t, x, y, z))
    if len(t) < 13 or not np.all(np.diff(t) > 0):
        return None
    # Standardize small cadence differences. Interpolation is retrospective only.
    ticks = np.arange(t[0], t[-1] + 0.01, 5.0)
    ix = np.searchsorted(t, ticks[1:], side="left")
    valid = t[ix] - t[ix - 1] <= 10
    x, y, z = (np.interp(ticks, t, v) for v in (x, y, z))
    dx, dy, dz = np.diff(x), np.diff(y), np.diff(z)
    speed = np.hypot(dx, dy) / 5
    valid &= (speed >= 5) & (speed <= 75) & (abs(dz) < 50) & (z[1:] > 250) & (z[:-1] > 250)
    if valid.sum() < 12:
        return None
    angle = np.angle(np.exp(1j * np.diff(np.arctan2(dx, dy))))
    angle = np.r_[0.0, np.where(valid[:-1] & valid[1:], angle, 0.0)]
    turning = abs(np.convolve(angle, np.ones(5), mode="same")) >= math.pi
    turning = binary_closing(turning, structure=np.ones(3)) & valid
    seconds = 0.0
    gains = []
    radii = []
    durations = []
    gaps = []
    prev = None
    for i, j in segments(turning):
        duration = (j - i) * 5
        arc = abs(angle[i:j].sum())
        gain = (z[j] - z[i]) / duration
        if duration < 45 or arc < math.tau or gain < 0.15:
            continue
        if prev is not None and valid[prev:i].all():
            gaps.append(math.hypot(x[i] - x[prev], y[i] - y[prev]) / 1000)
        prev = j
        seconds += duration
        gains.append(gain)
        durations.append(duration)
        radii.append(speed[i:j].sum() * 5 / arc)
    straight = valid & ~turning
    loss = []
    for i, j in segments(straight):
        if j - i >= 6:
            loss.append((z[i] - z[j]) * 1000 / (speed[i:j].sum() * 5))
    pairs = valid[:-1] & valid[1:]
    acf = np.nan
    if np.sum(pairs) > 4 and np.std(dz[:-1][pairs]) > 0 and np.std(dz[1:][pairs]) > 0:
        acf = float(np.corrcoef(dz[:-1][pairs], dz[1:][pairs])[0, 1])
    return dict(
        fixes=int(valid.sum()),
        climb_count=len(gains),
        climb_rate=median(gains),
        climb_duration=median(durations),
        circle_radius=median(radii),
        gap_km=median(gaps),
        speed=median(speed[valid]),
        loss_per_km=median(loss),
        height_acf=acf,
        climb_fraction=seconds / (5 * valid.sum()),
        encounter=int(any(c >= 1.5 for c in gains)),
    )


def aggregate(measurements):
    records = [r for r in measurements if r is not None]
    if not records:
        raise ValueError("No usable tracks in this sample")
    df = pd.DataFrame(records)
    averages = df[list(FIELDS)].mean()
    return dict(
        windows=len(df),
        climb_windows=int(df.climb_rate.notna().sum()),
        gap_windows=int(df.gap_km.notna().sum()),
        **averages.to_dict(),
    )


def measured_day(g):
    """Only the first half-hour after 18 UTC. Discard takeoff plus the next 5 min."""
    rows = []
    for _, d in g.groupby("flight_id"):
        time = d.utc
        midnight = time.iloc[0].normalize()
        t = (time - midnight).dt.total_seconds().to_numpy() - 18 * 3600
        airborne = np.flatnonzero(d.alt_m.to_numpy() > 250)
        if not len(airborne):
            continue
        mask = (t >= 0) & (t <= WINDOW) & (t >= t[airborne[0]] + 300)
        if mask.sum() < 13:
            continue
        lat = d.lat.to_numpy()[mask]
        lon = d.lon.to_numpy()[mask]
        x = 6371000 * np.deg2rad(lon - lon[0]) * math.cos(math.radians(lat.mean()))
        y = 6371000 * np.deg2rad(lat - lat[0])
        rows.append(metrics(t[mask], x, y, d.alt_m.to_numpy()[mask]))
    return aggregate(rows)


def observed(path):
    df = pd.read_csv(path, usecols=["utc", "split", "flight_id", "lat", "lon", "alt_m"])
    df["utc"] = pd.to_datetime(df.utc, utc=True)
    df["day"] = df.utc.dt.strftime("%Y-%m-%d")
    if (
        df.groupby("day").split.nunique().max() != 1
        or df.groupby("flight_id").day.nunique().max() != 1
    ):
        raise ValueError("Flight or day crosses data splits")
    return pd.DataFrame(
        [dict(day=day, split=d.split.iloc[0], **measured_day(d)) for day, d in df.groupby("day")]
    )


def background(row):
    # 925 hPa is approximated by a 750 m anchor in this flatland experiment.
    if not np.isfinite([row.wind_e, row.wind_n, row.pbl_m, row.cloud_pct, row.heat_w_m2]).all():
        raise ValueError("Incomplete launch atmosphere")
    return Background(
        at_750=(float(row.wind_e), float(row.wind_n)),
        depth_m=float(row.pbl_m),
        cloud_fraction=float(row.cloud_pct) / 100.0,
        heat_w_m2=float(row.heat_w_m2),
    )


def simulate(policy, bg, seed):
    from pilot_panel import PilotPanel

    # Keep a plausible full-task deadline even though measurement ends after 30 min.
    kwargs = dict(task_distance_km=25.0, thermal_density=0.30, max_time=10800)
    if bg is None:
        env = SoaringEnv(
            sky_profile="shifted",
            thermal_drift=True,
            wind_sensor="estimate",
            lift_sensor="vario",
            **kwargs,
        )
    else:
        env = RealisticSoaringEnv(background=bg, **kwargs)
    panel = PilotPanel(env, groups=())
    try:

        def sample():
            return env.time, env.state.x, env.state.y, env.state.alt

        obs, _ = panel.reset(seed=seed)
        stack = np.zeros((1, 8 * len(obs)), dtype=np.float32)
        stack[0, -len(obs) :] = obs
        trace = [sample()]
        for i in range(WINDOW):
            action = policy.predict(stack, deterministic=True)[0][0]
            obs, _, done, truncated, info = panel.step(action)
            stack[:, : -len(obs)] = stack[:, len(obs) :].copy()
            stack[:, -len(obs) :] = obs
            if (i + 1) % 5 == 0:
                trace.append(sample())
            if done or truncated:
                break
        return metrics(*np.array(trace).T), env.time
    finally:
        panel.close()


def discrepancy(source, target):
    loss = 0.0
    for name, scale in COST_WEIGHTS.items():
        observed = target[name]
        if np.isfinite(observed):
            loss += abs(source[name] - observed) / scale if np.isfinite(source[name]) else 2.0
    return loss


def run_split(policy, dates, days, atmospheres, settings, n):
    rows = []
    for idx, day in enumerate(dates):
        if day not in days:
            continue
        for method, scale in settings.items():
            bg = None if scale is None else replace(atmospheres[day], strength_scale=scale)
            measurements = []
            elapsed = []
            for j in range(n):
                seed = BASE + 100 * idx + j
                file = WORK / f"{day}-{method}-{seed}.json"
                if file.exists():
                    values, seconds = json.loads(file.read_text())
                else:
                    values, seconds = simulate(policy, bg, seed)
                    file.write_text(json.dumps([values, seconds]) + "\n")
                measurements.append(values)
                elapsed.append(seconds)
            rows.append(
                dict(
                    day=day,
                    method=method,
                    strength_scale=scale,
                    launches=n,
                    short_windows=int(np.sum(np.array(elapsed) < WINDOW)),
                    **aggregate(measurements),
                )
            )
            print(day, method, "done", flush=True)
    return pd.DataFrame(rows)


def match(table, reference):
    table = table.copy()
    table["split"] = table.day.map(reference.split)
    table["abs_error"] = [discrepancy(rec, reference.loc[rec.day]) for _, rec in table.iterrows()]
    table["brier"] = [
        p * (1 - q) ** 2 + (1 - p) * q**2
        for p, q in zip(table.day.map(reference.encounter), table.encounter, strict=True)
    ]
    return table


def run():
    from autonomous import frozen, study

    study.B.one_thread()
    policy, settings = frozen(PILOT)
    assert not settings["groups"] and settings["visual"]
    WORK.mkdir(exist_ok=True, parents=True)
    cfg = {
        "pilot": digest(PILOT / "model.zip"),
        "code": digest(Path(__file__)),
        "simulator": digest(ROOT / "soaring_rl/envs/realism.py"),
        "weather": digest(ARCHIVE / "launch.csv"),
        "tracks": digest(ARCHIVE / "tracks.csv"),
        "seed": BASE,
        "scales": list(SCALES),
    }
    lock = WORK / "lock.json"
    if lock.exists() and json.loads(lock.read_text()) != cfg:
        raise ValueError("Changed study inputs. Use a clean cache.")
    lock.write_text(json.dumps(cfg, indent=2) + "\n")
    obs = observed(ARCHIVE / "tracks.csv")
    obs.to_csv(REPORT / "observed.csv", index=False)
    ref = obs.set_index("day")
    launch = pd.read_csv(ARCHIVE / "launch.csv")
    launch["utc"] = pd.to_datetime(launch.utc, utc=True)
    at18 = launch[launch.utc.dt.hour == 18]
    if at18.utc.duplicated().any():
        raise ValueError("Duplicate launch weather")
    weather = {r.utc.strftime("%Y-%m-%d"): background(r) for r in at18.itertuples()}
    dates = sorted(ref.index)
    if set(weather) != set(dates):
        raise ValueError("Each day needs one fixed launch snapshot")
    groups = {s: list(g.day) for s, g in obs.groupby("split")}
    scales = {f"x{a}": a for a in SCALES}
    train = match(run_split(policy, dates, groups["development"], weather, scales, 4), ref)
    train.to_csv(REPORT / "fit.csv", index=False)
    scores = train.groupby("method").abs_error.mean()
    chosen = scores.idxmin()
    cfg.update(scale=scales[chosen], train_scores=scores.to_dict())
    (REPORT / "frozen.json").write_text(json.dumps(cfg, indent=2) + "\n")
    control = {"shifted": None, "conditioned": 1.0}
    if scales[chosen] != 1.0:
        control["calibrated"] = scales[chosen]
    checks = match(
        run_split(policy, dates, groups["validation"] + groups["test"], weather, control, 8), ref
    )
    checks.to_csv(REPORT / "held-out.csv", index=False)
    print(checks[["day", "method", "abs_error", "brier"]].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--observed-only", action="store_true")
    REPORT.mkdir(exist_ok=True, parents=True)
    if p.parse_args().observed_only:
        g = observed(ARCHIVE / "tracks.csv")
        g.to_csv(REPORT / "observed.csv", index=False)
        print(g[["day", "split", "windows", "climb_windows"]].to_string(index=False))
    else:
        run()
