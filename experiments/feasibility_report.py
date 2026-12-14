"""How much does selecting the flying day change the denominator? Retrospective audit."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from feasibility_flights import CASES, OUT, PACKAGE, REPORT, digest, study
from overnight.efficiency import shared_efficiency
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import binomtest

STUDIES = (
    "full-pilot",
    "thermal-skills",
    "reserve-study",
    "fork-flights",
    "cockpit-study",
    "predictive",
)
TRACKS = OUT.parent / "flight-archive/tracks.csv"


def panel():
    rows = []
    for name in STUDIES:
        root = REPORT.parent / name
        spec = json.loads((root / "selection.json").read_text())
        if name == "full-pilot":
            sha = spec["candidates"][spec["selected"]]["sha256"]
        else:
            sha = spec.get("weights", spec.get("hashes", {}))["baseline"]
        assert sha == digest(PACKAGE / "model.zip")
        df = pd.read_csv(root / "test.csv")
        g = df[df.agent == "autonomous"] if name == "full-pilot" else df[df.arm == "baseline"]
        assert len(g) == 120
        for r in g.itertuples():
            cfg = study.run.level_cfg(r.level)["task_sampler"](np.random.default_rng(r.seed))
            xy = np.array([(0, 0), *cfg["turnpoints"], (0, 0)])
            km = np.linalg.norm(np.diff(xy, axis=0), axis=1).sum() / 1000
            assert (
                abs(km - r.km) < 1e-6
                and r.n_points == len(xy)
                and abs(cfg["max_time"] - r.limit) < 1e-6
            )
            rows.append(
                dict(
                    study=name,
                    seed=r.seed,
                    panel=r.panel,
                    condition=r.condition,
                    fingerprint=r.fingerprint,
                    km=km,
                    turnpoints=r.n_points - 2,
                    wind=cfg["wind_speed"],
                    density=cfg["thermal_density"],
                    radius=cfg["thermal_radius"],
                    finish=int(r.outcome == "finished"),
                    outcome=r.outcome,
                    safe=r.safe,
                    seconds=r.seconds,
                    points=r.points,
                    low_s=r.low_s,
                    start_alt=r.start_alt,
                    end_alt=r.end_alt,
                    progress=r.progress,
                )
            )
    frame = pd.DataFrame(rows)
    assert frame.seed.nunique() == frame.fingerprint.nunique() == len(frame)
    return frame


def archive():
    t = pd.read_csv(TRACKS, usecols=["flight_id", "utc", "lat", "lon"])
    g = t.groupby("flight_id")
    a = np.radians(t.lat)
    b = np.radians(g.lat.transform("first"))
    d = np.radians(t.lon - g.lon.transform("first"))
    t["km"] = 12742 * np.arcsin(
        np.sqrt(np.sin((a - b) / 2) ** 2 + np.cos(a) * np.cos(b) * np.sin(d / 2) ** 2)
    )
    z = g.km.agg(["max", "last"])
    assert len(z) == 478 and len(t) == 1084736
    counts = []
    for threshold in [0, 20, 30]:
        for r in [1, 2, 3, 5]:
            sel = z[z["max"] >= threshold]
            counts.append(
                dict(
                    min_excursion=threshold,
                    return_radius=r,
                    logs=len(sel),
                    near=int((sel["last"] <= r).sum()),
                )
            )
    return pd.DataFrame(counts)


def score(x, y, test):
    # Fixed L2 penalty. Center and scale on training studies only.
    mean, sd = x.mean(0), x.std(0)

    def design(v):
        return np.column_stack([np.ones(len(v)), (v - mean) / sd])

    m = design(x)

    def objective(b):
        s = m @ b
        value = np.logaddexp(0, s).sum() - y @ s + 0.5 * b[1:] @ b[1:]
        return value, m.T @ (expit(s) - y) + np.r_[0.0, b[1:]]

    fit = minimize(objective, np.zeros(m.shape[1]), jac=True, method="L-BFGS-B")
    assert fit.success
    return expit(design(test) @ fit.x)


def rank(df):
    weather = df[["radius", "density", "wind"]].to_numpy()
    task = df[["km", "turnpoints"]].to_numpy()
    rng = np.random.default_rng(205110000)
    # Illustrative forecast error, not calibrated to live products.
    noisy = weather.copy()
    noisy[:, :2] *= np.exp(rng.normal(0, [0.25, 0.35], (len(df), 2)))
    noisy[:, 2] = np.maximum(0, noisy[:, 2] + rng.normal(0, 0.75, len(df)))
    y = df.finish.to_numpy()
    records = []
    for kind, x in dict(
        task=task, weather=weather, both=np.c_[weather, task], noisy=np.c_[noisy, task]
    ).items():
        col = "rank_" + kind
        for study_name in STUDIES:
            mask = df.study.eq(study_name).to_numpy()
            df.loc[mask, col] = score(x[~mask], y[~mask], x[mask])
        for count in [120, 90, 60, 30]:
            use = (
                df.sort_values([col, "seed"], ascending=[False, True]).groupby("study").head(count)
            )
            records.append(
                dict(
                    inputs=kind,
                    kept_pct=count * 100 / 120,
                    starts=len(use),
                    finishes=use.finish.sum(),
                    reserve=use.safe.sum(),
                    completion=use.finish.mean(),
                    all_offers_finished=use.finish.sum() / len(df),
                    skipped_successes=df.finish.sum() - use.finish.sum(),
                )
            )
    return pd.DataFrame(records)


def contrasts():
    d = pd.read_csv(REPORT.parent / "predictive/test.csv")
    x = d[d.arm == "baseline"].set_index("seed").sort_index()
    alt = d[d.arm != "baseline"].groupby("seed").finish.sum()
    detail = x[["panel", "condition", "finish", "safe", "km", "points", "n_points"]].copy()
    detail["other_finishes"] = alt
    mat = pd.read_csv(REPORT / "matched.csv")
    assert len(mat) == 480 and mat.energy_error.lt(1e-6).all()
    cues = pd.read_csv(REPORT / "cues.csv").assign(variant="cues")
    assert len(cues) == 120 and cues.energy_error.lt(1e-6).all()
    mat = pd.concat([mat, cues], ignore_index=True)
    contrast = []
    for k in (*CASES, "cues"):
        y = mat[mat.variant == k].set_index("seed").loc[x.index]
        assert (x.fingerprint == y.original).all()
        if k == "route":
            assert (y.fingerprint == x.fingerprint).all()
        win = y.outcome.eq("finished")
        detail[k] = win.astype(int)
        for name, m in [
            ("all", x.km > 0),
            ("changing", x.panel == "changing"),
            ("shifted", x.panel == "shifted"),
            ("narrow", x.condition == "narrow"),
            ("combined", x.condition == "combined"),
        ]:
            b = x.finish.eq(1)
            gain = int((m & win & ~b).sum())
            loss = int((m & ~win & b).sum())
            rec = study.B.totals(y[m].to_dict("records"))
            ok = m & win & b
            entry = dict(
                variant=k,
                subset=name,
                prior=int((m & b).sum()),
                gains=gain,
                losses=loss,
                p=binomtest(gain, gain + loss).pvalue if gain + loss else 1,
                shared=int(ok.sum()),
                time_ratio=(y.seconds[ok] / x.seconds[ok]).mean(),
                circle_min=(y.circle_s[ok] - x.circle_s[ok]).mean() / 60,
                **rec,
            )
            if k == "route":
                eff = shared_efficiency(
                    x[m].reset_index().to_dict("records"), y[m].reset_index().to_dict("records")
                )
                assert eff["common_finishes"] == entry["shared"]
                entry["course_speed_delta_kmh"] = eff["course_speed_delta_kmh"]
            contrast.append(entry)
    detail.to_csv(REPORT / "cases.csv")
    pd.DataFrame(contrast).to_csv(REPORT / "effects.csv", index=False)


def main(partial):
    REPORT.mkdir(exist_ok=True, parents=True)
    df = panel()
    rank(df).to_csv(REPORT / "selection.csv", index=False)
    df.to_csv(REPORT / "launches.csv", index=False)
    table = df.groupby(["panel", "condition"]).agg(
        starts=("seed", "size"),
        finishes=("finish", "sum"),
        reserve=("safe", "sum"),
        km=("km", "mean"),
        radius=("radius", "mean"),
        density=("density", "mean"),
        wind=("wind", "mean"),
    )
    table.to_csv(REPORT / "families.csv")
    if TRACKS.exists():
        archive().to_csv(REPORT / "returns.csv", index=False)
    if not partial:
        contrasts()
        from feasibility_chart import draw

        draw()
        paths = [p for p in REPORT.iterdir() if p.name != "manifest.json"] + list(
            Path(__file__).parent.glob("feasibility_*.py")
        )
        paths.extend(REPORT.parent / n / f for n in STUDIES for f in ("test.csv", "selection.json"))
        paths.append(study.ROOT / "tests/test_feasibility.py")
        (REPORT / "manifest.json").write_text(
            json.dumps(
                {p.relative_to(study.ROOT).as_posix(): digest(p) for p in sorted(paths)}, indent=2
            )
            + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    main(parser.parse_args().partial)
