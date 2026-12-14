"""Rebuild cockpit qualification results using the existing paired bootstrap."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from cockpit import ARMS
from cockpit_eval import MODELS, check, freeze, launches, selection
from cockpit_train import OUT, PACKAGE, RECIPES, REPORT, SEEDS, STEPS, digest, study
from reserve_report import compare, decision, summarize
from reserve_train import SEEDS as PREVIOUS


def pairs(df, panel, draws=6000):
    # Old bootstrap routine uses identifiers from the previous study. Match their
    # positions while retaining the actual identifiers in all exported flight data.
    assert set(df.train_seed) == {0, *SEEDS}
    data = df.assign(train_seed=df.train_seed.replace(dict(zip(SEEDS, PREVIOUS, strict=True))))
    results = compare(data, panel, draws=draws, arms=RECIPES)
    for j, control in enumerate(ARMS[:-1]):
        sub = data[data.arm != "practice"].copy()
        sub["arm"] = sub.arm.replace({control: "practice"})
        higher = ARMS[1:] if j == 0 else (ARMS[j + 1],)
        extra = compare(sub, panel, draws=draws, arms=("practice", *higher))
        results.extend(
            dict(row, reference=control) for row in extra if row["reference"] == "practice"
        )
    return results


def summary(df, keys):
    stats = summarize(df, keys)
    totals = df.groupby(keys, as_index=False).sum(numeric_only=True)

    def ratio(a, b):
        return totals[a] / totals[b].replace(0, np.nan)

    assert stats[keys].equals(totals[keys])
    stats["mean_cruise_tas"] = ratio("cruise_tas_sum", "cruise_s")
    stats["mean_stf"] = ratio("target_sum", "cruise_targets")
    stats["mean_absolute_stf_error"] = ratio("error_sum", "cruise_targets")
    stats["mc_available_pct"] = 100 * ratio("mc_seconds", "seconds")
    return stats


def manifest():
    here = Path(__file__).parent
    files = [p for p in REPORT.iterdir() if p.is_file() and p.name != "manifest.json"]
    files.extend(p for p in here.glob("cockpit*") if p.is_file())
    files.extend([PACKAGE / "model.zip", PACKAGE / "run.json"])
    for dep in (
        "reserve_eval",
        "reserve_train",
        "reserve_report",
        "pilot_panel",
        "fc_instruments",
        "thermal_eval",
        "thermal_visuals",
        "autonomous_replays",
        "roll_replays",
        "pilot_inputs",
        "autonomous",
        "full_pilot_train",
        "flight_eval",
        "run",
    ):
        files.append(here / (dep + ".py"))
    data = study.manifest()
    result = {k: data[k] for k in ("runtime", "device", "threads", "hashes")}
    result["hashes"].update(
        {p.relative_to(study.ROOT).as_posix(): digest(p) for p in sorted(files)}
    )
    result["starts"] = {stage: launches(stage) for stage in ("validation", "test", "stress")}
    (REPORT / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")


def extra_summary(test):
    rows = pd.read_csv(REPORT / "extra-test.csv")
    compared = pd.concat([test[test.arm.isin(["baseline", "visual"])], rows], ignore_index=True)
    assert len(rows) == 720 and not rows.duplicated(["seed", "arm", "train_seed"]).any()
    assert compared.groupby("seed").fingerprint.nunique().eq(1).all()
    assert compared.groupby("seed").size().eq(10).all()
    assert rows.safe.eq(rows.finish.eq(1) & rows.min_alt.ge(300)).all()
    summarize(compared, ["arm"]).to_csv(REPORT / "extra-overall.csv", index=False)
    summarize(compared, ["arm", "train_seed"]).to_csv(REPORT / "extra-seeds.csv", index=False)
    records = []
    compared["train_seed"] = compared.train_seed.replace(dict(zip(SEEDS, PREVIOUS, strict=True)))
    for label, g in [("all", compared), *compared.groupby("panel")]:
        for control, arms in (("visual", ("ekf", "stochastic")), ("ekf", ("stochastic",))):
            indexed = g.assign(arm=g.arm.replace({control: "practice"}))
            for r in compare(indexed, label, arms=("practice", *arms)):
                if r["reference"] == "practice":
                    records.append(dict(r, reference=control))
                elif control == "visual" and r["arm"] != "practice":
                    records.append(r)
    pd.DataFrame(records).to_csv(REPORT / "extra-pairs.csv", index=False)


def main():
    valid = pd.read_csv(REPORT / "validation.csv")
    test = pd.read_csv(REPORT / "test.csv")
    check(valid, "validation")
    check(test, "test")
    selected = json.loads((REPORT / "selection.json").read_text())
    assert selected == {**freeze(), **selection(valid)}
    logs = []
    for arm, s in MODELS[1:]:
        r = json.loads((OUT / f"{arm}-{s}" / "run.json").read_text())
        assert r["settings"]["steps"] == STEPS
        logs.append(
            dict(
                arm=arm,
                train_seed=s,
                episodes=r["episodes"],
                steps=STEPS,
                initial_error=r["initial_error"],
                sha256=r["sha256"],
            )
        )
    pd.DataFrame(logs).to_csv(REPORT / "training.csv", index=False)
    for file, df, keys in [
        ("validation-summary", valid, ["arm"]),
        ("overall", test, ["arm"]),
        ("per-seed", test, ["arm", "train_seed"]),
        ("panels", test, ["panel", "arm"]),
        ("conditions", test, ["panel", "condition", "arm"]),
    ]:
        summary(df, keys).to_csv(REPORT / (file + ".csv"), index=False)
    table = [r for panel, g in [("all", test), *test.groupby("panel")] for r in pairs(g, panel)]
    pd.DataFrame(table).to_csv(REPORT / "pairs.csv", index=False)
    result = decision(test, selected, table)
    result["gates"]["cost_vs_m0"] = next(
        bool(r["cost"] < 0)
        for r in table
        if r["arm"] == selected["nominee"] and r["reference"] == "m0" and r["panel"] == "all"
    )
    result["promote"] = all(result["gates"].values())
    (REPORT / "decision.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
    if (REPORT / "extra-test.csv").exists():
        extra_summary(test)
    manifest()


if __name__ == "__main__":
    study.B.one_thread()
    main()
