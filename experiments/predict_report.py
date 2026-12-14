"""Score matched performance and report the predeclared decision."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from cockpit_train import PACKAGE, digest, study
from overnight.efficiency import shared_efficiency
from predict_data import OUT, REPORT
from predict_eval import freeze, plans, verify
from predict_train import ARMS, JOBS, SEEDS, check
from reserve_report import SEEDS as LEGACY
from reserve_report import compare, decision, summarize
from thermal_eval import selection


def paired(df, panel):
    # Align the three matched indices with the existing bootstrap routine.
    index = df.assign(train_seed=df.train_seed.replace(dict(zip(SEEDS, LEGACY, strict=True))))
    rows = compare(index, panel, arms=ARMS)
    for control in ("solver", "predict"):
        subset = index[index.arm.isin(["baseline", control, "combined"])].copy()
        subset["arm"] = subset.arm.replace({control: "practice"})
        rows.extend(
            dict(r, reference=control)
            for r in compare(subset, panel, arms=("practice", "combined"))
            if r["reference"] == "practice"
        )
    return rows


def efficiency(df):
    ref = df[df.arm == "baseline"].to_dict("records")
    for (arm, s), g in df[df.arm != "baseline"].groupby(["arm", "train_seed"]):
        base = pd.DataFrame(ref).set_index("seed")
        sub = g.set_index("seed").loc[base.index]
        ok = (base.finish == 1) & (sub.finish == 1)
        speed = sub.cruise_sum / sub.cruise_s - base.cruise_sum / base.cruise_s
        yield dict(
            arm=arm,
            train_seed=s,
            paired_tas_delta=float(speed[ok].mean()),
            **shared_efficiency(ref, g.to_dict("records")),
        )


def summary(df, keys):
    stats = summarize(df, keys)
    t = df.groupby(keys, as_index=False).sum(numeric_only=True)
    assert stats[keys].equals(t[keys])
    stats["cruise_tas"] = t.cruise_sum / t.cruise_s
    stats["speed_target_mae"] = t.error_sum / t.target_s.replace(0, np.nan)
    return stats


def manifest():
    spec = study.manifest()
    files = [p for p in REPORT.iterdir() if p.is_file() and p.name != "manifest.json"]
    here = Path(__file__).parent
    files.extend(here.glob("predict*.py"))
    files.extend(
        here / (s + ".py")
        for s in (
            "benchmark",
            "cockpit",
            "cockpit_train",
            "cockpit_stress",
            "cockpit_dashboard",
            "pilot_panel",
            "pilot_inputs",
            "reserve_eval",
            "reserve_report",
            "thermal_eval",
            "realism_flights",
            "overnight/audit",
            "overnight/efficiency",
        )
    )
    files.extend(
        [
            PACKAGE / "model.zip",
            REPORT.parent / "cockpit-study/transfer-backgrounds.csv",
            REPORT.parent / "realism/frozen.json",
            here / "cockpit_dashboard.html",
            study.ROOT / "tests/test_predict.py",
        ]
    )
    spec["hashes"].update({p.relative_to(study.ROOT).as_posix(): digest(p) for p in sorted(files)})
    (REPORT / "manifest.json").write_text(
        json.dumps({k: spec[k] for k in ("hashes", "runtime", "device", "threads")}, indent=2)
        + "\n"
    )


def main():
    study.B.one_thread()
    pick = json.loads((REPORT / "selection.json").read_text())
    validation = pd.read_csv(REPORT / "validation.csv")
    assert pick == {**freeze(), **selection(validation)}
    test = pd.read_csv(REPORT / "test.csv")
    for stage, df in [("validation", validation), ("test", test)]:
        verify(df, plans(stage, pick))
    for label, g, cols in [
        ("validation-summary", validation, ["arm"]),
        ("overall", test, ["arm"]),
        ("per-seed", test, ["arm", "train_seed"]),
        ("panels", test, ["panel", "arm"]),
        ("conditions", test, ["panel", "condition", "arm"]),
    ]:
        summary(g, cols).to_csv(REPORT / f"{label}.csv", index=False)
    eff = pd.DataFrame(efficiency(test))
    eff.to_csv(REPORT / "efficiency.csv", index=False)
    pairs = [r for label, g in [("all", test), *test.groupby("panel")] for r in paired(g, label)]
    pd.DataFrame(pairs).to_csv(REPORT / "pairs.csv", index=False)
    verdict = decision(test, pick, pairs)
    (REPORT / "decision.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(verdict)
    if (REPORT / "stress.csv").exists():
        stress = pd.read_csv(REPORT / "stress.csv")
        verify(stress, plans("stress", pick))
        summary(stress, ["arm", "mode"]).to_csv(REPORT / "stress-summary.csv", index=False)
    if (REPORT / "transfer.csv").exists():
        transfer = pd.read_csv(REPORT / "transfer.csv")
        assert len(transfer) == 120 and transfer.groupby("seed").fingerprint.nunique().eq(1).all()
        pd.DataFrame(
            [
                dict(day=d, arm=a, **study.B.totals(g.to_dict("records")))
                for (d, a), g in transfer.groupby(["day", "arm"])
            ]
        ).to_csv(REPORT / "transfer-summary.csv", index=False)
    training = []
    for arm, s in JOBS:
        r = check(arm, s)
        training.append(
            dict(
                arm=arm,
                seed=s,
                episodes=r["episodes"],
                steps=r["settings"]["steps"],
                eligible=r["eligible"],
                initial_error=r["initial_error"],
                loss_first=r["losses"][0],
                loss_last=r["losses"][-1],
                sha256=r["sha256"],
                head=r["head"],
            )
        )
    pd.DataFrame(training).to_csv(REPORT / "training.csv", index=False)
    records = {
        k: json.loads((OUT / f"{k}.json").read_text()) for k in ("teach", "probe", "data-lock")
    }
    (REPORT / "data.json").write_text(json.dumps(records, indent=2) + "\n")
    manifest()


if __name__ == "__main__":
    main()
