"""Change only the MacCready indication. Separate fixed observation and closed-loop effects."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from cockpit import ARMS, NAMES, InstrumentsV1
from cockpit_eval import fly, freeze, launches, policy
from cockpit_replay import simulated
from cockpit_train import OUT, REPORT, SEEDS, study

MODES = {"normal": None, "zero": 0.0, "high": 3.0, "missing": "missing"}


def override(fix, mode):
    packets = []
    for p in fix.packets:
        if p.group == "setting":
            if mode == "missing":
                continue
            if mode != "normal":
                p = replace(p, values=(MODES[mode], 0, 1.0, 0.0))
        packets.append(p)
    return replace(fix, packets=tuple(packets))


def stack(events, arm, mode):
    box = InstrumentsV1(arm)
    frames = []
    targets = []
    for fix in events:
        frames.append(box.observe(override(fix, mode)))
        targets.append(box.display["stf"])
    return np.array([frames[i - 7 : i + 1] for i in range(7, len(frames))]).reshape(
        len(frames) - 7, -1
    ), np.array(targets[7:], float)


@torch.inference_mode()
def sensitivity():
    events = simulated()
    rows = []
    for arm in ARMS:
        batch = {mode: stack(events, arm, mode) for mode in MODES}
        for seed in SEEDS:
            model = policy(arm, seed)
            u = {k: model.predict(x, deterministic=True)[0] for k, (x, _) in batch.items()}
            # Airspeed target is meaningful only in straight flight with a valid ring.
            track = np.array([abs(f.packets[1].values[3]) < 0.175 for f in events[7:]])
            available = (
                batch["high"][0].reshape(len(track), 8, -1)[:, -1, NAMES.index("setting_valid")]
                > 0.5
            )
            valid = track & available if arm != "m0" else track
            if arm not in ("m0", "m1"):
                valid &= np.isfinite(batch["high"][1]) & np.isfinite(batch["zero"][1])
            delta = u["high"][valid] - u["zero"][valid]

            # The simulator floors 24 + 10 * action at stall + 2 m/s.
            def commanded(mode):
                return np.clip(24.0 + 10.0 * u[mode][valid, 1], 20.0, 45.0)

            speed_delta = commanded("high") - commanded("zero")
            if arm == "m0":
                assert np.all(delta == 0)
            target = batch["high"][1] - batch["zero"][1]
            finite = target[valid & np.isfinite(target)]
            rows.append(
                dict(
                    arm=arm,
                    train_seed=seed,
                    frames=int(valid.sum()),
                    mc_stf_delta=float(finite.mean()) if len(finite) else None,
                    raw_abs_speed_delta=10 * float(abs(delta[:, 1]).mean()),
                    mean_requested_speed_delta=float(speed_delta.mean()),
                    abs_requested_speed_delta=float(abs(speed_delta).mean()),
                    mean_abs_bank_request_delta=float(abs(delta[:, 0]).mean()),
                    faster_fraction=float((speed_delta > 0).mean()),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(REPORT / "sensitivity.csv", index=False)
    print(
        df.groupby("arm")[
            ["mc_stf_delta", "mean_requested_speed_delta", "abs_requested_speed_delta"]
        ].mean()
    )


def worker(job):
    arm, seed, case, mode = job
    path = OUT / "stress" / f"{arm}-{seed}-{case[3]}-{mode}.json"
    if path.exists():
        return json.loads(path.read_text())
    row, _, _ = fly(arm, seed, case, override=MODES[mode])
    row["mode"] = mode
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(row))
    tmp.replace(path)
    return row


def stress(workers):
    folder = OUT / "stress"
    folder.mkdir(exist_ok=True)
    stamp = folder / "lock"
    lock = freeze()
    if stamp.exists() and json.loads(stamp.read_text()) != lock:
        raise ValueError("Frozen inputs changed")
    stamp.write_text(json.dumps(lock))
    jobs = [
        (a, s, c, m)
        for c in launches("stress")
        for a in ("m2", "visual")
        for s in SEEDS
        for m in MODES
    ]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=study.B.one_thread) as pool:
        for f in as_completed([pool.submit(worker, j) for j in jobs]):
            rows.append(f.result())
            if len(rows) % 72 == 0:
                print("stress", len(rows), flush=True)
    df = pd.DataFrame(rows).sort_values(["seed", "arm", "train_seed", "mode"])
    assert len(df) == 288 and df.groupby("seed").fingerprint.nunique().eq(1).all()
    assert df[df["mode"] == "missing"].mc_seconds.eq(0).all()
    df.to_csv(REPORT / "stress.csv", index=False)
    table = df.groupby(["arm", "mode"]).agg(
        starts=("seed", "size"),
        finishes=("finish", "sum"),
        reserve=("safe", "sum"),
        cost=("score_time", "mean"),
        landouts=("outcome", lambda x: (x == "landed_out").sum()),
        timeouts=("outcome", lambda x: (x == "timeout").sum()),
    )
    table.to_csv(REPORT / "stress-summary.csv")
    print(table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    study.B.one_thread()
    stress(args.workers)
    sensitivity()
