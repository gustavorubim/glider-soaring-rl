"""Classify lift indications before landing out, independently of policy reward."""

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from stable_baselines3 import PPO

EXP = (
    Path(os.environ.get("GLIDER_DIAGNOSTIC_ENGINE", Path(__file__).resolve().parents[2]))
    / "experiments"
)
sys.path[:0] = [str(EXP), str(EXP.parent)]
import run  # noqa: E402

from overnight.audit import AuditedFlight  # noqa: E402
from overnight.panels import cases  # noqa: E402


def contact_metrics(samples):
    """Join indications separated by at most eight seconds; use total energy for actual gain."""
    contacts = []
    cluster = []
    for index, (netto, _, _) in enumerate(samples):
        if netto < 1.0:
            continue
        if cluster and index - cluster[-1] > 9:
            contacts.append(cluster)
            cluster = []
        cluster.append(index)
    if cluster:
        contacts.append(cluster)
    opportunities = [c for c in contacts if len(c) >= 5]
    captured = 0
    for c in opportunities:
        segment = samples[c[0] : c[-1] + 1]
        if (
            len(segment) >= 30
            and sum(s[1] for s in segment) >= 20
            and sum(abs(s[2]) >= 15 for s in segment) >= 15
        ):
            captured += 1
    return dict(
        contacts=len(opportunities),
        captured=captured,
        contact_seconds=sum(map(len, opportunities)),
        energy_gain=sum(max(0.0, s[1]) for s in samples),
    )


class FlightProbe(AuditedFlight):
    def reset(self, **kwargs):
        self.samples = []
        return super().reset(**kwargs)

    def step(self, action):
        e = self.unwrapped
        old = e.state
        obs, reward, term, trunc, info = super().step(action)
        s = e.state
        kinetic = 0.0
        if e.changing_sky:
            before = math.hypot(old.vx - s.wind_x, old.vy - s.wind_y)
            kinetic = (s.airspeed**2 - before**2) / (2 * e.glider.G)
        self.samples.append((e.sensed_lift, s.alt - old.alt + kinetic, math.degrees(s.bank)))
        if term or trunc:
            info["contact_metrics"] = {
                **contact_metrics(self.samples),
                **{"last600_" + k: v for k, v in contact_metrics(self.samples[-600:]).items()},
            }
        return obs, reward, term, trunc, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    c = json.loads((a.root / "state.json").read_text())["registry"][a.name]
    cfg = json.loads(Path(c["config"]).read_text())
    model = PPO.load(c["model"], device="cpu")
    ref = {
        (r["condition"], int(r["seed"])): r
        for r in csv.DictReader((a.root / "bench/rank" / (a.name + ".csv")).open())
    }
    rows = []
    for label, level, profile, seed in cases("rank"):
        if level not in ("night:sparse", "night:wind", "night:combined", "test:dens_1"):
            continue
        vec = run.make_vec(
            SimpleNamespace(
                **{**cfg, "level": level, "sky_profile": profile, "speed_guidance": "route"}
            ),
            1,
            None,
        )
        try:
            raw = vec
            while hasattr(raw, "venv"):
                raw = raw.venv
            raw.envs[0] = FlightProbe(raw.envs[0])
            vec.seed(seed)
            obs = vec.reset()
            while True:
                act, _ = model.predict(obs, deterministic=True)
                obs, _, done, (info,) = vec.step(act)
                if done[0]:
                    break
            audit = info["audit"]
            expected = ref[label, seed]
            if (
                audit["fingerprint"] != expected["fingerprint"]
                or audit["outcome"] != expected["outcome"]
                or audit["seconds"] != float(expected["seconds"])
            ):
                raise ValueError(
                    f"diagnostic mismatch {label} {seed}: fp_equal={audit['fingerprint'] == expected['fingerprint']} observed={audit['outcome']}@{audit['seconds']}, ranked={expected['outcome']}@{expected['seconds']}"
                )
            rows.append(
                dict(
                    model=a.name,
                    condition=label,
                    seed=seed,
                    outcome=audit["outcome"],
                    seconds=audit["seconds"],
                    geometric_climb=audit["climb"],
                    **info["contact_metrics"],
                )
            )
        finally:
            vec.close()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
