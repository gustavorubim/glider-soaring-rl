"""Paired cockpit-input interventions on unassisted development flights."""

import argparse
import csv
import json
import sys
from pathlib import Path

import torch
from stable_baselines3 import PPO


def mask_stack(obs, kind):
    """Leave the underlying sensor history untouched across consecutive actions."""
    if kind == "intact":
        return obs
    result = obs.copy()
    view = result.reshape(len(obs), 4, -1)
    if view.shape[-1] != 71:
        raise ValueError("expected the course-wind, 49-cell cloud and 8-value memory layout")
    if kind == "clouds":
        view[:, :, 14:63] = 0
    elif kind == "wind":
        view[:, :, 12:14] = 0
    elif kind == "memory":
        view[:, :, 63:71] = 0
    elif kind == "varios":
        view[:, :, 5:7] = 0
        view[:, :, 63:71] = 0
    else:
        raise ValueError(kind)
    return result


class InstrumentPilot:
    def __init__(self, model, kind):
        self.model, self.kind = model, kind

    def predict(self, obs, deterministic):
        return self.model.predict(mask_stack(obs, self.kind), deterministic=deterministic)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--intact", type=Path, required=True, help="same model's audited unassisted ranking CSV"
    )
    p.add_argument("--mask", choices=("clouds", "wind", "memory", "varios"), required=True)
    a = p.parse_args()
    engine = a.engine.resolve()
    sys.path[:0] = [str(engine / "experiments"), str(engine), str(Path(__file__).resolve().parent)]
    from lab import digest, measure, paired, read_rows, save

    from overnight.bench import replay
    from overnight.panels import cases

    torch.set_num_threads(1)
    meta = json.loads(a.intact.with_suffix(".json").read_text())
    identity = meta["identity"]
    if (
        a.intact.resolve().parent != (a.root / "bench/rank-off").resolve()
        or identity["panel"] != "rank"
        or identity["model"] != digest(a.model)
        or identity["config"] != digest(a.config)
        or identity["engine"] != str(engine)
        or meta["result_sha256"] != digest(a.intact)
    ):
        raise ValueError("the reference must be a verified matching unassisted ranking run")
    original = read_rows(a.intact)
    cfg = json.loads(a.config.read_text())
    if not (
        cfg["pilot_memory"]
        and cfg["ego_wind"]
        and cfg["cloud_map"]
        and cfg["frame_stack"] == 4
        and cfg["wind_frame"] == "course"
    ):
        raise ValueError("wrong instrument configuration")
    model = InstrumentPilot(PPO.load(a.model, device="cpu"), a.mask)
    groups = {}
    for cond, level, sky, seed in cases("rank"):
        groups.setdefault((cond, level, sky), []).append(seed)
    rows = []
    for (label, level, sky), seeds in groups.items():
        rows.extend(replay(model, cfg, (label, level, sky, seeds), "off", True))
        print(label, len(rows), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / (a.mask + ".csv")
    with path.open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    rows = read_rows(path)
    comparison = paired(original, rows)
    save(
        a.out / (a.mask + ".json"),
        dict(
            mask=a.mask,
            sha256=digest(path),
            model_sha256=digest(a.model),
            reference_sha256=meta["result_sha256"],
            results=measure(rows),
            intact=measure(original),
            vs_intact=comparison,
        ),
    )


if __name__ == "__main__":
    main()
