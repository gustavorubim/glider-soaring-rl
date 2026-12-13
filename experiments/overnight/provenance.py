"""Verify that a selected artifact is the archived training snapshot it claims to be."""

import hashlib
import json
import subprocess
import zipfile
from pathlib import Path

from overnight.exact_replication import source_for
from overnight.lab import digest


def verify_training(root, selected):
    model = Path(selected["model"])
    config = Path(selected["config"])
    cfg = json.loads(config.read_text())
    step = int(model.stem.split("_")[-1])
    if not model.resolve().is_relative_to((root / "trials").resolve()):
        raise ValueError("selected PPO archive outside campaign trials")
    if model.parent.parent != config.parent or config.parent.name != f"seed{cfg['seed']}":
        raise ValueError("archive and config do not share the training run")
    if (
        cfg["obs"] != "ego"
        or cfg.get("lift_sensor") not in (None, "vario")
        or cfg.get("wind_sensor") not in (None, "estimate")
    ):
        raise ValueError("training config includes an unqualified sensor interface")
    if cfg["dirty_tree"]:
        raise ValueError("uncommitted training source")
    if not 0 < step <= cfg["timesteps"]:
        raise ValueError("checkpoint timestep outside training budget")
    with zipfile.ZipFile(model) as z:
        if z.testzip() is not None:
            raise ValueError("bad SB3 archive checksum")
        data = json.loads(z.read("data"))
        if data["num_timesteps"] != step:
            raise ValueError("archive timestep does not match filename")
        parameter_sha = hashlib.sha256(z.read("policy.pth")).hexdigest()
    src = source_for(root, cfg)
    changed = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "soaring_rl", "experiments"], cwd=src, text=True
    )
    if changed:
        raise ValueError("training snapshot changed since scoring")
    init = Path(cfg["init_model"])
    if not init.is_absolute():
        init = src / init
    parent_sha = digest(init)
    matches = []
    for f in sorted((root / "plans").glob("*.json")):
        for planned in json.loads(f.read_text()):
            if planned["name"] == cfg["name"] and planned["seed"] == cfg["seed"]:
                if (
                    parent_sha != planned["parent"]["sha256"]
                    or cfg["timesteps"] != planned["steps"]
                    or cfg["level"] != "night:" + planned["level"]
                    or cfg["sky_profile"] != planned["profile"]
                ):
                    raise ValueError("archived run differs from the persisted wave plan")
                matches.append(f.stem)
    return dict(
        model_sha256=digest(model),
        config_sha256=digest(config),
        parameters_sha256=parameter_sha,
        parent_sha256=parent_sha,
        source=cfg["commit"],
        training_seed=cfg["seed"],
        steps=step,
        matching_plans=matches,
        level=cfg["level"],
        sky_profile=cfg.get("sky_profile", "reference"),
        pilot_memory=cfg.get("pilot_memory", False),
    )
