"""Recreate the selected training recipe at two additional seeds, independent of selection."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from overnight.lab import candidate, execute, save, score


def replicate(root, engine, selected, jobs=2):
    cfg = json.loads(Path(selected["config"]).read_text())
    # Match the source revision that generated the selected weights.
    import subprocess

    matching = [
        d
        for d in (root / "snapshots").iterdir()
        if d.is_dir()
        and subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=d, text=True)
        .strip()
        .startswith(cfg["commit"])
    ]
    if not matching:
        raise RuntimeError(f"no archived training revision for {cfg['commit']}")
    original = matching[0]
    step = int(Path(selected["model"]).stem.split("_")[-1])
    scalars = (
        "algo",
        "obs",
        "frame_stack",
        "wind_frame",
        "energy_ld",
        "phi_cap",
        "ent_coef",
        "n_epochs",
        "n_steps",
        "clip_range",
        "target_kl",
        "gamma",
        "gae_lambda",
        "batch_size",
        "n_envs",
        "race_clock",
        "reserve_cost",
        "reserve_margin",
        "level",
        "sky_profile",
        "lr",
        "finish_bonus",
        "crash_penalty",
        "time_penalty",
    )
    switches = ("ego_wind", "cloud_map", "energy_wind", "pbrs", "pilot_memory")
    opts = []
    for k in scalars:
        if k in cfg and cfg[k] is not None:
            opts += ["--" + k.replace("_", "-"), str(cfg[k])]
    for k in switches:
        if cfg.get(k):
            opts += ["--" + k.replace("_", "-")]
    if "speed_guidance" in cfg:
        opts += ["--speed-guidance", cfg["speed_guidance"]]
    init = Path(cfg["init_model"])
    if not init.is_absolute():
        init = original / init

    def fit(seed):
        name = "locked_replication"
        folder = root / "trials" / name / f"seed{seed}"
        cmd = [
            sys.executable,
            "-u",
            "experiments/run.py",
            "--name",
            name,
            "--out",
            str(root / "trials"),
            "--seed",
            str(seed),
            "--init-model",
            str(init),
            "--timesteps",
            str(step),
            "--eval-every",
            str(step),
            "--eval-level",
            "test:boss",
            "--eval-episodes",
            "2",
            "--eval-seed-base",
            "25000",
            "--save-evals",
            *opts,
        ]
        if not (folder / "summary.json").exists():
            execute(root, f"{name}-{seed}", cmd, original)
        return candidate(
            f"{name}.s{seed}.k{step}", folder / "ckpt" / f"model_{step}.zip", folder / "config.json"
        )

    with ThreadPoolExecutor(jobs) as pool:
        reps = list(pool.map(fit, (18001, 18002)))
    save(root / "replications.json", reps)
    for c in reps:
        score(root, engine, c, "rank")
    return reps
