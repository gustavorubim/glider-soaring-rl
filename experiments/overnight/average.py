"""Average related warm-started policies in the same feature coordinates for a transfer trial."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from stable_baselines3 import PPO

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXP))
import run  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source", nargs=3, action="append", metavar=("MODEL", "CONFIG", "WEIGHT"), required=True
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    weights = [float(w) for _, _, w in a.source]
    if any(w < 0 for w in weights) or abs(sum(weights) - 1) > 1e-8:
        raise ValueError("expected convex weights")
    configs = [json.loads(Path(c).read_text()) for _, c, _ in a.source]
    required = ("algo", "obs", "ego_wind", "wind_frame", "frame_stack", "cloud_map", "net")
    if any([c.get(k) for k in required] != [configs[0].get(k) for k in required] for c in configs):
        raise ValueError("incompatible policy architecture or feature semantics")
    cfg = dict(configs[0])
    cfg.update(pilot_memory=any(c.get("pilot_memory") for c in configs), speed_guidance="off")
    vec = run.make_vec(SimpleNamespace(**{**cfg, "level": "night:ordinary"}), 1, None)
    try:
        net = [int(s) for s in cfg["net"].split(",")]
        destination = PPO(
            "MlpPolicy",
            vec,
            device="cpu",
            seed=0,
            policy_kwargs=dict(net_arch=dict(pi=net, vf=net)),
            verbose=0,
        )
        expected = destination.policy.state_dict()
        result = {}
        sources = []
        for (m, _, _), w in zip(a.source, weights):
            src = PPO.load(m, device="cpu")
            sd = run.widen_obs(src.policy.state_dict(), expected, cfg["frame_stack"])
            for key, tensor in sd.items():
                if not tensor.is_floating_point():
                    raise ValueError(f"unhandled discrete buffer {key}")
                result[key] = w * tensor if key not in result else result[key] + w * tensor
            sources.append(
                dict(weight=w, model_sha256=hashlib.sha256(Path(m).read_bytes()).hexdigest())
            )
        destination.policy.load_state_dict(result, strict=True)
        a.out.mkdir(parents=True, exist_ok=False)
        destination.save(a.out / "model.zip")
        cfg.update(name="weight_average", sources=sources)
        (a.out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    finally:
        vec.close()


if __name__ == "__main__":
    main()
