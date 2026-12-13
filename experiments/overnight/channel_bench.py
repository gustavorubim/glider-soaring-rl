"""Replay a bank command and a pitch command from independently selected policies."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO


class Channels:
    def __init__(self, bank, pitch):
        self.bank = bank
        self.pitch = pitch

    @staticmethod
    def command(model, obs, deterministic):
        width = model.observation_space.shape[0]
        # The smaller pilot uses the common instrument prefix of each of the four frames.
        view = obs.reshape(len(obs), 4, -1)[:, :, : width // 4].reshape(len(obs), width)
        return model.predict(view, deterministic=deterministic)[0]

    def predict(self, obs, deterministic):
        left = self.command(self.bank, obs, deterministic)
        right = left if self.pitch is self.bank else self.command(self.pitch, obs, deterministic)
        return np.stack((left[:, 0], right[:, 1]), axis=1), None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--pitch", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shift", type=int, required=True)
    a = p.parse_args()
    engine = a.engine.resolve()
    sys.path[:0] = [str(engine / "experiments"), str(engine)]
    from overnight.bench import replay
    from overnight.panels import cases

    torch.set_num_threads(1)
    bank = PPO.load(a.bank, device="cpu")
    pitch = bank if a.bank.resolve() == a.pitch.resolve() else PPO.load(a.pitch, device="cpu")
    model = Channels(bank, pitch)
    cfg = json.loads(a.config.read_text())
    groups = {}
    for label, level, sky, seed in cases("screen"):
        groups.setdefault((label, level, sky), []).append(seed + a.shift)
    rows = []
    for (label, level, sky), seeds in groups.items():
        rows.extend(replay(model, cfg, (label, level, sky, seeds), "route", True))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
