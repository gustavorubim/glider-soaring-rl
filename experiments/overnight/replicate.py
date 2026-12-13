"""Recreate the selected training recipe at two independent seeds."""

from overnight.exact_replication import replay_training
from overnight.lab import save


def replicate(root, engine, selected, jobs=2):
    repeats = replay_training(root, engine, selected, jobs=jobs)
    save(root / "replications.json", repeats)
    return repeats
