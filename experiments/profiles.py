"""Packaged flight configurations used by the public evaluator and benchmark."""

from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models"
AGENTS = {
    "completion": ("cloud_map_agent_fs8", "route"),
    "cruise": ("overnight_general_candidate", "route"),
    "baseline": ("cloud_map_agent_cap", "route"),
    "unassisted": ("cloud_map_agent_fs8", "off"),
}


def profile(name):
    folder, guidance = AGENTS[name]
    return MODELS / folder / "model.zip", MODELS / folder / "config.json", guidance
