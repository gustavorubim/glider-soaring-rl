"""Frozen source identities for the overnight experiments and sealed panels."""

import subprocess
from functools import lru_cache
from pathlib import Path

REVISIONS = {
    "altimeter_train_v1": "9032341e63a2ca69d6928c02c82a86bb900e8e92",
    "altimeter_v1": "9c301c85b4a913d85735b8cf663886be4a386f00",
    "audit_v1": "e7b5f05f1540f5f93228e0f9724f069415c57939",
    "average_v1": "c34eabbcc95cdf677f7a4ec14b979d708d62a868",
    "channel_v1": "63e394b215955c473bfc572be98532614cf19d5b",
    "channel_eval_v1": "155f02dd06fe8732a6184d26bf3eef022fca57d7",
    "channel_run_v2": "a9bc664ad6a62719040348a1699021d5bc78b25b",
    "choice_v1": "9ccb44b3655edf34b11ba8c446752c9e079708b4",
    "clearance_v1": "7abc4c74442be0277b8893f8d1c4b1cb98f644f9",
    "clock_task_v1": "6c3e4b3206fe812c1d1e56aa553787ec737f76e0",
    "control": "d198b4ca00f5848f893c3faa0d9d3ebb789c6776",
    "cruise_v1": "d0eeb61c52ce105af7ddb0195250de70050c52d6",
    "diversion_v1": "1881ad6c20f3b825c247267696771124e68457d9",
    "expert_v1": "ea31be99642333a917591eae303dd24c00db3a0e",
    "exposure_credit_v1": "f68b23d2f8ae291f92078f2d344459160ab80a53",
    "group_v1": "c1e950bf59caeafa38e899ecc034347afc01bb8c",
    "health_v1": "8712811870229380278c8da45ccc238e9c58ec8f",
    "imitation_v1": "bdb5665d237fa3e66b418699144e6fd1d4b73ded",
    "kinematics_v1": "27529ea3572d473816882486c229b31383cea647",
    "learn_v2": "21cbaa65da89a9791e56fa2170f259d78626d71d",
    "locked_response_v1": "4b96e0bc3196560ccaddec51fd721dac60f17802",
    "mission_v1": "5da24a74debaa4efd4c0864c916baa85af8dffd1",
    "orbit_exit_v1": "5516aa9611ce9c74354b65f074ae1d41e230efe0",
    "outcome_search_v1": "032bc23812f89d1a46572f989d4df3deb4874d18",
    "parent_anchor_v1": "872d264b17249895eecfc7e44292081e2651d6c1",
    "polar_v1": "5eb6561cd9051bea41f454b014d02d7260aa9be3",
    "reflection_v1": "66b6b87aa69f54031bd74fbc234dcc424b4eb5ae",
    "replay_v1": "4108a99b996babf62542d5537ce4d7b9df84a386",
    "response_transfer_v1": "626848158916abcac221759cbf6de99a941d3a58",
    "response_factors_v1": "a3e1eb243433f799ebc8fc62f1a7f84cf530bdfe",
    "safe_mission_v1": "44bc3f1df95148b2a01a37a8231a7983f047459d",
    "safe_speed_v1": "9e0ad0eb21d0cdb50674277404b0d96dbc579280",
    "sky_v1": "b4518a6065ee7b43e28fcc667413686d473e1626",
    "sounding_v1": "b42d06feb20c3f471dd59461c17183eb17684673",
    "sparse_discovery_v1": "5acae9ee7a7a706d672c31f6f89659ea6fd99698",
    "sparse_discovery_v2": "801e75c77ab832286f9c53ba074e45200ef9be34",
    "sparse_rescue_v1": "ef120511a5827df72b901603709d71fdf68ef5a0",
    "static_airframe_v1": "1aeb6841d63dd4d24e444ed1dd361d3e5a45d6c2",
    "streets_v1": "d687476c797546b4ea5b48a1b5b45f9e02a283c9",
    "supervisor_v1": "63318734d5098068313554c1b1ed711266f84220",
    "tail_clearance_v1": "75e6b6b9c87efe319e9ebaa2e08aa2fa19e8afba",
    "visibility_v1": "730eaf594f4d063c1cca4446bfe3c74c6743de7b",
    "whole_flight_v1": "e73d3f1478822035c81bb0e8a0f54be233148be4",
}

PANEL_ENGINES = {
    "core": "audit_v1",
    "general": "audit_v1",
    "stress": "audit_v1",
    "streets": "streets_v1",
    "polar": "polar_v1",
    "soundings": "sounding_v1",
}


def verified_checkout(root: Path, name: str):
    path = (root / "snapshots" / name).resolve()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    if revision != REVISIONS[name]:
        raise ValueError(f"wrong archived revision for {name}")
    changes = subprocess.check_output(
        [
            "git",
            "--no-optional-locks",
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "soaring_rl",
            "experiments",
        ],
        cwd=path,
        text=True,
    )
    if changes:
        raise ValueError(f"scientific sources changed in {name}")
    return path


@lru_cache(maxsize=32)
def verified_scorer(root: Path, panel: str):
    return verified_checkout(root, PANEL_ENGINES[panel])
