"""Time, provenance, coordinate and coverage regressions for the public archive."""

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
import flight_archive as archive
from flight_archive_report import cloud_motion
from flight_archive_weather import (
    LATENCY,
    asof_issued,
    observation_index,
    release,
    rotate,
    scan_angles,
)


def igc_line(t, status="A"):
    clock = f"{t // 3600:02}{t // 60 % 60:02}{t % 60:02}"
    return f"B{clock}2824600N08150400W{status}{100 + t // 2:05}{200 + t // 2:05}"


def test_parse_valid_monotonic_florida_fixes():
    rows = [
        "HFDTE120324",
        "HFDTEDATE:120324,01",
        "B",
        "Bbadly formed",
        igc_line(0),
        igc_line(3),
        igc_line(5, "V"),
        *[igc_line(t) for t in range(10, 1810, 5)],
    ]
    content = "\r\n".join(rows).encode()
    samples, reason = archive.parse_igc(content, "20240312")
    assert reason == "accepted"
    np.testing.assert_allclose(
        samples[:2], [[0, 28.41, -81.84, 200, 100], [10, 28.41, -81.84, 205, 105]]
    )
    assert archive.parse_igc(content, "20260312") == (None, "date")
    assert archive.parse_igc(content[:100], "20240312") == (None, "short")
    with pytest.raises(ValueError):
        archive.parse_igc(content, "20240312", 0)


def test_offline_cache_never_refreshes(tmp_path, monkeypatch):
    url = "https://example.invalid/archive"
    path = tmp_path / "day.zip"
    raw = b"sample"
    digest = hashlib.sha256(raw).hexdigest()
    meta = {"sha256": digest, "url": url, "modified": "sample"}
    monkeypatch.setattr(archive, "pinned", lambda: {url: (digest, "sample")})
    with pytest.raises(FileNotFoundError):
        archive.fetch(path, url)
    path.write_bytes(raw)
    sidecar = tmp_path / "day.zip.metadata.json"
    sidecar.write_text(json.dumps(meta))
    assert archive.fetch(path, url) == (raw, meta)
    sidecar.write_text(json.dumps({**meta, "modified": "later"}))
    with pytest.raises(ValueError, match="publication"):
        archive.fetch(path, url)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="mismatch"):
        archive.fetch(path, url)


def test_publication_constraints_and_interpolation():
    assert release({"modified": "Thu, 01 Jan 1970 00:00:25 GMT"}, 10, 30) == 30 + LATENCY
    with pytest.raises(ValueError):
        release({"modified": None}, 10)
    query = np.array([0, 1, 1.5, 2, 2.5, 3, 4])
    values = np.repeat([[10.0], [20.0], [40.0]], len(query), axis=1)
    leads = np.array([1, 2, 3])
    observed = asof_issued(leads, values, query, 1.5)
    np.testing.assert_allclose(observed, [np.nan, np.nan, 15, 20, 30, 40, np.nan])
    values[2, :] = np.nan
    assert asof_issued(leads, values, query, 1.5)[3] == 20


def test_older_delayed_scan_cannot_supersede_newer_or_look_ahead():
    ticks = np.array([100, 105, 110, 115, 120, 130, 131])
    delivered = np.array([115, 110, 130])
    sampled = np.array([90, 100, 110])
    indices = observation_index(ticks, delivered, sampled, 20)
    np.testing.assert_array_equal(indices, [-1, -1, 1, 1, 1, 2, -1])
    np.testing.assert_array_equal(
        indices[:5], observation_index(ticks[:5], delivered[:2], sampled[:2], 20)
    )
    with pytest.raises(ValueError):
        observation_index(ticks, np.array([104]), np.array([105]), 20)


def test_coordinate_frames_and_altitude_parallax():
    assert rotate(2, -1, -97.5) == pytest.approx((2, -1))
    e, n = rotate(10, 0, -81.84)
    assert n < 0 and np.hypot(e, n) == pytest.approx(10)

    def angles(lon, lat, h):
        return scan_angles(lon, lat, h, 6378137, 6356752.31414, 35786023, -75)

    assert angles(-75, 0, 0) == pytest.approx((0, 0))
    x, y = angles(-81.84, 28.41, 0)
    assert -0.02 < x < -0.015 and 0.08 < y < 0.09
    elevated = angles(-81.84, 28.41, 1500)
    assert elevated[0] < x and elevated[1] > y


def test_cloud_shift_in_north_up_reference_grid():
    mask = np.random.default_rng(43).integers(0, 2, size=(96, 96)).astype(float)
    shifted = np.roll(mask, (-2, 4), axis=(0, 1))
    result = cloud_motion(mask, shifted, 2000)
    assert result["accepted"] and result["motion_e"] == 4 and result["motion_n"] == 2
    assert not cloud_motion(mask * 0, mask * 0, 1800)["accepted"]
    with pytest.raises(ValueError):
        cloud_motion(mask, mask, 8000)


def test_committed_coverage_has_disjoint_days_and_archive_evidence():
    report = archive.REPORT
    coverage = pd.read_csv(report / "coverage.csv", dtype={"day": str})
    assert dict(zip(coverage.day, coverage.split, strict=True)) == archive.SPLITS
    assert Counter(coverage.split) == {"development": 7, "validation": 1, "test": 2}
    assert coverage.day.nunique() == len(coverage) == 10
    quality = json.loads((report / "quality.json").read_text())
    assert coverage.flights.sum() == quality["flights"] == 478
    assert coverage.fixes.sum() == quality["retained_fixes"] == 1084736
    assert coverage.joint_n.sum() == quality["coverage"]
    assert coverage.joint_n.le(coverage[["hrrr_n", "goes_n", "fixes"]].min(axis=1)).all()
    manifest = pd.read_csv(report / "weather.csv")
    assert manifest.url.is_unique and manifest.sha256.str.fullmatch("[0-9a-f]{64}").all()
    clouds = manifest[manifest.variable == "goes_cloud"]
    assert len(clouds) == 160
    assert clouds.receipt_unix.ge(clouds.scan_end_unix + LATENCY).all()
    assert clouds.receipt_unix.ge(clouds.creation_unix + LATENCY).all()
    motions = pd.read_csv(report / "motion.csv")
    assert motions.receipt_unix.ge(motions.scan_end_unix + LATENCY).all()
    assert motions.loc[~motions.accepted, "motion_e"].isna().all()
