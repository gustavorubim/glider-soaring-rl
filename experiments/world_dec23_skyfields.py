"""SkyFields v1. Hourly, first-issue regional diagnostics for flatland research.

load_many/load_issued and IssuedDay belong to the replay producer. Give consumers
only the immutable SkyFields snapshot returned by build(). No simulator imports.
Times are seconds from 16 UTC on the named day. Wind is stored as delivered.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from itertools import product
from pathlib import Path
from types import MappingProxyType
from typing import ClassVar
from zipfile import ZipFile

import numpy as np

VERSION = "dec23-skyfields-v1"
ISSUE_S = -10800.0
CELL_M = 6000.0
HALF_M = 72000.0
SHAPE = (10, 24, 24)
LEVELS = ("10", "925", "850", "700")
NAMES = (
    "HPBL_surface",
    "SHTFL_surface",
    "TMP_2m_above_ground",
    "DPT_2m_above_ground",
    "TCDC_entire_atmosphere",
    "LCDC_low_cloud_layer",
    "CAPE_surface",
    "UGRD_10m_above_ground",
    "VGRD_10m_above_ground",
    "UGRD_925mb",
    "VGRD_925mb",
    "UGRD_850mb",
    "VGRD_850mb",
    "UGRD_700mb",
    "VGRD_700mb",
    "HGT_surface",
)
DAY_SHAPE = (10, len(NAMES), 24, 24)
# Central directory identity check only. The queue independently pins full source bytes.
_INVENTORY = {
    "region.npy": (1268271165, 19936),
    "day.npy": (114535624, 19936),
    "split.npy": (3124065442, 12508),
    "names.npy": (3984114633, 1536),
    "hours.npy": (180388370, 208),
    "grid.npy": (1964521662, 456376448),
}
UNITS = MappingProxyType(
    dict(
        heat_wm2="W/m²",
        depth_agl_m="m AGL",
        terrain_msl_m="m MSL (model terrain)",
        lcl_agl_m="m AGL",
        base_agl_m="m AGL",
        ceiling_agl_m="m AGL",
        total_cloud_pct="%",
        low_cloud_pct="%",
        cape_jkg="J/kg",
        potential_m2s2="m²/s²",
        wstar_mps="m/s",
        peak_mps="m/s",
        net_mps="m/s",
        trend_mps_h="(m/s)/h",
        uncertainty_mps="m/s",
        street_axis_rad="rad CCW from east modulo π",
        street_score="1",
        convergence_s="1/s",
        shear925_850_mps_per_100hpa="(m/s)/(100 hPa)",
        shear850_700_mps_per_100hpa="(m/s)/(100 hPa)",
        **{axis + level + "_mps": "m/s" for level in LEVELS for axis in ("u", "v")},
    )
)


def _freeze(a):
    """Immutable byte backing also prevents re-enabling the writable flag."""
    x = np.asarray(a)
    return np.frombuffer(x.tobytes(), x.dtype).reshape(x.shape)


VALID_S = _freeze(np.arange(10, dtype=float) * 3600.0)
CENTRES_M = _freeze(np.arange(24, dtype=float) * CELL_M - HALF_M + CELL_M / 2)


def _number(value):
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, float, np.integer, np.floating))
        or not math.isfinite(value)
    ):
        raise ValueError("Expected a finite scalar")
    return float(value)


def _clock(published_s, received_s):
    p = _number(published_s)
    r = None if received_s is None else _number(received_s)
    if p < ISSUE_S or (r is not None and r < p):
        raise ValueError("Expected issue <= publication <= receipt")
    return p, r


@dataclass(frozen=True, slots=True, eq=False)
class IssuedDay:
    """Producer packet, one forecast only. No scenario inputs or second-cycle axis."""

    region: str
    day: str
    grid: np.ndarray = field(repr=False)
    published_s: float
    received_s: float | None
    issued_s: ClassVar[float] = ISSUE_S

    def __post_init__(self):
        p, r = _clock(self.published_s, self.received_s)
        a = np.asarray(
            np.ma.filled(self.grid, np.nan) if np.ma.isMaskedArray(self.grid) else self.grid
        )
        if a.shape != DAY_SHAPE or a.dtype.kind != "f":
            raise ValueError("Expected a single 13 UTC packet in World field order")
        object.__setattr__(self, "published_s", p)
        object.__setattr__(self, "received_s", r)
        object.__setattr__(self, "grid", _freeze(a))


def _key(region, day):
    r, d = str(region), str(day)
    if (
        r not in {"florida", "georgia", "texas", "illinois"}
        or len(d) != 8
        or not d.isascii()
        or not d.isdigit()
    ):
        raise ValueError("Development region/date required")
    if datetime.strptime(d, "%Y%m%d").year not in {2023, 2024, 2025}:
        raise ValueError("Development year required")
    return r, d


def _selected(z, requested):
    def array(name):
        with z.open(name + ".npy") as f:
            return np.lib.format.read_array(f, allow_pickle=False)

    if not np.array_equal(array("hours"), np.arange(16, 26)) or not np.array_equal(
        array("names"), NAMES
    ):
        raise ValueError("Different valid hours or field order")
    regions, days, splits = map(array, ("region", "day", "split"))
    selected = {}
    for i, (region, date, split) in enumerate(zip(regions, days, splits, strict=True)):
        key = str(region), str(date)
        if key not in requested:
            continue
        expected = "val" if key[1].startswith("2025") else "train"
        if split != expected or key in selected:
            raise ValueError("Disallowed split or ambiguous key")
        selected[key] = i
    if set(selected) != requested:
        raise ValueError("Requested development key unavailable")
    return len(days), selected


def _issued_packets(z, requested, published_s, received_s):
    """Select indices from metadata before opening the grid. Seek forward only.

    ZIP may decompress skipped bytes internally. Never form an array from any
    omitted day or the second cycle, and never materialize the archive grid.
    """
    n, selected = _selected(z, requested)
    out = {}
    with z.open("grid.npy") as f:
        fmt = np.lib.format
        if fmt.read_magic(f) != (1, 0):
            raise ValueError("Unknown NPY version")
        shape, fortran, dtype = fmt.read_array_header_1_0(f)
        if shape != (n, 2, *DAY_SHAPE) or fortran or dtype != np.dtype("<f4"):
            raise ValueError("Unexpected forecast layout")
        width = math.prod(DAY_SHAPE) * dtype.itemsize
        start = f.tell()
        if z.getinfo("grid.npy").file_size != start + 2 * n * width:
            raise ValueError("Grid byte count")
        for key, i in selected.items():
            target = start + i * 2 * width
            while f.tell() < target:
                end = min(f.tell() + (8 << 20), target)
                if f.seek(end) != end:
                    raise ValueError("Incomplete forecast stream")
            if f.tell() != target:
                raise ValueError("Reordered packet")
            buf = f.read(width)
            if len(buf) != width:
                raise ValueError("Truncated forecast")
            grid = np.frombuffer(buf, dtype).reshape(DAY_SHAPE)
            out[key] = IssuedDay(*key, grid, published_s, received_s)
    return out


def load_many(path, pairs, *, published_s, received_s):
    """Deduplicate requested (region, YYYYMMDD) keys and read a single ZIP stream."""
    p, r = _clock(published_s, received_s)
    keys = {_key(region, day) for region, day in pairs}
    if not keys:
        raise ValueError("No selected dates")
    path = Path(path)
    if path.parts[-3:] != ("data", "world", "hrrr.npz"):
        raise ValueError("Expected the approved development hrrr.npz")
    with ZipFile(path) as z:
        files = z.infolist()
        if (
            len(files) != len(_INVENTORY)
            or {f.filename: (f.CRC, f.file_size) for f in files} != _INVENTORY
        ):
            raise ValueError("Unexpected development archive inventory")
        return _issued_packets(z, keys, p, r)


def load_issued(path, region, day, *, published_s, received_s):
    key = _key(region, day)
    return load_many(path, [key], published_s=published_s, received_s=received_s)[key]


def _finite(x, lo, hi):
    return np.where(np.isfinite(x) & (x >= lo) & (x <= hi), x, np.nan)


def _envelope(heat, depth, temp, lcl, sink):
    w = np.cbrt((9.81 / (1.15 * 1005.0)) * heat * depth / temp)
    r = np.minimum(0.5, lcl / np.where(depth > 0, depth, 1.0))
    peak = w * np.sqrt(4 * r * (1 - r))
    net = peak - sink
    target = (sink + 0.5) / np.where(w > 0, w, 1.0)
    fraction = 0.5 * (1 + np.sqrt(1 - np.minimum(target, 1) ** 2))
    ceiling = np.where(net >= 0.5, np.minimum(depth * fraction, lcl), 0.0)
    return w, peak, net, np.where(np.isfinite(net), ceiling, np.nan)


def _trend(x):
    out = np.empty_like(x)
    out[0] = x[1] - x[0]
    out[-1] = x[-1] - x[-2]
    out[1:-1] = 0.5 * (x[2:] - x[:-2])
    return np.where(np.isfinite(x), out, np.nan)


def _cross(x):
    return (
        x[:, 1:-1, 1:-1] + x[:, 1:-1, :-2] + x[:, 1:-1, 2:] + x[:, :-2, 1:-1] + x[:, 2:, 1:-1]
    ) / 5


def _organization(u, v, w):
    """10 m surface diagnostics only. No assumed pressure-to-height conversion."""
    speed = np.hypot(u, v)
    square = np.where(speed >= 1, speed**2, np.nan)
    c = _cross((u * u - v * v) / square)
    s = _cross(2 * u * v / square)
    coherence = np.minimum(1.0, np.hypot(c, s))
    area = np.s_[:, 1:-1, 1:-1]
    axis, score, convergence = (np.full_like(u, np.nan) for _ in range(3))
    wind = speed[area]
    lift = w[area]
    axis[area] = np.where(
        (coherence > 1e-6) & (lift > 0), np.mod(0.5 * np.arctan2(s, c), np.pi), np.nan
    )
    score[area] = coherence * lift / (lift + 1.0) * wind / (wind + lift + 1.0)
    div = (u[:, 1:-1, 2:] - u[:, 1:-1, :-2] + v[:, 2:, 1:-1] - v[:, :-2, 1:-1]) / (2 * CELL_M)
    convergence[area] = np.where(np.isfinite(wind), -div, np.nan)
    return axis, score, convergence


def _diagnose(raw, sink):
    z, h, t, d, cloud, low, cape, *winds, terrain = np.moveaxis(raw.astype(float, copy=False), 1, 0)
    z = _finite(z, 0, 12000)
    h = _finite(h, -2500, 2500)
    t = _finite(t, 180, 350)
    d = _finite(d, 120, 350)
    depth = np.minimum(z, 4500.0)
    heat = np.clip(h, 0, 700)
    lcl = np.where(d <= t + 2, np.maximum(t - d, 0) * 125.0, np.nan)
    w, peak, net, ceiling = _envelope(heat, depth, t, lcl, sink)
    trend = _trend(w)
    stress = np.zeros_like(net)
    for sign in (-1, 1):
        shifted = _envelope(
            np.clip(heat + sign * (30 + 0.15 * heat), 0, 700),
            np.clip(depth + sign * (100 + 0.1 * depth), 0, 4500),
            t,
            np.maximum(0, lcl + sign * 125),
            sink,
        )[2]
        stress += 0.5 * np.abs(shifted - net)
    lead_h = (VALID_S[:, None, None] - ISSUE_S) / 3600.0
    uncertainty = (
        stress + 0.2 + 0.02 * lead_h + 0.25 * np.where(np.isfinite(trend), np.abs(trend), 1.0)
    )
    data = dict(
        heat_wm2=heat,
        depth_agl_m=depth,
        terrain_msl_m=_finite(terrain, -500, 9000),
        lcl_agl_m=lcl,
        base_agl_m=np.where((lcl <= depth) & (heat > 0) & (depth > 0), lcl, np.nan),
        ceiling_agl_m=ceiling,
        total_cloud_pct=_finite(cloud, 0, 100),
        low_cloud_pct=_finite(low, 0, 100),
        cape_jkg=_finite(cape, 0, 25000),
        potential_m2s2=w * w,
        wstar_mps=w,
        peak_mps=peak,
        net_mps=net,
        trend_mps_h=trend,
        uncertainty_mps=uncertainty,
    )
    for i, level in enumerate(LEVELS):
        u, v = (_finite(x, -150, 150) for x in winds[2 * i : 2 * i + 2])
        ok = np.isfinite(u) & np.isfinite(v)
        data[f"u{level}_mps"] = np.where(ok, u, np.nan)
        data[f"v{level}_mps"] = np.where(ok, v, np.nan)
    for a, b in ((925, 850), (850, 700)):
        du = data[f"u{b}_mps"] - data[f"u{a}_mps"]
        dv = data[f"v{b}_mps"] - data[f"v{a}_mps"]
        data[f"shear{a}_{b}_mps_per_100hpa"] = np.hypot(du, dv) * 100 / (a - b)
    data["street_axis_rad"], data["street_score"], data["convergence_s"] = _organization(
        data["u10_mps"], data["v10_mps"], w
    )
    flags = dict(
        heat_wm2=(h < 0) | (h > 700), depth_agl_m=z > 4500, lcl_agl_m=(d > t) & (d <= t + 2)
    )
    buoyant = flags["heat_wm2"] | flags["depth_agl_m"]
    for name in ("wstar_mps", "potential_m2s2", "street_score", "street_axis_rad"):
        flags[name] = buoyant
    all_flags = buoyant | flags["lcl_agl_m"]
    for name in ("base_agl_m", "peak_mps", "net_mps", "ceiling_agl_m"):
        flags[name] = all_flags
    neighbors = buoyant.copy()
    neighbors[:-1] |= buoyant[1:]
    neighbors[1:] |= buoyant[:-1]
    flags["trend_mps_h"] = neighbors
    flags["uncertainty_mps"] = neighbors | all_flags
    return data, flags


def _weights(x, y, valid_s, asof_s, available):
    x, y, t = np.broadcast_arrays(*(np.asarray(value, dtype=float) for value in (x, y, valid_s)))
    inside = (
        available
        & (np.abs(x) <= HALF_M)
        & (np.abs(y) <= HALF_M)
        & (t >= max(asof_s, 0.0))
        & (t <= VALID_S[-1])
    )
    edge = inside & ((np.abs(x) > CENTRES_M[-1]) | (np.abs(y) > CENTRES_M[-1]))
    axes = []
    for a, origin, step, count in (
        (t, 0.0, 3600.0, 10),
        (y, CENTRES_M[0], CELL_M, 24),
        (x, CENTRES_M[0], CELL_M, 24),
    ):
        f = np.clip((np.where(inside, a, 0.0) - origin) / step, 0, count - 1)
        i = np.minimum(f.astype(np.intp), count - 2)
        axes.append(((i, 1 - (f - i)), (i + 1, f - i)))
    return inside, edge, [((k, j, i), a * b * c) for (k, a), (j, b), (i, c) in product(*axes)]


def _blend(layer, weights, inside):
    total = np.zeros_like(inside, dtype=float)
    for index, weight in weights:
        total += np.where(weight > 0, layer[index] * weight, 0.0)
    return np.where(inside, total, np.nan)


@dataclass(frozen=True, slots=True, eq=False)
class SkyFields:
    version: ClassVar[str] = VERSION
    origin_utc_hour: ClassVar[int] = 16
    publication_measured: ClassVar[bool] = False
    receipt_measured: ClassVar[bool] = False
    units: ClassVar = UNITS
    valid_s: ClassVar = VALID_S
    centres_m: ClassVar = CENTRES_M
    cell_m: ClassVar[float] = CELL_M
    region: str
    day: str
    asof_s: float
    issued_s: float | None
    published_s: float | None
    received_s: float | None
    age_s: float | None
    receipt_age_s: float | None
    turn_sink_mps: float
    link_up: bool
    available: bool
    layers: Mapping[str, np.ndarray] = field(repr=False)
    missing: Mapping[str, np.ndarray] = field(repr=False)
    clipped: Mapping[str, np.ndarray] = field(repr=False)

    def sample(self, x_m, y_m, valid_s, *, names=None):
        """Broadcast World metres and elapsed seconds. Missing corners are never filled."""
        selected = (
            tuple(self.layers)
            if names is None
            else ((names,) if isinstance(names, str) else tuple(names))
        )
        if not set(selected) <= self.layers.keys():
            raise ValueError("Unknown SkyFields layer")
        inside, edge, weights = _weights(x_m, y_m, valid_s, self.asof_s, self.available)
        result = {}
        clipped = np.zeros_like(inside, dtype=bool)
        for key in selected:
            a = self.layers[key]
            if key == "street_axis_rad":
                c = _blend(np.cos(2 * a), weights, inside)
                s = _blend(np.sin(2 * a), weights, inside)
                val = np.where(np.hypot(c, s) > 1e-6, np.mod(0.5 * np.arctan2(s, c), np.pi), np.nan)
            else:
                val = _blend(a, weights, inside)
            result[key] = val
            for index, weight in weights:
                clipped |= (weight > 0) & self.clipped[key][index]
        thermal = (
            result["net_mps"]
            if "net_mps" in result
            else _blend(self.layers["net_mps"], weights, inside)
        )
        # Interpolating a thresholded top between strong and weak cells can
        # otherwise show usable height even where net climb has fallen below target.
        if "ceiling_agl_m" in result:
            result["ceiling_agl_m"] = np.where(thermal < 0.5, 0.0, result["ceiling_agl_m"])
        wind = (
            result["u10_mps"]
            if "u10_mps" in result
            else _blend(self.layers["u10_mps"], weights, inside)
        )
        result.update(
            valid=np.asarray(np.isfinite(thermal)),
            wind_valid=np.asarray(np.isfinite(wind)),
            edge=np.asarray(edge),
            clipped=np.asarray(inside & clipped),
        )
        return result


def build(day: IssuedDay, *, asof_s, turn_sink_mps=1.0, link_up=True):
    """Create a consumer snapshot. Link state never changes historical delivery."""
    if not isinstance(day, IssuedDay):
        raise TypeError("Expected the single issued packet")
    now, sink = _number(asof_s), _number(turn_sink_mps)
    if sink <= 0 or not isinstance(link_up, (bool, np.bool_)):
        raise ValueError("Expected positive turning sink and a boolean link state")
    delivered = day.received_s is not None and day.received_s <= now
    available = delivered and now <= VALID_S[-1]
    data, flags = _diagnose(day.grid, sink) if available else ({}, {})
    unknown = _freeze(np.full(SHAPE, np.nan))
    absent = _freeze(np.ones(SHAPE, dtype=bool))
    clear = _freeze(np.zeros(SHAPE, dtype=bool))
    layers = {}
    missing = {}
    clipped = {}
    for key in UNITS:
        layers[key] = _freeze(data[key]) if available else unknown
        missing[key] = _freeze(~np.isfinite(data[key])) if available else absent
        clipped[key] = _freeze(flags[key] & ~missing[key]) if key in flags else clear
    return SkyFields(
        day.region,
        day.day,
        now,
        ISSUE_S if delivered else None,
        day.published_s if delivered else None,
        day.received_s if delivered else None,
        now - ISSUE_S if delivered else None,
        now - day.received_s if delivered else None,
        sink,
        bool(link_up),
        bool(available),
        MappingProxyType(layers),
        MappingProxyType(missing),
        MappingProxyType(clipped),
    )
