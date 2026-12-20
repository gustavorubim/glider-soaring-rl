"""First-issue briefing producer and simulated receiver. No trajectory or label inputs."""

import math
from datetime import datetime, timedelta, timezone

import numpy as np
import world_dec23_clipaudit as ca
import world_dec23_dayfade as d
import world_dec23_profileview as pv
import world_dec23_skyfields as sky
from world_dec23_dayfade import need

EXTRA = ("trend_mps_h", "low_cloud_pct", "street_score", "street_axis_rad", "convergence_s")
WIND = ("along10", "along925", "along850")
FIELDS = (pv.NET, pv.UNC, pv.DEPTH, pv.TOP, *WIND, *EXTRA)
FLAGS = tuple(k for k in ca.FLAGS if k not in ("lost", "delayed"))
UNITS = {k: ("m/s" if k in WIND else sky.UNITS[k]) for k in FIELDS}
SCHEMA = "fieldpacket.1"


def scalar(v):
    need(not math.isinf(v), "Infinite forecast")
    return float(v) if math.isfinite(v) else None


def utc(day, s):
    anchor = datetime.strptime(day, "%Y%m%d").replace(hour=16, tzinfo=timezone.utc)
    return (
        (anchor + timedelta(seconds=float(s)))
        .isoformat(timespec="microseconds")
        .replace("+00:00", "Z")
    )


def project(fc, points, start, limit, control=None):
    """Server-side product. Use only the preloaded first issue for this plan."""
    need(
        type(fc) is sky.SkyFields
        and fc.available
        and fc.issued_s == -10800
        and fc.published_s == fc.received_s == -60
        and fc.asof_s == start,
        "Wrong source",
    )
    base = pv.profile(fc, points, start, limit, control)
    x, y, t = d.schedule(points, start, limit)
    flags, net, u = ca.quality(fc, x, y, t)
    extra = fc.sample(x, y, t, names=EXTRA)
    need(
        np.array_equal(base["net"], net, equal_nan=True)
        and np.array_equal(base["scale"], u, equal_nan=True)
        and np.array_equal(base["valid"], ~flags["unavailable"])
        and np.array_equal(base["clipped"] & base["valid"], flags["clipped"]),
        "Inconsistent support",
    )
    columns = {
        pv.NET: net,
        pv.UNC: u,
        pv.DEPTH: base["depth"],
        pv.TOP: base["ceiling"],
        **{k: base[k] for k in WIND},
        **{k: extra[k] for k in EXTRA},
    }
    samples = []
    for i in range(d.STEPS):
        samples.append(
            dict(
                east_m=float(x[i]),
                north_m=float(y[i]),
                eta_s=float(t[i]),
                valid_utc=utc(fc.day, t[i]),
                lead_s=float(t[i] - fc.issued_s),
                fields={k: scalar(a[i]) for k, a in columns.items()},
                flags={k: bool(flags[k][i]) for k in FLAGS},
            )
        )
    product = dict(
        day=fc.day,
        region=fc.region,
        start_s=float(start),
        plan_m=np.asarray(points, float).tolist(),
        samples=samples,
    )
    return product, base, flags


def receive(product, *, now, received, link):
    """Simulated transport boundary. A delivered cache survives loss of connectivity."""
    start = product["start_s"]
    need(
        type(link) is bool
        and math.isfinite(now)
        and now >= start
        and (received is None or (math.isfinite(received) and received >= -60)),
        "Invalid receiver clock",
    )
    day = product["day"]
    packet = dict(
        schema=SCHEMA,
        mode="preflight" if now == start else "planned_cache_replay",
        simulated=True,
        live=False,
        link_up=link,
        asof_utc=utc(day, now),
        launch_utc=utc(day, start),
        plan_m=[p.copy() for p in product["plan_m"]],
        coordinates="World local east,north from launch",
        grid_m=6000,
        cadence_s=3600,
        region=product["region"],
        units=UNITS.copy(),
        pressure_height_known=False,
        wind_levels=["10 m AGL", "925 hPa", "850 hPa"],
        net_turn_sink_mps=1.0,
        threshold_mps=0.5,
        uncertainty="sensitivity only",
        timing="modeled publication and receipt",
        issue=None,
        coverage="unavailable",
        samples=[],
    )
    if received is None or received > now:
        return packet
    packet["issue"] = dict(
        issued_utc=utc(day, -10800),
        published_utc=utc(day, -60),
        received_utc=utc(day, received),
        expires_utc=utc(day, 32400),
        age_s=float(now + 10800),
        receipt_age_s=float(now - received),
        transport_s=float(received + 60),
    )
    if now > 32400:
        packet["coverage"] = "expired"
        return packet
    packet["coverage"] = "delivered"
    for row in product["samples"]:
        if row["eta_s"] < now:
            continue
        packet["samples"].append(dict(row, fields=row["fields"].copy(), flags=row["flags"].copy()))
    return packet
