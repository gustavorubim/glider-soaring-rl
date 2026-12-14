"""Read the simulator's Lua export and verify packet-to-policy replay determinism."""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
from cockpit import ARMS, Fix, InstrumentsV1, Packet
from pilot_inputs import Navigation

DOC = Path(__file__).resolve().parents[1] / "docs/cockpit-study"
COLUMNS = (
    "seq clock utc lat lon msl ground track tas magnetic bank te netto mc clean ballast"
).split()


def read_log(path):
    for line in path.read_text(encoding="utf8", errors="replace").splitlines():
        if "PILOT1," in line:
            data = line.split("PILOT1,", 1)[1].split(",END")[0].split(",")
            yield dict(zip(COLUMNS, [float(s) if s else None for s in data], strict=True))


def from_export(rows, nav_at, *, origin, declination, capacity, automatic, flight):
    """Replay a single 1 Hz log segment. Task geometry must be independently declared.
    Settings metadata, magnetic variation and ballast capacity are external inputs.
    No operational advice should be generated from incomplete instrument groups.
    """
    first = None
    last_heading = None
    last_utc = None
    for row in rows:
        utc = row["utc"]
        if utc is None:
            continue
        if first is None:
            first = int(row["seq"])
        if last_utc is not None and utc < last_utc:
            raise ValueError("Split the stream at time rewinds")
        t = int(row["seq"]) - first
        packets = []

        def put(k, *values):
            packets.append(Packet(k, t, t, tuple(values) if None not in values else None))

        if last_utc != utc:
            if all(row[k] is not None for k in ("lat", "lon", "track", "ground")):
                east = (
                    math.radians(row["lon"] - origin[1])
                    * 6371000
                    * math.cos(math.radians(origin[0]))
                )
                north = math.radians(row["lat"] - origin[0]) * 6371000
                angle = math.radians(row["track"])
                put(
                    "gps",
                    east,
                    north,
                    row["ground"] * math.sin(angle),
                    row["ground"] * math.cos(angle),
                )
            if row["magnetic"] is not None and declination is not None:
                heading = math.radians(row["magnetic"] + declination)
                bank = math.radians(row["bank"]) if row["bank"] is not None else None
                rate = None
                if last_heading is not None and 0 < utc - last_utc <= 2:
                    rate = math.remainder(heading - last_heading, math.tau) / (utc - last_utc)
                put("air", row["msl"], row["tas"], heading, bank, rate)
                last_heading = heading
            else:
                last_heading = None
            put("vario", row["te"], row["netto"])
        last_utc = utc
        litres = None if row["ballast"] is None or capacity is None else row["ballast"] * capacity
        put("setting", row["mc"], automatic, row["clean"], litres)
        # Wind is deliberately unavailable in this export. An independent, valid
        # source can be supplied as a timestamped wind packet before encoding.
        yield Fix(t, nav_at(t, row), tuple(packets), source="xcsoar-lua", flight=flight)


def fixture_task(t, row):
    # A declared synthetic leg to an arbitrary point due north of the start area.
    north = math.radians(28.60 - row["lat"]) * 6371000
    east = math.radians(-81.7 - row["lon"]) * 6371000 * math.cos(math.radians(28.4))
    d = math.hypot(east, north)
    return Navigation(math.atan2(east, north), d, d, 22239, True, 3600, 150, (), 500)


def validate_replay(events, arm):
    online = InstrumentsV1(arm)
    vectors = np.stack([online.observe(fix) for fix in events])
    offline = InstrumentsV1(arm)
    reproduced = np.stack([offline.observe(Fix.decode(fix.encode())) for fix in events])
    np.testing.assert_array_equal(vectors, reproduced)
    return hashlib.sha256(vectors.tobytes()).hexdigest()


def recorded(fix):
    """Materialize native numbers at the recorder, including NumPy visual pixels."""
    return replace(
        fix,
        packets=tuple(
            replace(p, values=tuple(map(float, p.values))) if p.values is not None else p
            for p in fix.packets
        ),
    )


def simulated():
    from cockpit_train import make_vec

    vec = make_vec("visual", "night:ordinary", "changing")
    try:
        vec.seed(170110003)
        obs = vec.reset()
        feed = vec.venv.venv.envs[0].env.pipeline
        data = []
        live = []
        for i in range(250):
            data.append(recorded(feed.fix))
            live.append(obs[0, -len(feed.names) :].copy())
            obs, _, done, _ = vec.step(np.array([[0.55 if 10 <= i < 68 else 0.0, 0.0]], np.float32))
            assert not done[0]
        box = InstrumentsV1("visual")
        np.testing.assert_array_equal(live, [box.observe(Fix.decode(f.encode())) for f in data])
        return data
    finally:
        vec.close()


def main(log):
    source = DOC / "xcsoar.csv"
    if log:
        rows = [r for r in read_log(log) if r["lat"] and abs(r["lat"] - 28.4) < 0.1]
        assert len(rows) >= 45 and {0.0, 1.0, 2.5} <= set(r["mc"] for r in rows)
        with source.open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
    with source.open() as stream:
        rows = [{k: float(v) if v else None for k, v in r.items()} for r in csv.DictReader(stream)]
    events = list(
        from_export(
            rows,
            fixture_task,
            origin=(28.4, -81.7),
            declination=None,
            capacity=90,
            automatic=0,
            flight="synthetic",
        )
    )
    sim = simulated()
    for name, data in (("xcsoar", events), ("simulation", sim)):
        result = dict(frames=len(data), hashes={a: validate_replay(data, a) for a in ARMS})
        if name == "xcsoar":
            result["present"] = {k: sum(r[k] is not None for r in rows) for k in COLUMNS}
        print(name, len(data))
        (DOC / (name + "-replay.json")).write_text(json.dumps(result, indent=2) + "\n")
    # Short contiguous trace includes a turn, packet loss and recovery.
    (DOC / "packets.jsonl").write_text("".join(f.encode() + "\n" for f in sim[50:70]))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--log", type=Path)
    main(p.parse_args().log)
