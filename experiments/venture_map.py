"""Layered offline map built from preflight inputs only."""

import base64
import json
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
from horizon import LONGITUDE, route
from horizon_map import HTML
from venture_plan import DOC, field, inventory, load_grid, offer, scenarios


def encode(data, scale):
    x = np.rint(np.clip(np.nan_to_num(data) * scale, 0, 240)).astype("u1")
    x[~np.isfinite(data)] = 255
    return base64.b64encode(x.tobytes()).decode()


def payload():
    model = json.loads((DOC / "model.json").read_text())
    out = {}
    for row in json.loads((DOC / "schedule.json").read_text()):
        if row["split"] != "test":
            continue
        d = row["day"]
        p = offer(d)
        grid = load_grid("forecast")[d]
        log = inventory()[d]
        cloud = load_grid("cloud")[d]
        stamp = (
            datetime.fromtimestamp(log["satellite"]["end"], timezone.utc).strftime("%H:%M UTC")
            if log["coverage"]
            else "unavailable at cutoff"
        )
        day = dict(
            v1=encode(field(d, "v1", model), 160),
            v2=encode(field(d, "v2", model), 160),
            cloud=encode(np.where(cloud >= 0, cloud, np.nan), 240),
            terrain=encode(load_grid("terrain")[d], 2.4),
            sun=load_grid("solar")[d].tolist(),
            scan=stamp,
            band=model["radius"]["v2"],
            wind=grid[:, 2::4, 2::4, :2].round(1).tolist(),
            options=[],
        )
        if p:
            day.update(open=p.hour, close=p.close, pick=row["v2"], old=row["v1"])
            for choice in scenarios(d, model, "v2"):
                k = choice["km"]
                day["options"].append(
                    dict(
                        km=k,
                        ring=(route(replace(p, km=k)) / 1000).round(3).tolist(),
                        finish=round(choice["finish_p"] * 100),
                        reserve=round(choice["reserve_p"] * 100),
                        allowed=True,
                        score=round(choice["score"], 1),
                    )
                )
        out[d] = day
    return out


def build():
    layer = """<select id="layer" aria-label="Forecast layer"><option value="v2">Horizon v2 · potential</option><option value="v1">Horizon v1 · potential</option><option value="cloud">GOES · cloud fraction</option><option value="terrain">HRRR · terrain height</option></select>"""
    info = """<div class="card"><span class="label mint">Forecast inputs</span>
    <div id="meta"></div><small>Solar exposure uses a solar-angle estimate. The ± band targets 80% coverage of the later model index. Gray cloud pixels have no usable observation.</small></div>"""
    refresh = """const key=by('layer').value, fixed=key==='terrain'||key==='cloud';
 field=atob(day[key]);by('clock').textContent=fixed?(key==='cloud'?day.scan:'Static grid'):hour.value+':00 UTC';
 by('lo').textContent=fixed?'0':'0 · weak';
 by('hi').textContent=fixed?(key==='cloud'?'100% cloud':'100 m or higher'):'1.5 · strong';
 by('meta').textContent=hour.value+':00 UTC · solar '+(day.sun[h]*100).toFixed(0)+'% · v2 ±'+day.band[h].toFixed(2)+' · GOES '+day.scan;"""
    source = HTML
    edits = [
        ("Horizon / Preflight lab", "Horizon v2 / Preflight lab"),
        ("<h3>Convective potential</h3>", layer),
        (
            '0 · weak<div id="bar"></div>1.5 · strong',
            '<span id="lo"></span><div id="bar"></div><span id="hi"></span>',
        ),
        ("by('clock').textContent=hour.value+':00 UTC';", refresh),
        (
            "const z=Math.min(3.9999,field.charCodeAt(h*441+j*21+i)/60)",
            "const raw=field.charCodeAt((fixed?0:h)*441+j*21+i),z=Math.min(3.9999,raw/60)",
        ),
        ("t.fillStyle='rgb('", "t.fillStyle=raw===255?'#677783':'rgb('"),
        ("field=atob(day.field);", ""),
        ("hour.oninput=paint;", "hour.oninput=paint;by('layer').onchange=paint;"),
        ("find(d=>archive[d].pick)", "find(d=>archive[d].pick!==archive[d].old)"),
        ("previous rule ", "Horizon v1 "),
        ("<p>Choose a distance", info + "<p>Choose a distance"),
        (
            "The slider changes the weather layer only.",
            "The slider changes hourly layers and winds. The cloud scan and terrain stay fixed.",
        ),
        (
            "✓ marks the selection. A dash indicates a comparison distance outside the candidate set or time window.",
            "✓ marks the v2 selection. Forecast risk reduces the index by half the hourly band before route scoring.",
        ),
        ("No terrain, airspace", "No terrain clearance, airspace"),
        ("__ANGLE__", str(float(np.radians(LONGITUDE + 97.5) * np.sin(np.radians(38.5))))),
        ("__DATA__", json.dumps(payload(), separators=(",", ":"), allow_nan=False)),
    ]
    for a, b in edits:
        if source.count(a) != 1:
            raise ValueError(f"Horizon template changed near {a[:30]}")
        source = source.replace(a, b)
    return source


if __name__ == "__main__":
    (DOC / "preflight.html").write_text(build(), encoding="utf8")
