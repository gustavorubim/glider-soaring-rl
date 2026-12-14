"""Self-contained 13 UTC forecast explorer for the archived simulator tasks."""

import base64
import json
from dataclasses import replace

import numpy as np
from horizon import DOC, LONGITUDE, grids, offers, route
from horizon_plan import regional
from horizon_report import read


def payload():
    model = json.loads((DOC / "model.json").read_text())
    pred = read("predictions")
    schedule = json.loads((DOC / "schedule.json").read_text())
    out = {}
    for d, (split, p) in offers().items():
        if split != "test":
            continue
        grid = grids("forecast")[d]
        index = regional(grid, model["beta"])
        day = dict(
            field=base64.b64encode(
                np.clip(index * 160, 0, 255).round().astype("u1").tobytes()
            ).decode(),
            wind=grid[:, 2::4, 2::4, :2].round(1).tolist(),
            options=[],
        )
        if p:
            day.update(open=p.hour, close=p.close, pick=schedule[d], old=p.km)
            for r in pred[pred.day == d].itertuples():
                ring = route(replace(p, km=r.km)) / 1000
                day["options"].append(
                    dict(
                        km=r.km,
                        ring=ring.round(3).tolist(),
                        finish=round(r.finish_p * 100),
                        reserve=round(r.reserve_p * 100),
                        allowed=bool(r.allowed),
                        score=round(r.utility, 1),
                    )
                )
        out[d] = day
    return out


HTML = """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Horizon · Florida preflight lab</title>
<style>
*{box-sizing:border-box}body{background:#0e202e;color:#f6f7f2;margin:0;font:16px/1.48 system-ui,sans-serif}
main{width:min(1120px,96vw);margin:0 auto;padding:23px}header,.row{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
header{border-bottom:1px solid #355063;padding-bottom:16px}h1{font-size:27px;letter-spacing:-1px;margin:0}
h2{font-size:24px;font-weight:580;line-height:1.23;margin:8px 0}h3{font-weight:560}
small,.dim{color:#aec4d0;font-size:14px}.mint{color:#77ebcb}.label{letter-spacing:2px;text-transform:uppercase;font-size:12px;font-weight:700}
.layout{display:grid;grid-template-columns:1.22fr 1fr;gap:34px;padding:21px 0}canvas{width:100%;display:block;border-radius:8px}
select,button{background:#1c3749;border:1px solid #446074;color:inherit;border-radius:7px;font:inherit;padding:8px;cursor:pointer}
input{width:100%;accent-color:#75e1c2}button:hover,button:focus,select:focus{border-color:#77ebcb}
.card{background:#152f40;padding:19px;border-radius:11px;margin:20px 0}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;padding:9px 4px;border-bottom:1px solid #345469}th{font-size:13px;color:#b7cfde}td:first-child,th:first-child{text-align:left}
tr.active{background:#26505a}tr.active button{color:#8bffcf}
.legend{display:flex;align-items:center;gap:10px;font-size:13px;color:#c3d6e0;margin:10px 0}
#bar{height:10px;flex:1;border-radius:3px;background:linear-gradient(to right,#192b53,#315d9b,#159494,#78ceb2,#ffe494)}
#clock{font-variant-numeric:tabular-nums;color:#9affdd;font-weight:600}footer{border-top:1px solid #355063;padding:14px 0}
@media(max-width:760px){.layout{grid-template-columns:1fr;gap:4px}main{padding:12px}}
</style>
<main>
<header><div><span class="label mint">Florida · forecast archive</span><h1>Horizon / Preflight lab</h1></div>
<label>2025 date &nbsp;<select id="date"></select></label></header>
<div class="layout"><section>
<div class="row"><h3>Convective potential</h3><span id="clock"></span></div>
<canvas width="840" height="840" id="map" aria-label="Projected map of simulated soaring potential, route and 925 hPa wind vectors"></canvas>
<div class="legend">0 · weak<div id="bar"></div>1.5 · strong</div>
<input type="range" min="17" max="23" id="hour" step="1" aria-label="Forecast hour in UTC">
<div class="row dim"><span>17 UTC</span><span>20 UTC</span><span>23 UTC</span></div>
<p class="dim">Arrows show forecast wind direction of travel. Length scales with wind speed. The white outline marks the selected task, with launch and finish at the center.</p>
</section><section>
<p class="label mint">13 UTC cycle · planning at 17 UTC</p>
<h2 id="choice"></h2><div id="detail" class="dim"></div>
<div class="card"><div class="label">Distance scenarios</div>
<table><thead><tr><th>Route</th><th>Finish</th><th>Reserve</th><th>Score</th></tr></thead><tbody id="routes"></tbody></table>
<p id="note" class="dim"></p></div>
<p>Choose a distance to redraw the route. Probabilities are experimental forecasts for the autonomous pilot, fixed at declaration time. The slider changes the weather layer only.</p>
<p class="dim">Reserve means finishing while staying at least 300 m above the simulator datum. Score is expected kilometres with penalties for incomplete tasks and low finishes. The model selects the highest eligible score.</p>
<p class="dim">The index is a relative estimate derived from heating and boundary layer depth. It does not locate individual thermals or measure climb rate.</p>
</section></div>
<footer class="dim">Simulation research only · No operational guidance · HRRR forecast inputs · Local 120 × 120 km grid · No terrain, airspace, precipitation or landing checks</footer>
</main><script>
const archive=__DATA__,by=id=>document.getElementById(id),date=by('date'),hour=by('hour'),canvas=by('map'),c=canvas.getContext('2d');
const theta=__ANGLE__,co=Math.cos(theta),si=Math.sin(theta),cols=[[25,43,83],[49,93,155],[21,148,148],[120,206,178],[255,228,148]];
let day,field,km;
function project(x,y){return [420+(co*x-si*y)*7,420-(si*x+co*y)*7]}
function arrow(x,y,u,v){const a=Math.atan2(v,u),n=Math.hypot(v,u);if(n<.01)return;
 c.save();c.translate(x,y);c.rotate(a);c.lineWidth=3;c.strokeStyle='#ffffffbc';c.beginPath();c.moveTo(-n/2,0);c.lineTo(n/2,0);c.lineTo(n/2-8,-5);c.moveTo(n/2,0);c.lineTo(n/2-8,5);c.stroke();c.restore()}
function paint(){
 const h=Number(hour.value)-17;by('clock').textContent=hour.value+':00 UTC';
 const tmp=document.createElement('canvas');tmp.width=tmp.height=21;const t=tmp.getContext('2d');
 for(let j=0;j<21;j++)for(let i=0;i<21;i++){
 const z=Math.min(3.9999,field.charCodeAt(h*441+j*21+i)/60),m=Math.floor(z),rgb=cols[m].map((a,b)=>Math.round(a+(z-m)*(cols[m+1][b]-a)));
 t.fillStyle='rgb('+rgb.join(',')+')';t.fillRect(i,20-j,1,1)}
 c.drawImage(tmp,.5,.5,20,20,0,0,840,840);
 c.strokeStyle='#ffffff33';c.lineWidth=1;for(let i=84;i<840;i+=84){c.beginPath();c.moveTo(i,0);c.lineTo(i,840);c.moveTo(0,i);c.lineTo(840,i);c.stroke()}
 day.wind[h].forEach((line,j)=>line.forEach(([u,v],i)=>arrow(84+168*i,756-168*j,6*(co*u-si*v),-6*(si*u+co*v))));
 const choice=day.options.find(r=>r.km===km);
 if(choice){c.lineJoin='round';c.beginPath();choice.ring.forEach(([x,y])=>c.lineTo(...project(x,y)));
 c.strokeStyle='#102534';c.lineWidth=10;c.stroke();c.strokeStyle='white';c.lineWidth=5;c.stroke();
 choice.ring.forEach(([x,y])=>{c.beginPath();c.arc(...project(x,y),8,0,Math.PI*2);c.fillStyle='white';c.fill();c.strokeStyle='#102534';c.lineWidth=3;c.stroke()})}
 c.fillStyle='#142d40';c.fillRect(411,411,18,18);c.strokeStyle='white';c.lineWidth=3;c.strokeRect(411,411,18,18);
 c.fillStyle='#11283ccc';c.fillRect(18,771,161,52);c.fillStyle='white';c.font='21px system-ui';c.fillText('20 km',53,799);c.fillRect(28,810,140,3);
 c.fillStyle='#11283ccc';c.fillRect(760,14,62,98);c.fillStyle='white';c.fillText('N',783,40);arrow(791,75,-45*si,-45*co)
}
function rows(){
 by('routes').replaceChildren();
 day.options.forEach(o=>{const tr=by('routes').insertRow();tr.className=km===o.km?'active':'';
 const b=document.createElement('button');b.textContent=o.km+' km'+(day.pick===o.km?' ✓':'');b.onclick=()=>{km=o.km;rows();paint()};tr.insertCell().appendChild(b);
 [o.finish+'%',o.reserve+'%',o.allowed?o.score.toFixed(1):'—'].forEach(v=>tr.insertCell().textContent=v)});
}
function load(){
 day=archive[date.value];field=atob(day.field);km=day.pick;hour.value=day.open||17;
 by('choice').textContent=day.pick?'Selected task · '+km+' km':'Declined by day screen';
 by('detail').textContent=day.pick?'Window '+day.open+'–'+day.close+' UTC · previous rule '+day.old+' km':'The forecast did not pass the original launch rule.';
 by('note').textContent=day.pick?'✓ marks the selection. A dash indicates a comparison distance outside the candidate set or time window.':'No task was declared.';
 rows();paint()
}
Object.keys(archive).forEach(d=>date.add(new Option(d.slice(0,4)+'-'+d.slice(4,6)+'-'+d.slice(6,8)+(archive[d].pick?'':' · declined'),d)));
date.value=Object.keys(archive).find(d=>archive[d].pick);date.onchange=load;hour.oninput=paint;load();
</script></html>"""


def export():
    angle = np.radians(LONGITUDE + 97.5) * np.sin(np.radians(38.5))
    text = HTML.replace("__ANGLE__", str(float(angle))).replace(
        "__DATA__", json.dumps(payload(), separators=(",", ":"), allow_nan=False)
    )
    (DOC / "preflight.html").write_text(text, encoding="utf8")


if __name__ == "__main__":
    export()
