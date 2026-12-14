"""Synchronized telemetry playback from the examples used in the printed comparison."""

import json

import numpy as np
from cockpit_train import digest
from venture_report import DOC, KEYS
from venture_score import trace_path

HTML = """<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width, initial-scale=1">
<title>Horizon · Paired flight replay</title>
<style>
*{box-sizing:border-box}body{margin:3% auto;padding:0 24px;max-width:1190px;color:#132e44;background:#f5f8fa;font:16px system-ui}
header,.controls{display:flex;align-items:center;gap:14px;flex-wrap:wrap}header{justify-content:space-between}
h1{margin:4px 0 15px;font-size:clamp(24px,3vw,37px);letter-spacing:-1px}small{font-size:12px;font-weight:700;letter-spacing:1.6px;color:#037566}
select,button{font:inherit;padding:9px 14px;border:1px solid #cddbe3;border-radius:9px;background:white;color:inherit;max-width:100%}
button{background:#14374a;color:white;min-width:94px;cursor:pointer}
main{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin-top:16px}
section{background:white;border:1px solid #dbe5e9;padding:16px;border-radius:15px}
h2{font-size:17px;margin:0 0 5px}p{color:#516779;line-height:1.45;font-size:14px;margin:6px 0 12px}
canvas{width:100%;display:block}input{accent-color:#027463}#clock{font-variant-numeric:tabular-nums;font-weight:700}#seek{flex:1;min-width:130px}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
th,td{padding:10px 0;border-top:1px solid #e3eaef;text-align:right}th{color:#546a78;font-size:12px}td:first-child,th:first-child{text-align:left}
label{font-weight:650;cursor:pointer}small,footer{display:block}footer{font-size:13px;color:#516779;margin-top:14px}
@media(max-width:820px){main{grid-template-columns:1fr}body{padding:0 10px}section{padding:10px}td{font-size:12px}}
</style>
<header><div><small>HORIZON &nbsp; / &nbsp; SIMULATION</small><h1>Paired flight replay</h1></div><select id="cases" aria-label="Comparison"></select></header>
<section class=controls><button id=play>Play</button><span id=clock></span><input type=range min=0 step=1 id=seek aria-label="Flight time">
<select id=speed aria-label="Playback speed"><option value=20>20×</option><option selected value=100>100×</option><option value=300>300×</option></select></section>
<main><section><h2>Ground tracks</h2><p id=info></p><canvas id=map width=1040 height=900></canvas></section>
<section><h2>Altitude · m</h2><p>Elapsed minutes  /  Dotted line at 300 m</p>
<canvas id=profile width=1040 height=400></canvas>
<table><thead><tr><th>Pilot</th><th>Height</th><th>TAS</th><th>Bank</th><th>Status</th></tr></thead><tbody id=pilots></tbody></table>
<p>Toggle pilots to isolate their paths. The privileged pilot has a 90-second preview of simulated thermal cores.</p></section></main>
<footer>Selected contrasts from scored simulations · 5 s samples · Speeds in km/h · The last sample precedes the actual finish or floor exit by up to 5 s.</footer>
<script>
const casesData=__DATA__, el=id=>document.getElementById(id), pick=el('cases'), seek=el('seek'), play=el('play');
let d,running=false,time=0,prev=0;
casesData.forEach((c,i)=>pick.add(new Option(c.title+'  ·  '+c.day,i)));
function context(id){
 const ctx=el(id).getContext('2d'); ctx.setTransform(2,0,0,2,0,0);ctx.clearRect(0,0,520,450);
 ctx.font='13px system-ui';ctx.fillStyle='#536d81';ctx.lineJoin='round';return ctx;
}
function line(g,pts,c,w=1,dash=[]){
 g.beginPath();pts.forEach(([x,y])=>g.lineTo(x,y));g.strokeStyle=c;g.lineWidth=w;g.setLineDash(dash);g.stroke();g.setLineDash([]);
}
function dot(g,x,y,c,r=4){g.beginPath();g.arc(x,y,r,0,Math.PI*2);g.fillStyle=c;g.fill()}
function show(){
 let a=context('map'), b=context('profile'), s=d.arms;
 let flat=s.flatMap(p=>p.t).concat(d.route), extent=i=>[Math.min(...flat.map(v=>v[i])),Math.max(...flat.map(v=>v[i]))];
 let [l,r]=extent(0),[u,v]=extent(1),k=Math.min(435/(r-l),356/(v-u));
 const xy=([x,y])=>[260+k*(x-(l+r)/2),216-k*(y-(u+v)/2)];
 for(let i=-60000;i<=60000;i+=5000){
 line(a,[xy([i,-60000]),xy([i,60000])],'#e7eff3');line(a,[xy([-60000,i]),xy([60000,i])],'#e7eff3')}
 a.fillText('N ↑',12,19);line(a,[[15,432],[15+5000*k,432]],'#536d81',3);a.fillText('5 km',23+5000*k,436);
 const last=d.route.at(-1);dot(a,...xy(last),'#99dec388',last[2]*k);
 line(a,d.route.map(xy),'#6e7f89',1.3,[6,4]);d.route.forEach(p=>dot(a,...xy(p),'#536d81',3));
 let hmax=Math.ceil(Math.max(...s.flatMap(p=>p.t.map(v=>v[2])))/500)*500, X=t=>47+450*t/d.end,Y=h=>170-153*h/hmax;
 for(let h=0;h<=hmax;h+=500){b.fillText(h,4,Y(h)+4);line(b,[[47,Y(h)],[497,Y(h)]],'#e7eff3')}
 for(let t=0;t<=d.end;t+=Math.ceil(d.end/1800)*300)b.fillText(t/60,X(t)-5,193);
 line(b,[[47,Y(300)],[497,Y(300)]],'#607386',1,[3,4]);
 line(b,[[X(time),10],[X(time),170]],'#a5b8c5');
 s.forEach((p,i)=>{
 const shown=el('on'+i).checked, cells=el('r'+i).cells,arr=p.t.slice(0,Math.floor(time/5)+1),q=arr.at(-1);
 const values=[q[2]+' m',q[4],q[3]+'°',time>=p.end?p.out:'Flying'];
 values.forEach((val,j)=>cells[j+1].textContent=shown?val:'–');
 if(!shown)return;
 const pos=arr.map(xy),alt=arr.map((z,j)=>[X(j*5),Y(z[2])]);
 line(a,pos,p.c,1.9);dot(a,...pos.at(-1),p.c,4.7);line(b,alt,p.c,1.8);dot(b,...alt.at(-1),p.c);
 });
 seek.value=time;el('clock').textContent=Math.floor(time/60)+'m '+String(Math.floor(time%60)).padStart(2,'0')+'s';
}
function stop(){running=false;play.textContent='Play'}
function load(){
 stop();d=casesData[pick.value];seek.max=d.end;time=d.end;
 el('info').textContent=d.km+' km  /  Weather seed '+d.seed+'  /  Shaded finish cylinder';
 el('pilots').innerHTML=d.arms.map((p,i)=>'<tr id="r'+i+'"><td><label style="color:'+p.c+'"><input type="checkbox" id="on'+i+'" checked> '+p.label+'</label></td><td></td><td></td><td></td><td></td></tr>').join('');
 show();
}
function tick(now){
 if(!running)return;
 time=Math.min(d.end,time+(now-prev)*Number(el('speed').value)/1000);prev=now;show();
 if(time>=d.end)stop();else requestAnimationFrame(tick);
}
play.onclick=()=>{if(running)return stop(); if(time>=d.end)time=0;prev=performance.now();running=true;play.textContent='Pause'; requestAnimationFrame(tick)};
pick.onchange=load;seek.oninput=()=>{stop();time=Number(seek.value);show()};el('pilots').onchange=show;load();
</script></html>"""


def replay(cases, colors, labels, target=DOC / "replay.html"):
    records = []
    for df, title in cases:
        arms = []
        for n, color in colors.items():
            r = df.loc[n]
            file = trace_path(tuple(r[k] for k in KEYS))
            with np.load(file) as z:
                route = z["route"]
                t = z["trace"].copy()
            t[:, 3] = np.degrees(t[:, 3])
            t[:, 4] *= 3.6
            arms.append(
                dict(
                    label=labels[n],
                    c=color,
                    t=t.round().astype(int).tolist(),
                    end=int(r.seconds),
                    source=digest(file),
                    out={"finished": "Finish", "landed_out": "Floor exit", "timeout": "Timeout"}[
                        r.outcome
                    ],
                )
            )
        records.append(
            dict(
                title=title,
                day=str(r.day),
                seed=int(r.seed),
                km=int(r.declared),
                route=route.tolist(),
                arms=arms,
                end=max(a["end"] for a in arms),
            )
        )
    target.write_text(
        HTML.replace("__DATA__", json.dumps(records, separators=(",", ":"), allow_nan=False)),
        encoding="utf8",
    )
