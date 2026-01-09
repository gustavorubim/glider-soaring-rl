import os, re, math, sqlite3, time, datetime as dt
from dataclasses import dataclass
import requests

# pip install weglide-client numpy
import numpy as np
import weglide_client

FL_BBOX = dict(lat_min=24.3, lat_max=31.2, lon_min=-87.7, lon_max=-79.7)  # loose FL bbox

def in_bbox(lat, lon, b=FL_BBOX): return b["lat_min"]<=lat<=b["lat_max"] and b["lon_min"]<=lon<=b["lon_max"]

def unwrap_deg(a):
    a=np.asarray(a,float); out=a.copy()
    for i in range(1,len(out)):
        d=out[i]-out[i-1]
        if d>180: out[i:]-=360
        elif d<-180: out[i:]+=360
    return out

def haversine_m(lat1,lon1,lat2,lon2):
    R=6371000.0
    p1,p2=math.radians(lat1),math.radians(lat2)
    dphi=math.radians(lat2-lat1); dl=math.radians(lon2-lon1)
    a=math.sin(dphi/2)**2+math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
    return 2*R*math.asin(min(1,math.sqrt(a)))

def latlon_to_local_m(lat, lon, lat0, lon0):
    # simple local tangent approximation (fine for thermal-scale)
    R=6371000.0
    x=np.radians(lon-lon0)*R*np.cos(np.radians(lat0))
    y=np.radians(lat-lat0)*R
    return x,y

def parse_igc_b_records(igc_text):
    # Returns arrays: t_s, lat_deg, lon_deg, alt_m (GPS alt if present else pressure)
    t=[]; lat=[]; lon=[]; alt=[]
    for line in igc_text.splitlines():
        if not line.startswith("B") or len(line)<35: continue
        hhmmss=line[1:7]
        # IGC lat: DDMMmmmN, lon: DDDMMmmmE
        la=line[7:15]; lo=line[15:24]
        def conv_lat(s):
            dd=int(s[0:2]); mm=int(s[2:4]); mmm=int(s[4:7]); hemi=s[7]
            v=dd+(mm+mmm/1000)/60.0
            return -v if hemi=="S" else v
        def conv_lon(s):
            ddd=int(s[0:3]); mm=int(s[3:5]); mmm=int(s[5:8]); hemi=s[8]
            v=ddd+(mm+mmm/1000)/60.0
            return -v if hemi=="W" else v
        try:
            latv=conv_lat(la); lonv=conv_lon(lo)
            h=int(hhmmss[0:2]); m=int(hhmmss[2:4]); s=int(hhmmss[4:6])
            # altitudes: pressure alt (A) and GPS alt (B). Many logs store both.
            palt=int(line[25:30]); galt=int(line[30:35])
        except: 
            continue
        t.append(h*3600+m*60+s); lat.append(latv); lon.append(lonv); alt.append(galt if galt!=-9999 else palt)
    if len(t)<10: return None
    t=np.array(t,int); lat=np.array(lat,float); lon=np.array(lon,float); alt=np.array(alt,float)
    # handle midnight wrap
    t0=t[0]; t=t - t0; t[t<0]+=24*3600
    return t,lat,lon,alt

def smooth(x, w=9):
    if w<3 or w%2==0: return x
    k=np.ones(w)/w
    return np.convolve(x, k, mode="same")

@dataclass
class Thermal:
    start_i:int; end_i:int; direction:int
    center_lat:float; center_lon:float; radius_m:float
    avg_climb:float; net_gain:float; turns:float

def fit_circle_pratt(x,y):
    x=np.asarray(x); y=np.asarray(y)
    xm,ym=x.mean(),y.mean()
    u=x-xm; v=y-ym
    Suu=(u*u).sum(); Svv=(v*v).sum(); Suv=(u*v).sum()
    Suuu=(u*u*u).sum(); Svvv=(v*v*v).sum()
    Suvv=(u*v*v).sum(); Svuu=(v*u*u).sum()
    A=np.array([[Suu,Suv],[Suv,Svv]])
    b=np.array([0.5*(Suuu+Suvv),0.5*(Svvv+Svuu)])
    uc,vc=np.linalg.solve(A,b)
    xc=uc+xm; yc=vc+ym
    r=np.sqrt(((x-xc)**2+(y-yc)**2).mean())
    return xc,yc,r

def detect_thermals(t,lat,lon,alt, min_dur_s=90, win_s=45, min_turn_deg=360, min_turnrate_deg_s=3.0, min_dir_cons=0.75):
    # features
    dt_s=np.diff(t,prepend=t[0]); dt_s[dt_s<=0]=np.median(dt_s[dt_s>0]) if np.any(dt_s>0) else 1.0
    # heading from successive points
    hd=[]
    for i in range(len(lat)):
        j=min(i+1,len(lat)-1)
        y=math.radians(lat[j]-lat[i])
        x=math.radians(lon[j]-lon[i])*math.cos(math.radians(0.5*(lat[j]+lat[i])))
        hd.append((math.degrees(math.atan2(x,y))%360))
    hd=unwrap_deg(np.array(hd))
    dpsi=np.gradient(hd,t,edge_order=1)  # deg/s
    climb=np.gradient(smooth(alt,9),t,edge_order=1)  # m/s
    # sliding window classify
    step=int(max(1, round(win_s/ (np.median(dt_s)+1e-9))))
    w=int(max(5, round(win_s/ (np.median(dt_s)+1e-9))))
    is_th=np.zeros(len(t),dtype=bool); dir_sign=np.zeros(len(t),dtype=int)
    for i in range(0,len(t)-w, max(1,w//3)):
        sl=slice(i,i+w)
        tr=dpsi[sl]; cl=climb[sl]
        acc_turn=float((tr*np.diff(t[sl],prepend=t[sl][0])).sum())
        mean_abs=float(np.mean(np.abs(tr)))
        dirc=float(abs(np.mean(np.sign(tr[np.abs(tr)>1e-6])))) if np.any(np.abs(tr)>1e-6) else 0.0
        if abs(acc_turn)>=min_turn_deg and mean_abs>=min_turnrate_deg_s and dirc>=min_dir_cons:
            is_th[sl]=True
            dir_sign[sl]=1 if acc_turn>0 else -1
    # segment contiguous
    thermals=[]
    i=0
    while i<len(t):
        if not is_th[i]: i+=1; continue
        j=i
        while j<len(t) and is_th[j]: j+=1
        if t[j-1]-t[i] >= min_dur_s:
            seg=slice(i,j)
            # local projection around segment mean
            lat0=float(lat[seg].mean()); lon0=float(lon[seg].mean())
            x,y=latlon_to_local_m(lat[seg],lon[seg],lat0,lon0)
            try:
                xc,yc,r=fit_circle_pratt(x,y)
                center_lat=lat0+math.degrees(yc/6371000.0)
                center_lon=lon0+math.degrees(xc/(6371000.0*math.cos(math.radians(lat0))))
            except:
                center_lat=lat0; center_lon=lon0; r=float(np.sqrt(((x-x.mean())**2+(y-y.mean())**2).mean()))
            net=float(alt[j-1]-alt[i]); avg=float(np.mean(climb[seg]))
            turns=float((dpsi[seg]*np.diff(t[seg],prepend=t[seg][0])).sum()/360.0)
            direction=int(np.sign(np.sum(dir_sign[seg]))) or 1
            thermals.append(Thermal(i,j-1,direction,center_lat,center_lon,float(r),avg,net,turns))
        i=j
    return thermals

def db_init(path="fl_weglide.sqlite"):
    con=sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL;")
    con.execute("""CREATE TABLE IF NOT EXISTS flights(
        flight_id INTEGER PRIMARY KEY, date TEXT, pilot TEXT, source TEXT,
        in_florida INTEGER, igc_url TEXT
    );""")
    con.execute("""CREATE TABLE IF NOT EXISTS thermals(
        flight_id INTEGER, idx INTEGER, start_t INTEGER, end_t INTEGER, direction INTEGER,
        center_lat REAL, center_lon REAL, radius_m REAL, avg_climb REAL, net_gain REAL, turns REAL,
        PRIMARY KEY(flight_id, idx)
    );""")
    return con

def weglide_client_api():
    cfg=weglide_client.Configuration(host=os.getenv("WEGLIDE_API_URL","https://api.weglide.org"))
    tok=os.getenv("WEGLIDE_API_KEY")
    if tok:
        cfg.api_key={"Authorization": tok}; cfg.api_key_prefix={"Authorization":"Bearer"}
    return weglide_client.ApiClient(cfg)

def extract_igc_url(flight_obj):
    # Try common patterns; adjust once you inspect the object structure.
    for k in ("igc_url","igcUrl","download_igc_url","downloadIgcUrl","igc","igcFile","igc_file","file"):
        if hasattr(flight_obj,k):
            v=getattr(flight_obj,k)
            if isinstance(v,str) and v.startswith("http"): return v
            if hasattr(v,"url") and isinstance(v.url,str): return v.url
    return None

def main(max_flights=200, since_days=30, db_path="fl_weglide.sqlite"):
    con=db_init(db_path)
    with weglide_client_api() as api:
        flight_api=weglide_client.FlightApi(api)
        # Pull recent flights then filter to "in Florida" by checking whether any fix is in FL bbox.
        flights=flight_api.get_flights_v1_flight_get(limit=max_flights)  # see client docs :contentReference[oaicite:2]{index=2}
        sess=requests.Session()
        for f in flights:
            fid=int(getattr(f,"id"))
            pilot=getattr(getattr(f,"user",None),"name",None) if hasattr(f,"user") else None
            date=str(getattr(f,"date",None))
            igc_url=extract_igc_url(f)
            if not igc_url:
                # If you find a better endpoint/field from WeGlide's API docs, set igc_url here.
                con.execute("INSERT OR IGNORE INTO flights VALUES (?,?,?,?,?,?)",(fid,date,pilot,"weglide",0,None))
                continue
            try:
                r=sess.get(igc_url,timeout=30)
                if r.status_code!=200: raise RuntimeError(f"IGC GET {r.status_code}")
                parsed=parse_igc_b_records(r.text)
                if not parsed: raise RuntimeError("IGC parse failed")
                t,lat,lon,alt=parsed
            except Exception as e:
                con.execute("INSERT OR IGNORE INTO flights VALUES (?,?,?,?,?,?)",(fid,date,pilot,"weglide",0,igc_url))
                continue
            in_fl=int(np.any([in_bbox(float(la),float(lo)) for la,lo in zip(lat,lon)]))
            con.execute("INSERT OR REPLACE INTO flights VALUES (?,?,?,?,?,?)",(fid,date,pilot,"weglide",in_fl,igc_url))
            if not in_fl: continue
            thermals=detect_thermals(t,lat,lon,alt)
            con.execute("DELETE FROM thermals WHERE flight_id=?",(fid,))
            for k,th in enumerate(thermals):
                con.execute("INSERT OR REPLACE INTO thermals VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                            (fid,k,int(t[th.start_i]),int(t[th.end_i]),th.direction,th.center_lat,th.center_lon,
                             th.radius_m,th.avg_climb,th.net_gain,th.turns))
            con.commit()
            time.sleep(0.2)  # be polite to the API; avoid abusive usage :contentReference[oaicite:3]{index=3}
    con.close()
    print(f"Done. DB: {db_path}")

if __name__=="__main__":
    main()
