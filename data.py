"""
WeGlide Florida Flights: Download, Store, and Detect Thermals

This module provides a complete pipeline for:
1. Fetching flights from WeGlide API
2. Downloading and parsing IGC files
3. Filtering flights that occur in Florida
4. Detecting thermalling segments with center/radius estimation
5. Storing results in SQLite for analysis
6. Exporting data to JSON for visualization
"""

import argparse
import json
import math
import os
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import requests

# Florida bounding box (coarse filter)
FL_BBOX = dict(lat_min=24.3, lat_max=31.2, lon_min=-87.7, lon_max=-79.7)

# --- Utility functions ---

def in_bbox(lat: float, lon: float, b: dict = FL_BBOX) -> bool:
    """Check if a coordinate is within the bounding box."""
    return b["lat_min"] <= lat <= b["lat_max"] and b["lon_min"] <= lon <= b["lon_max"]


def unwrap_deg(a: np.ndarray) -> np.ndarray:
    """Unwrap angles to avoid 359->0 discontinuity."""
    a = np.asarray(a, float)
    out = a.copy()
    for i in range(1, len(out)):
        d = out[i] - out[i - 1]
        if d > 180:
            out[i:] -= 360
        elif d < -180:
            out[i:] += 360
    return out


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in meters between two points."""
    R = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1, math.sqrt(a)))


def latlon_to_local_m(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> tuple:
    """Convert lat/lon to local meters using tangent plane approximation."""
    R = 6371000.0
    x = np.radians(lon - lon0) * R * np.cos(np.radians(lat0))
    y = np.radians(lat - lat0) * R
    return x, y


def local_m_to_latlon(x: float, y: float, lat0: float, lon0: float) -> tuple:
    """Convert local meters back to lat/lon."""
    R = 6371000.0
    lat = lat0 + math.degrees(y / R)
    lon = lon0 + math.degrees(x / (R * math.cos(math.radians(lat0))))
    return lat, lon


def smooth(x: np.ndarray, w: int = 9) -> np.ndarray:
    """Apply moving average smoothing."""
    if w < 3 or w % 2 == 0:
        return x
    k = np.ones(w) / w
    return np.convolve(x, k, mode="same")


# --- IGC Parsing ---

def parse_igc_b_records(igc_text: str) -> Optional[tuple]:
    """
    Parse IGC B-records and extract time, lat, lon, altitude.

    Returns:
        Tuple of (t_s, lat_deg, lon_deg, alt_m) arrays, or None if parsing fails.
    """
    t, lat, lon, alt = [], [], [], []

    def conv_lat(s: str) -> float:
        dd = int(s[0:2])
        mm = int(s[2:4])
        mmm = int(s[4:7])
        hemi = s[7]
        v = dd + (mm + mmm / 1000) / 60.0
        return -v if hemi == "S" else v

    def conv_lon(s: str) -> float:
        ddd = int(s[0:3])
        mm = int(s[3:5])
        mmm = int(s[5:8])
        hemi = s[8]
        v = ddd + (mm + mmm / 1000) / 60.0
        return -v if hemi == "W" else v

    for line in igc_text.splitlines():
        if not line.startswith("B") or len(line) < 35:
            continue
        try:
            hhmmss = line[1:7]
            la = line[7:15]
            lo = line[15:24]
            latv = conv_lat(la)
            lonv = conv_lon(lo)
            h = int(hhmmss[0:2])
            m = int(hhmmss[2:4])
            s = int(hhmmss[4:6])
            palt = int(line[25:30])
            galt = int(line[30:35])
        except (ValueError, IndexError):
            continue

        t.append(h * 3600 + m * 60 + s)
        lat.append(latv)
        lon.append(lonv)
        alt.append(galt if galt != -9999 else palt)

    if len(t) < 10:
        return None

    t = np.array(t, int)
    lat = np.array(lat, float)
    lon = np.array(lon, float)
    alt = np.array(alt, float)

    # Handle midnight wrap
    t0 = t[0]
    t = t - t0
    t[t < 0] += 24 * 3600

    return t, lat, lon, alt


# --- Thermal Detection ---

@dataclass
class Thermal:
    """Detected thermal segment with circle fit parameters."""
    start_i: int
    end_i: int
    direction: int  # +1 right, -1 left
    center_lat: float
    center_lon: float
    radius_m: float
    avg_climb: float  # m/s
    net_gain: float  # meters
    turns: float


def fit_circle_pratt(x: np.ndarray, y: np.ndarray) -> tuple:
    """
    Fit a circle to 2D points using Pratt's algebraic method.

    Returns:
        Tuple of (center_x, center_y, radius)
    """
    x = np.asarray(x)
    y = np.asarray(y)
    xm, ym = x.mean(), y.mean()
    u = x - xm
    v = y - ym
    Suu = (u * u).sum()
    Svv = (v * v).sum()
    Suv = (u * v).sum()
    Suuu = (u * u * u).sum()
    Svvv = (v * v * v).sum()
    Suvv = (u * v * v).sum()
    Svuu = (v * u * u).sum()
    A = np.array([[Suu, Suv], [Suv, Svv]])
    b = np.array([0.5 * (Suuu + Suvv), 0.5 * (Svvv + Svuu)])
    uc, vc = np.linalg.solve(A, b)
    xc = uc + xm
    yc = vc + ym
    # Use max distance to ensure circle covers all points, plus 10% margin
    distances = np.sqrt((x - xc) ** 2 + (y - yc) ** 2)
    r = distances.max() * 1.1
    return xc, yc, r


def detect_thermals(
    t: np.ndarray,
    lat: np.ndarray,
    lon: np.ndarray,
    alt: np.ndarray,
    min_dur_s: int = 90,
    win_s: int = 45,
    min_turn_deg: float = 360,
    min_turnrate_deg_s: float = 3.0,
    min_dir_cons: float = 0.75,
    min_climb_mps: float = 0.2,
) -> list:
    """
    Detect thermalling segments in a flight track.

    Args:
        t: Time array in seconds
        lat: Latitude array in degrees
        lon: Longitude array in degrees
        alt: Altitude array in meters
        min_dur_s: Minimum thermal duration in seconds
        win_s: Sliding window size in seconds
        min_turn_deg: Minimum accumulated turn in degrees
        min_turnrate_deg_s: Minimum mean turn rate in deg/s
        min_dir_cons: Minimum direction consistency (0-1)
        min_climb_mps: Minimum mean climb rate within window (m/s)

    Returns:
        List of Thermal objects
    """
    dt_s = np.diff(t, prepend=t[0])
    dt_s[dt_s <= 0] = np.median(dt_s[dt_s > 0]) if np.any(dt_s > 0) else 1.0

    # Compute heading from successive points
    hd = []
    for i in range(len(lat)):
        j = min(i + 1, len(lat) - 1)
        y = math.radians(lat[j] - lat[i])
        x = math.radians(lon[j] - lon[i]) * math.cos(math.radians(0.5 * (lat[j] + lat[i])))
        hd.append(math.degrees(math.atan2(x, y)) % 360)
    hd = unwrap_deg(np.array(hd))

    dpsi = np.gradient(hd, t, edge_order=1)  # deg/s
    climb = np.gradient(smooth(alt, 9), t, edge_order=1)  # m/s

    # Sliding window classification
    w = int(max(5, round(win_s / (np.median(dt_s) + 1e-9))))
    is_th = np.zeros(len(t), dtype=bool)
    dir_sign = np.zeros(len(t), dtype=int)

    for i in range(0, len(t) - w, max(1, w // 3)):
        sl = slice(i, i + w)
        tr = dpsi[sl]
        dt_slice = np.diff(t[sl], prepend=t[sl][0])
        acc_turn = float((tr * dt_slice).sum())
        mean_abs = float(np.mean(np.abs(tr)))
        mask = np.abs(tr) > 1e-6
        dirc = float(abs(np.mean(np.sign(tr[mask])))) if np.any(mask) else 0.0

        mean_climb = float(np.mean(climb[sl]))
        if (
            abs(acc_turn) >= min_turn_deg
            and mean_abs >= min_turnrate_deg_s
            and dirc >= min_dir_cons
            and mean_climb >= min_climb_mps
        ):
            is_th[sl] = True
            dir_sign[sl] = 1 if acc_turn > 0 else -1

    # Segment contiguous thermal regions
    thermals = []
    i = 0
    while i < len(t):
        if not is_th[i]:
            i += 1
            continue
        j = i
        while j < len(t) and is_th[j]:
            j += 1
        if t[j - 1] - t[i] >= min_dur_s:
            seg = slice(i, j)
            lat0 = float(lat[seg].mean())
            lon0 = float(lon[seg].mean())
            x, y = latlon_to_local_m(lat[seg], lon[seg], lat0, lon0)
            try:
                xc, yc, r = fit_circle_pratt(x, y)
                center_lat, center_lon = local_m_to_latlon(xc, yc, lat0, lon0)
            except Exception:
                center_lat, center_lon = lat0, lon0
                # Use max distance for fallback, plus 10% margin
                distances = np.sqrt((x - x.mean()) ** 2 + (y - y.mean()) ** 2)
                r = float(distances.max() * 1.1)

            net = float(alt[j - 1] - alt[i])
            avg = float(np.mean(climb[seg]))
            dt_seg = np.diff(t[seg], prepend=t[seg][0])
            turns = float((dpsi[seg] * dt_seg).sum() / 360.0)
            direction = int(np.sign(np.sum(dir_sign[seg]))) or 1

            thermals.append(
                Thermal(i, j - 1, direction, center_lat, center_lon, float(r), avg, net, turns)
            )
        i = j

    return thermals


# --- Database Operations ---

def db_init(path: str = "fl_weglide.sqlite") -> sqlite3.Connection:
    """Initialize SQLite database with required tables."""
    con = sqlite3.connect(path)
    con.execute("PRAGMA journal_mode=WAL;")

    # Flights table with download status tracking
    con.execute("""
        CREATE TABLE IF NOT EXISTS flights(
            flight_id INTEGER PRIMARY KEY,
            date TEXT,
            pilot TEXT,
            source TEXT,
            in_florida INTEGER,
            igc_url TEXT,
            downloaded_at TEXT,
            download_status TEXT,
            error_message TEXT
        );
    """)

    # Fixes table for storing all GPS points
    con.execute("""
        CREATE TABLE IF NOT EXISTS fixes(
            flight_id INTEGER,
            t INTEGER,
            lat REAL,
            lon REAL,
            alt_m REAL,
            climb_rate REAL,
            turn_rate REAL,
            PRIMARY KEY(flight_id, t)
        );
    """)

    # Thermals table
    con.execute("""
        CREATE TABLE IF NOT EXISTS thermals(
            flight_id INTEGER,
            idx INTEGER,
            start_t INTEGER,
            end_t INTEGER,
            direction INTEGER,
            center_lat REAL,
            center_lon REAL,
            radius_m REAL,
            avg_climb REAL,
            net_gain REAL,
            turns REAL,
            PRIMARY KEY(flight_id, idx)
        );
    """)

    # Thermal points table for precise visualization
    con.execute("""
        CREATE TABLE IF NOT EXISTS thermal_points(
            flight_id INTEGER,
            thermal_idx INTEGER,
            t INTEGER,
            lat REAL,
            lon REAL,
            alt_m REAL,
            PRIMARY KEY(flight_id, thermal_idx, t)
        );
    """)

    con.commit()
    return con


def store_fixes(con: sqlite3.Connection, flight_id: int, t: np.ndarray, lat: np.ndarray,
                lon: np.ndarray, alt: np.ndarray, climb: np.ndarray, turn_rate: np.ndarray):
    """Store flight fixes in the database."""
    con.execute("DELETE FROM fixes WHERE flight_id=?", (flight_id,))
    for i in range(len(t)):
        con.execute(
            "INSERT INTO fixes VALUES (?,?,?,?,?,?,?)",
            (flight_id, int(t[i]), float(lat[i]), float(lon[i]), float(alt[i]),
             float(climb[i]) if i < len(climb) else None,
             float(turn_rate[i]) if i < len(turn_rate) else None)
        )


def store_thermal_points(con: sqlite3.Connection, flight_id: int, thermal_idx: int,
                         t: np.ndarray, lat: np.ndarray, lon: np.ndarray, alt: np.ndarray,
                         start_i: int, end_i: int):
    """Store thermal segment points for visualization."""
    con.execute("DELETE FROM thermal_points WHERE flight_id=? AND thermal_idx=?",
                (flight_id, thermal_idx))
    for i in range(start_i, end_i + 1):
        con.execute(
            "INSERT INTO thermal_points VALUES (?,?,?,?,?,?)",
            (flight_id, thermal_idx, int(t[i]), float(lat[i]), float(lon[i]), float(alt[i]))
        )


# --- WeGlide API ---

WEGLIDE_API_URL = os.getenv("WEGLIDE_API_URL", "https://api.weglide.org")

# Headers to avoid bot protection
WEGLIDE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://weglide.org",
    "Referer": "https://weglide.org/",
}


# Florida airports of interest
FLORIDA_AIRPORTS = {
    "seminole": 178587,  # Seminole Lake Gliderport
    "zephyrhills": 183052,  # Zephyrhills
}


def search_airport(session: requests.Session, name: str) -> Optional[dict]:
    """Search for an airport by name."""
    url = f"{WEGLIDE_API_URL}/v1/search"
    resp = session.post(
        url,
        json={"search_items": [{"key": "name", "value": name}], "documents": ["airport"]},
        headers=WEGLIDE_HEADERS,
        timeout=30
    )
    if resp.status_code == 200:
        results = resp.json()
        if results:
            return results[0]
    return None


def fetch_flights_by_airport(session: requests.Session, airport_id: int, limit: int = 500) -> list:
    """
    Fetch flights from a specific airport via the ranking endpoint.

    The ranking endpoint returns users ranked by their best flights from the airport.
    We extract all flight IDs and return basic flight info.

    Args:
        session: requests Session
        airport_id: WeGlide airport ID
        limit: Maximum number of users to query (each has up to 5 flights)

    Returns:
        List of flight dicts with id, scoring_date, and points
    """
    url = f"{WEGLIDE_API_URL}/v1/ranking"
    resp = session.post(
        url,
        json={"airport": str(airport_id), "limit": limit},
        headers=WEGLIDE_HEADERS,
        timeout=60
    )
    resp.raise_for_status()

    data = resp.json()
    flights = []
    seen_ids = set()

    for entry in data:
        user = entry.get("user", {})
        for f in entry.get("flight", []):
            fid = f.get("id")
            if fid and fid not in seen_ids:
                seen_ids.add(fid)
                flights.append({
                    "id": fid,
                    "scoring_date": f.get("scoring_date"),
                    "points": f.get("points"),
                    "user": {"name": user.get("name")},
                    "takeoff_airport": {"id": airport_id}
                })

    return flights


def fetch_flights_from_weglide(session: requests.Session, limit: int = 200) -> list:
    """Fetch flight list from WeGlide API using direct HTTP with pagination."""
    url = f"{WEGLIDE_API_URL}/v1/flight"
    all_flights = []
    page_size = min(100, limit)  # API max is 100
    skip = 0

    while len(all_flights) < limit:
        remaining = limit - len(all_flights)
        current_limit = min(page_size, remaining)

        params = {"limit": current_limit, "skip": skip}
        resp = session.get(url, params=params, headers=WEGLIDE_HEADERS, timeout=30)
        resp.raise_for_status()

        flights = resp.json()
        if not isinstance(flights, list) or len(flights) == 0:
            break

        all_flights.extend(flights)
        skip += len(flights)

        if len(flights) < current_limit:
            break  # No more results

    return all_flights


def fetch_flightdata(session: requests.Session, flight_id: int) -> Optional[tuple]:
    """
    Fetch flight track data from WeGlide flightdata endpoint.

    Returns:
        Tuple of (t, lat, lon, alt) numpy arrays, or None if failed.
    """
    url = f"{WEGLIDE_API_URL}/v1/flightdata/{flight_id}"
    resp = session.get(url, headers=WEGLIDE_HEADERS, timeout=30)

    if resp.status_code != 200:
        return None

    data = resp.json()
    times = data.get("time", [])
    alts = data.get("alt", [])
    geom = data.get("geom", {})
    coords = geom.get("coordinates", [])

    if not times or not alts or not coords:
        return None

    # Times and alts may be downsampled (e.g., 3000 points)
    # Coordinates are full resolution
    # We'll use the downsampled time/alt and interpolate coordinates to match
    n_time = len(times)
    n_coords = len(coords)

    if n_coords == 0:
        return None

    # Convert times from Unix timestamp to seconds from start
    t = np.array(times, dtype=int)
    t = t - t[0]

    alt = np.array(alts, dtype=float)

    # Sample coordinates to match time array length
    if n_coords != n_time:
        indices = np.linspace(0, n_coords - 1, n_time, dtype=int)
        coords = [coords[i] for i in indices]

    # Coordinates are [lon, lat]
    lon = np.array([c[0] for c in coords], dtype=float)
    lat = np.array([c[1] for c in coords], dtype=float)

    if len(t) < 10:
        return None

    return t, lat, lon, alt


def fetch_flight_detail(session: requests.Session, flight_id: int) -> Optional[dict]:
    """Fetch flight detail including task waypoints."""
    url = f"{WEGLIDE_API_URL}/v1/flightdetail/{flight_id}"
    resp = session.get(url, headers=WEGLIDE_HEADERS, timeout=30)

    if resp.status_code != 200:
        return None

    return resp.json()


def process_single_flight(flight_info: dict, check_florida: bool = True) -> Optional[dict]:
    """
    Fetch and process a single flight. Thread-safe.

    Args:
        flight_info: Dict with flight metadata (id, scoring_date, user, etc.)
        check_florida: Whether to check if flight is in Florida bounding box

    Returns:
        Dict with processed flight data, or None if failed/not in Florida
    """
    fid = int(flight_info.get("id", 0))
    user = flight_info.get("user", {})
    pilot = user.get("name") if isinstance(user, dict) else None
    date = str(flight_info.get("scoring_date") or flight_info.get("date", ""))

    # Each thread gets its own session for thread safety
    sess = requests.Session()

    try:
        parsed = fetch_flightdata(sess, fid)
        if not parsed:
            return {"fid": fid, "date": date, "pilot": pilot, "error": "Failed to fetch flight data"}

        t, lat, lon, alt = parsed

        # Check Florida bounding box
        if check_florida:
            in_fl = any(in_bbox(float(la), float(lo)) for la, lo in zip(lat, lon))
            if not in_fl:
                return {"fid": fid, "date": date, "pilot": pilot, "in_florida": False}

        # Compute derived values
        dt_s = np.diff(t, prepend=t[0])
        dt_s[dt_s <= 0] = np.median(dt_s[dt_s > 0]) if np.any(dt_s > 0) else 1.0

        # Heading calculation
        hd = []
        for i in range(len(lat)):
            j = min(i + 1, len(lat) - 1)
            y = math.radians(lat[j] - lat[i])
            x = math.radians(lon[j] - lon[i]) * math.cos(math.radians(0.5 * (lat[j] + lat[i])))
            hd.append(math.degrees(math.atan2(x, y)) % 360)
        hd = unwrap_deg(np.array(hd))

        climb = np.gradient(smooth(alt, 9), t, edge_order=1)
        turn_rate = np.gradient(hd, t, edge_order=1)

        # Detect thermals
        thermals = detect_thermals(t, lat, lon, alt)

        return {
            "fid": fid,
            "date": date,
            "pilot": pilot,
            "in_florida": True,
            "t": t,
            "lat": lat,
            "lon": lon,
            "alt": alt,
            "climb": climb,
            "turn_rate": turn_rate,
            "thermals": thermals,
        }

    except Exception as e:
        return {"fid": fid, "date": date, "pilot": pilot, "error": str(e)}


# --- JSON Export for Visualization ---

def export_flight_json(con: sqlite3.Connection, flight_id: int, output_dir: str = "viz_data"):
    """Export flight data and thermals to JSON for visualization."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Get flight info
    cur = con.execute("SELECT * FROM flights WHERE flight_id=?", (flight_id,))
    row = cur.fetchone()
    if not row:
        print(f"Flight {flight_id} not found")
        return

    flight_info = {
        "flight_id": row[0],
        "date": row[1],
        "pilot": row[2],
        "source": row[3],
        "in_florida": bool(row[4]),
    }

    # Get fixes
    cur = con.execute(
        "SELECT t, lat, lon, alt_m, climb_rate, turn_rate FROM fixes WHERE flight_id=? ORDER BY t",
        (flight_id,)
    )
    fixes = [{"t": r[0], "lat": r[1], "lon": r[2], "alt_m": r[3],
              "climb_rate": r[4], "turn_rate": r[5]} for r in cur.fetchall()]

    # Get thermals
    cur = con.execute(
        """SELECT idx, start_t, end_t, direction, center_lat, center_lon,
                  radius_m, avg_climb, net_gain, turns
           FROM thermals WHERE flight_id=? ORDER BY idx""",
        (flight_id,)
    )
    thermals = []
    for r in cur.fetchall():
        thermals.append({
            "idx": r[0], "start_t": r[1], "end_t": r[2], "direction": r[3],
            "center_lat": r[4], "center_lon": r[5], "radius_m": r[6],
            "avg_climb": r[7], "net_gain": r[8], "turns": r[9]
        })

    # Fetch scored contest geometry from WeGlide API
    # This is the actual optimized route shown on WeGlide, not declared waypoints
    scored_route = []
    contest_info = {}
    try:
        sess = requests.Session()
        detail = fetch_flight_detail(sess, flight_id)
        if detail and detail.get("contest"):
            contests = detail["contest"]
            # Find the best contest - use highest scoring valid contest
            # This matches what WeGlide displays as the primary route
            best_contest = None
            best_points = -1
            for c in contests:
                if c.get("valid") and c.get("points", 0) > best_points:
                    best_points = c.get("points", 0)
                    best_contest = c

            if best_contest:
                contest_info = {
                    "name": best_contest.get("name"),
                    "distance": best_contest.get("distance"),
                    "speed": best_contest.get("speed"),
                    "points": best_contest.get("points"),
                }
                score = best_contest.get("score", {})
                geom = score.get("geom", {})
                features = geom.get("features", [])

                # Extract turnpoints from the LineString segments
                turnpoints = []
                for feat in features:
                    line_geom = feat.get("geometry", {})
                    if line_geom.get("type") == "LineString":
                        coords = line_geom.get("coordinates", [])
                        if coords:
                            # Add start point of each segment
                            start = coords[0]
                            turnpoints.append({"lon": start[0], "lat": start[1]})
                            # Add end point of last segment
                            if feat == features[-1] and len(coords) > 1:
                                end = coords[-1]
                                turnpoints.append({"lon": end[0], "lat": end[1]})

                # Remove duplicates while preserving order
                seen = set()
                for tp in turnpoints:
                    key = (round(tp["lon"], 5), round(tp["lat"], 5))
                    if key not in seen:
                        seen.add(key)
                        scored_route.append(tp)

    except Exception:
        pass  # Contest data is optional

    # Write combined JSON
    data = {
        "flight": flight_info,
        "fixes": fixes,
        "thermals": thermals,
        "task": scored_route,
        "contest": contest_info if contest_info else None
    }
    json_path = output_path / f"flight_{flight_id}.json"
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"Exported: {json_path}")


def _fetch_contest_data(flight_id: int) -> dict:
    """Fetch contest data for a single flight. Thread-safe."""
    try:
        sess = requests.Session()
        detail = fetch_flight_detail(sess, flight_id)
        if detail and detail.get("contest"):
            contests = detail["contest"]
            best_contest = None
            best_points = -1
            for c in contests:
                if c.get("valid") and c.get("points", 0) > best_points:
                    best_points = c.get("points", 0)
                    best_contest = c

            if best_contest:
                scored_route = []
                contest_info = {
                    "name": best_contest.get("name"),
                    "distance": best_contest.get("distance"),
                    "speed": best_contest.get("speed"),
                    "points": best_contest.get("points"),
                }
                score = best_contest.get("score", {})
                geom = score.get("geom", {})
                features = geom.get("features", [])

                turnpoints = []
                for feat in features:
                    line_geom = feat.get("geometry", {})
                    if line_geom.get("type") == "LineString":
                        coords = line_geom.get("coordinates", [])
                        if coords:
                            start = coords[0]
                            turnpoints.append({"lon": start[0], "lat": start[1]})
                            if feat == features[-1] and len(coords) > 1:
                                end = coords[-1]
                                turnpoints.append({"lon": end[0], "lat": end[1]})

                seen = set()
                for tp in turnpoints:
                    key = (round(tp["lon"], 5), round(tp["lat"], 5))
                    if key not in seen:
                        seen.add(key)
                        scored_route.append(tp)

                return {"flight_id": flight_id, "contest": contest_info, "route": scored_route}
    except Exception:
        pass
    return {"flight_id": flight_id, "contest": None, "route": []}


def export_all_florida_flights(con: sqlite3.Connection, output_dir: str = "viz_data"):
    """Export all Florida flights to JSON with parallel contest data fetching."""
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    # Get all Florida flight IDs
    cur = con.execute("SELECT flight_id FROM flights WHERE in_florida=1")
    flight_ids = [row[0] for row in cur.fetchall()]

    if not flight_ids:
        print("No Florida flights to export")
        return

    print(f"Exporting {len(flight_ids)} flights with parallel contest fetching...")
    start_time = time.time()

    # Pre-fetch all flight data from database (fast)
    flight_data = {}
    for fid in flight_ids:
        cur = con.execute("SELECT * FROM flights WHERE flight_id=?", (fid,))
        row = cur.fetchone()
        if not row:
            continue

        flight_info = {
            "flight_id": row[0],
            "date": row[1],
            "pilot": row[2],
            "source": row[3],
            "in_florida": bool(row[4]),
        }

        cur = con.execute(
            "SELECT t, lat, lon, alt_m, climb_rate, turn_rate FROM fixes WHERE flight_id=? ORDER BY t",
            (fid,)
        )
        fixes = [{"t": r[0], "lat": r[1], "lon": r[2], "alt_m": r[3],
                  "climb_rate": r[4], "turn_rate": r[5]} for r in cur.fetchall()]

        cur = con.execute(
            """SELECT idx, start_t, end_t, direction, center_lat, center_lon,
                      radius_m, avg_climb, net_gain, turns
               FROM thermals WHERE flight_id=? ORDER BY idx""",
            (fid,)
        )
        thermals = []
        for r in cur.fetchall():
            thermals.append({
                "idx": r[0], "start_t": r[1], "end_t": r[2], "direction": r[3],
                "center_lat": r[4], "center_lon": r[5], "radius_m": r[6],
                "avg_climb": r[7], "net_gain": r[8], "turns": r[9]
            })

        flight_data[fid] = {"flight": flight_info, "fixes": fixes, "thermals": thermals}

    # Fetch contest data in parallel (slow network I/O)
    max_workers = min(16, len(flight_ids))
    contest_data = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_fid = {executor.submit(_fetch_contest_data, fid): fid for fid in flight_ids}
        for future in as_completed(future_to_fid):
            result = future.result()
            fid = result["flight_id"]
            contest_data[fid] = result

    # Write all JSON files
    for fid in flight_ids:
        if fid not in flight_data:
            continue

        data = flight_data[fid]
        contest = contest_data.get(fid, {})
        data["task"] = contest.get("route", [])
        data["contest"] = contest.get("contest")

        json_path = output_path / f"flight_{fid}.json"
        with open(json_path, "w") as f:
            json.dump(data, f, indent=2)

    elapsed = time.time() - start_time
    print(f"Exported {len(flight_ids)} flights in {elapsed:.1f}s ({len(flight_ids)/elapsed:.1f} flights/sec)")


def export_thermal_summary(con: sqlite3.Connection, output_path: str = "viz_data/thermals_summary.json"):
    """Export summary of all thermals for aggregate visualization."""
    cur = con.execute("""
        SELECT t.flight_id, f.date, t.idx, t.center_lat, t.center_lon,
               t.radius_m, t.avg_climb, t.net_gain, t.turns, t.direction
        FROM thermals t
        JOIN flights f ON t.flight_id = f.flight_id
        WHERE f.in_florida = 1
        ORDER BY f.date, t.flight_id, t.idx
    """)

    thermals = []
    for r in cur.fetchall():
        thermals.append({
            "flight_id": r[0], "date": r[1], "idx": r[2],
            "center_lat": r[3], "center_lon": r[4], "radius_m": r[5],
            "avg_climb": r[6], "net_gain": r[7], "turns": r[8], "direction": r[9]
        })

    Path(output_path).parent.mkdir(exist_ok=True)
    with open(output_path, "w") as f:
        json.dump({"thermals": thermals, "count": len(thermals)}, f, indent=2)
    print(f"Exported thermal summary: {output_path} ({len(thermals)} thermals)")


# --- Main Pipeline ---

def download_and_process(max_flights: int = 200, since_days: int = 30,
                         db_path: str = "fl_weglide.sqlite", store_all_fixes: bool = True,
                         airports: Optional[list] = None):
    """
    Main pipeline: fetch flights, download IGC, detect thermals, store in DB.

    Args:
        max_flights: Maximum number of flights to fetch
        since_days: Look back this many days (for filtering)
        db_path: SQLite database path
        store_all_fixes: Whether to store all GPS fixes (increases DB size)
        airports: List of airport names/IDs to filter by (e.g., ["seminole", "zephyrhills"])
    """
    con = db_init(db_path)
    sess = requests.Session()

    flights = []

    # Fetch flights - either by airport or globally
    if airports:
        print(f"Fetching flights from airports: {', '.join(airports)}")
        for airport in airports:
            # Resolve airport name to ID
            if airport.lower() in FLORIDA_AIRPORTS:
                airport_id = FLORIDA_AIRPORTS[airport.lower()]
                airport_name = airport.lower().title()
            elif airport.isdigit():
                airport_id = int(airport)
                airport_name = f"ID {airport_id}"
            else:
                # Search for airport
                result = search_airport(sess, airport)
                if result:
                    airport_id = result["id"]
                    airport_name = result["name"]
                else:
                    print(f"  Warning: Airport '{airport}' not found, skipping")
                    continue

            print(f"  Fetching from {airport_name} (ID: {airport_id})...")
            try:
                airport_flights = fetch_flights_by_airport(sess, airport_id, limit=max_flights)
                print(f"    Found {len(airport_flights)} flights")
                flights.extend(airport_flights)
            except Exception as e:
                print(f"    Error: {e}")

        # Deduplicate by flight ID
        seen = set()
        unique_flights = []
        for f in flights:
            if f["id"] not in seen:
                seen.add(f["id"])
                unique_flights.append(f)
        flights = unique_flights
        print(f"Total unique flights: {len(flights)}")
    else:
        print(f"Fetching flights from WeGlide (global)...")
        try:
            flights = fetch_flights_from_weglide(sess, limit=max_flights)
        except requests.exceptions.HTTPError as e:
            print(f"Error fetching flights: {e}")
            print("Note: WeGlide API may require authentication or have geo-restrictions.")
            con.close()
            return
        print(f"Fetched {len(flights)} flights from WeGlide")

    if not flights:
        print("No flights fetched; nothing to process.")
        con.close()
        return

    # Determine number of workers (limit to avoid overwhelming the API)
    max_workers = min(8, len(flights))
    check_florida = not airports  # Skip Florida check if filtering by airport

    print(f"Processing {len(flights)} flights with {max_workers} parallel workers...")
    start_time = time.time()

    florida_count = 0
    thermal_count = 0
    processed = 0

    # Process flights in parallel
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_flight = {
            executor.submit(process_single_flight, f, check_florida): f
            for f in flights
        }

        # Process results as they complete
        for future in as_completed(future_to_flight):
            processed += 1
            result = future.result()

            if result is None:
                continue

            fid = result["fid"]
            date = result.get("date", "")
            pilot = result.get("pilot")
            flightdata_url = f"{WEGLIDE_API_URL}/v1/flightdata/{fid}"
            now = time.strftime("%Y-%m-%d %H:%M:%S")

            # Handle errors
            if "error" in result:
                con.execute(
                    """INSERT OR REPLACE INTO flights VALUES (?,?,?,?,?,?,?,?,?)""",
                    (fid, date, pilot, "weglide", 0, flightdata_url, now, "error", result["error"])
                )
                continue

            # Handle non-Florida flights
            if not result.get("in_florida", False):
                con.execute(
                    """INSERT OR REPLACE INTO flights VALUES (?,?,?,?,?,?,?,?,?)""",
                    (fid, date, pilot, "weglide", 0, flightdata_url, now, "success", None)
                )
                continue

            # Store Florida flight
            florida_count += 1
            print(f"  [{processed}/{len(flights)}] Flight {fid} ({date}, {pilot})")

            con.execute(
                """INSERT OR REPLACE INTO flights VALUES (?,?,?,?,?,?,?,?,?)""",
                (fid, date, pilot, "weglide", 1, flightdata_url, now, "success", None)
            )

            # Store fixes
            t = result["t"]
            lat = result["lat"]
            lon = result["lon"]
            alt = result["alt"]
            climb = result["climb"]
            turn_rate = result["turn_rate"]

            if store_all_fixes:
                store_fixes(con, fid, t, lat, lon, alt, climb, turn_rate)

            # Store thermals
            thermals = result["thermals"]
            con.execute("DELETE FROM thermals WHERE flight_id=?", (fid,))

            for k, th in enumerate(thermals):
                con.execute(
                    "INSERT OR REPLACE INTO thermals VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                    (fid, k, int(t[th.start_i]), int(t[th.end_i]), th.direction,
                     th.center_lat, th.center_lon, th.radius_m, th.avg_climb, th.net_gain, th.turns)
                )
                store_thermal_points(con, fid, k, t, lat, lon, alt, th.start_i, th.end_i)
                thermal_count += 1

            # Commit every 10 flights for efficiency
            if florida_count % 10 == 0:
                con.commit()

    # Final commit
    con.commit()
    con.close()

    elapsed = time.time() - start_time
    print(f"\nDone in {elapsed:.1f}s. DB: {db_path}")
    print(f"  Florida flights: {florida_count}")
    print(f"  Thermals detected: {thermal_count}")
    print(f"  Throughput: {len(flights)/elapsed:.1f} flights/sec")


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(description="WeGlide Florida Flight Analysis")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # Download command
    dl_parser = subparsers.add_parser("download", help="Download and process flights")
    dl_parser.add_argument("--max-flights", type=int, default=200, help="Max flights to fetch")
    dl_parser.add_argument("--db", default="fl_weglide.sqlite", help="Database path")
    dl_parser.add_argument("--no-fixes", action="store_true", help="Don't store all GPS fixes")
    dl_parser.add_argument("--airports", nargs="+", metavar="NAME",
                          help="Filter by airports (e.g., seminole zephyrhills)")

    # Export command
    exp_parser = subparsers.add_parser("export", help="Export data to JSON")
    exp_parser.add_argument("--db", default="fl_weglide.sqlite", help="Database path")
    exp_parser.add_argument("--flight-id", type=int, help="Export specific flight")
    exp_parser.add_argument("--all", action="store_true", help="Export all Florida flights")
    exp_parser.add_argument("--summary", action="store_true", help="Export thermal summary")
    exp_parser.add_argument("--output-dir", default="viz_data", help="Output directory")

    args = parser.parse_args()

    if args.command == "download":
        download_and_process(
            max_flights=args.max_flights,
            db_path=args.db,
            store_all_fixes=not args.no_fixes,
            airports=args.airports
        )
    elif args.command == "export":
        con = sqlite3.connect(args.db)
        if args.flight_id:
            export_flight_json(con, args.flight_id, args.output_dir)
        if args.all:
            export_all_florida_flights(con, args.output_dir)
        if args.summary:
            export_thermal_summary(con, f"{args.output_dir}/thermals_summary.json")
        con.close()
    else:
        # Default: run download
        download_and_process()


if __name__ == "__main__":
    main()
