    # WeGlide Florida Flights: Download, Store, Detect Thermals (Plan)

## 1) Goal
Build a reproducible pipeline that:
1. Selects a set of WeGlide flights that occur in Florida (or intersect Florida airspace).
2. Downloads each flight’s IGC log.
3. Normalizes the logs into a local database for analysis.
4. Detects thermalling (circling) segments and estimates each thermal’s **center** and **radius**.
5. Prepares outputs for visualization and further research.

---

## 2) Scope and assumptions
- Primary data: **IGC flight logs** associated with WeGlide flights.
- Geographic filter: **Florida bounding box** (coarse filter), later upgrade to polygon boundaries or airport/region tags.
- Storage: **SQLite** (easy local setup); keep design compatible with Postgres later.
- Thermal identification: initial **rule-based detector** (turn-rate + direction consistency + accumulated turn + duration), followed by optional probabilistic/ML approach.

---

## 3) Data acquisition plan

### 3.1 Flight selection
**Intention**
- Pull a batch of flights from WeGlide (e.g., recent N flights or date-range query if supported).
- Decide whether a flight is “Florida” by testing whether any fixes (lat/lon points) fall within a Florida bounding box.

**Selection criteria (initial)**
- Recent flights (e.g., last 30 days) or a fixed sample size (e.g., 200–2000).
- “Florida” if **any** point in the track is inside:
  - `lat ∈ [24.3, 31.2]`, `lon ∈ [-87.7, -79.7]`

**Later refinements**
- Require takeoff or landing inside Florida.
- Use a Florida polygon boundary (more accurate than a bounding box).
- Filter by glider type, launch type, or contest class if relevant.

### 3.2 Downloading IGC
**Intention**
- For each selected flight, retrieve the associated IGC file via WeGlide API-provided download URL.
- Store raw IGC text (optional) or store parsed fixes immediately.

**Operational considerations**
- Respect API rate limits: throttle requests and use retries with backoff.
- Keep a “download status” per flight (success, missing URL, forbidden, parse error).

---

## 4) Database design (SQLite)

### 4.1 Tables (minimum viable)
**flights**
- `flight_id` (PK)
- `date` (ISO string)
- `pilot` (text)
- `source` (text, e.g., 'weglide')
- `in_florida` (0/1)
- `igc_url` (text)
- Optional: `downloaded_at`, `download_status`, `error_message`

**thermals**
- `flight_id` (FK)
- `idx` (thermal index within flight)
- `start_t` (sec from first fix)
- `end_t` (sec from first fix)
- `direction` (+1 right, -1 left)
- `center_lat`, `center_lon` (degrees)
- `radius_m` (meters)
- `avg_climb` (m/s)
- `net_gain` (meters)
- `turns` (number of full turns)
- Composite PK: (`flight_id`, `idx`)

### 4.2 Tables (recommended next)
**fixes**
- `flight_id`
- `t` (sec from first fix)
- `lat`, `lon` (degrees)
- `alt_m` (meters)
- Optional: groundspeed, heading, climb_rate, turn_rate (precomputed for fast viz)

**thermal_points** (optional for richer viz)
- `flight_id`, `idx`
- `t`, `lat`, `lon`, `alt_m`
- Allows highlighting the detected thermal arc precisely without reprocessing.

---

## 5) Thermal detection algorithm (initial implementation)

### 5.1 Feature extraction
From fixes (time, lat, lon, altitude):
- Heading/track angle `ψ(t)` from successive GPS positions
- Turn rate `dψ/dt` (deg/s), with heading unwrapping to avoid 359→0 discontinuity
- Climb rate `dh/dt` (m/s), computed from smoothed altitude
- Optional: curvature and radius proxies via `R ≈ v / |dψ/dt|` (requires groundspeed)

### 5.2 Segment classification rules
Classify windows as “thermal” if:
- Duration threshold (e.g., 60–90 s)
- Accumulated turn ≥ 360° (or 540° for higher precision)
- Mean absolute turn rate ≥ 3–6 deg/s
- Turn direction consistency ≥ 0.75 (mostly same sign)
- Optional: mean climb ≥ 0.2–0.5 m/s for “lift thermals” vs “circling in sink”

Merge adjacent windows into contiguous thermalling segments.

### 5.3 Thermal center and radius
For each thermalling segment:
- Convert lat/lon to local meters (ENU-style approximation around segment mean)
- Fit a circle to the ground track (Pratt/Kåsa fit):
  - Outputs circle center `(x_c, y_c)` and radius `R`
- Convert center back to lat/lon
- Optionally compute residual errors to reject poor fits (ridge turns, holding patterns)

**Outputs**
- Center lat/lon, radius (m), direction, turns, avg climb, net gain, time bounds.

---

## 6) Deliverables (Phase 1)
- `download_and_detect.py` (or similarly named script) that:
  - Queries flights
  - Downloads IGC
  - Parses fixes
  - Filters Florida flights
  - Writes DB
  - Detects thermals and writes results
- `fl_weglide.sqlite` database populated with flights and thermals
- `plan.md` (this document)

---

## 7) Next steps after Phase 1

### 7.1 Verify the pipeline works end-to-end
**Testing checklist**
1. Confirm API authentication works (public flights vs user flights).
2. Confirm IGC download URLs are correctly extracted from the API response.
3. Validate IGC parser:
   - Handles time wrap at midnight
   - Handles missing GPS altitude gracefully (fallback to pressure altitude if needed)
4. Validate Florida filtering:
   - Spot-check a few flights on a map
5. Validate thermal detection:
   - Compare detected segments with a couple of flights visually on WeGlide
   - Check that radius and center are plausible
6. Performance:
   - Run on ~200 flights
   - Ensure DB writes are correct and no duplicates/inconsistent keys

**Acceptance criteria (Phase 1)**
- At least one Florida flight downloads and parses successfully
- At least one thermal is detected with center/radius stored in DB
- No crashes across a batch run; errors are logged and pipeline continues

### 7.2 Build a visualization tool (HTML + Three.js)
**Goal**
Create a local, interactive viewer similar to WeGlide’s presentation:
- **Top-down view** (map-like plane) showing the flight path and thermal circles/segments
- **Side view** (altitude vs time or altitude vs distance)
- Highlight detected thermals and show metadata (center, radius, avg climb, turns)

**Proposed architecture**
- Export flight + thermals from SQLite to JSON:
  - `flight.json`: list of fixes `{t, lat, lon, alt_m}`
  - `thermals.json`: list of thermals `{start_t, end_t, center_lat, center_lon, radius_m, ...}`
- Static web app:
  - `index.html`
  - `viewer.js` (Three.js rendering)
  - Optionally `server.py` to serve files locally (simple HTTP server)

**Views**
1. **Top-down track**
   - Render polyline of ground track in local meters
   - Render thermal segments in a distinct style (thicker, different color)
   - Render a circle at detected thermal center with detected radius
   - Tooltip/panel for selected thermal

2. **Side profile**
   - Plot altitude vs time (simple canvas or SVG, or Three.js line)
   - Overlay thermal intervals (highlight band where `t ∈ [start_t, end_t]`)
   - Click in side view to sync selection in top view and vice versa

**User interactions**
- Hover/click to select thermal
- Scrubber to animate the glider position over time
- Toggle layers: full track, thermal segments, centers/radii

**Coordinate handling**
- Convert lat/lon to local meters for rendering (choose origin at first fix or segment mean)
- Optionally include a lightweight basemap later (but start without it)

---

## 8) Future enhancements (beyond the initial viewer)
- Cluster thermals across many flights to find “hot spots” (spatial clustering)
- Model thermal drift by fitting a moving center over time
- Replace rule-based detector with HMM/CRF classifier for robustness
- Add ridge-soaring and holding-pattern discrimination (circle-fit residual + climb signature)
- Add export formats: GeoJSON for thermals, GPX, CSV summaries

---

## 9) Risks and mitigations
- **API access limitations**: ensure polite throttling, caching, and retry logic.
- **Inconsistent IGC availability**: store download failures with reasons; proceed with remaining flights.
- **Noisy GPS / varying sample rates**: resample/smooth; use duration thresholds.
- **False positives**: add fit residual checks and optional climb constraints.
