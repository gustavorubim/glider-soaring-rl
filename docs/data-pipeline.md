# Data pipeline

`data.py` downloads soaring flights from the WeGlide API, detects thermalling segments,
fits thermal circles and stores everything in SQLite (`fl_weglide.sqlite`, git-ignored).
Imitation learning and the thermal-prediction pipeline both read this database; the RL
environment does not need it.

> WeGlide API notes: base URL `https://api.weglide.org`; contest/scored route data comes
> from `/v1/flightdetail/{id}`; track coordinates in `flightdata` are `[lon, lat]`.

## Download and process flights

```bash
# Download flights from Florida airports (recommended)
uv run python data.py download --airports seminole zephyrhills

# This fetches all flights from Seminole Lake and Zephyrhills airports
# Much more efficient than global download with Florida filtering
```

**Available airports:**
- `seminole` - Seminole Lake Gliderport (ID: 178587)
- `zephyrhills` - Zephyrhills (ID: 183052)

You can also search for any airport by name or use the WeGlide airport ID directly.

## Export data for visualization

```bash
# Export all Florida flights to JSON
uv run python data.py export --all

# Export a specific flight
uv run python data.py export --flight-id 12345

# Export thermal summary (all thermals across flights)
uv run python data.py export --summary
```

## View flights

```bash
# Start the local viewer server
uv run python viz/server.py

# Open http://localhost:8000 in your browser
# Load a flight JSON from viz_data/
```

## CLI Reference

### Download Command

```bash
uv run python data.py download [OPTIONS]

Options:
  --airports NAME [NAME ...]   Filter by airports (e.g., seminole zephyrhills)
  --max-flights INT            Maximum flights to fetch (default: 200)
  --db PATH                    SQLite database path (default: fl_weglide.sqlite)
  --no-fixes                   Don't store all GPS fixes (reduces DB size)
```

**Examples:**
```bash
# Download from specific airports (recommended for Florida)
uv run python data.py download --airports seminole zephyrhills

# Download from a single airport
uv run python data.py download --airports seminole

# Search for an airport by name
uv run python data.py download --airports "Seminole Lake"

# Use WeGlide airport ID directly
uv run python data.py download --airports 178587

# Global download with Florida bounding box filter (less efficient)
uv run python data.py download --max-flights 500
```

### Export Command

```bash
uv run python data.py export [OPTIONS]

Options:
  --db PATH           SQLite database path (default: fl_weglide.sqlite)
  --flight-id INT     Export a specific flight
  --all               Export all Florida flights
  --summary           Export thermal summary JSON
  --output-dir PATH   Output directory (default: viz_data)
```


## Database Schema

### flights
| Column | Type | Description |
|--------|------|-------------|
| flight_id | INTEGER | Primary key |
| date | TEXT | Flight date (ISO format) |
| pilot | TEXT | Pilot name |
| source | TEXT | Data source (e.g., 'weglide') |
| in_florida | INTEGER | 1 if flight is in Florida |
| igc_url | TEXT | URL to IGC file |
| downloaded_at | TEXT | Download timestamp |
| download_status | TEXT | success/error/no_url |
| error_message | TEXT | Error details if any |

### fixes
| Column | Type | Description |
|--------|------|-------------|
| flight_id | INTEGER | Foreign key to flights |
| t | INTEGER | Time in seconds from flight start |
| lat | REAL | Latitude in degrees |
| lon | REAL | Longitude in degrees |
| alt_m | REAL | Altitude in meters |
| climb_rate | REAL | Vertical speed (m/s) |
| turn_rate | REAL | Turn rate (deg/s) |

### thermals
| Column | Type | Description |
|--------|------|-------------|
| flight_id | INTEGER | Foreign key to flights |
| idx | INTEGER | Thermal index within flight |
| start_t | INTEGER | Start time (seconds) |
| end_t | INTEGER | End time (seconds) |
| direction | INTEGER | +1 right, -1 left |
| center_lat | REAL | Thermal center latitude |
| center_lon | REAL | Thermal center longitude |
| radius_m | REAL | Thermal radius in meters |
| avg_climb | REAL | Average climb rate (m/s) |
| net_gain | REAL | Net altitude gain (m) |
| turns | REAL | Number of complete turns |


## Thermal Detection Algorithm

The thermal detector uses a rule-based approach:

1. **Feature Extraction**: Compute heading, turn rate, and climb rate from GPS fixes
2. **Sliding Window Classification**: For each window, check:
   - Duration >= 90 seconds
   - Accumulated turn >= 360 degrees
   - Mean absolute turn rate >= 3 deg/s
   - Direction consistency >= 0.75 (mostly same turn direction)
3. **Segment Merging**: Merge adjacent classified windows
4. **Circle Fitting**: Fit a circle to the ground track using Pratt's method to estimate center and radius


## Thermal detection details

### Detection Pipeline

```mermaid
flowchart TB
    subgraph Input["Input Data"]
        GPS[GPS Fixes]
        ALT[Altitude]
        TIME[Timestamps]
    end

    subgraph Features["Feature Extraction"]
        HDG[Heading]
        TURN[Turn Rate]
        CLIMB[Climb Rate]
    end

    subgraph Detection["Sliding Window Classification"]
        WIN[90s Window]
        CHECK{Check Criteria}
    end

    subgraph Criteria["Detection Criteria"]
        C1["Turn ≥ 360°"]
        C2["Turn Rate ≥ 3°/s"]
        C3["Direction ≥ 75%"]
        C4["Climb ≥ 0.2 m/s"]
    end

    subgraph Output["Output"]
        MERGE[Merge Adjacent]
        FIT[Circle Fitting]
        THERMAL[Thermal Segments]
    end

    GPS --> HDG --> TURN
    ALT --> CLIMB
    TIME --> WIN

    WIN --> CHECK
    CHECK --> C1 & C2 & C3 & C4
    C1 & C2 & C3 & C4 --> MERGE --> FIT --> THERMAL
```

### Circle Fitting (Pratt's Method)

```mermaid
graph LR
    POINTS["Thermal GPS Points<br/>(lat, lon)"]
    CONVERT["Convert to<br/>Local (x, y)"]
    FIT["Pratt's Algebraic<br/>Circle Fit"]
    RESULT["Center (cx, cy)<br/>Radius r"]

    POINTS --> CONVERT --> FIT --> RESULT
```

**Pratt's Method** minimizes algebraic distance to fit a circle:
1. Center matrix A from (x, y) points
2. Solve eigenvalue problem
3. Extract center and radius from eigenvector


## Visualization

The viewer provides:

- **Interactive Map View**:
  - Flight track with thermal segments highlighted in orange
  - Pan by dragging, zoom with scroll wheel
  - Double-click to reset view
- **Thermal Circles**:
  - Green circles showing detected thermal centers and radii
  - Center point and radius line for each thermal
  - Circles sized to encompass all thermal points
- **Scored Route**:
  - Pink overlay showing the WeGlide-scored route
  - Matches the route displayed on WeGlide website
- **Altitude Profile**: Time vs altitude with climb/sink coloring
- **Time Scrubber**: Animate through the flight
- **Thermal List**: Click to highlight individual thermals


## Configuration

### Florida Airports

The following airports are built-in shortcuts:

| Name | Airport ID | Location |
|------|------------|----------|
| `seminole` | 178587 | Seminole Lake Gliderport |
| `zephyrhills` | 183052 | Zephyrhills |

You can add more airports by searching for them by name or using their WeGlide airport ID.

### Florida Bounding Box

When using global download (without `--airports`), flights are filtered using:
- Latitude: 24.3° to 31.2° N
- Longitude: -87.7° to -79.7° W
