# Soaring-DL: WeGlide Florida Flight Analysis

A pipeline for downloading, analyzing, and visualizing soaring flights from WeGlide, with automatic thermal detection.

## Features

- **Flight Download**: Fetch flights from WeGlide API with IGC file parsing
- **Florida Filtering**: Automatically filter flights that occur within Florida airspace
- **Thermal Detection**: Rule-based algorithm to detect thermalling segments
- **Circle Fitting**: Estimate thermal center and radius using Pratt's algebraic method
- **SQLite Storage**: Store flights, fixes, and thermals for analysis
- **JSON Export**: Export flight data for visualization
- **Interactive Viewer**: Three.js-based visualization with top-down and altitude profile views

## Installation

This project uses [uv](https://github.com/astral-sh/uv) for Python environment and dependency management.

```bash
# Clone the repository
git clone <repo-url>
cd soaring-dl

# Install dependencies with uv
uv sync

# Or create a virtual environment manually
uv venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
uv pip install -e .
```

## Quick Start

### 1. Download and Process Flights

```bash
# Download up to 200 recent flights, filter for Florida, detect thermals
uv run python data.py download --max-flights 200

# Or run without arguments for default behavior
uv run python data.py
```

### 2. Export Data for Visualization

```bash
# Export all Florida flights to JSON
uv run python data.py export --all

# Export a specific flight
uv run python data.py export --flight-id 12345

# Export thermal summary (all thermals across flights)
uv run python data.py export --summary
```

### 3. View Flights

```bash
# Start the local viewer server
uv run python viz/server.py

# Open http://localhost:8000 in your browser
# Load a flight JSON from viz_data/
```

## Project Structure

```
soaring-dl/
├── data.py              # Main pipeline script
├── pyproject.toml       # uv/Python project config
├── plan.md              # Detailed implementation plan
├── README.md            # This file
├── fl_weglide.sqlite    # SQLite database (created on first run)
├── viz_data/            # Exported JSON files
│   ├── flight_*.json    # Individual flight data
│   └── thermals_summary.json
└── viz/                 # Visualization app
    ├── index.html       # Main viewer page
    ├── viewer.js        # Three.js rendering logic
    └── server.py        # Local HTTP server
```

## CLI Reference

### Download Command

```bash
uv run python data.py download [OPTIONS]

Options:
  --max-flights INT   Maximum flights to fetch (default: 200)
  --db PATH           SQLite database path (default: fl_weglide.sqlite)
  --no-fixes          Don't store all GPS fixes (reduces DB size)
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

## Visualization

The viewer provides:

- **Top-down Map View**: Flight track with thermal segments highlighted
- **Altitude Profile**: Time vs altitude with climb/sink coloring
- **Thermal Circles**: Visualize detected thermal centers and radii
- **Time Scrubber**: Animate through the flight
- **Thermal List**: Click to highlight individual thermals

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| WEGLIDE_API_URL | https://api.weglide.org | WeGlide API endpoint |
| WEGLIDE_API_KEY | (none) | API key for authenticated requests |

### Florida Bounding Box

The default Florida filter uses:
- Latitude: 24.3° to 31.2° N
- Longitude: -87.7° to -79.7° W

## Development

```bash
# Install dev dependencies
uv sync --dev

# Run linter
uv run ruff check .

# Run tests
uv run pytest
```

## License

MIT License - see LICENSE file for details.
