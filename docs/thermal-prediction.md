# Thermal prediction from weather data

A separate deep learning pipeline that predicts thermal probability heatmaps from ERA5 weather data. This model learns to predict where thermals are likely to occur based on atmospheric conditions, using the detected thermals from WeGlide flights as ground truth.

The detailed design follows the quick start below.

### Quick Start

#### End-to-End Training (Recommended)

Run the complete pipeline with a single command:

```bash
# Full pipeline: download flights → detect thermals → download weather → train → visualize
uv run python scripts/train_thermal_e2e.py --airports seminole zephyrhills

# With custom options
uv run python scripts/train_thermal_e2e.py \
    --airports seminole zephyrhills \
    --max-flights 500 \
    --max-dates 50 \
    --epochs 100 \
    --batch-size 32

# Skip already-completed steps
uv run python scripts/train_thermal_e2e.py --skip-download --skip-weather
```

**E2E Script Options:**

| Option | Default | Description |
|--------|---------|-------------|
| `--airports` | seminole zephyrhills | Airports to download from |
| `--max-flights` | 200 | Max flights per airport |
| `--max-dates` | 30 | Max dates for weather download |
| `--epochs` | 50 | Training epochs |
| `--batch-size` | 16 | Batch size |
| `--skip-download` | False | Skip flight download |
| `--skip-weather` | False | Skip weather download |
| `--skip-training` | False | Skip model training |

**Outputs:**
- `checkpoints/thermal_pred/` - Model checkpoints and training results
- `plots/thermal_pred/` - Diagnostic visualizations
  - `train_comparison_*.png` - Train set heatmap comparisons
  - `test_comparison_*.png` - Test set heatmap comparisons
  - `metrics.png` - Performance metrics bar chart
  - `confusion_matrix.png` - Classification confusion matrix
  - `training_curves.png` - Loss curves over training

#### Step-by-Step (Manual Pipeline)

```bash
# 1. Setup CDS API (one-time)
# Create ~/.cdsapirc with:
#   url: https://cds.climate.copernicus.eu/api
#   key: your-api-key

# 2. Download weather data for flight dates
uv run python scripts/download_weather.py

# 3. Train the thermal prediction model
uv run python scripts/train_thermal_pred.py --epochs 100

# 4. Generate predictions
uv run python scripts/predict_thermals.py --date 2024-03-15

# 5. View predictions in the flight viewer
uv run python viz/server.py
# Open http://localhost:8000 and enable "Show thermal prediction"
```

### Architecture

```
thermal_prediction/
├── data/              # ERA5 download, grid alignment, dataset
├── models/            # U-Net for spatial prediction
├── training/          # Training loop with early stopping
├── inference/         # Prediction from weather data
└── viz/               # Heatmap export for Three.js
```

### Key Features

- **Input**: 21 ERA5 weather variables (CAPE, boundary layer height, temperature, wind, etc.)
- **Output**: Probability heatmap (18x12 grid covering Central Florida)
- **Ground Truth**: ~5,976 thermals detected from ~350 Florida flights
- **Model**: U-Net with Focal + Dice loss for class imbalance
- **Use Case**: Pre-flight planning - predict thermal locations from weather forecasts


---

# Thermal Prediction from Weather Data

## Goal
Build a deep learning model that predicts thermal probability heatmaps from weather data for pre-flight planning.

**Input**: ERA5 weather reanalysis data (temperature, CAPE, boundary layer height, etc.)
**Output**: Spatial probability heatmap showing likely thermal locations
**Training Data**: ~5,976 detected thermals from ~350 Florida flights (WeGlide ground truth)

---

## Data Flow: How WeGlide Thermals Become Training Labels

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         EXISTING DATA (Ground Truth)                    │
├─────────────────────────────────────────────────────────────────────────┤
│  fl_weglide.sqlite                                                      │
│  ├── flights table: flight_id, date (e.g., "2024-03-15")               │
│  └── thermals table: flight_id, center_lat, center_lon, avg_climb,     │
│                      start_t, end_t, radius_m, net_gain                │
│                                                                         │
│  Example: Thermal at (28.386°N, 81.817°W) on 2024-03-15 at 14:00 UTC   │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         NEW: Weather Data Download                       │
├─────────────────────────────────────────────────────────────────────────┤
│  For each unique flight date in database:                               │
│  → Download ERA5 weather grid for 2024-03-15, hours 12:00-21:00 UTC    │
│  → Variables: temperature, CAPE, boundary layer height, wind, etc.     │
│  → Grid: 18x12 cells covering Central Florida                          │
│                                                                         │
│  Result: weather_data/era5/era5_2024-03-15.nc                          │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         Grid Alignment (Create Labels)                   │
├─────────────────────────────────────────────────────────────────────────┤
│  ThermalLoader queries database:                                        │
│    SELECT center_lat, center_lon, avg_climb FROM thermals              │
│    WHERE flight_id IN (flights with date='2024-03-15')                 │
│                                                                         │
│  GridAligner creates binary heatmap:                                    │
│    - Grid cell (28.25-28.5°N, 81.75-82.0°W) → contains thermal → 1     │
│    - Other cells → no thermal → 0                                       │
│                                                                         │
│  Result: 18x12 binary target heatmap                                   │
└─────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                         Training Pair                                    │
├─────────────────────────────────────────────────────────────────────────┤
│  X (input):  ERA5 weather grid      (21, 18, 12) - 21 weather channels │
│  y (target): Thermal heatmap        (1, 18, 12)  - from WeGlide data   │
│                                                                         │
│  Model learns: weather patterns → thermal probability                   │
└─────────────────────────────────────────────────────────────────────────┘
```

**Key Point**: The WeGlide thermals are the ground truth labels. The model learns which weather patterns correspond to thermal presence based on where pilots actually found thermals.

---

## Data Acquisition Sequence (Flights First, Then Weather)

```
STEP 1: Flight Data (ALREADY DONE)
──────────────────────────────────
  uv run python data.py download --airports seminole zephyrhills

  Result: fl_weglide.sqlite contains:
  - 350 Florida flights with dates
  - ~5,976 detected thermals with location + time
  - Geographic range: 26.3°N-30.3°N, 83.0°W-81.0°W

STEP 2: Query Flight Dates
──────────────────────────
  SELECT DISTINCT date FROM flights f
  JOIN thermals t ON f.flight_id = t.flight_id
  WHERE f.in_florida = 1

  Result: ~200 unique dates with thermal observations

STEP 3: Download Weather (NEW - aligned to flights)
───────────────────────────────────────────────────
  For each flight date:
    - Download ERA5 covering 26°N-30.5°N, 83.5°W-80.5°W (superset of flight area)
    - Download hours 12:00-21:00 UTC (typical Florida thermal hours)
    - Store as weather_data/era5/era5_{date}.nc

STEP 4: Temporal Alignment (during training)
────────────────────────────────────────────
  For each thermal:
    - Flight date: 2024-03-15
    - Thermal start_t: 50400 seconds (14:00 local = ~19:00 UTC)
    - Match to nearest ERA5 hour: 19:00 UTC

  Training sample:
    X = ERA5 weather at 2024-03-15 19:00 UTC
    y = Heatmap with 1s at thermal locations active around 19:00
```

This ensures weather data is **always aligned** to when and where pilots actually flew.

---

## Folder Structure

```
thermal_prediction/
├── __init__.py
├── data/
│   ├── __init__.py
│   ├── era5_client.py         # CDS API wrapper for ERA5 downloads
│   ├── era5_config.py         # Variable definitions, grid bounds
│   ├── grid_alignment.py      # Align thermals to weather grid cells
│   ├── dataset.py             # PyTorch Dataset for training
│   └── preprocessing.py       # Normalization, feature engineering
├── models/
│   ├── __init__.py
│   ├── unet.py                # U-Net architecture for spatial prediction
│   └── losses.py              # Focal Loss, Dice Loss for imbalanced data
├── training/
│   ├── __init__.py
│   └── trainer.py             # Training loop with validation
├── inference/
│   ├── __init__.py
│   └── predictor.py           # Load model, generate predictions
└── viz/
    ├── __init__.py
    └── heatmap_export.py      # Export predictions for Three.js

scripts/
├── download_weather.py        # CLI for ERA5 downloads
├── preprocess_weather.py      # Align weather with thermals
├── train_thermal_pred.py      # Training script
└── predict_thermals.py        # Generate predictions
```

---

## Implementation Tasks

### Phase 1: Data Infrastructure

1. **Create package structure**
   - Create `thermal_prediction/` directory with submodules
   - Add `__init__.py` files

2. **ERA5 Client** (`thermal_prediction/data/era5_client.py`)
   - Implement CDS API wrapper using `cdsapi` library
   - Download surface + pressure level variables
   - Grid: 26.0°N-30.5°N, 83.5°W-80.5°W (0.25° resolution = 18x12 grid)
   - Hours: 12:00-21:00 UTC (Florida thermal hours)

3. **ERA5 Config** (`thermal_prediction/data/era5_config.py`)
   - Define weather variables:
     - Surface: `t2m`, `blh`, `cape`, `cin`, `sshf`, `ssrd`, `u10`, `v10`, `lsm`
     - Pressure (850/700/500 hPa): `t`, `z`, `q`, `w`
   - Define grid bounds and resolution

4. **Download Script** (`scripts/download_weather.py`)
   - Query database for unique flight dates with thermals
   - Batch download ERA5 data for each date
   - Store in `weather_data/era5/` as NetCDF files

### Phase 2: Data Pipeline

5. **Grid Alignment** (`thermal_prediction/data/grid_alignment.py`)
   - `GridAligner` class to map thermal lat/lon to grid cells
   - Create binary heatmap (thermal present/absent per cell)
   - Handle thermals that span multiple cells

6. **Thermal Loader** (`thermal_prediction/data/thermal_loader.py`)
   - Query thermals by date from SQLite
   - Convert relative time (start_t) to absolute datetime
   - Follow `FlightDataLoader` pattern from `soaring_rl/data/loader.py`

7. **PyTorch Dataset** (`thermal_prediction/data/dataset.py`)
   - Load weather grid + thermal heatmap pairs
   - Normalization (z-score per variable)
   - Input shape: `(B, 21, 18, 12)` - 21 channels, 18x12 grid
   - Output shape: `(B, 1, 18, 12)` - probability heatmap

8. **Preprocessing Script** (`scripts/preprocess_weather.py`)
   - Combine weather + thermal data
   - Create train/val/test splits by date (70/15/15)
   - Compute normalization statistics

### Phase 3: Model Training

9. **U-Net Model** (`thermal_prediction/models/unet.py`)
   - Encoder-decoder with skip connections
   - Input: 21 weather channels
   - Output: 1 probability channel (sigmoid)
   - Base features: 64, 3 downsampling levels

10. **Loss Functions** (`thermal_prediction/models/losses.py`)
    - `FocalLoss`: Handle class imbalance (most cells have no thermals)
    - `DiceLoss`: Spatial overlap metric
    - `CombinedLoss`: Weighted sum of both

11. **Trainer** (`thermal_prediction/training/trainer.py`)
    - Training loop with Adam optimizer
    - Early stopping on validation loss
    - Checkpoint best model
    - Learning rate: 1e-4, batch size: 32

12. **Training Script** (`scripts/train_thermal_pred.py`)
    - CLI interface matching existing `scripts/train_il.py` pattern
    - Tensorboard logging
    - Save to `checkpoints/thermal_pred/`

### Phase 4: Inference & Visualization

13. **Predictor** (`thermal_prediction/inference/predictor.py`)
    - Load trained model
    - Accept ERA5 NetCDF or forecast data
    - Return probability heatmap

14. **Heatmap Export** (`thermal_prediction/viz/heatmap_export.py`)
    - Export predictions as JSON for Three.js
    - Format: `{grid: {...}, cells: [{lat, lon, probability}, ...]}`

15. **Prediction Script** (`scripts/predict_thermals.py`)
    - Generate predictions for a date or forecast file
    - Save to `predictions/` directory

16. **Visualization Integration** (extend `viz/viewer.js`)
    - Add heatmap layer rendering
    - Color scale: yellow (low) to red (high probability)
    - Toggle checkbox in UI
    - Add `/api/prediction/{date}` endpoint to `viz/server.py`

### Phase 5: Dependencies

17. **Update pyproject.toml**
    ```toml
    # Add to dependencies:
    "cdsapi>=0.7",           # Copernicus Climate Data Store API
    "xarray>=2024.1",        # NetCDF handling
    "netCDF4>=1.6",          # NetCDF file format
    ```

---

## ERA5 Variables (21 total channels)

| Variable | ERA5 Name | Description |
|----------|-----------|-------------|
| 2m Temperature | `t2m` | Surface instability |
| Boundary Layer Height | `blh` | Convective depth (key!) |
| CAPE | `cape` | Convective available potential energy |
| CIN | `cin` | Convective inhibition |
| Sensible Heat Flux | `sshf` | Thermal trigger |
| Solar Radiation | `ssrd` | Ground heating |
| 10m U Wind | `u10` | Wind drift |
| 10m V Wind | `v10` | Wind drift |
| Land-Sea Mask | `lsm` | Terrain feature |
| Temperature (850/700/500) | `t` | Lapse rate |
| Geopotential (850/700/500) | `z` | Pressure height |
| Specific Humidity (850/700/500) | `q` | Moisture |
| Vertical Velocity (850/700/500) | `w` | Large-scale lift |

---

## Critical Files to Reference

- `soaring_rl/data/loader.py` - Pattern for `ThermalLoader`
- `scripts/train_il.py` - Pattern for training script CLI
- `viz/viewer.js` - Three.js rendering to extend
- `viz/server.py` - Server endpoints to extend
- `data.py` - Database schema and thermal detection

---

## Verification Plan

1. **Data Pipeline**
   - Run `uv run python scripts/download_weather.py --start-date 2024-01-01 --end-date 2024-01-07`
   - Verify NetCDF files created in `weather_data/era5/`
   - Check grid dimensions match expected 18x12

2. **Training**
   - Run `uv run python scripts/train_thermal_pred.py --epochs 10`
   - Verify loss decreases on both train and validation
   - Check `checkpoints/thermal_pred/best_model.pt` exists

3. **Inference**
   - Run `uv run python scripts/predict_thermals.py --date 2024-03-15`
   - Verify JSON output in `predictions/`
   - Check probability values are in [0, 1]

4. **Visualization**
   - Start server: `uv run python viz/server.py`
   - Open viewer, toggle "Show thermal prediction"
   - Verify heatmap overlay renders correctly
   - Compare predicted hot spots with actual detected thermals

5. **End-to-End**
   - Select a test date not used in training
   - Generate prediction and visualize alongside actual flight thermals
   - Qualitatively assess if predictions align with observed thermals

---

## Notes

- **CDS API Setup**: User needs to register at https://cds.climate.copernicus.eu and create `~/.cdsapirc`
- **Download Time**: ERA5 downloads can be slow; implement caching and progress tracking
- **Class Imbalance**: ~95% of grid cells have no thermals; Focal Loss is essential
- **Small Grid**: 18x12 is small for deep U-Net; may need shallower architecture or upsampling input
- **Future**: For real-time pre-flight use, replace ERA5 with GFS/HRRR forecast data (similar format)
