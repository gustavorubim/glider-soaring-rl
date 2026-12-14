"""Offline archive verification, historical cloud motion and a public aggregate summary."""

import json

import numpy as np
import pandas as pd
from flight_archive import DAYS, OUT, REPORT, SPLITS, WX, digest
from flight_archive_weather import GOES_TTL, LATENCY, cloud_points, scans

PIXEL_M = 2000
BORDER = 14


def cloud_motion(older, newer, seconds):
    """Translate a fixed Florida cloud patch over time. No raw source motion fields."""
    import cv2

    cv2.setNumThreads(1)
    if (
        older.shape != newer.shape
        or min(older.shape) <= 2 * BORDER + 3
        or not 0 < seconds <= GOES_TTL
    ):
        raise ValueError("Incorrect region or cadence")
    estimate = {"motion_e": np.nan, "motion_n": np.nan, "correlation": np.nan, "accepted": False}
    template = older[BORDER:-BORDER, BORDER:-BORDER]
    if not np.isfinite(template).all() or not np.isfinite(newer).all():
        return estimate
    if template.std() < 0.18 or newer.std() < 0.18:
        return estimate
    score = cv2.matchTemplate(newer.astype("f4"), template.astype("f4"), cv2.TM_CCOEFF_NORMED)
    _, confidence, _, (cx, cy) = cv2.minMaxLoc(score)
    estimate["correlation"] = confidence
    if confidence < 0.45 or max(abs(cx - BORDER), abs(cy - BORDER)) == BORDER:
        return estimate
    return dict(
        estimate,
        motion_e=(cx - BORDER) * PIXEL_M / seconds,
        motion_n=(BORDER - cy) * PIXEL_M / seconds,
        accepted=True,
    )


def motions(manifest):
    import netCDF4 as nc
    from pyproj import Proj

    # 240 km square centered on the launch, sampled in a north-up local CRS.
    axis = np.arange(-60, 61) * PIXEL_M
    x, y = np.meshgrid(axis, -axis)
    projection = Proj("+proj=aeqd +lat_0=28.41 +lon_0=-81.84 +ellps=WGS84")
    lon, lat = projection(x, y, inverse=True)
    records = manifest.set_index("url")
    rows = []
    for day in DAYS:
        previous = None
        for path, url in scans(day, False):
            r = records.loc[url]
            with nc.Dataset(str(path)) as obj:
                mask = cloud_points(obj, lon, lat, 1500)
            if previous is not None:
                before, old = previous
                span = r.scan_end_unix - before.scan_end_unix
                if 0 < span <= GOES_TTL and before.receipt_unix <= r.receipt_unix:
                    rows.append(
                        dict(
                            day=day,
                            split=SPLITS[day],
                            scan_end_unix=r.scan_end_unix,
                            receipt_unix=r.receipt_unix,
                            elapsed_s=span,
                            **cloud_motion(old, mask, span),
                        )
                    )
            previous = r, mask
    pd.DataFrame(rows).to_csv(REPORT / "motion.csv", index=False, float_format="%.12f")


def verify_cache(flights, weather):
    known = {}
    for folder in ("ssa", "weather"):
        for path in (OUT / folder).rglob("*.metadata.json"):
            meta = json.loads(path.read_text())
            if meta["url"] in known:
                raise ValueError("Duplicate source")
            actual = digest(path.with_name(path.name.removesuffix(".metadata.json")).read_bytes())
            if actual != meta["sha256"]:
                raise ValueError("Modified cache")
            known[meta["url"]] = actual
    for r in pd.concat([flights, weather]).itertuples():
        if known.get(r.url) != r.sha256:
            raise ValueError(f"Archive checksum mismatch: {r.url}")
    clouds = weather.query('variable=="goes_cloud"')
    scans_ok = (clouds.receipt_unix >= clouds.scan_end_unix + LATENCY) & (
        clouds.receipt_unix >= clouds.creation_unix + LATENCY
    )
    if not scans_ok.all():
        raise ValueError("Future cloud frame")


def quality():
    columns = [
        "flight_id",
        "utc",
        "split",
        "goes_scan_age_s",
        "goes_delivery_age_s",
        "goes_cloud_1500m",
        "forecast_issue_unix",
        *WX,
        "wind_age_s",
        "pbl_m_age_s",
        "temp_k_age_s",
        "rh_pct_age_s",
        "cloud_pct_age_s",
        "heat_w_m2_age_s",
    ]
    sample = pd.read_csv(OUT / "fixes.csv", usecols=columns)
    day = sample.utc.str.slice(0, 10).str.replace("-", "")
    utc = pd.to_datetime(sample.utc, utc=True)
    gaps = utc.groupby(sample.flight_id).diff().dt.total_seconds()
    assert (gaps.dropna() >= 5).all()
    assert (sample.split == day.map(SPLITS)).all()
    assert sample.groupby("flight_id").split.nunique().eq(1).all()
    assert sample.filter(regex="_age_s$").min().min() >= 0
    ages = sample.goes_scan_age_s.dropna()
    assert ages.between(LATENCY, GOES_TTL).all()
    assert ((sample.goes_scan_age_s - sample.goes_delivery_age_s).dropna() >= LATENCY - 0.001).all()
    assert (utc >= pd.to_datetime(sample.forecast_issue_unix, unit="s", utc=True)).all()
    assert sample.goes_cloud.dropna().isin([0, 1]).all()
    bounds = (sample.goes_cloud_1500m - sample.goes_cloud).abs().dropna()
    records = dict(
        flights=int(sample.flight_id.nunique()),
        retained_fixes=len(sample),
        coverage=int(sample[WX].notna().all(axis=1).sum()),
        scan_age_percentiles_seconds=ages.quantile([0.05, 0.5, 0.95]).round(1).tolist(),
        fraction_cloud_mask_changed_by_1500m_assumption=round(bounds.mean(), 4),
        median_fix_interval_s=float(gaps.median()),
        intervals_above_15s=int(gaps.gt(15).sum()),
    )
    (REPORT / "quality.json").write_text(json.dumps(records, indent=2) + "\n")
    print(records, flush=True)


def chart():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    table = pd.read_csv(REPORT / "coverage.csv")
    table["speed"] = np.hypot(table.wind_e, table.wind_n)
    palette = dict(development="#246b86", validation="#995015", test="#31744e")
    c = table.split.map(palette)
    labels = pd.to_datetime(table.day.astype(str)).dt.strftime("%b %d, %Y")
    y = np.arange(len(table))
    fig, axes = plt.subplots(1, 4, figsize=(13, 5.8), dpi=130, sharey=True)
    fig.patch.set_facecolor("#f6f9fa")
    fig.subplots_adjust(left=0.14, right=0.98, bottom=0.16, top=0.77, wspace=0.13)
    fig.text(
        0.034, 0.92, "Ten days of Florida contest flights", size=21, weight="bold", color="#162f42"
    )
    fig.text(
        0.034,
        0.857,
        f"{table.flights.sum():,} retained flights   /   {table.fixes.sum():,} GPS fixes   /   Seminole Lake, Florida",
        size=12,
        color="#375266",
    )
    fig.legend(
        handles=[Patch(facecolor=v, label=k.title()) for k, v in palette.items()],
        loc="upper right",
        bbox_to_anchor=(0.986, 0.97),
        frameon=False,
        ncol=3,
    )
    for ax, (metric, title, digits) in zip(
        axes,
        [
            ("flights", "Flights", 0),
            ("speed", "925 hPa wind, m/s", 1),
            ("pbl_m", "Boundary layer, m", 0),
            ("goes_cloud", "Cloudy fixes, %", 1),
        ],
        strict=True,
    ):
        numbers = table[metric] * (100 if metric == "goes_cloud" else 1)
        ax.set_facecolor("#f6f9fa")
        ax.barh(y, numbers, color=c, height=0.55)
        ax.set_xlim(0, numbers.max() * 1.42)
        ax.set_title(title, loc="left", fontsize=11, weight="bold", color="#162f42")
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0, pad=12, labelsize=10, labelcolor="#375266")
        ax.set_yticks(y, labels)
        ax.spines[:].set_visible(False)
        for i, n in enumerate(numbers):
            ax.text(
                n + numbers.max() * 0.04,
                i,
                f"{n:,.{digits}f}",
                va="center",
                fontsize=10,
                color="#162f42",
            )
    axes[0].invert_yaxis()
    fig.text(
        0.034,
        0.086,
        "Wind is the magnitude of the mean forecast vector. Boundary layer height is a forecast mean. Both are weighted by recorded fixes.",
        size=10,
        color="#375266",
    )
    fig.text(
        0.034,
        0.043,
        "Cloudy fixes use the last available GOES-East mask at each position. Coverage reflects where the gliders flew.",
        size=10,
        color="#375266",
    )
    fig.savefig(REPORT / "archive.png")
    plt.close(fig)


def main():
    flights = pd.read_csv(REPORT / "flights.csv")
    weather = pd.read_csv(REPORT / "weather.csv")
    verify_cache(flights, weather)
    quality()
    motions(weather)
    chart()


if __name__ == "__main__":
    main()
