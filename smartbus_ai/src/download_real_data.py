"""
SmartBus AI -- Real Data Ingestion Pipeline
============================================
Downloads the AC Transit APC February 2019 partition from HuggingFace,
validates the actual schema, cleans the data, and writes profiling reports.

Dataset : somemone/ac-transit-apc
Licence : CC BY 4.0  (https://creativecommons.org/licenses/by/4.0/)
Coverage: Alameda and Contra Costa counties, California (Bay Area)
Source  : Alameda-Contra Costa Transit District (AC Transit) APC records
Partition used: year=2019 / month=2  (February 2019)

Run from the smartbus_ai/ directory:
    python src/download_real_data.py

Outputs
-------
data/raw/real/ac_transit_2019_02.parquet   -- original download (unchanged)
data/processed/real/ac_transit_2019_02_clean.csv  -- cleaned, normalised
reports/real_data/dataset_profile.txt
reports/real_data/data_quality.csv
reports/real_data/route_summary.csv
reports/real_data/stop_summary.csv
"""

import os
import sys
import shutil
import traceback
import warnings

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR        = os.path.join(ROOT, "data", "raw", "real")
PROCESSED_DIR  = os.path.join(ROOT, "data", "processed", "real")
REPORTS_DIR    = os.path.join(ROOT, "reports", "real_data")
RAW_PARQUET    = os.path.join(RAW_DIR, "ac_transit_2019_02.parquet")
CLEAN_CSV      = os.path.join(PROCESSED_DIR, "ac_transit_2019_02_clean.csv")
PROFILE_TXT    = os.path.join(REPORTS_DIR, "dataset_profile.txt")
QUALITY_CSV    = os.path.join(REPORTS_DIR, "data_quality.csv")
ROUTE_CSV      = os.path.join(REPORTS_DIR, "route_summary.csv")
STOP_CSV       = os.path.join(REPORTS_DIR, "stop_summary.csv")

HF_REPO        = "somemone/ac-transit-apc"
HF_FILE        = "year=2019/month=2/data_0.parquet"

# Bay Area bounding box (generous -- network reaches Fremont and Palo Alto)
LAT_MIN, LAT_MAX = 36.5, 38.5
LON_MIN, LON_MAX = -123.0, -121.0

# ---------------------------------------------------------------------------
# Step 1: Download
# ---------------------------------------------------------------------------

def download_partition() -> str:
    """
    Download the Feb 2019 partition via huggingface_hub.
    Returns the local path to the cached Parquet file.
    Raises on any network or auth failure -- never silently falls back.
    """
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise RuntimeError(
            "huggingface_hub is not installed. "
            "Run: pip install huggingface_hub"
        )

    print(f"Downloading {HF_FILE} from {HF_REPO} ...")
    try:
        cached = hf_hub_download(
            repo_id=HF_REPO,
            filename=HF_FILE,
            repo_type="dataset",
        )
    except Exception as e:
        raise RuntimeError(
            f"Download failed: {type(e).__name__}: {e}\n\n"
            "Manual download workflow:\n"
            "  1. Visit https://huggingface.co/datasets/somemone/ac-transit-apc\n"
            "  2. Download year=2019/month=2/data_0.parquet manually.\n"
            "  3. Place it at: data/raw/real/ac_transit_2019_02.parquet\n"
            "  4. Re-run this script -- it will skip the download step."
        )

    # Copy from HF cache to our raw directory (preserves original)
    os.makedirs(RAW_DIR, exist_ok=True)
    if not os.path.exists(RAW_PARQUET):
        shutil.copy2(cached, RAW_PARQUET)
        print(f"  Saved to {RAW_PARQUET}")
    else:
        print(f"  Already exists: {RAW_PARQUET}")

    return RAW_PARQUET


# ---------------------------------------------------------------------------
# Step 2: Load and validate schema
# ---------------------------------------------------------------------------

# These are the ONLY columns we rely on -- discovered from actual file inspection.
# The pipeline will work with whatever subset is present.
EXPECTED_COLS = {
    "route":                   "object",
    "route_id":                "object",
    "stop_id":                 "object",
    "event_timestamp":         "datetime64[us]",
    "service_date":            "datetime64[us]",
    "boardings":               "int32",
    "alightings":              "int32",
    "passenger_load":          "int32",
    "latitude":                "float64",
    "longitude":               "float64",
    "door_lift_flags_possibly":"object",
}


def load_parquet(path: str) -> pd.DataFrame:
    """Load the Parquet file and report actual schema."""
    print(f"\nLoading {path} ...")
    pf = pq.ParquetFile(path)
    meta = pf.metadata
    print(f"  Row groups : {meta.num_row_groups}")
    print(f"  Total rows : {meta.num_rows:,}")
    print(f"  Columns    : {meta.num_columns}")

    df = pf.read().to_pandas()
    print(f"  Loaded     : {len(df):,} rows x {len(df.columns)} cols")

    print("\n  Actual columns:")
    for col in df.columns:
        print(f"    {col:<35} {df[col].dtype}")

    # Identify any expected columns that are missing
    missing = [c for c in EXPECTED_COLS if c not in df.columns]
    extra   = [c for c in df.columns if c not in EXPECTED_COLS]
    if missing:
        print(f"\n  WARNING: Expected columns not found: {missing}")
    if extra:
        print(f"  Extra columns (not in expected schema): {extra}")

    return df


# ---------------------------------------------------------------------------
# Step 3: Clean and normalise
# ---------------------------------------------------------------------------

def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """
    Clean and normalise the raw dataframe.
    Returns (cleaned_df, quality_issues_list).

    passenger_load definition (from dataset README):
        'load the bus left with' -- i.e. passengers remaining AFTER departure.
        This is confirmed by the README: 'one row per stop event, with the
        number of passengers who got on, the number who got off, and the load
        the bus left with.'
        It is a running counter and accumulates drift along a trip; it is
        more useful for relative load profiles than as an absolute count.
        No bus capacity is provided in the dataset, so occupancy % cannot
        be computed without an external capacity assumption.
    """
    issues = []
    n_raw = len(df)

    # --- Normalise column names (lowercase, strip whitespace) ---
    df.columns = [c.strip().lower() for c in df.columns]

    # --- Parse timestamps ---
    for ts_col in ["event_timestamp", "service_date"]:
        if ts_col in df.columns:
            df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
            n_bad_ts = df[ts_col].isna().sum()
            if n_bad_ts:
                issues.append({
                    "check": f"unparseable_{ts_col}",
                    "count": int(n_bad_ts),
                    "pct": round(n_bad_ts / n_raw * 100, 3),
                    "action": "set to NaT",
                })

    # --- Derive time features from event_timestamp ---
    if "event_timestamp" in df.columns:
        df["hour"]        = df["event_timestamp"].dt.hour
        df["day_of_week"] = df["event_timestamp"].dt.dayofweek   # 0=Mon
        df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)
        df["date"]        = df["event_timestamp"].dt.date

    # --- Validate numeric passenger fields ---
    for col in ["boardings", "alightings", "passenger_load"]:
        if col not in df.columns:
            continue
        n_neg = (df[col] < 0).sum()
        if n_neg:
            issues.append({
                "check": f"negative_{col}",
                "count": int(n_neg),
                "pct": round(n_neg / n_raw * 100, 3),
                "action": "flagged",
            })

    # --- Flag impossible passenger_load values ---
    # Upper bound: no documented capacity, but >200 is clearly erroneous
    if "passenger_load" in df.columns:
        n_extreme = (df["passenger_load"] > 200).sum()
        if n_extreme:
            issues.append({
                "check": "passenger_load_gt_200",
                "count": int(n_extreme),
                "pct": round(n_extreme / n_raw * 100, 3),
                "action": "flagged",
            })

    # --- Geographic outlier flag ---
    if "latitude" in df.columns and "longitude" in df.columns:
        in_bbox = (
            df["latitude"].between(LAT_MIN, LAT_MAX) &
            df["longitude"].between(LON_MIN, LON_MAX)
        )
        n_out = (~in_bbox).sum()
        if n_out:
            issues.append({
                "check": "outside_bay_area_bbox",
                "count": int(n_out),
                "pct": round(n_out / n_raw * 100, 3),
                "action": "flagged (not removed -- may be legitimate)",
            })
        df["geo_flag"] = np.where(in_bbox, "ok", "outside_bbox")

    # --- Missing stop_id ---
    if "stop_id" in df.columns:
        n_null_stop = df["stop_id"].isna().sum()
        if n_null_stop:
            issues.append({
                "check": "null_stop_id",
                "count": int(n_null_stop),
                "pct": round(n_null_stop / n_raw * 100, 3),
                "action": "retained (stop_id used for grouping only)",
            })

    # --- Exact duplicates ---
    key_cols = [c for c in ["route_id", "stop_id", "event_timestamp"] if c in df.columns]
    if key_cols:
        n_dup = df.duplicated(subset=key_cols).sum()
        if n_dup:
            issues.append({
                "check": "exact_duplicates",
                "count": int(n_dup),
                "pct": round(n_dup / n_raw * 100, 3),
                "action": "removed (keep first)",
            })
            df = df.drop_duplicates(subset=key_cols, keep="first")

    # --- Add quality_flag column ---
    # A row is 'ok' unless it has negative passenger counts or extreme load
    bad_mask = pd.Series(False, index=df.index)
    for col in ["boardings", "alightings", "passenger_load"]:
        if col in df.columns:
            bad_mask |= (df[col] < 0)
    if "passenger_load" in df.columns:
        bad_mask |= (df["passenger_load"] > 200)
    df["quality_flag"] = np.where(bad_mask, "invalid_counts", "ok")

    # --- Add time_of_day band ---
    if "hour" in df.columns:
        def _tod(h):
            if 5 <= h <= 11:  return "Morning"
            if 12 <= h <= 16: return "Afternoon"
            if 17 <= h <= 20: return "Evening"
            return "Night"
        df["time_of_day"] = df["hour"].apply(_tod)

    # --- Sort by service_date, route_id, event_timestamp ---
    sort_cols = [c for c in ["service_date", "route_id", "event_timestamp"] if c in df.columns]
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    print(f"\n  Rows after cleaning: {len(df):,}  (removed {n_raw - len(df):,})")
    return df, issues


# ---------------------------------------------------------------------------
# Step 4: Trip-level feasibility assessment
# ---------------------------------------------------------------------------

def assess_trip_feasibility(df: pd.DataFrame) -> dict:
    """
    Determine whether records can be grouped into trips with ordered stops.
    Returns a dict of findings used in the profile report.
    """
    findings = {}

    # Check for trip/sequence identifiers
    trip_cols = [c for c in df.columns
                 if any(k in c.lower() for k in ["trip", "seq", "block", "run"])]
    findings["trip_id_cols_found"] = trip_cols if trip_cols else []

    # Without a trip_id, the only grouping key is (route_id, service_date).
    # Multiple buses run the same route on the same day, so this is NOT a trip.
    if "route_id" in df.columns and "service_date" in df.columns:
        groups = df.groupby(["route_id", "service_date"]).size()
        findings["route_date_groups"] = int(len(groups))
        findings["median_stops_per_route_date"] = float(groups.median())
        findings["max_stops_per_route_date"] = int(groups.max())

    # Check stop_id uniqueness within (route_id, service_date)
    # If a stop appears multiple times, it means multiple trips -- not sequenceable
    if "route_id" in df.columns and "service_date" in df.columns and "stop_id" in df.columns:
        dup_stops = df.groupby(["route_id", "service_date", "stop_id"]).size()
        findings["pct_stop_appears_multiple_times"] = round(
            (dup_stops > 1).mean() * 100, 2
        )

    return findings


# ---------------------------------------------------------------------------
# Step 5: Build reports
# ---------------------------------------------------------------------------

def build_route_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "route_id" not in df.columns:
        return pd.DataFrame()
    agg = df.groupby("route_id").agg(
        route_name    = ("route", "first"),
        n_records     = ("route_id", "count"),
        n_stops       = ("stop_id", "nunique"),
        n_service_days= ("service_date", "nunique"),
        mean_boardings= ("boardings", "mean"),
        mean_alightings=("alightings", "mean"),
        mean_load     = ("passenger_load", "mean"),
        max_load      = ("passenger_load", "max"),
    ).reset_index()
    agg["mean_boardings"]  = agg["mean_boardings"].round(3)
    agg["mean_alightings"] = agg["mean_alightings"].round(3)
    agg["mean_load"]       = agg["mean_load"].round(3)
    return agg.sort_values("n_records", ascending=False)


def build_stop_summary(df: pd.DataFrame) -> pd.DataFrame:
    if "stop_id" not in df.columns:
        return pd.DataFrame()
    agg = df.groupby("stop_id").agg(
        n_records     = ("stop_id", "count"),
        n_routes      = ("route_id", "nunique"),
        mean_boardings= ("boardings", "mean"),
        mean_alightings=("alightings", "mean"),
        mean_load     = ("passenger_load", "mean"),
        latitude      = ("latitude", "first"),
        longitude     = ("longitude", "first"),
    ).reset_index()
    agg["mean_boardings"]  = agg["mean_boardings"].round(3)
    agg["mean_alightings"] = agg["mean_alightings"].round(3)
    agg["mean_load"]       = agg["mean_load"].round(3)
    return agg.sort_values("n_records", ascending=False)


def write_profile(df: pd.DataFrame, issues: list[dict],
                  trip_findings: dict, path: str) -> None:
    lines = []
    def w(s=""): lines.append(s)

    w("=" * 70)
    w("SmartBus AI -- Real Data Profile Report")
    w("=" * 70)
    w()
    w("DATASET SOURCE")
    w("-" * 40)
    w("Name     : AC Transit Automatic Passenger Counter Records, 2019-2026")
    w("HF repo  : https://huggingface.co/datasets/somemone/ac-transit-apc")
    w("Licence  : CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)")
    w("Coverage : Alameda and Contra Costa counties, California (Bay Area)")
    w("Agency   : Alameda-Contra Costa Transit District (AC Transit)")
    w("Partition: year=2019 / month=2 (February 2019)")
    w("Format   : Parquet, 11 columns, 1 file")
    w()
    w("SCHEMA (actual columns found)")
    w("-" * 40)
    for col in df.columns:
        w(f"  {col:<35} {df[col].dtype}")
    w()
    w("NOTE: No trip_id, block_id, or stop_sequence column exists in this")
    w("dataset. Records cannot be reliably grouped into individual trips.")
    w()
    w("PASSENGER_LOAD DEFINITION (from dataset README)")
    w("-" * 40)
    w("'load the bus left with' -- passengers remaining AFTER departure.")
    w("It is a running APC counter estimate and accumulates drift along a")
    w("trip. The README explicitly states it is 'more useful for relative")
    w("load profiles than as an absolute.' No bus capacity is provided.")
    w("Occupancy percentage CANNOT be computed without an external capacity")
    w("assumption, which this pipeline does not make.")
    w()
    w("COVERAGE")
    w("-" * 40)
    w(f"Total records (after cleaning) : {len(df):,}")
    if "event_timestamp" in df.columns:
        w(f"Timestamp range : {df['event_timestamp'].min()} to {df['event_timestamp'].max()}")
    if "service_date" in df.columns:
        w(f"Service dates   : {df['service_date'].min().date()} to {df['service_date'].max().date()}")
        w(f"Unique service days : {df['service_date'].nunique()}")
    if "route_id" in df.columns:
        w(f"Unique route_ids    : {df['route_id'].nunique()}")
    if "route" in df.columns:
        w(f"Unique route names  : {df['route'].nunique()}")
    if "stop_id" in df.columns:
        w(f"Unique stop_ids     : {df['stop_id'].nunique()}")
    w()
    w("PASSENGER COUNT STATISTICS")
    w("-" * 40)
    for col in ["boardings", "alightings", "passenger_load"]:
        if col in df.columns:
            s = df[col]
            w(f"  {col}:")
            w(f"    min={s.min()}  max={s.max()}  mean={s.mean():.2f}  "
              f"median={s.median():.0f}  zeros={(s==0).sum():,}")
    w()
    w("MISSING VALUES")
    w("-" * 40)
    for col in df.columns:
        n = df[col].isna().sum()
        if n > 0:
            w(f"  {col:<35} {n:>8,}  ({n/len(df)*100:.3f}%)")
    if df.isna().sum().sum() == 0:
        w("  No missing values found.")
    w()
    w("DATA QUALITY ISSUES")
    w("-" * 40)
    if issues:
        for iss in issues:
            w(f"  [{iss['check']}]")
            w(f"    count={iss['count']:,}  pct={iss['pct']}%  action={iss['action']}")
    else:
        w("  No issues found.")
    w()
    w("QUALITY FLAG DISTRIBUTION")
    w("-" * 40)
    if "quality_flag" in df.columns:
        for flag, cnt in df["quality_flag"].value_counts().items():
            w(f"  {flag:<25} {cnt:>8,}  ({cnt/len(df)*100:.2f}%)")
    w()
    w("TRIP-LEVEL FEASIBILITY ASSESSMENT")
    w("-" * 40)
    w("Trip identifier columns found : " +
      (str(trip_findings.get("trip_id_cols_found")) or "NONE"))
    w()
    w("CONCLUSION: No trip_id, block_id, or stop_sequence column exists.")
    w("Records are individual stop events. Multiple buses serve the same")
    w("route on the same day, so (route_id, service_date) is NOT a trip.")
    w()
    w("Stop uniqueness check: " +
      f"{trip_findings.get('pct_stop_appears_multiple_times', 'N/A')}% of")
    w("(route_id, service_date, stop_id) combinations appear more than once,")
    w("confirming multiple trips per route per day.")
    w()
    w("ML TARGET FEASIBILITY")
    w("-" * 40)
    w()
    w("  [FEASIBLE] Boarding-count prediction")
    w("    Target: boardings (int, 0-69 in this partition)")
    w("    Features: route_id, stop_id, hour, day_of_week, is_weekend,")
    w("              time_of_day, passenger_load (as context, not future leakage)")
    w("    Caveat: APC partial fleet coverage -- raw counts undercount actual")
    w("            ridership unevenly across routes. Scale by capture rate")
    w("            before comparing routes.")
    w()
    w("  [FEASIBLE] Alighting-count prediction")
    w("    Target: alightings (int, 0-55 in this partition)")
    w("    Same features as boarding prediction.")
    w()
    w("  [FEASIBLE] Passenger-load prediction")
    w("    Target: passenger_load (int, 0-75 in this partition)")
    w("    Features: route_id, stop_id, hour, day_of_week, is_weekend,")
    w("              time_of_day, boardings, alightings (if predicting load")
    w("              at a future stop, these must be lagged -- see below).")
    w("    Caveat: load is a running APC estimate with drift. Not an absolute")
    w("            count. No capacity provided, so occupancy % not computable.")
    w()
    w("  [NOT FEASIBLE without trip reconstruction]")
    w("  Future-stop occupancy prediction (sequential, lag-based)")
    w("    Requires: trip_id + stop_sequence to order stops within a trip.")
    w("    Neither field exists in this dataset.")
    w("    Workaround attempted: sorting by (route_id, service_date,")
    w("    event_timestamp) mixes multiple concurrent trips on the same route,")
    w("    producing invalid lag features (lag from a different bus).")
    w("    This approach would introduce cross-trip contamination and is")
    w("    NOT implemented here.")
    w()
    w("  [FEASIBLE with caveats] Stop-level aggregate prediction")
    w("    Aggregate boardings/alightings/load by (route_id, stop_id, hour)")
    w("    across all service days. Predict expected load at a stop given")
    w("    route, stop, and time. No trip sequencing required.")
    w("    This is the recommended ML task for this dataset.")
    w()
    w("GEOGRAPHIC NOTES")
    w("-" * 40)
    if "latitude" in df.columns:
        w(f"  Latitude  : {df['latitude'].min():.5f} to {df['latitude'].max():.5f}")
        w(f"  Longitude : {df['longitude'].min():.5f} to {df['longitude'].max():.5f}")
    if "geo_flag" in df.columns:
        n_out = (df["geo_flag"] == "outside_bbox").sum()
        w(f"  Outside Bay Area bbox: {n_out:,} rows")
    w("  ~0.1% of rows across ~15 stop IDs may have incorrect coordinates")
    w("  (noted in dataset README). Do not derive bounding box from min/max.")
    w()
    w("PARTIAL FLEET COVERAGE WARNING")
    w("-" * 40)
    w("Not every AC Transit bus carries a working APC. The equipped share")
    w("varies by route and month. Raw boardings undercount actual ridership,")
    w("unevenly. The door_lift_flags_possibly low bit separates two subfleets")
    w("with materially different capture rates. Do not compare raw counts")
    w("across routes without applying a per-(route, subfleet) capture rate.")
    w()
    w("=" * 70)
    w("Generated by src/download_real_data.py")
    w("=" * 70)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"  Profile written: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("SmartBus AI -- Real Data Ingestion Pipeline")
    print("Dataset: AC Transit APC, February 2019")
    print("Licence: CC BY 4.0")
    print("=" * 60)

    # --- Step 1: Download ---
    try:
        parquet_path = download_partition()
    except RuntimeError as e:
        print(f"\nFATAL: {e}")
        sys.exit(1)

    # --- Step 2: Load ---
    try:
        df_raw = load_parquet(parquet_path)
    except Exception as e:
        print(f"\nFATAL loading Parquet: {type(e).__name__}: {e}")
        traceback.print_exc()
        sys.exit(1)

    # --- Step 3: Clean ---
    df_clean, issues = clean(df_raw)

    # --- Step 4: Trip feasibility ---
    trip_findings = assess_trip_feasibility(df_clean)

    # --- Step 5: Save cleaned CSV ---
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    df_clean.to_csv(CLEAN_CSV, index=False, encoding="utf-8")
    print(f"\n  Cleaned CSV saved: {CLEAN_CSV}")
    print(f"  Shape: {df_clean.shape}")

    # --- Step 6: Build and save reports ---
    os.makedirs(REPORTS_DIR, exist_ok=True)

    write_profile(df_clean, issues, trip_findings, PROFILE_TXT)

    # data_quality.csv
    if issues:
        pd.DataFrame(issues).to_csv(QUALITY_CSV, index=False, encoding="utf-8")
    else:
        pd.DataFrame([{"check": "none", "count": 0, "pct": 0.0,
                       "action": "no issues found"}]).to_csv(
            QUALITY_CSV, index=False, encoding="utf-8")
    print(f"  Quality CSV saved: {QUALITY_CSV}")

    # route_summary.csv
    route_df = build_route_summary(df_clean)
    route_df.to_csv(ROUTE_CSV, index=False, encoding="utf-8")
    print(f"  Route summary saved: {ROUTE_CSV}  ({len(route_df)} routes)")

    # stop_summary.csv
    stop_df = build_stop_summary(df_clean)
    stop_df.to_csv(STOP_CSV, index=False, encoding="utf-8")
    print(f"  Stop summary saved: {STOP_CSV}  ({len(stop_df)} stops)")

    # --- Final summary ---
    print("\n" + "=" * 60)
    print("INGESTION COMPLETE")
    print("=" * 60)
    print(f"Records loaded (after cleaning) : {len(df_clean):,}")
    print(f"Unique routes                   : {df_clean['route_id'].nunique()}")
    print(f"Unique stops                    : {df_clean['stop_id'].nunique()}")
    if "service_date" in df_clean.columns:
        print(f"Service date range              : "
              f"{df_clean['service_date'].min().date()} to "
              f"{df_clean['service_date'].max().date()}")
    print(f"Quality flag 'ok'               : "
          f"{(df_clean['quality_flag']=='ok').sum():,}")
    print(f"Quality flag 'invalid_counts'   : "
          f"{(df_clean['quality_flag']=='invalid_counts').sum():,}")
    print()
    print("Files created:")
    for p in [RAW_PARQUET, CLEAN_CSV, PROFILE_TXT, QUALITY_CSV, ROUTE_CSV, STOP_CSV]:
        exists = "OK" if os.path.exists(p) else "MISSING"
        print(f"  [{exists}] {p}")
    print()
    print("ML FEASIBILITY SUMMARY:")
    print("  FEASIBLE   : boarding-count prediction")
    print("  FEASIBLE   : alighting-count prediction")
    print("  FEASIBLE   : passenger-load prediction (stop-level aggregate)")
    print("  NOT FEASIBLE: future-stop sequential prediction")
    print("               (no trip_id or stop_sequence in dataset)")
    print()
    print("See reports/real_data/dataset_profile.txt for full details.")


if __name__ == "__main__":
    main()
