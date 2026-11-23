"""
SmartBus AI — Phase 2: Preprocessing & Feature Engineering
Run from the smartbus_ai/ directory:  python src/preprocess.py

Produces:
  data/processed/features.csv
  data/processed/data_quality_report.txt
  data/processed/feature_columns.json
"""

import os
import sys
import json
import textwrap
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Resolve project root so imports work regardless of working directory
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import (
    CROWD_LOW_THRESHOLD, CROWD_HIGH_THRESHOLD,
    TIME_BANDS, RAW_DATA_FILE, PROCESSED_DIR,
    FEATURES_CSV, QUALITY_REPORT, FEATURE_COLUMNS,
)

# ---------------------------------------------------------------------------
# Required columns — validated before any processing begins
# ---------------------------------------------------------------------------
REQUIRED_COLS = [
    "trip_id", "route_id", "stop_id", "stop_sequence",
    "timestamp", "passengers_on", "passengers_off",
    "load", "capacity", "day_of_week", "hour", "data_source",
]


# ── 1. Load ──────────────────────────────────────────────────────────────────

def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Raw data not found at '{path}'.\n"
            "Run inspect_data.py first to generate the dataset."
        )
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} rows from '{path}'")
    return df


# ── 2. Validate columns ───────────────────────────────────────────────────────

def validate_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Required columns missing from dataset: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )
    print(f"Column validation passed — all {len(REQUIRED_COLS)} required columns present.")


# ── 3. Type coercion ──────────────────────────────────────────────────────────

def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    n_bad_ts = df["timestamp"].isna().sum()
    if n_bad_ts:
        print(f"  WARNING: {n_bad_ts} rows have unparseable timestamps — will be dropped.")
    for col in ["passengers_on", "passengers_off", "load", "capacity",
                "stop_sequence", "day_of_week", "hour"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ── 4. Missing-value handling ─────────────────────────────────────────────────

def handle_missing(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    report = {}
    # Rows with unparseable timestamps cannot be used at all
    ts_null = df["timestamp"].isna().sum()
    if ts_null:
        df = df.dropna(subset=["timestamp"])
        report["dropped_bad_timestamp"] = int(ts_null)
        print(f"  Dropped {ts_null} rows with invalid timestamps.")

    # Numeric columns: report and impute with median (conservative choice)
    num_cols = ["passengers_on", "passengers_off", "load", "capacity",
                "stop_sequence", "day_of_week", "hour"]
    for col in num_cols:
        n = df[col].isna().sum()
        if n:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            report[f"imputed_{col}"] = int(n)
            print(f"  Imputed {n} missing '{col}' values with median ({median_val:.1f}).")

    report["missing_total"] = sum(report.values())
    return df, report


# ── 5. Duplicate detection ────────────────────────────────────────────────────

def check_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """
    A true duplicate is an identical (trip_id, stop_id, timestamp) combination.
    We keep the first occurrence and report how many were removed.
    """
    key = ["trip_id", "stop_id", "timestamp"]
    n_dupes = df.duplicated(subset=key).sum()
    if n_dupes:
        df = df.drop_duplicates(subset=key, keep="first")
        print(f"  Removed {n_dupes} duplicate (trip_id, stop_id, timestamp) rows.")
    else:
        print("  No duplicate rows found.")
    return df, int(n_dupes)


# ── 6. Impossible-value detection ────────────────────────────────────────────

def flag_impossible_values(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Flags records that violate physical constraints.
    Decision: flag and KEEP them (marked in 'quality_flag') rather than
    silently deleting, so downstream models can optionally exclude them.
    Rationale: with only 500 synthetic rows, silent deletion would
    meaningfully reduce training data; flagging is more transparent.
    """
    flags = pd.Series(["ok"] * len(df), index=df.index)
    report = {}

    neg_on = df["passengers_on"] < 0
    neg_off = df["passengers_off"] < 0
    neg_load = df["load"] < 0
    bad_cap = df["capacity"] <= 0
    over_cap = df["load"] > df["capacity"]

    flag_map = {
        "negative_passengers_on":  neg_on,
        "negative_passengers_off": neg_off,
        "negative_load":           neg_load,
        "non_positive_capacity":   bad_cap,
        "load_exceeds_capacity":   over_cap,
    }

    for label, mask in flag_map.items():
        count = mask.sum()
        report[label] = int(count)
        if count:
            flags[mask] = label
            print(f"  Flagged {count} rows: {label}  → kept, marked in 'quality_flag'")

    df = df.copy()
    df["quality_flag"] = flags
    total_flagged = (flags != "ok").sum()
    report["total_flagged"] = int(total_flagged)
    print(f"  Total flagged rows: {total_flagged} / {len(df)} "
          f"({100 * total_flagged / len(df):.1f}%)")
    return df, report


# ── 7. Feature engineering ────────────────────────────────────────────────────

def assign_time_of_day(hour: int) -> str:
    for label, (start, end) in TIME_BANDS.items():
        if start <= end:
            if start <= hour <= end:
                return label
        else:                        # wraps midnight (Night: 21–4)
            if hour >= start or hour <= end:
                return label
    return "Unknown"


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # occupancy_pct — safe division; capacity=0 already flagged above
    df["occupancy_pct"] = np.where(
        df["capacity"] > 0,
        (df["load"] / df["capacity"] * 100).round(2),
        np.nan,
    )

    # crowd_level — configurable thresholds from config.py
    def label_crowd(pct):
        if pd.isna(pct):
            return "Unknown"
        if pct < CROWD_LOW_THRESHOLD:
            return "Low"
        if pct < CROWD_HIGH_THRESHOLD:
            return "Medium"
        return "High"

    df["crowd_level"] = df["occupancy_pct"].apply(label_crowd)

    # is_weekend — derived from timestamp (authoritative source)
    # day_of_week in the CSV is 0=Mon…6=Sun (pandas convention)
    df["is_weekend"] = (df["timestamp"].dt.dayofweek >= 5).astype(int)

    # Verify the existing day_of_week column matches the timestamp
    dow_mismatch = (df["day_of_week"] != df["timestamp"].dt.dayofweek).sum()
    if dow_mismatch:
        print(f"  NOTE: {dow_mismatch} rows have day_of_week mismatching timestamp — "
              "using timestamp-derived value for is_weekend.")

    # time_of_day category
    df["time_of_day"] = df["timestamp"].dt.hour.apply(assign_time_of_day)

    # stop_progress — relative position of this stop within its trip
    # Requires knowing the max stop_sequence per trip.
    # LIMITATION: because trips are randomly shuffled in the synthetic data,
    # max_stop_sequence is computed per trip_id across the whole dataset.
    # In real data this should be computed per trip instance (trip_id + date).
    trip_max = df.groupby("trip_id")["stop_sequence"].transform("max")
    df["stop_progress"] = (df["stop_sequence"] / trip_max).round(4)

    # passenger_change
    df["passenger_change"] = df["passengers_on"] - df["passengers_off"]

    return df


# ── 8. Leakage-safe feature sets ─────────────────────────────────────────────

def build_feature_sets(df: pd.DataFrame) -> dict:
    """
    Returns a dict documenting which columns belong to each feature set.
    No data is split here — that happens in Phase 3 (train_regression.py).

    Feature Set A — Current-state analysis (crowd classification)
      May use load/occupancy_pct because we are describing the CURRENT bus.

    Feature Set B — Future-stop prediction (regression target: load)
      Must NOT use load, occupancy_pct, passengers_on, passengers_off of the
      TARGET stop, because those values are only known after arrival.

    LIMITATION (synthetic data): the dataset has no previous-stop occupancy
    column. In a real dataset you would lag load by one stop_sequence within
    each trip. That lag feature is documented here but cannot be computed
    without ordered, complete trip sequences — which the random synthetic
    data does not guarantee.
    """
    id_cols = ["trip_id", "route_id", "stop_id", "timestamp", "data_source", "quality_flag"]

    feature_set_a = {
        "description": "Current-state analysis — crowd level classification",
        "leakage_risk": "None — all features describe the current bus state",
        "features": [
            "stop_sequence", "stop_progress",
            "hour", "day_of_week", "is_weekend", "time_of_day",
            "load", "occupancy_pct", "passenger_change",
            "passengers_on", "passengers_off",
        ],
        "target": "crowd_level",
        "id_cols": id_cols,
    }

    feature_set_b = {
        "description": "Future-stop prediction — regression target is load at next stop",
        "leakage_risk": (
            "load, occupancy_pct, passengers_on, passengers_off are EXCLUDED "
            "because they are only known after the bus reaches the stop."
        ),
        "features": [
            "stop_sequence", "stop_progress",
            "hour", "day_of_week", "is_weekend", "time_of_day",
            "passenger_change",   # net change at PREVIOUS stop (safe if lagged)
        ],
        "target": "load",
        "known_limitation": (
            "Synthetic data lacks ordered trip sequences, so a proper "
            "previous-stop lag feature cannot be computed. Phase 3 will "
            "use stop_sequence and temporal features as proxies."
        ),
        "id_cols": id_cols,
    }

    return {"feature_set_A": feature_set_a, "feature_set_B": feature_set_b}


# ── 9. Validation checks ──────────────────────────────────────────────────────

def run_validation(df: pd.DataFrame) -> None:
    errors = []

    # occupancy_pct must be in [0, 100] for valid rows
    valid = df[df["quality_flag"] == "ok"]
    oob = valid[(valid["occupancy_pct"] < 0) | (valid["occupancy_pct"] > 100)]
    if not oob.empty:
        errors.append(f"occupancy_pct out of [0,100] for {len(oob)} 'ok' rows")

    # crowd_level must only contain known labels
    valid_labels = {"Low", "Medium", "High", "Unknown"}
    bad_labels = set(df["crowd_level"].unique()) - valid_labels
    if bad_labels:
        errors.append(f"Unexpected crowd_level values: {bad_labels}")

    # stop_progress must be in (0, 1]
    bad_prog = df[(df["stop_progress"] <= 0) | (df["stop_progress"] > 1)]
    if not bad_prog.empty:
        errors.append(f"stop_progress out of (0,1] for {len(bad_prog)} rows")

    # is_weekend must be 0 or 1
    bad_wknd = df[~df["is_weekend"].isin([0, 1])]
    if not bad_wknd.empty:
        errors.append(f"is_weekend has non-binary values in {len(bad_wknd)} rows")

    if errors:
        print("\n  VALIDATION ERRORS:")
        for e in errors:
            print(f"    ✗ {e}")
        raise AssertionError("Validation failed — see errors above.")
    else:
        print("  All validation checks passed [OK]")


# ── 10. Save outputs ──────────────────────────────────────────────────────────

def save_outputs(df: pd.DataFrame, quality: dict, feature_sets: dict) -> None:
    os.makedirs(os.path.join(ROOT, PROCESSED_DIR), exist_ok=True)

    # features.csv
    features_path = os.path.join(ROOT, FEATURES_CSV)
    df.to_csv(features_path, index=False)
    print(f"\n  Saved features.csv   : {features_path}")

    # data_quality_report.txt
    report_path = os.path.join(ROOT, QUALITY_REPORT)
    crowd_dist = df["crowd_level"].value_counts().to_dict()
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("SmartBus AI — Data Quality Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Source file   : {RAW_DATA_FILE}\n")
        f.write(f"Final row count: {len(df)}\n")
        f.write(f"Final columns  : {len(df.columns)}\n\n")
        f.write("Missing / Imputed Values\n")
        f.write("-" * 30 + "\n")
        for k, v in quality["missing"].items():
            f.write(f"  {k}: {v}\n")
        f.write("\nDuplicate Rows Removed\n")
        f.write("-" * 30 + "\n")
        f.write(f"  {quality['duplicates']}\n\n")
        f.write("Impossible-Value Flags\n")
        f.write("-" * 30 + "\n")
        for k, v in quality["flags"].items():
            f.write(f"  {k}: {v}\n")
        f.write("\nCrowd-Level Distribution\n")
        f.write("-" * 30 + "\n")
        for label, count in sorted(crowd_dist.items()):
            pct = 100 * count / len(df)
            f.write(f"  {label:<10}: {count:>4}  ({pct:.1f}%)\n")
        f.write(textwrap.dedent(f"""
Crowd Thresholds (prototype -- not validated on real data)
----------------------------------------------------------
  Low    : occupancy_pct < {CROWD_LOW_THRESHOLD}%
  Medium : {CROWD_LOW_THRESHOLD}% <= occupancy_pct < {CROWD_HIGH_THRESHOLD}%
  High   : occupancy_pct >= {CROWD_HIGH_THRESHOLD}%
  (Edit src/config.py to change these values)
"""))
    print(f"  Saved quality report : {report_path}")

    # feature_columns.json
    fc_path = os.path.join(ROOT, FEATURE_COLUMNS)
    with open(fc_path, "w") as f:
        json.dump(feature_sets, f, indent=2)
    print(f"  Saved feature_columns.json : {fc_path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 60)
    print("SmartBus AI — Phase 2: Preprocessing & Feature Engineering")
    print("=" * 60)

    raw_path = os.path.join(ROOT, RAW_DATA_FILE)

    # Step 1 — Load
    df = load_data(raw_path)

    # Step 2 — Validate columns
    validate_columns(df)

    # Step 3 — Coerce types
    print("\n[Type coercion]")
    df = coerce_types(df)

    # Step 4 — Missing values
    print("\n[Missing values]")
    df, missing_report = handle_missing(df)

    # Step 5 — Duplicates
    print("\n[Duplicate check]")
    df, n_dupes = check_duplicates(df)

    # Step 6 — Impossible values
    print("\n[Impossible-value check]")
    df, flag_report = flag_impossible_values(df)

    # Step 7 — Feature engineering
    print("\n[Feature engineering]")
    df = engineer_features(df)
    print(f"  Generated features: occupancy_pct, crowd_level, is_weekend, "
          f"time_of_day, stop_progress, passenger_change")

    # Step 8 — Feature set documentation
    feature_sets = build_feature_sets(df)

    # Step 9 — Validation
    print("\n[Validation checks]")
    run_validation(df)

    # Step 10 — Save
    quality = {
        "missing":    missing_report,
        "duplicates": n_dupes,
        "flags":      flag_report,
    }
    save_outputs(df, quality, feature_sets)

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("PHASE 2 COMPLETE")
    print("=" * 60)
    print(f"  Final dataset      : {len(df):,} rows × {len(df.columns)} columns")
    print(f"  New columns added  : occupancy_pct, crowd_level, is_weekend, "
          f"time_of_day, stop_progress, passenger_change, quality_flag")
    print(f"\n  Crowd-level distribution:")
    for label, count in df["crowd_level"].value_counts().sort_index().items():
        bar = "|" * (count // 10)
        print(f"    {label:<10}: {count:>4}  {bar}")
    print(f"\n  NOTE: All metrics above are from SYNTHETIC data.")
    print(f"  Do NOT interpret them as real-world bus passenger behaviour.")
    print("=" * 60)


if __name__ == "__main__":
    main()
