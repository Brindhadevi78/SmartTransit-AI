"""
SmartBus AI -- Phase 8: Memory-Efficient AC Transit Sample
===========================================================
Reads the Feb 2019 Parquet file one row-group at a time (never loading all
3M rows at once), draws a stratified sample of ~40,000 records that preserves
diversity across routes, stops, service dates, hours, and weekday/weekend,
then saves the sample for downstream training.

The original raw Parquet is NOT modified.

Run from smartbus_ai/:
    python src/sample_real_data.py

Output:
    data/processed/real/ac_transit_sample_40k.csv
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa

warnings.filterwarnings("ignore")

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_PQ     = os.path.join(ROOT, "data", "raw", "real", "ac_transit_2019_02.parquet")
OUT_CSV    = os.path.join(ROOT, "data", "processed", "real", "ac_transit_sample_40k.csv")

# Columns we actually need — Parquet lets us read only these
KEEP_COLS  = ["route_id", "stop_id", "event_timestamp", "service_date",
              "boardings", "alightings", "passenger_load",
              "latitude", "longitude", "door_lift_flags_possibly"]

TARGET_N   = 40_000
RANDOM_SEED = 42


def _time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive hour, day_of_week, is_weekend, time_of_day from event_timestamp."""
    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], errors="coerce")
    df["service_date"]    = pd.to_datetime(df["service_date"],    errors="coerce")
    df["hour"]        = df["event_timestamp"].dt.hour
    df["day_of_week"] = df["event_timestamp"].dt.dayofweek
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)

    def _tod(h):
        if 5 <= h <= 11:  return "Morning"
        if 12 <= h <= 16: return "Afternoon"
        if 17 <= h <= 20: return "Evening"
        return "Night"
    df["time_of_day"] = df["hour"].apply(_tod)
    return df


def _quality_flag(df: pd.DataFrame) -> pd.DataFrame:
    bad = (df["boardings"] < 0) | (df["alightings"] < 0) | (df["passenger_load"] < 0)
    df["quality_flag"] = np.where(bad, "invalid_counts", "ok")
    return df


def sample_parquet_stratified(pq_path: str, target_n: int, seed: int) -> pd.DataFrame:
    """
    Strategy: two-pass stratified sampling without loading the full file.

    Pass 1 (metadata only): count rows per row-group to compute per-group quota.
    Pass 2 (row-group by row-group): read only KEEP_COLS, apply a within-group
    stratified sample proportional to the group's share of target_n.

    Within each row-group we stratify by (route_id, hour_bin, is_weekend) to
    preserve diversity. If a stratum has fewer rows than its quota, all rows
    are kept.
    """
    rng = np.random.default_rng(seed)
    pf  = pq.ParquetFile(pq_path)
    meta = pf.metadata
    n_groups = meta.num_row_groups
    total_rows = meta.num_rows

    print(f"  Parquet: {n_groups} row groups, {total_rows:,} total rows")
    print(f"  Target sample: {target_n:,}")
    print(f"  Reading {len(KEEP_COLS)} columns per row-group (not all 11)")

    # Per-group row counts from metadata (no data read)
    group_sizes = [meta.row_group(i).num_rows for i in range(n_groups)]

    chunks = []
    collected = 0

    for g_idx in range(n_groups):
        g_size  = group_sizes[g_idx]
        # Proportional quota for this group
        quota   = max(1, int(round(target_n * g_size / total_rows)))

        # Read only needed columns
        table   = pf.read_row_group(g_idx, columns=KEEP_COLS)
        df_g    = table.to_pandas()

        # Drop null stop_id rows
        df_g    = df_g.dropna(subset=["stop_id"])
        df_g["stop_id"]  = df_g["stop_id"].astype(str)
        df_g["route_id"] = df_g["route_id"].astype(str)

        # Derive hour and weekend for stratification key
        df_g["event_timestamp"] = pd.to_datetime(df_g["event_timestamp"], errors="coerce")
        df_g["_hour"]       = df_g["event_timestamp"].dt.hour
        df_g["_is_weekend"] = (df_g["event_timestamp"].dt.dayofweek >= 5).astype(int)
        # Coarse hour bin (0-5, 6-9, 10-13, 14-17, 18-21, 22-23)
        df_g["_hbin"]       = pd.cut(df_g["_hour"],
                                     bins=[-1, 5, 9, 13, 17, 21, 23],
                                     labels=["night","am_peak","midday","pm_peak","evening","late"])
        df_g["_strat_key"]  = (df_g["route_id"].astype(str) + "_" +
                                df_g["_hbin"].astype(str) + "_" +
                                df_g["_is_weekend"].astype(str))

        if len(df_g) <= quota:
            sampled = df_g
        else:
            # Stratified sample: allocate quota proportionally across strata
            strat_counts = df_g["_strat_key"].value_counts()
            sampled_parts = []
            remaining_quota = quota
            for key, cnt in strat_counts.items():
                key_quota = max(1, int(round(quota * cnt / len(df_g))))
                key_quota = min(key_quota, cnt, remaining_quota)
                if key_quota <= 0:
                    continue
                mask = df_g["_strat_key"] == key
                part = df_g[mask]
                if len(part) <= key_quota:
                    sampled_parts.append(part)
                else:
                    idx = rng.choice(len(part), size=key_quota, replace=False)
                    sampled_parts.append(part.iloc[idx])
                remaining_quota -= key_quota
                if remaining_quota <= 0:
                    break
            sampled = pd.concat(sampled_parts, ignore_index=True) if sampled_parts else df_g.head(quota)

        # Drop helper columns
        sampled = sampled.drop(columns=["_hour", "_is_weekend", "_hbin", "_strat_key"],
                               errors="ignore")
        chunks.append(sampled)
        collected += len(sampled)

        if (g_idx + 1) % 10 == 0 or g_idx == n_groups - 1:
            print(f"  Row group {g_idx+1}/{n_groups} processed — "
                  f"collected so far: {collected:,}")

    df = pd.concat(chunks, ignore_index=True)
    print(f"\n  Raw collected: {len(df):,}")

    # Final trim to exactly target_n if over
    if len(df) > target_n:
        df = df.sample(n=target_n, random_state=seed).reset_index(drop=True)
    print(f"  Final sample size: {len(df):,}")
    return df


def main():
    print("=" * 60)
    print("SmartBus AI -- Phase 8: AC Transit Stratified Sample")
    print("=" * 60)

    if not os.path.exists(RAW_PQ):
        print(f"FATAL: Raw Parquet not found at {RAW_PQ}")
        print("Run src/download_real_data.py first.")
        sys.exit(1)

    # Check if sample already exists
    if os.path.exists(OUT_CSV):
        existing = pd.read_csv(OUT_CSV, nrows=1)
        n_existing = sum(1 for _ in open(OUT_CSV, encoding="utf-8")) - 1
        print(f"Sample already exists: {OUT_CSV} ({n_existing:,} rows)")
        print("Delete it to re-sample. Exiting.")
        return

    df = sample_parquet_stratified(RAW_PQ, TARGET_N, RANDOM_SEED)

    # Apply time features and quality flag
    df = _time_features(df)
    df = _quality_flag(df)

    # Remove exact duplicates
    key_cols = ["route_id", "stop_id", "event_timestamp"]
    n_before = len(df)
    df = df.drop_duplicates(subset=key_cols).reset_index(drop=True)
    if len(df) < n_before:
        print(f"  Removed {n_before - len(df)} duplicates")

    # Sort
    df = df.sort_values(["service_date", "route_id", "event_timestamp"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False, encoding="utf-8")

    print(f"\nSample saved: {OUT_CSV}")
    print(f"Shape       : {df.shape}")
    print(f"Routes      : {df['route_id'].nunique()}")
    print(f"Stops       : {df['stop_id'].nunique()}")
    print(f"Service days: {df['service_date'].nunique()}")
    print(f"Weekend rows: {df['is_weekend'].sum():,} ({df['is_weekend'].mean()*100:.1f}%)")
    print(f"Hour range  : {df['hour'].min()} - {df['hour'].max()}")
    print(f"Quality ok  : {(df['quality_flag']=='ok').sum():,}")
    print(f"\nBoardings   : min={df['boardings'].min()} max={df['boardings'].max()} "
          f"mean={df['boardings'].mean():.3f}")
    print(f"Alightings  : min={df['alightings'].min()} max={df['alightings'].max()} "
          f"mean={df['alightings'].mean():.3f}")
    print(f"Load        : min={df['passenger_load'].min()} max={df['passenger_load'].max()} "
          f"mean={df['passenger_load'].mean():.3f}")


if __name__ == "__main__":
    main()
