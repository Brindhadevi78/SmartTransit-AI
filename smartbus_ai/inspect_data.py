"""
SmartBus AI — Step 1: Data Inspection
Tries to download a small sample of the Chicago CTA Bus Ridership dataset.
Falls back to a clearly labelled synthetic dataset if download fails.
"""

import os
import io
import requests
import pandas as pd
import numpy as np

RAW_DIR = os.path.join(os.path.dirname(__file__), "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Attempt to fetch a real public dataset (Chicago CTA — Socrata API)
#    Endpoint returns stop-level daily boardings; we request only 500 rows.
# ---------------------------------------------------------------------------
CTA_URL = (
    "https://data.cityofchicago.org/resource/mq3i-nnqe.csv"
    "?$limit=500&$order=service_date DESC"
)
REAL_PATH = os.path.join(RAW_DIR, "cta_ridership_sample.csv")
SYNTH_PATH = os.path.join(RAW_DIR, "synthetic_bus_sample.csv")

def try_download_real() -> pd.DataFrame | None:
    print("Attempting to download CTA Bus Ridership sample (500 rows)...")
    try:
        resp = requests.get(CTA_URL, timeout=15)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        df.to_csv(REAL_PATH, index=False)
        print(f"  Saved to {REAL_PATH}")
        return df
    except Exception as exc:
        print(f"  Download failed: {exc}")
        return None


def make_synthetic() -> pd.DataFrame:
    """
    Clearly labelled synthetic dataset.
    Columns mirror what a real stop-level bus dataset would contain.
    NOT real-world data — for pipeline testing only.
    """
    print("\n[SYNTHETIC DATA] Generating clearly labelled synthetic dataset...")
    rng = np.random.default_rng(42)
    n = 500
    stops = [f"STOP_{i:03d}" for i in range(1, 21)]
    routes = ["R10", "R20", "R30"]

    df = pd.DataFrame({
        "trip_id":          rng.integers(1000, 1050, n).astype(str),
        "route_id":         rng.choice(routes, n),
        "stop_id":          rng.choice(stops, n),
        "stop_sequence":    rng.integers(1, 20, n),
        "timestamp":        pd.date_range("2024-01-01", periods=n, freq="5min"),
        "passengers_on":    rng.integers(0, 30, n),
        "passengers_off":   rng.integers(0, 20, n),
        "load":             rng.integers(0, 80, n),   # occupancy proxy
        "capacity":         np.full(n, 80),
        "day_of_week":      pd.date_range("2024-01-01", periods=n, freq="5min").day_of_week,
        "hour":             pd.date_range("2024-01-01", periods=n, freq="5min").hour,
    })
    df["data_source"] = "SYNTHETIC — not real-world data"
    df.to_csv(SYNTH_PATH, index=False)
    print(f"  Saved to {SYNTH_PATH}")
    return df


def inspect(df: pd.DataFrame, label: str) -> None:
    print(f"\n{'='*60}")
    print(f"DATASET: {label}")
    print(f"{'='*60}")
    print(f"Shape          : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"\nColumn names   :\n  {list(df.columns)}")
    print(f"\nData types:\n{df.dtypes.to_string()}")

    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("\nMissing values : none")
    else:
        print(f"\nMissing values :\n{missing.to_string()}")

    print(f"\nSample (first 3 rows):\n{df.head(3).to_string()}")

    num_cols = df.select_dtypes(include="number").columns.tolist()
    if num_cols:
        print(f"\nNumeric summary:\n{df[num_cols].describe().round(2).to_string()}")


def main():
    df = try_download_real()
    if df is not None:
        inspect(df, "CTA Bus Ridership (real, 500-row sample)")
    else:
        df = make_synthetic()
        inspect(df, "Synthetic Bus Dataset (NOT real-world data)")

    print("\n" + "="*60)
    print("INSPECTION COMPLETE")
    print("="*60)


if __name__ == "__main__":
    main()
