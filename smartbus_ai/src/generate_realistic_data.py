"""
SmartBus AI - Phase 5: Realistic Synthetic Dataset Generator
Run from the smartbus_ai/ directory:
    python src/generate_realistic_data.py

Output: data/raw/synthetic_bus_realistic.csv

IMPORTANT
---------
This dataset is SYNTHETIC. Every pattern (rush hours, route demand,
weekend differences) is a configurable assumption chosen to make the
ML pipeline more meaningful. None of these patterns represent actual
Coimbatore or any other real bus network.

Design goals vs Phase 1 dataset
---------------------------------
Phase 1: 500 rows, occupancy assigned randomly per row (no trip continuity).
Phase 5: 5000-10000 rows, occupancy evolves consistently stop-by-stop within
         each trip, enabling genuine lag features and sequential prediction.
"""

import os
import sys
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# Configurable simulation parameters
# All assumptions are documented here. Edit to explore different scenarios.
# ---------------------------------------------------------------------------

RANDOM_SEED = 42

# Fleet
BUS_CAPACITY = 60          # seats per bus
N_TRIPS      = 300         # total trips to simulate
STOPS_PER_ROUTE = {        # number of stops on each route
    "R10": 15,
    "R20": 12,
    "R30": 18,
    "R40": 10,
}
DWELL_MINUTES = 3          # minutes between consecutive stops

# Simulation date range
START_DATE = "2024-01-01"
END_DATE   = "2024-01-28"  # 4 weeks gives weekday/weekend variety

# Rush-hour multipliers applied to base boarding demand
# Keys are (start_hour_inclusive, end_hour_inclusive)
RUSH_HOUR_MULTIPLIERS = {
    (7,  9):  2.2,   # morning peak
    (17, 19): 2.0,   # evening peak
    (12, 13): 1.3,   # lunch bump
}

# Base boarding demand per stop per route (passengers per stop, non-rush)
ROUTE_BASE_DEMAND = {
    "R10": 5.0,   # moderate demand
    "R20": 7.0,   # higher demand (busier corridor)
    "R30": 4.0,   # lower demand
    "R40": 6.0,
}

# Stop-level boarding multipliers (some stops are busier)
# Applied as a multiplier on top of route base demand.
# Stops not listed default to 1.0.
BUSY_STOP_MULTIPLIERS = {
    1:  1.8,   # terminus / major interchange
    2:  1.4,
    10: 1.6,   # mid-route hub
    15: 1.5,
    18: 1.7,   # near-terminus
}

# Alighting fraction: fraction of current occupancy that alights at each stop.
# Increases toward the end of the route (more people get off near terminus).
# Configurable as (base_fraction, end_boost_fraction, boost_from_progress).
ALIGHT_BASE_FRAC   = 0.18   # fraction of current occupancy that alights
ALIGHT_END_BOOST   = 0.25   # extra fraction added near end of route
ALIGHT_BOOST_FROM  = 0.75   # stop_progress threshold where boost kicks in

# Weekend demand reduction factor
WEEKEND_DEMAND_FACTOR = 0.65

# Noise level: std dev of Gaussian noise added to boarding demand
BOARDING_NOISE_STD = 1.5

# Initial occupancy at trip start (passengers already on at first stop)
INITIAL_OCC_RANGE = (0, 8)


# ---------------------------------------------------------------------------
# Helper: rush-hour multiplier for a given hour
# ---------------------------------------------------------------------------

def get_rush_multiplier(hour: int) -> float:
    for (start, end), mult in RUSH_HOUR_MULTIPLIERS.items():
        if start <= hour <= end:
            return mult
    return 1.0


def hour_to_time_of_day(hour: int) -> str:
    if 5 <= hour <= 11:
        return "Morning"
    if 12 <= hour <= 16:
        return "Afternoon"
    if 17 <= hour <= 20:
        return "Evening"
    return "Night"


# ---------------------------------------------------------------------------
# Core: simulate one trip
# ---------------------------------------------------------------------------

def simulate_trip(rng: np.random.Generator,
                  trip_id: int,
                  route_id: str,
                  start_time: pd.Timestamp,
                  is_weekend: bool) -> list[dict]:
    """
    Simulate a single bus trip stop-by-stop.
    Occupancy evolves as:
        occ_after = occ_before + boarded - alighted
    Constraints enforced at every stop:
        alighted  <= occ_before
        occ_after >= 0
        occ_after <= BUS_CAPACITY
    """
    n_stops      = STOPS_PER_ROUTE[route_id]
    base_demand  = ROUTE_BASE_DEMAND[route_id]
    hour         = start_time.hour
    day_of_week  = start_time.dayofweek   # 0=Mon, 6=Sun
    rush_mult    = get_rush_multiplier(hour)
    weekend_mult = WEEKEND_DEMAND_FACTOR if is_weekend else 1.0

    # Initial occupancy (passengers already on board at stop 1)
    occ = int(rng.integers(INITIAL_OCC_RANGE[0], INITIAL_OCC_RANGE[1] + 1))

    records = []
    current_time = start_time

    for seq in range(1, n_stops + 1):
        stop_id      = f"STOP_{seq:03d}"
        stop_progress = round(seq / n_stops, 4)

        # --- Boarding ---
        stop_mult   = BUSY_STOP_MULTIPLIERS.get(seq, 1.0)
        mean_board  = base_demand * rush_mult * weekend_mult * stop_mult
        noise       = rng.normal(0, BOARDING_NOISE_STD)
        boarded     = max(0, int(round(mean_board + noise)))
        # Cap boarding so bus does not exceed capacity
        boarded     = min(boarded, BUS_CAPACITY - occ)

        # --- Alighting ---
        alight_frac = ALIGHT_BASE_FRAC
        if stop_progress >= ALIGHT_BOOST_FROM:
            alight_frac += ALIGHT_END_BOOST
        mean_alight = occ * alight_frac
        alighted    = max(0, int(round(rng.normal(mean_alight,
                                                   max(0.5, mean_alight * 0.2)))))
        alighted    = min(alighted, occ)   # cannot alight more than on board

        occ_before = occ
        occ_after  = occ_before + boarded - alighted
        # Safety clamp (should not trigger with above logic, but defensive)
        occ_after  = max(0, min(BUS_CAPACITY, occ_after))

        records.append({
            "trip_id":          trip_id,
            "route_id":         route_id,
            "stop_id":          stop_id,
            "stop_sequence":    seq,
            "n_stops_in_trip":  n_stops,
            "timestamp":        current_time,
            "day_of_week":      day_of_week,
            "hour":             hour,
            "is_weekend":       int(is_weekend),
            "time_of_day":      hour_to_time_of_day(hour),
            "passengers_on":    boarded,
            "passengers_off":   alighted,
            "occ_before":       occ_before,
            "occ_after":        occ_after,
            "capacity":         BUS_CAPACITY,
            "stop_progress":    stop_progress,
            "data_source":      "SYNTHETIC-REALISTIC - not real-world data",
        })

        occ = occ_after
        current_time += pd.Timedelta(minutes=DWELL_MINUTES)

    return records


# ---------------------------------------------------------------------------
# Validation checks
# ---------------------------------------------------------------------------

def validate_dataset(df: pd.DataFrame) -> None:
    errors = []

    if (df["occ_after"] < 0).any():
        errors.append(f"occ_after < 0 in {(df['occ_after'] < 0).sum()} rows")
    if (df["occ_after"] > df["capacity"]).any():
        errors.append(f"occ_after > capacity in {(df['occ_after'] > df['capacity']).sum()} rows")
    if (df["passengers_on"] < 0).any():
        errors.append(f"passengers_on < 0 in {(df['passengers_on'] < 0).sum()} rows")
    if (df["passengers_off"] < 0).any():
        errors.append(f"passengers_off < 0 in {(df['passengers_off'] < 0).sum()} rows")
    if (df["passengers_off"] > df["occ_before"]).any():
        errors.append(f"passengers_off > occ_before in "
                      f"{(df['passengers_off'] > df['occ_before']).sum()} rows")

    # Occupancy transition check
    computed = df["occ_before"] + df["passengers_on"] - df["passengers_off"]
    mismatch = (computed != df["occ_after"]).sum()
    if mismatch:
        errors.append(f"occ_after != occ_before + on - off in {mismatch} rows")

    # Timestamps increase within each trip
    for trip_id, grp in df.groupby("trip_id"):
        grp_sorted = grp.sort_values("stop_sequence")
        if not grp_sorted["timestamp"].is_monotonic_increasing:
            errors.append(f"Timestamps not monotonic in trip {trip_id}")
            break

    if errors:
        print("  VALIDATION ERRORS:")
        for e in errors:
            print(f"    FAIL: {e}")
        raise AssertionError("Dataset validation failed.")
    else:
        print("  All validation checks passed [OK]")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("\n" + "=" * 60)
    print("SmartBus AI - Phase 5: Realistic Dataset Generator")
    print("=" * 60)
    print("NOTE: All patterns are configurable synthetic assumptions.")
    print("      They do NOT represent any real bus network.\n")

    rng = np.random.default_rng(RANDOM_SEED)

    # Generate trip start times spread across the date range
    date_range = pd.date_range(START_DATE, END_DATE, freq="D")
    # Distribute trips across days and hours (weighted toward daytime)
    raw_p = [0.03, 0.08, 0.10, 0.10, 0.08, 0.06,   # 5-10
              0.06, 0.05, 0.05, 0.05, 0.05, 0.05,   # 11-16
              0.06, 0.06, 0.04, 0.03, 0.02, 0.01]   # 17-22
    hour_p = [v / sum(raw_p) for v in raw_p]         # normalise to sum=1
    trip_hours = rng.choice(range(5, 23), size=N_TRIPS, p=hour_p)
    trip_dates  = rng.choice(date_range, size=N_TRIPS)
    trip_routes = rng.choice(list(STOPS_PER_ROUTE.keys()), size=N_TRIPS)

    all_records = []
    for i in range(N_TRIPS):
        date      = pd.Timestamp(trip_dates[i])
        hour      = int(trip_hours[i])
        minute    = int(rng.integers(0, 60))
        start_ts  = date.replace(hour=hour, minute=minute, second=0)
        is_wknd   = date.dayofweek >= 5
        trip_id   = 10000 + i

        records = simulate_trip(rng, trip_id, trip_routes[i], start_ts, is_wknd)
        all_records.extend(records)

    df = pd.DataFrame(all_records)
    df = df.sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)

    print(f"  Generated {len(df):,} records across {N_TRIPS} trips")
    print(f"  Routes: {sorted(df['route_id'].unique())}")
    print(f"  Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"  Capacity: {BUS_CAPACITY} seats")

    print("\n[Validation]")
    validate_dataset(df)

    # Save
    out_path = os.path.join(ROOT, "data", "raw", "synthetic_bus_realistic.csv")
    df.to_csv(out_path, index=False)
    print(f"\n  Saved: {out_path}")

    # Quick summary
    occ_pct = (df["occ_after"] / df["capacity"] * 100)
    print(f"\n  occ_after summary:")
    print(f"    mean={occ_pct.mean():.1f}%  "
          f"median={occ_pct.median():.1f}%  "
          f"max={occ_pct.max():.1f}%")
    print(f"  passengers_on  mean={df['passengers_on'].mean():.1f}")
    print(f"  passengers_off mean={df['passengers_off'].mean():.1f}")
    print(f"  Weekend rows: {df['is_weekend'].sum():,} / {len(df):,}")

    print("\n" + "=" * 60)
    print("GENERATION COMPLETE")
    print("=" * 60)
    return df


if __name__ == "__main__":
    main()
