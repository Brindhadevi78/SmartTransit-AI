"""
SmartBus AI -- Phase 8: Coimbatore Local Prototype Dataset
===========================================================
Generates a clearly labelled SYNTHETIC prototype dataset for Coimbatore,
Tamil Nadu. All route names, stop names, passenger counts, and coordinates
are SIMULATED for demonstration purposes only.

No official route numbers, real schedules, verified coordinates, or actual
passenger counts are claimed. This dataset exists solely to demonstrate the
SmartBus AI pipeline in a local context.

Run from smartbus_ai/:
    python src/generate_local_data.py

Outputs:
    data/processed/local/coimbatore_routes.csv
    data/processed/local/coimbatore_stops.csv
    data/processed/local/coimbatore_smartbus_dataset.csv
"""

import os
import numpy as np
import pandas as pd

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_DIR  = os.path.join(ROOT, "data", "processed", "local")
RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Route definitions
# Prototype routes inspired by major Coimbatore corridors.
# Route numbers, names, and stop counts are SIMULATED.
# ---------------------------------------------------------------------------
ROUTES = [
    {"route_id": "CBE-1",  "route_name": "Gandhipuram - Ukkadam",        "n_stops": 14, "bus_capacity": 60, "base_demand": 0.55},
    {"route_id": "CBE-2",  "route_name": "Gandhipuram - RS Puram",       "n_stops": 10, "bus_capacity": 60, "base_demand": 0.50},
    {"route_id": "CBE-3",  "route_name": "Gandhipuram - Peelamedu",      "n_stops": 16, "bus_capacity": 60, "base_demand": 0.60},
    {"route_id": "CBE-4",  "route_name": "Gandhipuram - Singanallur",    "n_stops": 18, "bus_capacity": 60, "base_demand": 0.65},
    {"route_id": "CBE-5",  "route_name": "Gandhipuram - Saibaba Colony", "n_stops": 12, "bus_capacity": 60, "base_demand": 0.45},
    {"route_id": "CBE-6",  "route_name": "Ukkadam - Peelamedu",          "n_stops": 15, "bus_capacity": 60, "base_demand": 0.50},
    {"route_id": "CBE-7",  "route_name": "RS Puram - Singanallur",       "n_stops": 13, "bus_capacity": 60, "base_demand": 0.55},
    {"route_id": "CBE-8",  "route_name": "Gandhipuram - Kovaipudur",     "n_stops": 20, "bus_capacity": 60, "base_demand": 0.40},
    {"route_id": "CBE-9",  "route_name": "Peelamedu - Ukkadam",          "n_stops": 17, "bus_capacity": 60, "base_demand": 0.48},
    {"route_id": "CBE-10", "route_name": "Gandhipuram - Vadavalli",      "n_stops": 11, "bus_capacity": 60, "base_demand": 0.42},
]

# ---------------------------------------------------------------------------
# Stop name pools per route (simulated locality names)
# ---------------------------------------------------------------------------
STOP_POOLS = {
    "CBE-1":  ["Gandhipuram Bus Stand", "Town Hall", "Cross Cut Road", "Oppanakara Street",
               "Katcheri Road", "Nehru Street", "Big Bazaar Street", "Sathy Road Junction",
               "Variety Hall Road", "Lakshmi Mills", "Mettupalayam Road", "Perur Road",
               "Ukkadam Bus Stand", "Ukkadam Market"],
    "CBE-2":  ["Gandhipuram Bus Stand", "Avinashi Road", "Trichy Road Junction",
               "Sivasamy Road", "Bharathi Park", "DB Road", "Race Course",
               "RS Puram Market", "Cowley Brown Road", "RS Puram Bus Stop"],
    "CBE-3":  ["Gandhipuram Bus Stand", "Avinashi Road", "Hopes College",
               "Nava India", "Tidel Park", "Peelamedu Junction", "Airport Road",
               "Codissia", "Suguna Kalyana Mandapam", "Peelamedu Bus Stop",
               "Neelikonampalayam", "Kalapatti Road", "Selvapuram", "Peelamedu Market",
               "Avinashi Road End", "Peelamedu Final"],
    "CBE-4":  ["Gandhipuram Bus Stand", "Avinashi Road", "Hopes College",
               "Nava India", "Tidel Park", "Peelamedu Junction", "Ramanathapuram",
               "Ondipudur", "Singanallur Junction", "Singanallur Market",
               "Singanallur Bus Stop", "Lakshmi Nagar", "Nehru Nagar",
               "Singanallur Lake", "Singanallur Final", "Vellalore Road",
               "Vellalore Junction", "Singanallur End"],
    "CBE-5":  ["Gandhipuram Bus Stand", "Saibaba Colony Junction", "Saibaba Colony Market",
               "Saibaba Colony Park", "Saibaba Colony School", "Saibaba Colony Hospital",
               "Saibaba Colony End", "Saibaba Colony North", "Saibaba Colony South",
               "Saibaba Colony West", "Saibaba Colony East", "Saibaba Colony Final"],
    "CBE-6":  ["Ukkadam Bus Stand", "Ukkadam Market", "Perur Road", "Lakshmi Mills",
               "Mettupalayam Road", "Sathy Road Junction", "Variety Hall Road",
               "Nehru Street", "Katcheri Road", "Oppanakara Street",
               "Cross Cut Road", "Town Hall", "Avinashi Road", "Peelamedu Junction",
               "Peelamedu Bus Stop"],
    "CBE-7":  ["RS Puram Bus Stop", "RS Puram Market", "Cowley Brown Road",
               "DB Road", "Bharathi Park", "Sivasamy Road", "Trichy Road Junction",
               "Avinashi Road", "Peelamedu Junction", "Ramanathapuram",
               "Ondipudur", "Singanallur Junction", "Singanallur Bus Stop"],
    "CBE-8":  ["Gandhipuram Bus Stand", "Saibaba Colony Junction", "Vadavalli Road",
               "Maruthamalai Road", "Siruvani Road", "Kovaipudur Junction",
               "Kovaipudur Market", "Kovaipudur School", "Kovaipudur Hospital",
               "Kovaipudur Park", "Kovaipudur North", "Kovaipudur South",
               "Kovaipudur West", "Kovaipudur East", "Kovaipudur Final",
               "Kovaipudur End", "Siruvani Dam Road", "Maruthamalai Temple Road",
               "Kovaipudur Terminus", "Kovaipudur Last Stop"],
    "CBE-9":  ["Peelamedu Bus Stop", "Peelamedu Market", "Peelamedu Junction",
               "Tidel Park", "Nava India", "Hopes College", "Avinashi Road",
               "Gandhipuram Bus Stand", "Town Hall", "Cross Cut Road",
               "Oppanakara Street", "Katcheri Road", "Nehru Street",
               "Big Bazaar Street", "Sathy Road Junction", "Lakshmi Mills",
               "Ukkadam Bus Stand"],
    "CBE-10": ["Gandhipuram Bus Stand", "Saibaba Colony Junction", "Vadavalli Road",
               "Vadavalli Market", "Vadavalli Junction", "Vadavalli School",
               "Vadavalli Hospital", "Vadavalli Park", "Vadavalli North",
               "Vadavalli South", "Vadavalli Final"],
}

# ---------------------------------------------------------------------------
# Demand multipliers
# ---------------------------------------------------------------------------
HOUR_DEMAND = {
    0: 0.05, 1: 0.03, 2: 0.02, 3: 0.02, 4: 0.05, 5: 0.15,
    6: 0.55, 7: 0.90, 8: 1.00, 9: 0.80, 10: 0.60, 11: 0.55,
    12: 0.65, 13: 0.70, 14: 0.60, 15: 0.65, 16: 0.75, 17: 0.95,
    18: 1.00, 19: 0.85, 20: 0.65, 21: 0.45, 22: 0.25, 23: 0.10,
}
WEEKEND_FACTOR = 0.70


def _demand_level(occ_pct: float) -> str:
    if occ_pct < 40:  return "Low"
    if occ_pct < 70:  return "Medium"
    return "High"


def build_routes_df() -> pd.DataFrame:
    rows = []
    for r in ROUTES:
        rows.append({
            "route_id":    r["route_id"],
            "route_name":  r["route_name"],
            "n_stops":     r["n_stops"],
            "bus_capacity":r["bus_capacity"],
            "base_demand": r["base_demand"],
            "data_source": "synthetic_prototype_coimbatore",
        })
    return pd.DataFrame(rows)


def build_stops_df() -> pd.DataFrame:
    rows = []
    # Coimbatore city centre approximate lat/lon
    BASE_LAT, BASE_LON = 11.0168, 76.9558
    rng = np.random.default_rng(RANDOM_SEED)
    seen = {}
    for r in ROUTES:
        stops = STOP_POOLS[r["route_id"]]
        for seq, name in enumerate(stops, start=1):
            key = name
            if key not in seen:
                lat = BASE_LAT + rng.uniform(-0.12, 0.12)
                lon = BASE_LON + rng.uniform(-0.12, 0.12)
                seen[key] = (round(lat, 5), round(lon, 5))
            lat, lon = seen[key]
            rows.append({
                "stop_id":     f"{r['route_id']}-S{seq:02d}",
                "stop_name":   name,
                "route_id":    r["route_id"],
                "stop_sequence": seq,
                "latitude":    lat,
                "longitude":   lon,
                "data_source": "synthetic_prototype_coimbatore",
            })
    return pd.DataFrame(rows)


def build_dataset(stops_df: pd.DataFrame) -> pd.DataFrame:
    """
    Generate one record per (route, stop, service_date, trip_within_day).
    Passenger counts are SIMULATED using demand multipliers.
    Occupancy is logically consistent: load evolves stop-by-stop within a trip.
    All values are clearly labelled synthetic.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    # 28 days: 4 weeks of February 2019 (to match AC Transit partition)
    dates = pd.date_range("2019-02-01", "2019-02-28", freq="D")
    # Trips per day per route: 3 on weekdays, 2 on weekends
    TRIPS_PER_DAY_WD = 3
    TRIPS_PER_DAY_WE = 2
    # Trip departure hours (approximate)
    TRIP_HOURS_WD = [7, 12, 17]
    TRIP_HOURS_WE = [9, 15]

    records = []

    for r in ROUTES:
        route_id   = r["route_id"]
        capacity   = r["bus_capacity"]
        base_dem   = r["base_demand"]
        stops      = stops_df[stops_df["route_id"] == route_id].sort_values("stop_sequence")

        for date in dates:
            dow        = date.dayofweek
            is_weekend = int(dow >= 5)
            wknd_f     = WEEKEND_FACTOR if is_weekend else 1.0
            trip_hours = TRIP_HOURS_WE if is_weekend else TRIP_HOURS_WD

            for trip_num, dep_hour in enumerate(trip_hours, start=1):
                # Starting load: 0-5 passengers already on at terminus
                load = int(rng.integers(0, 6))

                for _, stop_row in stops.iterrows():
                    seq        = stop_row["stop_sequence"]
                    n_stops    = r["n_stops"]
                    stop_prog  = seq / n_stops

                    # Demand varies by hour and stop position
                    hour_f     = HOUR_DEMAND.get(dep_hour, 0.5)
                    # Boardings peak in first half, alightings in second half
                    board_f    = max(0.0, 1.0 - stop_prog * 0.8)
                    alight_f   = min(1.0, stop_prog * 1.2)

                    mean_board = base_dem * hour_f * wknd_f * board_f * capacity * 0.15
                    mean_alight= base_dem * hour_f * wknd_f * alight_f * capacity * 0.12

                    boardings  = int(max(0, rng.poisson(max(0.01, mean_board))))
                    alightings = int(max(0, min(load, rng.poisson(max(0.01, mean_alight)))))

                    # Update load (cannot exceed capacity or go below 0)
                    load = int(np.clip(load + boardings - alightings, 0, capacity))

                    occ_pct    = round(load / capacity * 100, 2)
                    demand_lvl = _demand_level(occ_pct)

                    # Actual event hour: departure hour + ~2 min per stop
                    event_hour = dep_hour
                    event_min  = (seq - 1) * 2
                    if event_min >= 60:
                        event_hour = min(23, dep_hour + event_min // 60)
                        event_min  = event_min % 60

                    def _tod(h):
                        if 5 <= h <= 11:  return "Morning"
                        if 12 <= h <= 16: return "Afternoon"
                        if 17 <= h <= 20: return "Evening"
                        return "Night"

                    records.append({
                        "route_id":           route_id,
                        "route_name":         r["route_name"],
                        "stop_id":            stop_row["stop_id"],
                        "stop_name":          stop_row["stop_name"],
                        "stop_sequence":      seq,
                        "event_date":         date.date(),
                        "hour":               event_hour,
                        "day_of_week":        dow,
                        "is_weekend":         is_weekend,
                        "time_of_day":        _tod(event_hour),
                        "boardings":          boardings,
                        "alightings":         alightings,
                        "passenger_load":     load,
                        "bus_capacity":       capacity,
                        "occupancy_pct":      occ_pct,
                        "demand_level":       demand_lvl,
                        "trip_id":            f"{route_id}-{date.strftime('%Y%m%d')}-T{trip_num}",
                        "data_source":        "synthetic_prototype_coimbatore",
                    })

    df = pd.DataFrame(records)
    return df


def main():
    print("=" * 60)
    print("SmartBus AI -- Coimbatore Local Prototype Dataset")
    print("DISCLAIMER: All data is SYNTHETIC. No real routes, stops,")
    print("schedules, or passenger counts are represented.")
    print("=" * 60)

    os.makedirs(LOCAL_DIR, exist_ok=True)

    routes_df = build_routes_df()
    stops_df  = build_stops_df()
    dataset   = build_dataset(stops_df)

    # Validation checks
    assert (dataset["boardings"] >= 0).all(),      "Negative boardings found"
    assert (dataset["alightings"] >= 0).all(),     "Negative alightings found"
    assert (dataset["passenger_load"] >= 0).all(), "Negative load found"
    assert (dataset["occupancy_pct"] <= 100).all(),"Occupancy > 100% found"
    assert (dataset["occupancy_pct"] >= 0).all(),  "Negative occupancy found"
    # Verify load consistency: load = prev_load + boardings - alightings
    for tid, grp in dataset.groupby("trip_id"):
        grp = grp.sort_values("stop_sequence")
        loads = grp["passenger_load"].values
        boards = grp["boardings"].values
        alights = grp["alightings"].values
        for i in range(1, len(grp)):
            expected = int(np.clip(loads[i-1] + boards[i] - alights[i], 0, 60))
            assert loads[i] == expected, f"Load inconsistency in trip {tid} stop {i}"
    print("  All consistency checks passed.")

    routes_path  = os.path.join(LOCAL_DIR, "coimbatore_routes.csv")
    stops_path   = os.path.join(LOCAL_DIR, "coimbatore_stops.csv")
    dataset_path = os.path.join(LOCAL_DIR, "coimbatore_smartbus_dataset.csv")

    routes_df.to_csv(routes_path,  index=False, encoding="utf-8")
    stops_df.to_csv(stops_path,    index=False, encoding="utf-8")
    dataset.to_csv(dataset_path,   index=False, encoding="utf-8")

    print(f"\nRoutes saved  : {routes_path}  ({len(routes_df)} routes)")
    print(f"Stops saved   : {stops_path}  ({len(stops_df)} stops)")
    print(f"Dataset saved : {dataset_path}  ({len(dataset):,} rows)")
    print(f"\nDataset shape : {dataset.shape}")
    print(f"Trips         : {dataset['trip_id'].nunique()}")
    print(f"Date range    : {dataset['event_date'].min()} to {dataset['event_date'].max()}")
    print(f"Demand levels : {dataset['demand_level'].value_counts().to_dict()}")
    print(f"Occ pct range : {dataset['occupancy_pct'].min():.1f}% - {dataset['occupancy_pct'].max():.1f}%")
    print(f"\nNOTE: Strong model scores on this data reflect simulated")
    print(f"patterns only. Real-world accuracy is not established.")


if __name__ == "__main__":
    main()
