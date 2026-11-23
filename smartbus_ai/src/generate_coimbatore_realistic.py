"""
SmartTransit AI — Realistic Coimbatore Urban & Intercity Transit Generator
===========================================================================
Generates a realistic, highly calibrated transport dataset reflecting:
1. Bidirectional Corridors (Outbound LD-1..LD-5 and Inbound LD-1R..LD-5R)
2. Directional Peak Hour Flows:
   - Morning Peak (07:00-09:30): Inbound rush from suburban areas to city/work hubs.
   - Afternoon Peak (12:30-14:00): School & college dismissal surge.
   - Evening Peak (16:30-19:30): Massive Outbound rush from Gandhipuram & Ukkadam terminals (5 PM is High/Medium crowd).
3. Realistic Terminal Departure Loads:
   - Outbound peak buses start with 30-42 passengers boarding at Gandhipuram / Ukkadam.
4. Weekend Transit Patterns:
   - Friday evening student & worker surge.
   - Saturday morning and Sunday evening intercity surges.
5. Festival Surges:
   - Pongal Festival week (Jan 13-18) & Tamil New Year (Apr 13-16) with 1.6x-2.0x volume.
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_PATH = os.path.join(ROOT, "data", "processed", "local_v3", "coimbatore_longdistance_v3.csv")

RANDOM_SEED = 42
CAPACITY = 50
SIM_START = "2024-01-01"
SIM_DAYS = 120  # Jan 1 to Apr 29, 2024 (covers Pongal week, Tamil New Year, weekdays, weekends)

LOW_THRESHOLD = 40
HIGH_THRESHOLD = 70

# ---------------------------------------------------------------------------
# Corridors: Bidirectional (Outbound + Inbound Return)
# ---------------------------------------------------------------------------
BASE_CORRIDORS = [
    {
        "base_id": "LD-1",
        "route_name": "Gandhipuram-Karamadai",
        "stops": [
            "Gandhipuram Bus Stand",
            "Mettupalayam Road Junction [sim]",
            "Perur Chettipalayam [sim]",
            "Annur Road Junction [sim]",
            "Thudiyalur [sim]",
            "Karamadai Town [sim]",
            "Karamadai Bus Stand",
        ],
        "base_demand": 0.52,
    },
    {
        "base_id": "LD-2",
        "route_name": "Gandhipuram-Thondamuthur",
        "stops": [
            "Gandhipuram Bus Stand",
            "Saibaba Colony [sim]",
            "Vadavalli Junction [sim]",
            "Madukkarai Road [sim]",
            "Thondamuthur Town [sim]",
            "Thondamuthur Bus Stand",
        ],
        "base_demand": 0.48,
    },
    {
        "base_id": "LD-3",
        "route_name": "Gandhipuram-Valayar",
        "stops": [
            "Gandhipuram Bus Stand",
            "Ukkadam Bus Stand",
            "Podanur Junction [sim]",
            "Coimbatore South [sim]",
            "Madukkarai [sim]",
            "Ettimadai [sim]",
            "Walayar [sim]",
            "Valayar Check Post",
        ],
        "base_demand": 0.56,
    },
    {
        "base_id": "LD-4",
        "route_name": "Gandhipuram-Ukkadam-Somanur",
        "stops": [
            "Gandhipuram Bus Stand",
            "Ukkadam Bus Stand",
            "Singanallur [sim]",
            "Vellalore [sim]",
            "Karumathampatty [sim]",
            "Somanur Bus Stop",
        ],
        "base_demand": 0.50,
    },
    {
        "base_id": "LD-5",
        "route_name": "RailwayStation-Kinathukadavu",
        "stops": [
            "Coimbatore Railway Station",
            "Gandhipuram Bus Stand",
            "Ukkadam Bus Stand",
            "Podanur Junction [sim]",
            "Madukkarai [sim]",
            "Kinathukadavu Town [sim]",
            "Kinathukadavu Bus Stand",
        ],
        "base_demand": 0.50,
    },
]

# Build both Outbound and Inbound Corridors
CORRIDORS = []
for c in BASE_CORRIDORS:
    # Outbound (e.g. Gandhipuram -> Karamadai)
    CORRIDORS.append({
        "corridor_id": c["base_id"],
        "route_name": c["route_name"],
        "stops": c["stops"],
        "direction": "OUTBOUND",
        "base_demand": c["base_demand"],
    })
    # Inbound Return (e.g. Karamadai -> Gandhipuram)
    CORRIDORS.append({
        "corridor_id": f"{c['base_id']}R",
        "route_name": f"{c['route_name']} (Return)",
        "stops": list(reversed(c["stops"])),
        "direction": "INBOUND",
        "base_demand": c["base_demand"],
    })

# Operational departures throughout the entire day
ALL_TRIP_HOURS = [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]

# Real-world Coimbatore festival windows in Jan-Apr 2024
FESTIVAL_DATES = {
    # Pongal Season (Bhogi, Surya Pongal, Maatu Pongal, Kaanum Pongal)
    "2024-01-13": ("Pongal Eve", 1.65),
    "2024-01-14": ("Pongal Day 1", 1.85),
    "2024-01-15": ("Maatu Pongal", 1.95),
    "2024-01-16": ("Kaanum Pongal", 1.90),
    "2024-01-17": ("Post Pongal Return", 1.75),
    # Republic Day Weekend
    "2024-01-26": ("Holiday", 1.35),
    # Maha Shivaratri (Major pilgrimage to Isha / Poondi in Coimbatore)
    "2024-03-08": ("Maha Shivaratri", 1.60),
    # Tamil New Year & Vishu Weekend
    "2024-04-13": ("New Year Eve", 1.55),
    "2024-04-14": ("Tamil New Year", 1.70),
}

def get_tod(h):
    if 5 <= h <= 11: return "Morning"
    if 12 <= h <= 16: return "Afternoon"
    if 17 <= h <= 20: return "Evening"
    return "Night"

def get_demand_level(occ):
    if occ < LOW_THRESHOLD: return "Low"
    if occ < HIGH_THRESHOLD: return "Medium"
    return "High"

def generate_realistic_dataset():
    rng = np.random.default_rng(RANDOM_SEED)
    sim_dates = pd.date_range(SIM_START, periods=SIM_DAYS, freq="D")
    records = []

    print(f"Generating realistic dataset: {len(CORRIDORS)} corridors, {SIM_DAYS} days, {len(ALL_TRIP_HOURS)} departure hours...")

    for corridor in CORRIDORS:
        cid = corridor["corridor_id"]
        rname = corridor["route_name"]
        stops = corridor["stops"]
        direction = corridor["direction"]
        base_dem = corridor["base_demand"]
        n_stops = len(stops)

        for date in sim_dates:
            d_str = date.strftime("%Y-%m-%d")
            dow = date.dayofweek
            is_weekend = int(dow >= 5)

            # Check festival surge
            is_festival = 0
            fest_mult = 1.0
            if d_str in FESTIVAL_DATES:
                is_festival = 1
                fest_mult = FESTIVAL_DATES[d_str][1]

            # Weekend multiplier
            wknd_mult = 1.0
            if dow == 4:  # Friday evening rush
                wknd_mult = 1.15
            elif dow == 5:  # Saturday
                wknd_mult = 1.10
            elif dow == 6:  # Sunday
                wknd_mult = 1.12

            for trip_num, dep_hour in enumerate(ALL_TRIP_HOURS, start=1):
                trip_id = f"{cid}-{date.strftime('%Y%m%d')}-T{dep_hour:02d}"

                # Directional Peak Demand Factor
                # Morning (07:00-09:30): Inbound rush is HEAVY; Outbound is moderate
                # Evening (16:30-19:30): Outbound rush is HEAVY (5 PM!); Inbound is moderate
                if 7 <= dep_hour <= 9:
                    # Morning Peak
                    hour_factor = 0.95 if direction == "INBOUND" else 0.72
                elif 12 <= dep_hour <= 14:
                    # Afternoon School/College closing
                    hour_factor = 0.76
                elif 16 <= dep_hour <= 19:
                    # Evening Peak (5 PM, 6 PM, 7 PM)
                    hour_factor = 0.96 if direction == "OUTBOUND" else 0.74
                elif dep_hour == 6:
                    hour_factor = 0.55
                elif dep_hour in [10, 11, 15]:
                    hour_factor = 0.60
                elif dep_hour >= 20:
                    hour_factor = 0.50
                else:
                    hour_factor = 0.55

                # Adjust Sunday evening return into city
                if dow == 6 and dep_hour in [16, 17, 18, 19] and direction == "INBOUND":
                    hour_factor = 0.92

                # Starting load at terminal origin
                # For Outbound during evening peak: bus boards heavily at Gandhipuram / Ukkadam
                if direction == "OUTBOUND" and 16 <= dep_hour <= 19:
                    initial_load = int(rng.integers(22, 36))
                elif direction == "INBOUND" and 7 <= dep_hour <= 9:
                    initial_load = int(rng.integers(20, 32))
                elif is_festival:
                    initial_load = int(rng.integers(24, 38))
                else:
                    initial_load = int(rng.integers(6, 16))

                load = initial_load

                for seq, stop_name in enumerate(stops, start=1):
                    stop_id = f"{cid}-S{seq:02d}"
                    stop_prog = seq / n_stops

                    # Boarding & alighting flow along corridor
                    # First half: high boardings. Second half: high alightings.
                    # Terminus: everyone alights.
                    if seq == 1:
                        board_weight = 1.30
                        alight_weight = 0.05
                    elif seq == n_stops:
                        board_weight = 0.00
                        alight_weight = 1.00
                    else:
                        board_weight = max(0.08, 1.15 - stop_prog * 0.95)
                        alight_weight = min(0.95, stop_prog * 1.05)

                    # Major transit interchange hubs have extra boarding/alighting volume
                    if "Gandhipuram" in stop_name or "Ukkadam" in stop_name or "Railway" in stop_name:
                        board_weight = max(board_weight, 0.75)
                        alight_weight = max(alight_weight, 0.40)

                    # Calculate target boardings and alightings with Poisson distribution
                    mean_board = base_dem * hour_factor * wknd_mult * fest_mult * board_weight * 22.0
                    mean_alight = base_dem * hour_factor * wknd_mult * fest_mult * alight_weight * 18.0

                    load_before = load

                    # Alightings cannot exceed load_before
                    if seq == n_stops:
                        alightings = load_before
                    else:
                        raw_alight = int(rng.poisson(max(0.1, mean_alight)))
                        alightings = min(raw_alight, load_before)

                    load_mid = load_before - alightings
                    available_capacity = CAPACITY - load_mid

                    # Boardings limited by available capacity (with slight festival standing allowance)
                    max_allowed_board = available_capacity if not is_festival else (available_capacity + int(rng.integers(0, 5)))
                    raw_board = int(rng.poisson(max(0.1, mean_board)))
                    boardings = min(raw_board, max(0, max_allowed_board))
                    unserved_demand = max(0, raw_board - boardings)

                    load_after = int(np.clip(load_mid + boardings, 0, CAPACITY))
                    occ_pct = round(load_after / CAPACITY * 100.0, 1)
                    demand_lvl = get_demand_level(occ_pct)

                    event_min = (seq - 1) * 4
                    event_hour = min(23, dep_hour + event_min // 60)

                    records.append({
                        "corridor_id": cid,
                        "route_name": rname,
                        "bus_id": f"{cid}-BUS{(trip_num % 4) + 1:02d}",
                        "trip_id": trip_id,
                        "stop_id": stop_id,
                        "stop_name": stop_name,
                        "stop_sequence": seq,
                        "service_date": d_str,
                        "hour": event_hour,
                        "day_of_week": dow,
                        "is_weekend": is_weekend,
                        "time_of_day": get_tod(event_hour),
                        "load_before": load_before,
                        "alightings": alightings,
                        "boardings": boardings,
                        "load_after": load_after,
                        "unserved_demand": unserved_demand,
                        "bus_capacity": CAPACITY,
                        "occupancy_pct": occ_pct,
                        "demand_level": demand_lvl,
                        "data_source": "realistic_coimbatore_v3_calibrated",
                    })

                    load = load_after

    df = pd.DataFrame(records)
    print(f"Total rows generated: {len(df):,}")
    print(f"Corridors: {df['corridor_id'].unique()}")
    print("Demand Level distribution:")
    print(df['demand_level'].value_counts(normalize=True).round(3) * 100)

    # Save output
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved upgraded realistic dataset to {OUTPUT_PATH} ({os.path.getsize(OUTPUT_PATH) / (1024*1024):.2f} MB)")
    return df

if __name__ == "__main__":
    generate_realistic_dataset()
