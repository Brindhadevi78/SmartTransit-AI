"""
SmartBus AI -- Phase 10: Dataset Generation
=============================================
Produces two datasets:
  Dataset A: Anonymized benchmark from AC Transit APC sample (CC BY 4.0)
  Dataset B: Synthetic Coimbatore long-distance corridor prototype

Run from smartbus_ai/:
    python src/generate_phase10_datasets.py

Outputs:
    data/processed/real_v2/ac_transit_benchmark_anonymized.csv
    data/processed/real_v2/ac_transit_benchmark_provenance.txt
    data/processed/local_v2/coimbatore_longdistance_synthetic.csv
    reports/local_v2/phase10_generation_report.txt
    reports/local_v2/phase10_provenance.txt
"""

import os
import sys
import textwrap
import numpy as np
import pandas as pd
from datetime import datetime

ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_V2_DIR  = os.path.join(ROOT, "data", "processed", "real_v2")
LOCAL_V2_DIR = os.path.join(ROOT, "data", "processed", "local_v2")
REPORT_DIR   = os.path.join(ROOT, "reports", "local_v2")
SOURCE_40K   = os.path.join(ROOT, "data", "processed", "real", "ac_transit_sample_40k.csv")

RANDOM_SEED        = 42
CAPACITY           = 50
SIM_DAYS           = 90
SIM_START          = "2024-01-01"
BUSES_PER_CORRIDOR = 4
P10_LOW_THRESHOLD  = 40
P10_HIGH_THRESHOLD = 75

# ---------------------------------------------------------------------------
# Corridor definitions for Dataset B
# Terminal names are real Coimbatore localities.
# Intermediate stops are labelled [sim] and are entirely invented.
# No verified schedules, coordinates, or frequencies are claimed.
# ---------------------------------------------------------------------------
CORRIDORS = [
    {
        "corridor_id": "LD-1",
        "route_name":  "Gandhipuram-Karamadai",
        "stops": [
            "Gandhipuram Bus Stand",
            "Mettupalayam Road Junction [sim]",
            "Perur Chettipalayam [sim]",
            "Annur Road Junction [sim]",
            "Thudiyalur [sim]",
            "Karamadai Town [sim]",
            "Karamadai Bus Stand",
        ],
        "base_demand": 0.45,
    },
    {
        "corridor_id": "LD-2",
        "route_name":  "Gandhipuram-Thondamuthur",
        "stops": [
            "Gandhipuram Bus Stand",
            "Saibaba Colony [sim]",
            "Vadavalli Junction [sim]",
            "Madukkarai Road [sim]",
            "Thondamuthur Town [sim]",
            "Thondamuthur Bus Stand",
        ],
        "base_demand": 0.40,
    },
    {
        "corridor_id": "LD-3",
        "route_name":  "Gandhipuram-Valayar",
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
        "base_demand": 0.50,
    },
    {
        "corridor_id": "LD-4",
        "route_name":  "Ukkadam-Somanur",
        "stops": [
            "Ukkadam Bus Stand",
            "Singanallur [sim]",
            "Vellalore [sim]",
            "Karumathampatty [sim]",
            "Somanur Bus Stop",
        ],
        "base_demand": 0.38,
    },
    {
        "corridor_id": "LD-5",
        "route_name":  "RailwayStation-Kinathukadavu",
        "stops": [
            "Coimbatore Railway Station",
            "Gandhipuram Bus Stand",
            "Ukkadam Bus Stand",
            "Podanur Junction [sim]",
            "Madukkarai [sim]",
            "Kinathukadavu Town [sim]",
            "Kinathukadavu Bus Stand",
        ],
        "base_demand": 0.42,
    },
]

HOUR_DEMAND = {
    0: 0.04, 1: 0.02, 2: 0.02, 3: 0.02, 4: 0.05, 5: 0.18,
    6: 0.60, 7: 0.92, 8: 1.00, 9: 0.78, 10: 0.58, 11: 0.52,
    12: 0.62, 13: 0.68, 14: 0.58, 15: 0.64, 16: 0.76, 17: 0.94,
    18: 1.00, 19: 0.82, 20: 0.62, 21: 0.42, 22: 0.22, 23: 0.08,
}
WEEKEND_FACTOR = 0.68
TRIP_HOURS_WD  = [6, 9, 12, 16, 19]
TRIP_HOURS_WE  = [8, 12, 17]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _tod(h):
    if 5 <= h <= 11:  return "Morning"
    if 12 <= h <= 16: return "Afternoon"
    if 17 <= h <= 20: return "Evening"
    return "Night"


def _demand_level(occ_pct):
    if occ_pct < P10_LOW_THRESHOLD:  return "Low"
    if occ_pct < P10_HIGH_THRESHOLD: return "Medium"
    return "High"


def _guard_outputs():
    """Abort if any Phase 10 output already exists to prevent overwrites."""
    targets = [
        os.path.join(REAL_V2_DIR,  "ac_transit_benchmark_anonymized.csv"),
        os.path.join(REAL_V2_DIR,  "ac_transit_benchmark_provenance.txt"),
        os.path.join(LOCAL_V2_DIR, "coimbatore_longdistance_synthetic.csv"),
        os.path.join(REPORT_DIR,   "phase10_generation_report.txt"),
        os.path.join(REPORT_DIR,   "phase10_provenance.txt"),
    ]
    existing = [p for p in targets if os.path.exists(p)]
    if existing:
        print("ERROR: Phase 10 outputs already exist. Remove them manually before rerunning.")
        for p in existing:
            print(" ", p)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Dataset A -- Anonymized AC Transit benchmark
# Source columns (confirmed from ac_transit_sample_40k.csv):
#   route_id(int64), stop_id(int64), event_timestamp(object),
#   service_date(object), boardings(int64), alightings(int64),
#   passenger_load(int64), latitude(float64), longitude(float64),
#   door_lift_flags_possibly(int64), hour(int64), day_of_week(int64),
#   is_weekend(int64), time_of_day(object), quality_flag(object)
# ---------------------------------------------------------------------------
def build_dataset_a():
    """
    Load the 40k AC Transit sample and produce an anonymized benchmark.
    - route_id and stop_id replaced with consistent generic IDs (R0001, S0001).
    - All observed measurements preserved unchanged.
    - No trip_id, bus_id, capacity, or stop_sequence invented.
    - Missing values kept as-is (source has zero nulls).
    - data_source column added.
    Returns: (df_out, route_map, stop_map)
    """
    df = pd.read_csv(SOURCE_40K)

    # Consistent mapping: sort originals so mapping is deterministic
    route_map = {orig: "R{:04d}".format(i + 1)
                 for i, orig in enumerate(sorted(df["route_id"].unique()))}
    stop_map  = {orig: "S{:04d}".format(i + 1)
                 for i, orig in enumerate(sorted(df["stop_id"].unique()))}

    out = df.copy()
    out["route_id"] = out["route_id"].map(route_map)
    out["stop_id"]  = out["stop_id"].map(stop_map)
    out["data_source"] = (
        "ac_transit_apc_feb2019_anonymized_CC_BY_4.0_somemone_huggingface"
    )

    col_order = [
        "route_id", "stop_id",
        "event_timestamp", "service_date",
        "boardings", "alightings", "passenger_load",
        "latitude", "longitude",
        "door_lift_flags_possibly",
        "hour", "day_of_week", "is_weekend", "time_of_day",
        "quality_flag", "data_source",
    ]
    return out[col_order], route_map, stop_map


# ---------------------------------------------------------------------------
# Dataset B -- Coimbatore long-distance synthetic prototype
# ---------------------------------------------------------------------------
def build_dataset_b():
    """
    Simulate 90 days across 5 corridors, 4 buses each, capacity=50.
    Passenger-flow rules enforced at every stop:
        load_after = load_before - alightings + boardings
        alightings  <= load_before
        boardings   <= CAPACITY - (load_before - alightings)
        load_after  in [0, CAPACITY]
        unserved_demand = max(0, raw_demand - boardings)
        occupancy_pct   = load_after / CAPACITY * 100
        demand_level    derived from occupancy_pct
    All values are SIMULATED. No real schedules or counts are claimed.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    sim_dates = pd.date_range(SIM_START, periods=SIM_DAYS, freq="D")
    records = []

    for corridor in CORRIDORS:
        cid        = corridor["corridor_id"]
        route_name = corridor["route_name"]
        stops      = corridor["stops"]
        n_stops    = len(stops)
        base_dem   = corridor["base_demand"]

        for bus_num in range(1, BUSES_PER_CORRIDOR + 1):
            bus_id = "{}-BUS{:02d}".format(cid, bus_num)

            for date in sim_dates:
                dow        = date.dayofweek
                is_weekend = int(dow >= 5)
                wknd_f     = WEEKEND_FACTOR if is_weekend else 1.0
                trip_hours = TRIP_HOURS_WE if is_weekend else TRIP_HOURS_WD

                for trip_num, dep_hour in enumerate(trip_hours, start=1):
                    trip_id = "{}-{}-T{}".format(
                        bus_id, date.strftime("%Y%m%d"), trip_num)
                    # Small random starting load (passengers already on board)
                    load = int(rng.integers(0, 4))

                    for seq, stop_name in enumerate(stops, start=1):
                        stop_id   = "{}-S{:02d}".format(cid, seq)
                        stop_prog = seq / n_stops
                        hour_f    = HOUR_DEMAND.get(dep_hour, 0.5)

                        # Boardings peak in first half, alightings in second
                        board_f  = max(0.0, 1.0 - stop_prog * 0.85)
                        alight_f = min(1.0, stop_prog * 1.3)

                        mean_board  = base_dem * hour_f * wknd_f * board_f  * CAPACITY * 0.18
                        mean_alight = base_dem * hour_f * wknd_f * alight_f * CAPACITY * 0.15

                        load_before = load

                        # Alightings: cannot exceed current load
                        raw_alight = int(rng.poisson(max(0.01, mean_alight)))
                        alightings = int(min(raw_alight, load_before))

                        load_mid  = load_before - alightings
                        available = CAPACITY - load_mid

                        # Boardings: limited by available capacity
                        raw_board       = int(rng.poisson(max(0.01, mean_board)))
                        boardings       = int(min(raw_board, available))
                        unserved_demand = int(max(0, raw_board - boardings))

                        load_after = load_mid + boardings
                        # Safety clamp (should never trigger after above logic)
                        load_after = int(np.clip(load_after, 0, CAPACITY))

                        occ_pct    = round(load_after / CAPACITY * 100, 2)
                        demand_lvl = _demand_level(occ_pct)

                        # Event hour advances ~3 min per stop for long-distance
                        event_min  = (seq - 1) * 3
                        event_hour = min(23, dep_hour + event_min // 60)

                        records.append({
                            "corridor_id":     cid,
                            "route_name":      route_name,
                            "bus_id":          bus_id,
                            "trip_id":         trip_id,
                            "stop_id":         stop_id,
                            "stop_name":       stop_name,
                            "stop_sequence":   seq,
                            "service_date":    date.date(),
                            "hour":            event_hour,
                            "day_of_week":     dow,
                            "is_weekend":      is_weekend,
                            "time_of_day":     _tod(event_hour),
                            "load_before":     load_before,
                            "alightings":      alightings,
                            "boardings":       boardings,
                            "load_after":      load_after,
                            "unserved_demand": unserved_demand,
                            "bus_capacity":    CAPACITY,
                            "occupancy_pct":   occ_pct,
                            "demand_level":    demand_lvl,
                            "data_source":     "synthetic_prototype_coimbatore_v2",
                        })

                        # Carry load forward to next stop
                        load = load_after

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_dataset_a(df):
    failures = []
    if not df["route_id"].str.match(r"^R\d{4}$").all():
        failures.append("some route_id values not in R#### format")
    if not df["stop_id"].str.match(r"^S\d{4}$").all():
        failures.append("some stop_id values not in S#### format")
    if (df["boardings"] < 0).any():
        failures.append("negative boardings found")
    if (df["alightings"] < 0).any():
        failures.append("negative alightings found")
    if (df["passenger_load"] < 0).any():
        failures.append("negative passenger_load found")
    if df["data_source"].isnull().any():
        failures.append("null data_source values")
    return failures


def validate_dataset_b(df):
    failures = []
    if (df["load_after"] < 0).any():
        failures.append("negative load_after found")
    if (df["load_after"] > CAPACITY).any():
        failures.append("load_after exceeds capacity {}".format(CAPACITY))
    if (df["load_before"] < 0).any():
        failures.append("negative load_before found")
    if (df["alightings"] < 0).any():
        failures.append("negative alightings found")
    if (df["boardings"] < 0).any():
        failures.append("negative boardings found")
    if (df["unserved_demand"] < 0).any():
        failures.append("negative unserved_demand found")
    if (df["alightings"] > df["load_before"]).any():
        failures.append("alightings exceed load_before")
    available = CAPACITY - (df["load_before"] - df["alightings"])
    if (df["boardings"] > available).any():
        failures.append("boardings exceed available capacity")
    expected_load = df["load_before"] - df["alightings"] + df["boardings"]
    if not (df["load_after"] == expected_load).all():
        failures.append("load_after != load_before - alightings + boardings")
    expected_occ = (df["load_after"] / CAPACITY * 100).round(2)
    if not (df["occupancy_pct"] == expected_occ).all():
        failures.append("occupancy_pct inconsistent with load_after")
    computed_dem = df["occupancy_pct"].apply(_demand_level)
    if not (df["demand_level"] == computed_dem).all():
        failures.append("demand_level inconsistent with occupancy_pct")
    # Load continuity: load_before at stop N must equal load_after at stop N-1
    trip_failures = 0
    for tid, grp in df.groupby("trip_id"):
        grp = grp.sort_values("stop_sequence")
        la = grp["load_after"].values
        lb = grp["load_before"].values
        for i in range(1, len(grp)):
            if lb[i] != la[i - 1]:
                trip_failures += 1
    if trip_failures > 0:
        failures.append(
            "{} stop(s) where load_before != previous load_after".format(trip_failures))
    return failures


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------
def write_provenance_a(route_map, stop_map, df):
    n_routes = len(route_map)
    n_stops  = len(stop_map)
    text = textwrap.dedent("""\
    SmartBus AI -- Phase 10 Dataset A Provenance
    =============================================
    Generated : {ts}

    ORIGINAL SOURCE
    ---------------
    Dataset  : AC Transit Automatic Passenger Counter Records
    Publisher: Alameda-Contra Costa Transit District (AC Transit)
    HuggingFace: https://huggingface.co/datasets/somemone/ac-transit-apc
    Licence  : CC BY 4.0
    Coverage : Alameda and Contra Costa counties, California (Bay Area)
    Partition: February 2019
    Full partition rows: 3,073,254

    SAMPLING
    --------
    A stratified sample of 39,999 records was drawn from the full partition
    in Phase 8 (src/sample_real_data.py) using stratification by route_id,
    hour, and is_weekend. The sample is stored at:
        data/processed/real/ac_transit_sample_40k.csv

    ANONYMIZATION APPLIED IN PHASE 10
    ----------------------------------
    - route_id: original integer IDs replaced with R0001..R{nr:04d}
      ({nr} unique routes). Mapping is consistent: same original ID
      always maps to the same anonymized ID within this file.
    - stop_id: original integer IDs replaced with S0001..S{ns:04d}
      ({ns} unique stops). Same consistency guarantee.
    - All other columns are UNCHANGED from the sampled source.

    COLUMNS PRESERVED UNCHANGED
    ---------------------------
    event_timestamp, service_date, boardings, alightings, passenger_load,
    latitude, longitude, door_lift_flags_possibly, hour, day_of_week,
    is_weekend, time_of_day, quality_flag

    FIELDS NOT AVAILABLE IN SOURCE (NOT INVENTED)
    ----------------------------------------------
    trip_id       : not present in AC Transit APC dataset
    bus_id        : not present in AC Transit APC dataset
    bus_capacity  : not provided; occupancy % cannot be computed
    stop_sequence : not present in AC Transit APC dataset

    KNOWN LIMITATIONS
    -----------------
    - Not every AC Transit bus carries a working APC. Raw boardings
      undercount actual ridership unevenly by route.
    - passenger_load is a running APC estimate with drift; not an
      absolute count of passengers on board.
    - ~0.1% of rows in the original dataset have incorrect coordinates
      (noted in the dataset README). Coordinates are preserved as-is.
    - Anonymization replaces identifiers but does not guarantee
      complete re-identification protection. Combinations of
      timestamp, location, and counts may still be linkable.
    - This file is derived from CC BY 4.0 data. Attribution required.

    ATTRIBUTION
    -----------
    Source: somemone/ac-transit-apc on HuggingFace
    Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)
    Original data: Alameda-Contra Costa Transit District (AC Transit)
    Derived work: SmartBus AI Phase 10 anonymized benchmark
    """).format(ts=datetime.now().strftime("%Y-%m-%d %H:%M"),
                nr=n_routes, ns=n_stops)
    path = os.path.join(REAL_V2_DIR, "ac_transit_benchmark_provenance.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def write_provenance_b():
    text = textwrap.dedent("""\
    SmartBus AI -- Phase 10 Dataset B Provenance
    =============================================
    Generated : {ts}

    DATASET IDENTITY
    ----------------
    Name    : Coimbatore Long-Distance Corridor Synthetic Prototype
    Version : Phase 10 (v2)
    Type    : Fully synthetic simulation
    Purpose : Academic ML prototype demonstration

    CORRIDORS
    ---------
    Five candidate long-distance corridors:
    LD-1: Gandhipuram - Karamadai         (7 stops)
    LD-2: Gandhipuram - Thondamuthur      (6 stops)
    LD-3: Gandhipuram - Valayar           (8 stops)
    LD-4: Ukkadam - Somanur               (5 stops)
    LD-5: Railway Station - Kinathukadavu (7 stops)

    Terminal names are real Coimbatore localities.
    Intermediate stops are labelled [sim] and are entirely invented.
    No official route numbers, verified schedules, or real frequencies
    are claimed for any corridor.

    SIMULATION PARAMETERS
    ---------------------
    Simulation days   : {sd} (starting {ss})
    Buses per corridor: {bpc} (20 total)
    Bus capacity      : {cap} passengers
    Random seed       : {rs}
    Weekday trips     : {wtd} per bus per day at hours {htd}
    Weekend trips     : {wte} per bus per day at hours {hte}

    WHAT IS VERIFIED
    ----------------
    - Terminal locality names exist in Coimbatore district.
    - Gandhipuram Bus Stand and Ukkadam Bus Stand are major real terminals.
    - Coimbatore Railway Station is a real landmark.
    - Karamadai, Thondamuthur, Valayar/Walayar, Somanur, and
      Kinathukadavu are real localities in Coimbatore district.

    WHAT IS SIMULATED
    -----------------
    - All intermediate stop names (marked [sim]).
    - All stop sequences and stop counts.
    - All departure times and trip frequencies.
    - All passenger boarding, alighting, and load counts.
    - All demand multipliers and base demand values.
    - No GPS coordinates are assigned to any stop.

    PASSENGER FLOW RULES ENFORCED
    ------------------------------
    load_after = load_before - alightings + boardings
    alightings <= load_before
    boardings  <= CAPACITY - (load_before - alightings)
    load_after in [0, {cap}] at all times
    unserved_demand = max(0, raw_demand - boardings)
    occupancy_pct   = load_after / {cap} * 100
    demand_level: Low < {lo}% | Medium {lo}-{hi}% | High >= {hi}%

    DISCLAIMER
    ----------
    This dataset does not represent actual Coimbatore bus ridership.
    It is an academic prototype for demonstrating ML pipeline techniques.
    Do not use for transport planning, policy, or operational decisions.
    """).format(
        ts=datetime.now().strftime("%Y-%m-%d %H:%M"),
        sd=SIM_DAYS, ss=SIM_START, bpc=BUSES_PER_CORRIDOR,
        cap=CAPACITY, rs=RANDOM_SEED,
        wtd=len(TRIP_HOURS_WD), htd=TRIP_HOURS_WD,
        wte=len(TRIP_HOURS_WE), hte=TRIP_HOURS_WE,
        lo=P10_LOW_THRESHOLD, hi=P10_HIGH_THRESHOLD)
    path = os.path.join(REPORT_DIR, "phase10_provenance.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def write_generation_report(df_a, df_b, val_a, val_b):
    dem_b = df_b["demand_level"].value_counts().to_dict()
    unserved_total  = int(df_b["unserved_demand"].sum())
    unserved_trips  = int((df_b.groupby("trip_id")["unserved_demand"].sum() > 0).sum())
    val_a_str = "\n    ".join("FAIL: " + f for f in val_a) if val_a else "All checks passed."
    val_b_str = "\n    ".join("FAIL: " + f for f in val_b) if val_b else "All checks passed."

    text = textwrap.dedent("""\
    SmartBus AI -- Phase 10 Generation Report
    ==========================================
    Generated : {ts}
    Random seed: {rs}

    DATASET A -- AC Transit Anonymized Benchmark
    --------------------------------------------
    Source : data/processed/real/ac_transit_sample_40k.csv
    Output : data/processed/real_v2/ac_transit_benchmark_anonymized.csv
    Rows        : {ra_rows:,}
    Columns     : {ra_cols}
    Unique routes (anonymized): {ra_routes}
    Unique stops  (anonymized): {ra_stops}
    Date range  : {ra_d0} to {ra_d1}
    Boardings   : min={ra_bmin}  max={ra_bmax}  mean={ra_bmean:.3f}
    Alightings  : min={ra_amin}  max={ra_amax}  mean={ra_amean:.3f}
    Pass. load  : min={ra_lmin}  max={ra_lmax}  mean={ra_lmean:.3f}
    Nulls       : {ra_nulls}
    Duplicates  : {ra_dups}
    Validation  : {val_a}

    DATASET B -- Coimbatore Long-Distance Synthetic Prototype
    ----------------------------------------------------------
    Output : data/processed/local_v2/coimbatore_longdistance_synthetic.csv
    Rows        : {rb_rows:,}
    Columns     : {rb_cols}
    Corridors   : {rb_corr}
    Buses       : {rb_buses}
    Trips       : {rb_trips:,}
    Date range  : {rb_d0} to {rb_d1}
    Sim days    : {sd}
    Capacity    : {cap} passengers per bus
    Buses/corridor: {bpc}

    Passenger flow:
    Boardings   : min={rb_bmin}  max={rb_bmax}  mean={rb_bmean:.3f}
    Alightings  : min={rb_amin}  max={rb_amax}  mean={rb_amean:.3f}
    Load after  : min={rb_lmin}  max={rb_lmax}  mean={rb_lmean:.3f}
    Occ pct     : min={rb_omin:.1f}%  max={rb_omax:.1f}%  mean={rb_omean:.1f}%
    Unserved demand (total passengers turned away): {unserved_total:,}
    Trips with any unserved demand: {unserved_trips:,}

    Demand level distribution:
    Low    : {dem_low:,}
    Medium : {dem_med:,}
    High   : {dem_high:,}

    Thresholds (Phase 10): Low<{lo}% | Medium {lo}-{hi}% | High>={hi}%
    Note: Phase 9 dashboard uses Low<40%, High>=70% from src/config.py

    Nulls       : {rb_nulls}
    Duplicates  : {rb_dups}
    Validation  : {val_b}

    FIELD DESCRIPTIONS -- DATASET B
    --------------------------------
    corridor_id     : synthetic corridor ID (LD-1 to LD-5)          [simulated]
    route_name      : human-readable corridor name                   [simulated]
    bus_id          : simulated bus identifier                       [simulated]
    trip_id         : unique trip per bus per day                    [simulated]
    stop_id         : stop identifier within corridor                [simulated]
    stop_name       : terminals=real locality; intermediates=[sim]   [mixed]
    stop_sequence   : stop order within trip                         [simulated]
    service_date    : simulation date                                [simulated]
    hour            : hour of day at stop event                      [derived]
    day_of_week     : 0=Monday ... 6=Sunday                         [derived]
    is_weekend      : 1 if Saturday or Sunday                        [derived]
    time_of_day     : Morning/Afternoon/Evening/Night                [derived]
    load_before     : passengers on bus before stop event            [derived]
    alightings      : passengers leaving at this stop                [simulated]
    boardings       : passengers boarding at this stop               [simulated]
    load_after      : passengers on bus after stop event             [derived]
    unserved_demand : passengers who could not board (capacity full) [derived]
    bus_capacity    : maximum passenger capacity = {cap}             [configured]
    occupancy_pct   : load_after / bus_capacity * 100                [derived]
    demand_level    : Low/Medium/High from occupancy_pct             [derived]
    data_source     : always synthetic_prototype_coimbatore_v2       [label]

    KNOWN ASSUMPTIONS AND LIMITATIONS
    ----------------------------------
    - All passenger counts, schedules, and frequencies are SIMULATED.
    - Terminal names are real Coimbatore localities; their use does not
      imply verified route numbers, schedules, or service frequencies.
    - Intermediate stops marked [sim] are entirely invented.
    - No coordinates are assigned to Dataset B stops.
    - Demand multipliers are prototype estimates, not calibrated against
      real Coimbatore ridership surveys.
    - This dataset does not represent actual Coimbatore bus ridership.
    """).format(
        ts=datetime.now().strftime("%Y-%m-%d %H:%M"), rs=RANDOM_SEED,
        ra_rows=len(df_a), ra_cols=len(df_a.columns),
        ra_routes=df_a["route_id"].nunique(), ra_stops=df_a["stop_id"].nunique(),
        ra_d0=df_a["service_date"].min(), ra_d1=df_a["service_date"].max(),
        ra_bmin=int(df_a["boardings"].min()), ra_bmax=int(df_a["boardings"].max()),
        ra_bmean=df_a["boardings"].mean(),
        ra_amin=int(df_a["alightings"].min()), ra_amax=int(df_a["alightings"].max()),
        ra_amean=df_a["alightings"].mean(),
        ra_lmin=int(df_a["passenger_load"].min()), ra_lmax=int(df_a["passenger_load"].max()),
        ra_lmean=df_a["passenger_load"].mean(),
        ra_nulls=int(df_a.isnull().sum().sum()), ra_dups=int(df_a.duplicated().sum()),
        val_a=val_a_str,
        rb_rows=len(df_b), rb_cols=len(df_b.columns),
        rb_corr=df_b["corridor_id"].nunique(),
        rb_buses=df_b["bus_id"].nunique(), rb_trips=df_b["trip_id"].nunique(),
        rb_d0=str(df_b["service_date"].min()), rb_d1=str(df_b["service_date"].max()),
        rb_bmin=int(df_b["boardings"].min()), rb_bmax=int(df_b["boardings"].max()),
        rb_bmean=df_b["boardings"].mean(),
        rb_amin=int(df_b["alightings"].min()), rb_amax=int(df_b["alightings"].max()),
        rb_amean=df_b["alightings"].mean(),
        rb_lmin=int(df_b["load_after"].min()), rb_lmax=int(df_b["load_after"].max()),
        rb_lmean=df_b["load_after"].mean(),
        rb_omin=df_b["occupancy_pct"].min(), rb_omax=df_b["occupancy_pct"].max(),
        rb_omean=df_b["occupancy_pct"].mean(),
        unserved_total=unserved_total, unserved_trips=unserved_trips,
        dem_low=dem_b.get("Low", 0), dem_med=dem_b.get("Medium", 0),
        dem_high=dem_b.get("High", 0),
        lo=P10_LOW_THRESHOLD, hi=P10_HIGH_THRESHOLD,
        rb_nulls=int(df_b.isnull().sum().sum()), rb_dups=int(df_b.duplicated().sum()),
        val_b=val_b_str,
        sd=SIM_DAYS, cap=CAPACITY, bpc=BUSES_PER_CORRIDOR)

    path = os.path.join(REPORT_DIR, "phase10_generation_report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 62)
    print("SmartBus AI -- Phase 10 Dataset Generation")
    print("=" * 62)

    _guard_outputs()

    os.makedirs(REAL_V2_DIR,  exist_ok=True)
    os.makedirs(LOCAL_V2_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR,   exist_ok=True)

    print("\n[1/4] Building Dataset A (anonymized AC Transit benchmark)...")
    df_a, route_map, stop_map = build_dataset_a()
    print("      {:,} rows | {:} routes | {:} stops".format(
        len(df_a), df_a["route_id"].nunique(), df_a["stop_id"].nunique()))

    print("[2/4] Validating Dataset A...")
    val_a = validate_dataset_a(df_a)
    if val_a:
        for f in val_a:
            print("  FAIL:", f)
        sys.exit(1)
    print("      All Dataset A checks passed.")

    print("\n[3/4] Building Dataset B (Coimbatore long-distance synthetic)...")
    df_b = build_dataset_b()
    print("      {:,} rows | {:,} trips | {:} buses".format(
        len(df_b), df_b["trip_id"].nunique(), df_b["bus_id"].nunique()))

    print("[4/4] Validating Dataset B...")
    val_b = validate_dataset_b(df_b)
    if val_b:
        for f in val_b:
            print("  FAIL:", f)
        sys.exit(1)
    print("      All Dataset B checks passed.")

    print("\nWriting outputs...")
    path_a = os.path.join(REAL_V2_DIR, "ac_transit_benchmark_anonymized.csv")
    df_a.to_csv(path_a, index=False, encoding="utf-8")
    print("  Dataset A    ->", path_a)

    path_b = os.path.join(LOCAL_V2_DIR, "coimbatore_longdistance_synthetic.csv")
    df_b.to_csv(path_b, index=False, encoding="utf-8")
    print("  Dataset B    ->", path_b)

    prov_a = write_provenance_a(route_map, stop_map, df_a)
    print("  Provenance A ->", prov_a)

    prov_b = write_provenance_b()
    print("  Provenance B ->", prov_b)

    rpt = write_generation_report(df_a, df_b, val_a, val_b)
    print("  Report       ->", rpt)

    print("\n" + "=" * 62)
    print("Phase 10 generation complete.")
    print("  Dataset A : {:,} rows".format(len(df_a)))
    print("  Dataset B : {:,} rows | {:,} trips | {:} buses".format(
        len(df_b), df_b["trip_id"].nunique(), df_b["bus_id"].nunique()))
    print("  Demand B  :", df_b["demand_level"].value_counts().to_dict())
    print("  Unserved  : {:,} passengers across {:,} trips".format(
        int(df_b["unserved_demand"].sum()),
        int((df_b.groupby("trip_id")["unserved_demand"].sum() > 0).sum())))
    print("=" * 62)


if __name__ == "__main__":
    main()
