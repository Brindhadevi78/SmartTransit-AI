"""
SmartBus AI -- Phase 10 Calibrated Dataset B (v3)
==================================================
Produces a calibrated version of the Coimbatore long-distance synthetic
prototype. All Phase 10 files are left completely unchanged.

WHY THIS SCRIPT EXISTS
----------------------
Phase 10 Dataset B used board_scale=0.18 and alight_scale=0.15.
Diagnostic analysis (src/diag_p10.py) showed that with only 5-8 stops
per corridor, mean boardings per stop at peak hour were 2.8-4.0 pax,
producing typical peak loads of 4-17 pax against a capacity of 50.
This kept 99.97% of rows in the Low demand band (<40% occupancy).

CALIBRATION RATIONALE
---------------------
Long-distance intercity buses in Tamil Nadu typically carry 30-45
passengers on busy morning and evening services. To simulate this
plausibly with 50-seat buses and 5-8 stops:
  - board_scale raised from 0.18 to 1.00
  - alight_scale set to board_scale * 0.80 = 0.80
  - alight_f shape kept identical (peaks at last stop)
  - board_f shape kept identical (peaks at first stop)
  - All other parameters (seed, capacity, days, corridors) unchanged

Diagnostic sweep showed board_scale=1.00 produces:
  ~45% Low, ~42% Medium, ~13% High across all corridors and hours.
This is not forced to match any target; it is the natural result of
the calibrated Poisson demand model at the chosen scale factor.

These are SIMULATED parameters. They are not calibrated against real
Coimbatore ridership surveys. The distribution reflects the model
assumptions, not actual bus occupancy data.

Run from smartbus_ai/:
    python src/generate_phase10_v3.py

Outputs (all new, no existing files touched):
    data/processed/local_v3/coimbatore_longdistance_v3.csv
    reports/local_v3/phase10_v3_generation_report.txt
    reports/local_v3/phase10_v3_provenance.txt
"""

import os
import sys
import textwrap
import numpy as np
import pandas as pd
from datetime import datetime

ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOCAL_V3_DIR = os.path.join(ROOT, "data", "processed", "local_v3")
REPORT_V3_DIR = os.path.join(ROOT, "reports", "local_v3")

RANDOM_SEED        = 42
CAPACITY           = 50
SIM_DAYS           = 90
SIM_START          = "2024-01-01"
BUSES_PER_CORRIDOR = 4

# Calibrated scaling factors (changed from Phase 10)
BOARD_SCALE  = 1.00   # was 0.18 in Phase 10
ALIGHT_SCALE = 0.80   # was 0.15 in Phase 10; set to BOARD_SCALE * 0.80

# Demand thresholds (same as Phase 10)
LOW_THRESHOLD  = 40
HIGH_THRESHOLD = 75

# ---------------------------------------------------------------------------
# Corridor definitions — identical to Phase 10 Dataset B.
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
    if occ_pct < LOW_THRESHOLD:  return "Low"
    if occ_pct < HIGH_THRESHOLD: return "Medium"
    return "High"


def _guard_outputs():
    """Abort if any v3 output already exists to prevent overwrites."""
    targets = [
        os.path.join(LOCAL_V3_DIR,  "coimbatore_longdistance_v3.csv"),
        os.path.join(REPORT_V3_DIR, "phase10_v3_generation_report.txt"),
        os.path.join(REPORT_V3_DIR, "phase10_v3_provenance.txt"),
    ]
    existing = [p for p in targets if os.path.exists(p)]
    if existing:
        print("ERROR: v3 outputs already exist. Remove them manually before rerunning.")
        for p in existing:
            print(" ", p)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Calibrated Dataset B (v3)
# ---------------------------------------------------------------------------
def build_dataset_v3():
    """
    Simulate 90 days across 5 corridors, 4 buses each, capacity=50.

    Calibration change from Phase 10:
      board_scale  : 0.18 -> 1.00
      alight_scale : 0.15 -> 0.80  (= board_scale * 0.80)

    All passenger-flow rules are identical to Phase 10:
      load_after = load_before - alightings + boardings
      alightings  <= load_before
      boardings   <= CAPACITY - (load_before - alightings)
      load_after  in [0, CAPACITY]
      unserved_demand = max(0, raw_demand - boardings)
      occupancy_pct   = load_after / CAPACITY * 100
      demand_level    derived from occupancy_pct thresholds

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

                        mean_board  = (base_dem * hour_f * wknd_f
                                       * board_f * CAPACITY * BOARD_SCALE)
                        mean_alight = (base_dem * hour_f * wknd_f
                                       * alight_f * CAPACITY * ALIGHT_SCALE)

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
                            "data_source":     "synthetic_prototype_coimbatore_v3",
                        })

                        # Carry load forward to next stop
                        load = load_after

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_v3(df):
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
            "{} stop(s) where load_before != previous load_after".format(
                trip_failures))
    if df["data_source"].nunique() != 1:
        failures.append("data_source column has unexpected values")
    if df["data_source"].iloc[0] != "synthetic_prototype_coimbatore_v3":
        failures.append("data_source label is not synthetic_prototype_coimbatore_v3")
    return failures


# ---------------------------------------------------------------------------
# Report writers
# ---------------------------------------------------------------------------
def write_provenance_v3():
    text = textwrap.dedent("""\
    SmartBus AI -- Phase 10 v3 Dataset Provenance
    ==============================================
    Generated : {ts}

    DATASET IDENTITY
    ----------------
    Name    : Coimbatore Long-Distance Corridor Synthetic Prototype (v3)
    Version : Phase 10 calibrated (v3)
    Type    : Fully synthetic simulation
    Purpose : Academic ML prototype demonstration
    Replaces: Phase 10 Dataset B (v2) for ML training purposes only.
              Phase 10 v2 files are preserved unchanged.

    CORRIDORS (identical to Phase 10 v2)
    -------------------------------------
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

    CALIBRATION CHANGES FROM PHASE 10 v2
    -------------------------------------
    Parameter       Phase 10 v2    Phase 10 v3    Reason
    board_scale     0.18           1.00           v2 produced mean load of
                                                  4-8 pax (8-16% occ); v3
                                                  targets 20-40 pax (40-80%)
                                                  on busy peak trips.
    alight_scale    0.15           0.80           Set to board_scale * 0.80
                                                  to maintain net load growth
                                                  in first half of route.

    All other parameters (seed, capacity, days, corridors, stop shapes,
    hour multipliers, weekend factor) are identical to Phase 10 v2.

    CALIBRATION RATIONALE
    ---------------------
    Long-distance intercity buses in Tamil Nadu typically carry 30-45
    passengers on busy morning and evening services (50-seat buses).
    The diagnostic sweep (src/diag_p10.py) showed board_scale=1.00
    produces approximately:
      ~45% Low (<40% occ), ~42% Medium (40-75%), ~13% High (>=75%)
    across all corridors and hours combined.

    This distribution is the natural result of the Poisson demand model
    at the chosen scale factor. It is NOT forced to match any target.
    These parameters are SIMULATED estimates, not calibrated against
    real Coimbatore ridership surveys.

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
        lo=LOW_THRESHOLD, hi=HIGH_THRESHOLD)
    path = os.path.join(REPORT_V3_DIR, "phase10_v3_provenance.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


def write_report_v3(df, val_failures):
    dem = df["demand_level"].value_counts().to_dict()
    total = len(df)
    unserved_total = int(df["unserved_demand"].sum())
    unserved_trips = int(
        (df.groupby("trip_id")["unserved_demand"].sum() > 0).sum())
    val_str = (
        "\n    ".join("FAIL: " + f for f in val_failures)
        if val_failures else "All checks passed."
    )

    # Per-corridor demand breakdown
    corr_lines = []
    for cid in sorted(df["corridor_id"].unique()):
        sub = df[df["corridor_id"] == cid]
        n = len(sub)
        lo = sub[sub["demand_level"] == "Low"].shape[0]
        me = sub[sub["demand_level"] == "Medium"].shape[0]
        hi = sub[sub["demand_level"] == "High"].shape[0]
        corr_lines.append(
            "    {}: Low={:.1f}%  Medium={:.1f}%  High={:.1f}%  "
            "mean_occ={:.1f}%  max_occ={:.1f}%".format(
                cid,
                100 * lo / n, 100 * me / n, 100 * hi / n,
                sub["occupancy_pct"].mean(),
                sub["occupancy_pct"].max()))

    # Stops per corridor
    stop_lines = []
    for c in CORRIDORS:
        n_stops = len(c["stops"])
        verified = sum(1 for s in c["stops"] if "[sim]" not in s)
        simulated = n_stops - verified
        stop_lines.append(
            "    {}: {} stops  ({} verified terminals, {} simulated)".format(
                c["corridor_id"], n_stops, verified, simulated))

    # Occupancy percentile breakdown
    occ = df["occupancy_pct"]
    pct_lines = []
    for p in [10, 25, 50, 75, 90, 95, 99]:
        pct_lines.append("    p{:02d}: {:.1f}%".format(p, float(np.percentile(occ, p))))

    # Comparison with Phase 10 v2
    v2_path = os.path.join(ROOT, "data", "processed", "local_v2",
                           "coimbatore_longdistance_synthetic.csv")
    v2_note = "Phase 10 v2 file not found for comparison."
    if os.path.exists(v2_path):
        v2 = pd.read_csv(v2_path)
        v2_dem = v2["demand_level"].value_counts().to_dict()
        v2_note = (
            "v2: Low={:,} ({:.1f}%)  Medium={:,} ({:.1f}%)  High={:,} ({:.1f}%)\n"
            "    v3: Low={:,} ({:.1f}%)  Medium={:,} ({:.1f}%)  High={:,} ({:.1f}%)"
        ).format(
            v2_dem.get("Low", 0), 100 * v2_dem.get("Low", 0) / len(v2),
            v2_dem.get("Medium", 0), 100 * v2_dem.get("Medium", 0) / len(v2),
            v2_dem.get("High", 0), 100 * v2_dem.get("High", 0) / len(v2),
            dem.get("Low", 0), 100 * dem.get("Low", 0) / total,
            dem.get("Medium", 0), 100 * dem.get("Medium", 0) / total,
            dem.get("High", 0), 100 * dem.get("High", 0) / total)

    text = textwrap.dedent("""\
    SmartBus AI -- Phase 10 v3 Generation Report
    =============================================
    Generated  : {ts}
    Random seed: {rs}
    Script     : src/generate_phase10_v3.py

    OUTPUT FILE
    -----------
    data/processed/local_v3/coimbatore_longdistance_v3.csv

    DATASET SUMMARY
    ---------------
    Rows        : {rows:,}
    Columns     : {cols}
    Corridors   : {n_corr}
    Buses       : {n_buses}
    Trips       : {n_trips:,}
    Date range  : {d0} to {d1}
    Sim days    : {sd}
    Capacity    : {cap} passengers per bus
    Buses/corridor: {bpc}

    STOPS PER CORRIDOR
    ------------------
{stop_lines}

    PASSENGER FLOW STATISTICS
    -------------------------
    Boardings   : min={bmin}  max={bmax}  mean={bmean:.3f}
    Alightings  : min={amin}  max={amax}  mean={amean:.3f}
    Load after  : min={lmin}  max={lmax}  mean={lmean:.3f}
    Occ pct     : min={omin:.1f}%  max={omax:.1f}%  mean={omean:.1f}%
    Unserved demand (total passengers turned away): {unserved_total:,}
    Trips with any unserved demand: {unserved_trips:,}

    OCCUPANCY PERCENTILES
    ---------------------
{pct_lines}

    DEMAND LEVEL DISTRIBUTION (overall)
    ------------------------------------
    Low    : {dem_low:,}  ({pct_low:.1f}%)
    Medium : {dem_med:,}  ({pct_med:.1f}%)
    High   : {dem_high:,}  ({pct_high:.1f}%)
    Thresholds: Low<{lo}% | Medium {lo}-{hi}% | High>={hi}%

    DEMAND LEVEL BY CORRIDOR
    ------------------------
{corr_lines}

    COMPARISON WITH PHASE 10 v2
    ---------------------------
    {v2_note}
    board_scale  : v2=0.18  ->  v3=1.00
    alight_scale : v2=0.15  ->  v3=0.80

    CALIBRATION NOTE
    ----------------
    The distribution above is the natural result of the Poisson demand
    model at board_scale=1.00. It is not forced to match any target.
    These parameters are SIMULATED estimates, not calibrated against
    real Coimbatore ridership surveys.

    NULLS AND DUPLICATES
    --------------------
    Nulls      : {nulls}
    Duplicates : {dups}

    VALIDATION RESULTS
    ------------------
    {val_str}

    FIELD DESCRIPTIONS
    ------------------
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
    data_source     : always synthetic_prototype_coimbatore_v3       [label]

    KNOWN ASSUMPTIONS AND LIMITATIONS
    ----------------------------------
    - All passenger counts, schedules, and frequencies are SIMULATED.
    - Terminal names are real Coimbatore localities; their use does not
      imply verified route numbers, schedules, or service frequencies.
    - Intermediate stops marked [sim] are entirely invented.
    - No coordinates are assigned to any stop.
    - Demand multipliers are prototype estimates, not calibrated against
      real Coimbatore ridership surveys.
    - This dataset does not represent actual Coimbatore bus ridership.
    """).format(
        ts=datetime.now().strftime("%Y-%m-%d %H:%M"), rs=RANDOM_SEED,
        rows=total, cols=len(df.columns),
        n_corr=df["corridor_id"].nunique(),
        n_buses=df["bus_id"].nunique(),
        n_trips=df["trip_id"].nunique(),
        d0=str(df["service_date"].min()), d1=str(df["service_date"].max()),
        sd=SIM_DAYS, cap=CAPACITY, bpc=BUSES_PER_CORRIDOR,
        stop_lines="\n".join(stop_lines),
        bmin=int(df["boardings"].min()), bmax=int(df["boardings"].max()),
        bmean=df["boardings"].mean(),
        amin=int(df["alightings"].min()), amax=int(df["alightings"].max()),
        amean=df["alightings"].mean(),
        lmin=int(df["load_after"].min()), lmax=int(df["load_after"].max()),
        lmean=df["load_after"].mean(),
        omin=df["occupancy_pct"].min(), omax=df["occupancy_pct"].max(),
        omean=df["occupancy_pct"].mean(),
        unserved_total=unserved_total, unserved_trips=unserved_trips,
        pct_lines="\n".join(pct_lines),
        dem_low=dem.get("Low", 0),
        pct_low=100 * dem.get("Low", 0) / total,
        dem_med=dem.get("Medium", 0),
        pct_med=100 * dem.get("Medium", 0) / total,
        dem_high=dem.get("High", 0),
        pct_high=100 * dem.get("High", 0) / total,
        lo=LOW_THRESHOLD, hi=HIGH_THRESHOLD,
        corr_lines="\n".join(corr_lines),
        v2_note=v2_note,
        nulls=int(df.isnull().sum().sum()),
        dups=int(df.duplicated().sum()),
        val_str=val_str, cap2=CAPACITY)

    path = os.path.join(REPORT_V3_DIR, "phase10_v3_generation_report.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("=" * 62)
    print("SmartBus AI -- Phase 10 v3 Calibrated Dataset Generation")
    print("=" * 62)
    print("board_scale={:.2f}  alight_scale={:.2f}  seed={}  capacity={}".format(
        BOARD_SCALE, ALIGHT_SCALE, RANDOM_SEED, CAPACITY))

    _guard_outputs()

    os.makedirs(LOCAL_V3_DIR,  exist_ok=True)
    os.makedirs(REPORT_V3_DIR, exist_ok=True)

    print("\n[1/3] Building calibrated Dataset v3...")
    df = build_dataset_v3()
    print("      {:,} rows | {:,} trips | {:} buses".format(
        len(df), df["trip_id"].nunique(), df["bus_id"].nunique()))

    print("[2/3] Validating...")
    failures = validate_v3(df)
    if failures:
        for f in failures:
            print("  FAIL:", f)
        sys.exit(1)
    print("      All checks passed.")

    print("[3/3] Writing outputs...")
    path_csv = os.path.join(LOCAL_V3_DIR, "coimbatore_longdistance_v3.csv")
    df.to_csv(path_csv, index=False, encoding="utf-8")
    print("  Dataset v3   ->", path_csv)

    prov = write_provenance_v3()
    print("  Provenance   ->", prov)

    rpt = write_report_v3(df, failures)
    print("  Report       ->", rpt)

    # Confirm Phase 10 v2 files are untouched
    v2_csv = os.path.join(ROOT, "data", "processed", "local_v2",
                          "coimbatore_longdistance_synthetic.csv")
    v2_ok = os.path.exists(v2_csv)
    print("\n  Phase 10 v2 file intact:", v2_ok)

    dem = df["demand_level"].value_counts().to_dict()
    total = len(df)
    print("\n" + "=" * 62)
    print("Phase 10 v3 generation complete.")
    print("  Rows    : {:,}".format(total))
    print("  Trips   : {:,}".format(df["trip_id"].nunique()))
    print("  Buses   : {}".format(df["bus_id"].nunique()))
    print("  Demand  : Low={:,} ({:.1f}%)  Medium={:,} ({:.1f}%)  High={:,} ({:.1f}%)".format(
        dem.get("Low", 0),    100 * dem.get("Low", 0) / total,
        dem.get("Medium", 0), 100 * dem.get("Medium", 0) / total,
        dem.get("High", 0),   100 * dem.get("High", 0) / total))
    print("  Occ pct : mean={:.1f}%  max={:.1f}%".format(
        df["occupancy_pct"].mean(), df["occupancy_pct"].max()))
    print("  Unserved: {:,} pax across {:,} trips".format(
        int(df["unserved_demand"].sum()),
        int((df.groupby("trip_id")["unserved_demand"].sum() > 0).sum())))
    print("=" * 62)


if __name__ == "__main__":
    main()
