"""
Diagnostic: analyse Phase 10 Dataset B demand arithmetic.
Finds why 99.97% of rows are Low demand and what scaling is needed.
"""
import numpy as np

CAPACITY = 50
P10_LOW  = 40   # occupancy % threshold
P10_HIGH = 75

CORRIDORS = [
    ("LD-1", 0.45, 7),
    ("LD-2", 0.40, 6),
    ("LD-3", 0.50, 8),
    ("LD-4", 0.38, 5),
    ("LD-5", 0.42, 7),
]
HOUR_DEMAND_PEAK = 1.00   # hour 8 or 18

# ---- Phase 10 scaling factors ----
P10_BOARD_SCALE  = 0.18
P10_ALIGHT_SCALE = 0.15

print("=" * 65)
print("PHASE 10 DEMAND ARITHMETIC DIAGNOSIS")
print("=" * 65)

print("\n1. Mean boardings per stop at peak hour, first stop of each corridor")
print("   Formula: base_dem * hour_f * wknd_f * board_f * CAPACITY * scale")
for cid, base_dem, n_stops in CORRIDORS:
    seq = 1
    stop_prog = seq / n_stops
    board_f = max(0.0, 1.0 - stop_prog * 0.85)
    mean_b = base_dem * HOUR_DEMAND_PEAK * 1.0 * board_f * CAPACITY * P10_BOARD_SCALE
    print(f"  {cid}: base={base_dem}, board_f={board_f:.3f}, mean_board={mean_b:.3f} pax/stop")

print("\n2. Simulated cumulative load trace (peak hour, seed=42, first trip)")
rng = np.random.default_rng(42)
for cid, base_dem, n_stops in CORRIDORS:
    load = 0
    loads = []
    for seq in range(1, n_stops + 1):
        stop_prog = seq / n_stops
        board_f  = max(0.0, 1.0 - stop_prog * 0.85)
        alight_f = min(1.0, stop_prog * 1.3)
        mean_b = base_dem * HOUR_DEMAND_PEAK * 1.0 * board_f  * CAPACITY * P10_BOARD_SCALE
        mean_a = base_dem * HOUR_DEMAND_PEAK * 1.0 * alight_f * CAPACITY * P10_ALIGHT_SCALE
        raw_a = int(rng.poisson(max(0.01, mean_a)))
        alight = min(raw_a, load)
        mid = load - alight
        raw_b = int(rng.poisson(max(0.01, mean_b)))
        board = min(raw_b, CAPACITY - mid)
        load = mid + board
        loads.append(load)
    max_occ = max(loads) / CAPACITY * 100
    print(f"  {cid}: loads={loads}  max_occ={max_occ:.1f}%  -> {'Low' if max_occ<P10_LOW else 'Medium/High'}")

print("\n3. Root cause summary")
print("   - P10 board scale = 0.18, alight scale = 0.15")
print("   - For LD-3 (best case): mean_board at stop 1 = {:.3f} pax".format(
    0.50 * 1.0 * 1.0 * (1 - 1/8*0.85) * CAPACITY * P10_BOARD_SCALE))
print("   - Routes have only 5-8 stops; load never accumulates enough")
print("   - Alightings drain load aggressively in second half")
print("   - Max observed load = 25 (50% occ) but only in rare Poisson spikes")
print("   - 40% occ threshold = 20 pax; typical peak load = 4-8 pax")
print("   - Gap: need ~5x more boarding demand to reach Medium regularly")

print("\n4. Calibration target")
print("   Goal: realistic long-distance bus with 50 seats")
print("   Target: ~30-40% Low, ~45-50% Medium, ~10-20% High at peak hours")
print("   This means peak load should reach 20-40 pax on busy trips")
print("   Required mean_board at peak first stop: ~6-8 pax")
print("   Required board_scale: ~0.18 * (7/2.0) = ~0.63")
print()

# ---- Find calibration parameters ----
print("5. Calibration parameter search")
print("   Testing board_scale values to find one that gives ~35% Medium+High")
for bs in [0.50, 0.60, 0.70, 0.80, 0.90, 1.00, 1.10, 1.20]:
    rng2 = np.random.default_rng(42)
    all_loads = []
    for cid, base_dem, n_stops in CORRIDORS:
        for _ in range(200):   # 200 sample trips
            load = int(rng2.integers(0, 4))
            for seq in range(1, n_stops + 1):
                stop_prog = seq / n_stops
                board_f  = max(0.0, 1.0 - stop_prog * 0.85)
                alight_f = min(1.0, stop_prog * 1.3)
                mean_b = base_dem * HOUR_DEMAND_PEAK * 1.0 * board_f  * CAPACITY * bs
                mean_a = base_dem * HOUR_DEMAND_PEAK * 1.0 * alight_f * CAPACITY * (bs * 0.80)
                raw_a = int(rng2.poisson(max(0.01, mean_a)))
                alight = min(raw_a, load)
                mid = load - alight
                raw_b = int(rng2.poisson(max(0.01, mean_b)))
                board = min(raw_b, CAPACITY - mid)
                load = mid + board
                all_loads.append(load / CAPACITY * 100)
    low    = sum(1 for x in all_loads if x < P10_LOW)
    medium = sum(1 for x in all_loads if P10_LOW <= x < P10_HIGH)
    high   = sum(1 for x in all_loads if x >= P10_HIGH)
    total  = len(all_loads)
    print(f"  board_scale={bs:.2f}: Low={100*low/total:.1f}%  "
          f"Medium={100*medium/total:.1f}%  High={100*high/total:.1f}%  "
          f"max_load={max(all_loads):.0f}%")

print("\nDone.")
