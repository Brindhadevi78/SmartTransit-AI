"""Standalone post-generation validation for Phase 10 v3 output."""
import pandas as pd
import numpy as np
import os
import sys

ROOT = r"C:\Users\brindha\OneDrive\Desktop\machine learning project\smartbus_ai"
sys.path.insert(0, os.path.join(ROOT, "src"))
from generate_phase10_v3 import validate_v3, CORRIDORS

PATH_V3 = os.path.join(ROOT, "data", "processed", "local_v3",
                        "coimbatore_longdistance_v3.csv")
PATH_V2 = os.path.join(ROOT, "data", "processed", "local_v2",
                        "coimbatore_longdistance_synthetic.csv")

df = pd.read_csv(PATH_V3)

print("=== Dataset v3 post-generation validation ===")
print("rows:", len(df), " cols:", len(df.columns))
print("columns:", list(df.columns))
print()

dem = df["demand_level"].value_counts().to_dict()
total = len(df)
print("Demand distribution:")
for k in ["Low", "Medium", "High"]:
    n = dem.get(k, 0)
    print("  {}: {:,} ({:.1f}%)".format(k, n, 100 * n / total))
print()

occ = df["occupancy_pct"]
print("Occupancy percentiles:")
for p in [10, 25, 50, 75, 90, 95, 99]:
    print("  p{:02d}: {:.1f}%".format(p, float(np.percentile(occ, p))))
print()

print("Per-corridor demand:")
for cid in sorted(df["corridor_id"].unique()):
    sub = df[df["corridor_id"] == cid]
    n = len(sub)
    lo = (sub["demand_level"] == "Low").sum()
    me = (sub["demand_level"] == "Medium").sum()
    hi = (sub["demand_level"] == "High").sum()
    print("  {}: Low={:.1f}%  Med={:.1f}%  High={:.1f}%  "
          "mean_occ={:.1f}%  max_occ={:.1f}%".format(
              cid, 100*lo/n, 100*me/n, 100*hi/n,
              sub["occupancy_pct"].mean(), sub["occupancy_pct"].max()))
print()

print("Stops per corridor:")
for c in CORRIDORS:
    n_stops = len(c["stops"])
    verified = sum(1 for s in c["stops"] if "[sim]" not in s)
    print("  {}: {} stops ({} verified terminals, {} simulated)".format(
        c["corridor_id"], n_stops, verified, n_stops - verified))
print()

print("Unserved demand:")
print("  Total pax turned away:", int(df["unserved_demand"].sum()))
print("  Trips with any unserved:",
      int((df.groupby("trip_id")["unserved_demand"].sum() > 0).sum()))
print("  Max unserved at one stop:", int(df["unserved_demand"].max()))
print()

failures = validate_v3(df)
print("Validation:", "PASS -- all checks passed" if not failures else failures)
print()

v2 = pd.read_csv(PATH_V2)
print("Phase 10 v2 intact:", len(v2) == 52800,
      " rows:", len(v2),
      " data_source:", v2["data_source"].iloc[0])
print("Phase 10 v3 data_source:", df["data_source"].iloc[0])
print("nulls v3:", df.isnull().sum().sum(),
      " dups v3:", int(df.duplicated().sum()))
print()
print("ALL DONE")
