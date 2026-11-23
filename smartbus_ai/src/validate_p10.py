"""Standalone post-generation validation for Phase 10 outputs."""
import pandas as pd
import os
import sys

ROOT = r"C:\Users\brindha\OneDrive\Desktop\machine learning project\smartbus_ai"
sys.path.insert(0, os.path.join(ROOT, "src"))
from generate_phase10_datasets import validate_dataset_a, validate_dataset_b

PATH_A = os.path.join(ROOT, "data", "processed", "real_v2",
                      "ac_transit_benchmark_anonymized.csv")
PATH_B = os.path.join(ROOT, "data", "processed", "local_v2",
                      "coimbatore_longdistance_synthetic.csv")
PATH_ORIG = os.path.join(ROOT, "data", "processed", "local",
                         "coimbatore_smartbus_dataset.csv")

a = pd.read_csv(PATH_A)
b = pd.read_csv(PATH_B)

print("=== Dataset A ===")
print("rows:", len(a), " cols:", len(a.columns))
print("columns:", list(a.columns))
print("route_id sample:", a["route_id"].head(3).tolist(),
      " nunique:", a["route_id"].nunique())
print("stop_id sample:", a["stop_id"].head(3).tolist(),
      " nunique:", a["stop_id"].nunique())
print("nulls:", a.isnull().sum().sum())
print("data_source:", a["data_source"].iloc[0])
val_a = validate_dataset_a(a)
print("Validation A:", "PASS" if not val_a else val_a)

print()
print("=== Dataset B ===")
print("rows:", len(b), " cols:", len(b.columns))
print("columns:", list(b.columns))
print("corridors:", sorted(b["corridor_id"].unique()))
print("buses:", b["bus_id"].nunique(), " trips:", b["trip_id"].nunique())
print("date range:", b["service_date"].min(), "to", b["service_date"].max())
print("load_after range:", b["load_after"].min(), "-", b["load_after"].max())
print("occ_pct range:", b["occupancy_pct"].min(), "-", b["occupancy_pct"].max())
print("demand dist:", b["demand_level"].value_counts().to_dict())
print("unserved total:", b["unserved_demand"].sum())
print("nulls:", b.isnull().sum().sum())
print("data_source:", b["data_source"].iloc[0])
val_b = validate_dataset_b(b)
print("Validation B:", "PASS" if not val_b else val_b)

print()
print("=== Original Phase 8 files untouched ===")
orig = pd.read_csv(PATH_ORIG)
print("Phase 8 rows:", len(orig),
      " data_source:", orig["data_source"].unique())
model_dir = os.path.join(ROOT, "models", "local")
models_ok = all(
    os.path.exists(os.path.join(model_dir, f))
    for f in ["best_boardings_model.joblib",
              "best_occupancy_pct_model.joblib",
              "best_demand_level_model.joblib"]
)
print("Local models intact:", models_ok)
print()
print("ALL DONE")
