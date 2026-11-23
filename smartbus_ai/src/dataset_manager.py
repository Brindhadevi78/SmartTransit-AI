"""
SmartTransit AI — Centralized Dataset Manager & Dynamic Switching Architecture
Supports:
1. Template Dataset (Default Baseline Template)
2. Coimbatore Prototype Dataset (Synthetic/Simulated Local Transport Data)
3. User-Uploaded Custom Transit Datasets (Validated & Versioned)
"""

import os
import re
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEMPLATE_CSV = os.path.join(ROOT, "data", "template", "template_transit_dataset.csv")
COIMBATORE_CSV = os.path.join(ROOT, "data", "processed", "local_v3", "coimbatore_longdistance_v3.csv")
UPLOADS_DIR = os.path.join(ROOT, "data", "uploads")
CONFIG_PATH = os.path.join(ROOT, "data", "active_dataset_config.json")

os.makedirs(UPLOADS_DIR, exist_ok=True)

# Stop Coordinates Dictionary (combining Coimbatore + Template stops)
STOP_COORDINATES_MAP = {
    # Terminals and major interchanges
    "Gandhipuram Bus Stand": (11.0185, 76.9655),
    "Coimbatore Railway Station": (10.9989, 76.9637),
    "Ukkadam Bus Stand": (10.9890, 76.9550),

    # LD-1: Gandhipuram - Karamadai
    "Mettupalayam Road Junction [sim]": (11.0345, 76.9530),
    "Perur Chettipalayam [sim]": (11.0550, 76.9490),
    "Annur Road Junction [sim]": (11.0680, 76.9460),
    "Thudiyalur [sim]": (11.0779, 76.9442),
    "Karamadai Town [sim]": (11.2380, 76.9550),
    "Karamadai Bus Stand": (11.2440, 76.9600),

    # LD-2: Gandhipuram - Thondamuthur
    "Saibaba Colony [sim]": (11.0267, 76.9405),
    "Vadavalli Junction [sim]": (11.0210, 76.9015),
    "Madukkarai Road [sim]": (11.0080, 76.8700),
    "Thondamuthur Town [sim]": (10.9950, 76.8370),
    "Thondamuthur Bus Stand": (10.9980, 76.8320),

    # LD-3: Gandhipuram - Valayar
    "Podanur Junction [sim]": (10.9632, 76.9740),
    "Coimbatore South [sim]": (10.9400, 76.9650),
    "Madukkarai [sim]": (10.9020, 76.9600),
    "Ettimadai [sim]": (10.8980, 76.8970),
    "Walayar [sim]": (10.8350, 76.8520),
    "Valayar Check Post": (10.8310, 76.8480),

    # LD-4: Ukkadam - Somanur
    "Singanallur [sim]": (10.9995, 77.0255),
    "Vellalore [sim]": (10.9670, 77.0180),
    "Karumathampatty [sim]": (11.1070, 77.1780),
    "Somanur Bus Stop": (11.0910, 77.1990),

    # LD-5: RailwayStation - Kinathukadavu
    "Kinathukadavu Town [sim]": (10.8250, 77.0180),
    "Kinathukadavu Bus Stand": (10.8200, 77.0220),

    # Template Stops
    "Central Metro Terminal": (11.0185, 76.9655),
    "Commercial Boulevard": (11.0380, 76.9850),
    "Transit Junction North": (11.0620, 77.0100),
    "Aviation Plaza": (11.0950, 77.0350),
    "International Airport Hub": (11.1300, 77.0580),
    "University Avenue": (11.0250, 76.9320),
    "Financial District": (11.0120, 76.8950),
    "Cyber City Square": (10.9980, 76.8620),
    "Innovation Tech Park": (10.9850, 76.8300),
    "South Gateway Station": (10.9900, 76.9600),
    "Riverside Promenade": (10.9650, 76.9720),
    "Harbour Crossing": (10.9400, 76.9950),
    "Old Town Market": (10.9150, 77.0250),
    "Maritime Terminal": (10.8900, 77.0500),
}


def get_default_config() -> dict:
    """Returns the default configuration (Template Dataset)."""
    return {
        "dataset_id": "template",
        "dataset_name": "Template Transit Dataset",
        "dataset_type": "Template",
        "file_path": TEMPLATE_CSV,
        "provenance": "Template Transit Prototype Dataset — Simulated Baseline Transit Network",
        "status": "ACTIVE & VERIFIED",
        "last_activated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "bus_capacity": 50,
        "models_key": "template"
    }


def get_active_config() -> dict:
    """Reads the active dataset configuration from JSON file or initializes default."""
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            # Verify file exists or auto-resolve portable relative path
            path = cfg.get("file_path", "")
            if not os.path.exists(path):
                if cfg.get("dataset_id") == "coimbatore" or "coimbatore" in path.lower():
                    cfg["file_path"] = COIMBATORE_CSV
                elif cfg.get("dataset_id") == "template" or "template" in path.lower():
                    cfg["file_path"] = TEMPLATE_CSV
                else:
                    rel = os.path.join(ROOT, "data", "uploads", os.path.basename(path))
                    if os.path.exists(rel):
                        cfg["file_path"] = rel
                    else:
                        cfg = get_default_config()
            return cfg
        except Exception:
            pass

    # Fallback to template
    cfg = get_default_config()
    save_active_config(cfg)
    return cfg


def save_active_config(cfg: dict):
    """Writes the active dataset configuration to JSON file safely."""
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
    except Exception as e:
        print(f"Warning: Failed to save active dataset config: {e}")


def load_dataset_from_path(path: str) -> pd.DataFrame:
    """Loads and returns the dataframe from path with column sanitization."""
    if not os.path.isabs(path):
        candidate = os.path.join(ROOT, path)
        if os.path.exists(candidate):
            path = candidate
    if not os.path.exists(path):
        if "coimbatore" in path.lower() and os.path.exists(COIMBATORE_CSV):
            path = COIMBATORE_CSV
        else:
            path = TEMPLATE_CSV
    df = pd.read_csv(path)
    return df


def get_active_dataset_and_meta():
    """Returns (df, meta_dict) for the currently active dataset."""
    cfg = get_active_config()
    path = cfg.get("file_path", TEMPLATE_CSV)
    df = load_dataset_from_path(path)

    # Gather live summary metrics
    corridors = list(df["corridor_id"].unique()) if "corridor_id" in df.columns else []
    stops = list(df["stop_id"].unique()) if "stop_id" in df.columns else []
    trips = len(df["trip_id"].unique()) if "trip_id" in df.columns else 0

    meta = {
        "dataset_id": cfg.get("dataset_id", "template"),
        "dataset_name": cfg.get("dataset_name", "Template Transit Dataset"),
        "dataset_type": cfg.get("dataset_type", "Template"),
        "file_path": path,
        "source_filename": os.path.basename(path),
        "total_records": len(df),
        "routes_count": len(corridors),
        "stops_count": len(stops),
        "trips_count": trips,
        "provenance": cfg.get("provenance", "Transit Dataset"),
        "status": cfg.get("status", "ACTIVE & VERIFIED"),
        "last_activated": cfg.get("last_activated", "Unknown"),
        "bus_capacity": int(cfg.get("bus_capacity", 50)),
        "models_key": cfg.get("models_key", "template"),
        "corridors": corridors,
    }
    return df, meta


def get_models_for_active_dataset():
    """Returns compatible trained ML models dictionary for active dataset."""
    cfg = get_active_config()
    models_key = cfg.get("models_key", "template")

    models = {}
    if models_key == "coimbatore":
        base_dir = os.path.join(ROOT, "models", "phase12", "local_v3")
    else:
        base_dir = os.path.join(ROOT, "models", "template")

    mapping = {
        "p12_boardings": os.path.join(base_dir, "boardings_model.joblib"),
        "p12_alightings": os.path.join(base_dir, "alightings_model.joblib"),
        "p12_occ_pct": os.path.join(base_dir, "occupancy_pct_model.joblib"),
        "p12_demand_level": os.path.join(base_dir, "demand_level_model.joblib"),
    }

    for k, p in mapping.items():
        if os.path.exists(p):
            try:
                models[k] = joblib.load(p)
            except Exception as e:
                print(f"Error loading model {k} from {p}: {e}")
                models[k] = None
        else:
            # Fallback to local_v3 if template model missing
            fallback_p = os.path.join(ROOT, "models", "phase12", "local_v3", os.path.basename(p))
            if os.path.exists(fallback_p):
                models[k] = joblib.load(fallback_p)
            else:
                models[k] = None

    return models


def get_stop_coords(stop_name: str, fallback_lat=11.0185, fallback_lon=76.9655):
    """Retrieve latitude and longitude for a stop name across all known networks."""
    clean = stop_name.replace(" [sim]", "").replace("[sim]", "").strip()
    if stop_name in STOP_COORDINATES_MAP:
        return STOP_COORDINATES_MAP[stop_name]
    if clean in STOP_COORDINATES_MAP:
        return STOP_COORDINATES_MAP[clean]
    for k, v in STOP_COORDINATES_MAP.items():
        if clean.lower() in k.lower() or k.lower() in clean.lower():
            return v
    return (fallback_lat, fallback_lon)


# ---------------------------------------------------------------------------
# DATASET VALIDATION ENGINE
# ---------------------------------------------------------------------------
REQUIRED_COLUMNS = [
    "corridor_id", "route_name", "stop_id", "stop_name", "stop_sequence",
    "hour", "day_of_week", "is_weekend", "time_of_day",
    "boardings", "alightings", "occupancy_pct"
]

COLUMN_ALIASES = {
    "route_id": "corridor_id",
    "corridor": "corridor_id",
    "line_id": "corridor_id",
    "route": "route_name",
    "name": "stop_name",
    "seq": "stop_sequence",
    "passengers_on": "boardings",
    "passengers_off": "alightings",
    "passenger_load": "load_after",
    "capacity": "bus_capacity",
    "occupancy": "occupancy_pct",
    "demand": "demand_level",
    "event_hour": "hour",
}

def validate_transit_dataset(df_input: pd.DataFrame) -> tuple[bool, dict, pd.DataFrame]:
    """
    Validates a DataFrame against project schema and quality requirements.
    Returns: (is_valid: bool, report: dict, clean_df: pd.DataFrame)
    """
    errors = []
    warnings = []
    df = df_input.copy()

    # Step 1: Auto-map compatible column aliases
    mapped_cols = {}
    for col in df.columns:
        c_lower = col.strip().lower()
        if c_lower in COLUMN_ALIASES and COLUMN_ALIASES[c_lower] not in df.columns:
            mapped_cols[col] = COLUMN_ALIASES[c_lower]

    if mapped_cols:
        df.rename(columns=mapped_cols, inplace=True)
        warnings.append(f"Auto-mapped columns: {mapped_cols}")

    # Step 2: Check Required Columns
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        # Check if we can derive time_of_day
        if "time_of_day" in missing_cols and "hour" in df.columns:
            df["time_of_day"] = df["hour"].apply(lambda h: "Morning" if 5 <= h <= 11 else ("Afternoon" if 12 <= h <= 16 else ("Evening" if 17 <= h <= 20 else "Night")))
            missing_cols.remove("time_of_day")
            warnings.append("Derived missing column 'time_of_day' from 'hour'.")

        # Check if we can derive is_weekend
        if "is_weekend" in missing_cols and "day_of_week" in df.columns:
            df["is_weekend"] = df["day_of_week"].apply(lambda d: int(d >= 5))
            missing_cols.remove("is_weekend")
            warnings.append("Derived missing column 'is_weekend' from 'day_of_week'.")

        # Check if we can derive occupancy_pct from load and capacity
        if "occupancy_pct" in missing_cols and "load_after" in df.columns and "bus_capacity" in df.columns:
            df["occupancy_pct"] = np.clip((df["load_after"] / df["bus_capacity"]) * 100.0, 0, 100).round(1)
            missing_cols.remove("occupancy_pct")
            warnings.append("Derived missing column 'occupancy_pct' from load_after / bus_capacity.")

    if missing_cols:
        errors.append(f"Missing mandatory columns: {missing_cols}")

    if errors:
        return False, {
            "status": "FAILED",
            "is_valid": False,
            "errors": errors,
            "warnings": warnings,
            "total_records": len(df),
            "valid_records": 0,
            "invalid_records": len(df),
            "corridors_count": 0,
            "stops_count": 0
        }, df

    # Step 3: Type Conversions and Value Checks
    try:
        df["hour"] = pd.to_numeric(df["hour"], errors="coerce")
        df["stop_sequence"] = pd.to_numeric(df["stop_sequence"], errors="coerce")
        df["boardings"] = pd.to_numeric(df["boardings"], errors="coerce")
        df["alightings"] = pd.to_numeric(df["alightings"], errors="coerce")
        df["occupancy_pct"] = pd.to_numeric(df["occupancy_pct"], errors="coerce")
    except Exception as e:
        errors.append(f"Data type conversion error: {str(e)}")

    # Null checks on key columns
    null_counts = df[REQUIRED_COLUMNS].isnull().sum()
    cols_with_nulls = null_counts[null_counts > 0].to_dict()
    if cols_with_nulls:
        warnings.append(f"Missing values found: {cols_with_nulls}. Rows with nulls will be dropped.")
        df.dropna(subset=REQUIRED_COLUMNS, inplace=True)

    # Range checks
    invalid_hours = df[(df["hour"] < 0) | (df["hour"] > 23)]
    if len(invalid_hours) > 0:
        errors.append(f"Found {len(invalid_hours)} records with invalid hour values (<0 or >23).")

    invalid_occ = df[(df["occupancy_pct"] < 0) | (df["occupancy_pct"] > 100)]
    if len(invalid_occ) > 0:
        warnings.append(f"Found {len(invalid_occ)} records with occupancy outside [0, 100]%. Values clipped.")
        df["occupancy_pct"] = np.clip(df["occupancy_pct"], 0, 100)

    neg_boardings = df[df["boardings"] < 0]
    if len(neg_boardings) > 0:
        errors.append(f"Found {len(neg_boardings)} records with negative boardings.")

    neg_alightings = df[df["alightings"] < 0]
    if len(neg_alightings) > 0:
        errors.append(f"Found {len(neg_alightings)} records with negative alightings.")

    # Duplicate checks
    dups = df.duplicated(subset=["corridor_id", "stop_sequence", "hour", "day_of_week", "service_date"] if "service_date" in df.columns else ["corridor_id", "stop_sequence", "hour", "day_of_week"]).sum()
    if dups > 0:
        warnings.append(f"Found {dups} duplicate stop observation records.")

    # Ensure demand_level is present
    if "demand_level" not in df.columns:
        df["demand_level"] = df["occupancy_pct"].apply(lambda o: "Low" if o < 40 else ("Medium" if o < 70 else "High"))
        warnings.append("Added computed 'demand_level' classification column.")

    # Capacity check
    if "bus_capacity" not in df.columns:
        df["bus_capacity"] = 50
        warnings.append("Assumed standard nominal bus capacity = 50 seats.")

    # Summary
    corridors_count = len(df["corridor_id"].unique())
    stops_count = len(df["stop_id"].unique())

    if corridors_count == 0:
        errors.append("Dataset contains 0 valid corridors.")

    is_valid = len(errors) == 0 and len(df) > 0

    report = {
        "status": "PASSED" if is_valid else "FAILED",
        "is_valid": is_valid,
        "errors": errors,
        "warnings": warnings,
        "total_records": len(df_input),
        "valid_records": len(df) if is_valid else 0,
        "invalid_records": len(df_input) - len(df),
        "corridors_count": corridors_count,
        "stops_count": stops_count,
        "detected_corridors": list(df["corridor_id"].unique())[:10],
    }

    return is_valid, report, df


def activate_uploaded_dataset(clean_df: pd.DataFrame, filename: str) -> dict:
    """
    Saves the validated dataset version and switches the active configuration to it.
    """
    timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = re.sub(r"[^a-zA-Z0-9_\.]", "_", filename)
    saved_filename = f"dataset_{timestamp_str}_{safe_name}"
    saved_path = os.path.join(UPLOADS_DIR, saved_filename)

    # Save to versioned storage
    clean_df.to_csv(saved_path, index=False)

    # Detect if this is Coimbatore prototype dataset
    is_cbe = False
    if "LD-1" in clean_df["corridor_id"].values or "coimbatore" in filename.lower():
        is_cbe = True

    dataset_name = "Coimbatore Prototype Dataset" if is_cbe else f"User Dataset ({filename})"
    dataset_type = "Coimbatore Prototype" if is_cbe else "User-Uploaded Dataset"
    provenance = ("Coimbatore Prototype Dataset — Synthetic/Simulated Data"
                  if is_cbe else f"Uploaded Transit Operations Dataset ({filename})")
    models_key = "coimbatore" if is_cbe else "template"

    cfg = {
        "dataset_id": "coimbatore" if is_cbe else f"upload_{timestamp_str}",
        "dataset_name": dataset_name,
        "dataset_type": dataset_type,
        "file_path": saved_path,
        "provenance": provenance,
        "status": "ACTIVE & VERIFIED",
        "last_activated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "bus_capacity": int(clean_df["bus_capacity"].iloc[0]) if "bus_capacity" in clean_df.columns else 50,
        "models_key": models_key,
        "original_filename": filename,
        "version_id": saved_filename
    }

    save_active_config(cfg)
    return cfg


def restore_template_dataset() -> dict:
    """Restores the original Template Dataset configuration."""
    cfg = get_default_config()
    save_active_config(cfg)
    return cfg
