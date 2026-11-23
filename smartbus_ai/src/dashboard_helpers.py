"""
SmartBus AI - Dashboard helper functions (Phase 6 update).
Supports two experiment configurations:
  - "baseline"   : original 500-row experiment (models/, reports/)
  - "realistic"  : sequential 4169-row experiment (models/realistic/, reports/realistic/)
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
import joblib

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# ---------------------------------------------------------------------------
# Experiment configurations
# Each entry maps a config key to all paths and feature schemas for that
# experiment. Adding a third experiment only requires a new entry here.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Real-data experiment config (AC Transit APC, Feb 2019)
# No models trained yet -- check_experiment_files() will report missing.
# ---------------------------------------------------------------------------
_REAL_REPORTS = os.path.join(ROOT, "reports", "real_data")
_REAL_PROCESSED = os.path.join(ROOT, "data", "processed", "real")

EXPERIMENTS = {
    "real": {
        "label":       "AC Transit APC -- Real Sample (Feb 2019, ~40k records)",
        "description": (
            "39,999-record stratified sample from 3M real AC Transit APC "
            "stop events, February 2019. Licence: CC BY 4.0. "
            "Targets: boardings and alightings (regression). "
            "No capacity in dataset -- occupancy % not computed."
        ),
        "features_csv":  os.path.join(_REAL_PROCESSED, "ac_transit_sample_40k.csv"),
        "reg_model":     os.path.join(ROOT, "models", "real", "best_boardings_model.joblib"),
        "clf_model":     None,
        "reports_dir":   _REAL_REPORTS,
        "reg_csv":       os.path.join(_REAL_REPORTS, "real_boardings_regression.csv"),
        "clf_csv":       None,
        "fi_csv":        None,
        "reg_plot":      os.path.join(_REAL_REPORTS, "real_boardings_regression.png"),
        "cm_plot":       None,
        "summary_txt":   os.path.join(_REAL_REPORTS, "dataset_strategy_report.txt"),
        "cluster_csv":   None,
        "anomaly_csv":   None,
        "reg_target":    "boardings",
        "clf_target":    None,
        "num_features":  ["hour", "day_of_week", "is_weekend", "passenger_load"],
        "cat_features":  ["route_id", "stop_id", "time_of_day"],
        "routes":        [],
        "capacity":      None,
        "source_url":    "https://huggingface.co/datasets/somemone/ac-transit-apc",
        "licence":       "CC BY 4.0",
        "geographic_coverage": "Alameda and Contra Costa counties, California",
        "models_trained": True,
    },
    "local": {
        "label":       "Coimbatore Local Prototype [SYNTHETIC]",
        "description": (
            "11,096-row SYNTHETIC prototype for Coimbatore, Tamil Nadu. "
            "All routes, stops, and passenger counts are simulated. "
            "Targets: boardings (regression), occupancy_pct (regression), "
            "demand_level (classification: Low/Medium/High). "
            "Capacity=60 explicitly defined."
        ),
        "features_csv":  os.path.join(ROOT, "data", "processed", "local",
                                      "coimbatore_smartbus_dataset.csv"),
        "reg_model":     os.path.join(ROOT, "models", "local",
                                      "best_boardings_model.joblib"),
        "clf_model":     os.path.join(ROOT, "models", "local",
                                      "best_demand_level_model.joblib"),
        "reports_dir":   os.path.join(ROOT, "reports", "local"),
        "reg_csv":       os.path.join(ROOT, "reports", "local",
                                      "local_boardings_regression.csv"),
        "clf_csv":       os.path.join(ROOT, "reports", "local",
                                      "local_demand_classification.csv"),
        "fi_csv":        None,
        "reg_plot":      os.path.join(ROOT, "reports", "local",
                                      "local_boardings_regression.png"),
        "cm_plot":       os.path.join(ROOT, "reports", "local",
                                      "local_demand_confusion_matrix.png"),
        "summary_txt":   os.path.join(_REAL_REPORTS, "dataset_strategy_report.txt"),
        "cluster_csv":   None,
        "anomaly_csv":   None,
        "reg_target":    "boardings",
        "clf_target":    "demand_level",
        "num_features":  ["stop_sequence", "hour", "day_of_week", "is_weekend"],
        "cat_features":  ["route_id", "stop_id", "time_of_day"],
        "routes":        ["CBE-1","CBE-2","CBE-3","CBE-4","CBE-5",
                          "CBE-6","CBE-7","CBE-8","CBE-9","CBE-10"],
        "capacity":      60,
        "source_url":    None,
        "licence":       "Synthetic prototype -- no licence",
        "geographic_coverage": "Coimbatore, Tamil Nadu (simulated)",
        "models_trained": True,
    },
    "baseline": {
        "label":        "Original Baseline Experiment",
        "description":  (
            "500-row synthetic dataset. Occupancy assigned randomly per row "
            "(no trip continuity). Leakage-safe features: stop_sequence, "
            "stop_progress, hour, day_of_week, is_weekend, route_id, time_of_day."
        ),
        "features_csv":  os.path.join(ROOT, "data", "processed", "features.csv"),
        "reg_model":     os.path.join(ROOT, "models", "best_regression_model.joblib"),
        "clf_model":     os.path.join(ROOT, "models", "best_classification_model.joblib"),
        "reports_dir":   os.path.join(ROOT, "reports"),
        "reg_csv":       os.path.join(ROOT, "reports", "regression_comparison.csv"),
        "clf_csv":       os.path.join(ROOT, "reports", "classification_comparison.csv"),
        "fi_csv":        os.path.join(ROOT, "reports", "feature_importance.csv"),
        "reg_plot":      os.path.join(ROOT, "reports", "regression_model_comparison.png"),
        "cm_plot":       os.path.join(ROOT, "reports", "confusion_matrix.png"),
        "summary_txt":   os.path.join(ROOT, "reports", "model_evaluation_summary.txt"),
        "cluster_csv":   os.path.join(ROOT, "reports", "clustering_summary.csv"),
        "anomaly_csv":   os.path.join(ROOT, "reports", "anomaly_summary.csv"),
        "reg_target":    "occupancy_pct",
        "clf_target":    "crowd_level",
        "num_features":  ["stop_sequence", "stop_progress", "hour",
                          "day_of_week", "is_weekend"],
        "cat_features":  ["route_id", "time_of_day"],
        "routes":        ["R10", "R20", "R30"],
        "capacity":      80,
    },
    "realistic": {
        "label":        "Sequential Passenger-Flow Experiment",
        "description":  (
            "4,169-row synthetic dataset with physically consistent occupancy "
            "evolution across stops. Key feature: lag_occ_after (previous-stop "
            "occupancy, genuinely available before the next stop is served)."
        ),
        "features_csv":  os.path.join(ROOT, "data", "processed", "realistic",
                                      "features_realistic.csv"),
        "reg_model":     os.path.join(ROOT, "models", "realistic",
                                      "best_regression_model.joblib"),
        "clf_model":     os.path.join(ROOT, "models", "realistic",
                                      "best_classification_model.joblib"),
        "reports_dir":   os.path.join(ROOT, "reports", "realistic"),
        "reg_csv":       os.path.join(ROOT, "reports", "realistic",
                                      "regression_comparison.csv"),
        "clf_csv":       os.path.join(ROOT, "reports", "realistic",
                                      "classification_comparison.csv"),
        "fi_csv":        os.path.join(ROOT, "reports", "realistic",
                                      "feature_importance.csv"),
        "reg_plot":      os.path.join(ROOT, "reports", "realistic",
                                      "regression_model_comparison.png"),
        "cm_plot":       os.path.join(ROOT, "reports", "realistic",
                                      "confusion_matrix.png"),
        "summary_txt":   os.path.join(ROOT, "reports", "realistic",
                                      "experiment_summary.txt"),
        "cluster_csv":   None,
        "anomaly_csv":   None,
        "reg_target":    "occ_after_pct",
        "clf_target":    "crowd_level_after",
        "num_features":  ["lag_occ_after", "lag_passengers_on", "lag_passengers_off",
                          "lag_occ_change", "stop_sequence", "stop_progress",
                          "n_stops_in_trip", "hour", "day_of_week", "is_weekend"],
        "cat_features":  ["route_id", "time_of_day"],
        "routes":        ["R10", "R20", "R30", "R40"],
        "capacity":      60,
    },
}


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def hour_to_time_of_day(hour: int) -> str:
    if 5 <= hour <= 11:
        return "Morning"
    if 12 <= hour <= 16:
        return "Afternoon"
    if 17 <= hour <= 20:
        return "Evening"
    return "Night"


def load_report_csv(path: str) -> pd.DataFrame | None:
    if path and os.path.exists(path):
        return pd.read_csv(path)
    return None


def load_text_report(path: str) -> str:
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return f.read()
    return "Report file not found."


def check_experiment_files(exp_key: str) -> list[str]:
    """Return list of missing critical files for the given experiment."""
    cfg = EXPERIMENTS[exp_key]
    required = [cfg["features_csv"], cfg["reg_model"], cfg["reg_csv"]]
    # clf_model and clf_csv are None for experiments without classification
    if cfg.get("clf_model"):
        required.append(cfg["clf_model"])
    if cfg.get("clf_csv"):
        required.append(cfg["clf_csv"])
    return [p for p in required if p and not os.path.exists(p)]


# ---------------------------------------------------------------------------
# Cached loaders (called with experiment key so Streamlit caches per-key)
# ---------------------------------------------------------------------------

def load_features(exp_key: str) -> pd.DataFrame:
    path = EXPERIMENTS[exp_key]["features_csv"]
    df = pd.read_csv(path)
    # Different experiments use different timestamp column names
    for ts_col in ["timestamp", "event_timestamp", "event_date"]:
        if ts_col in df.columns:
            df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
    return df


def load_reg_model(exp_key: str):
    return joblib.load(EXPERIMENTS[exp_key]["reg_model"])


def load_clf_model(exp_key: str):
    path = EXPERIMENTS[exp_key].get("clf_model")
    if not path or not os.path.exists(path):
        return None
    return joblib.load(path)


# ---------------------------------------------------------------------------
# Best-model helpers (read from saved CSVs, never hardcoded)
# ---------------------------------------------------------------------------

def get_best_reg(exp_key: str) -> dict | None:
    """Return the best regression row as a dict, or None if file missing."""
    df = load_report_csv(EXPERIMENTS[exp_key]["reg_csv"])
    if df is None:
        return None
    non_dummy = df[df["Model"] != "DummyRegressor"]
    if non_dummy.empty:
        return None
    return non_dummy.loc[non_dummy["RMSE"].idxmin()].to_dict()


def get_best_clf(exp_key: str) -> dict | None:
    """Return the best classification row as a dict, or None if file missing."""
    clf_csv = EXPERIMENTS[exp_key].get("clf_csv")
    if not clf_csv:
        return None
    df = load_report_csv(clf_csv)
    if df is None:
        return None
    non_dummy = df[df["Model"] != "DummyClassifier"]
    if non_dummy.empty:
        return None
    return non_dummy.loc[non_dummy["Macro_F1"].idxmax()].to_dict()


# ---------------------------------------------------------------------------
# Input-row builders — one per experiment
# ---------------------------------------------------------------------------

def build_baseline_input(route_id: str, stop_sequence: int, hour: int,
                         day_of_week: int, is_weekend: int,
                         stop_progress: float) -> pd.DataFrame:
    """Build input row for the baseline pipeline (7 features)."""
    cfg = EXPERIMENTS["baseline"]
    tod = hour_to_time_of_day(hour)
    row = {
        "stop_sequence": stop_sequence,
        "stop_progress": stop_progress,
        "hour":          hour,
        "day_of_week":   day_of_week,
        "is_weekend":    is_weekend,
        "route_id":      route_id,
        "time_of_day":   tod,
    }
    all_feats = cfg["num_features"] + cfg["cat_features"]
    return pd.DataFrame([row])[all_feats]


def build_realistic_input(route_id: str, stop_sequence: int, hour: int,
                          day_of_week: int, is_weekend: int,
                          stop_progress: float, n_stops_in_trip: int,
                          lag_occ_after: int, lag_passengers_on: int,
                          lag_passengers_off: int) -> pd.DataFrame:
    """
    Build input row for the realistic pipeline (12 features).
    lag_occ_change is derived from lag_passengers_on - lag_passengers_off
    (the net change at the previous stop), which is computable from the
    other user-supplied lag inputs.
    """
    cfg = EXPERIMENTS["realistic"]
    tod = hour_to_time_of_day(hour)
    lag_occ_change = lag_passengers_on - lag_passengers_off
    row = {
        "lag_occ_after":      lag_occ_after,
        "lag_passengers_on":  lag_passengers_on,
        "lag_passengers_off": lag_passengers_off,
        "lag_occ_change":     lag_occ_change,
        "stop_sequence":      stop_sequence,
        "stop_progress":      stop_progress,
        "n_stops_in_trip":    n_stops_in_trip,
        "hour":               hour,
        "day_of_week":        day_of_week,
        "is_weekend":         is_weekend,
        "route_id":           route_id,
        "time_of_day":        tod,
    }
    all_feats = cfg["num_features"] + cfg["cat_features"]
    return pd.DataFrame([row])[all_feats]


def build_real_input(route_id: str, stop_id: str, hour: int,
                     day_of_week: int, is_weekend: int,
                     passenger_load: int) -> pd.DataFrame:
    """Build input row for the AC Transit real-data pipeline (7 features)."""
    cfg = EXPERIMENTS["real"]
    tod = hour_to_time_of_day(hour)
    row = {
        "hour":           hour,
        "day_of_week":    day_of_week,
        "is_weekend":     is_weekend,
        "passenger_load": passenger_load,
        "route_id":       str(route_id),
        "stop_id":        str(stop_id),
        "time_of_day":    tod,
    }
    all_feats = cfg["num_features"] + cfg["cat_features"]
    return pd.DataFrame([row])[all_feats]


def build_local_input(route_id: str, stop_id: str, stop_sequence: int,
                      hour: int, day_of_week: int,
                      is_weekend: int) -> pd.DataFrame:
    """Build input row for the Coimbatore local pipeline (7 features)."""
    cfg = EXPERIMENTS["local"]
    tod = hour_to_time_of_day(hour)
    row = {
        "stop_sequence": stop_sequence,
        "hour":          hour,
        "day_of_week":   day_of_week,
        "is_weekend":    is_weekend,
        "route_id":      route_id,
        "stop_id":       stop_id,
        "time_of_day":   tod,
    }
    all_feats = cfg["num_features"] + cfg["cat_features"]
    return pd.DataFrame([row])[all_feats]


# ---------------------------------------------------------------------------
# Prediction wrappers
# ---------------------------------------------------------------------------

def predict_occupancy(model, row: pd.DataFrame) -> float:
    return float(model.predict(row)[0])


def predict_crowd(model, row: pd.DataFrame) -> str:
    return str(model.predict(row)[0])


# ---------------------------------------------------------------------------
# Recommendation scoring (unchanged from Phase 4)
# ---------------------------------------------------------------------------

def recommend_bus(buses: list[dict], crowd_weight: float = 0.6) -> list[dict]:
    """
    Score = (1-crowd_weight)*(1-norm_wait) + crowd_weight*(1-norm_crowd)
    Higher score = better option.
    """
    if not buses:
        return []
    max_wait  = max(b["wait_min"]  for b in buses) or 1
    max_crowd = max(b["crowd_pct"] for b in buses) or 1
    for b in buses:
        nw = b["wait_min"]  / max_wait
        nc = b["crowd_pct"] / max_crowd
        b["score"] = round((1 - crowd_weight) * (1 - nw) +
                            crowd_weight * (1 - nc), 3)
    buses.sort(key=lambda x: x["score"], reverse=True)
    for i, b in enumerate(buses):
        b["rank"] = i + 1
    return buses
