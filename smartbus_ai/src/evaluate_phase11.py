"""
SmartBus AI -- Phase 11: Out-of-Sample Evaluation
==================================================
Evaluates the five Phase 8 saved models against the two Phase 10 datasets.
Read-only with respect to all existing project assets.

Models evaluated
----------------
  A  models/local/best_boardings_model.joblib      -> local_v3 boardings
  B  models/local/best_occupancy_pct_model.joblib  -> local_v3 occupancy_pct
  C  models/local/best_demand_level_model.joblib   -> local_v3 demand_level
  D  models/real/best_boardings_model.joblib       -> real_v2 boardings
  E  models/real/best_alightings_model.joblib      -> real_v2 alightings

Excluded (incompatible feature schema -- lag features not present):
  models/realistic/best_regression_model.joblib
  models/realistic/best_classification_model.joblib

Outputs (all new, nothing existing is touched)
-----------------------------------------------
  reports/phase11/real_v2_boardings_eval.csv
  reports/phase11/real_v2_alightings_eval.csv
  reports/phase11/real_v2_residuals_boardings.csv
  reports/phase11/real_v2_residuals_alightings.csv
  reports/phase11/local_v3_boardings_eval.csv
  reports/phase11/local_v3_occupancy_eval.csv
  reports/phase11/local_v3_demand_clf_eval.csv
  reports/phase11/local_v3_demand_per_class.csv
  reports/phase11/local_v3_demand_confusion_matrix.png
  reports/phase11/local_v3_corridor_breakdown.csv
  reports/phase11/phase11_evaluation_report.txt
  reports/phase11/phase11_evaluation_report_summary.txt

Run from smartbus_ai/:
    python src/evaluate_phase11.py
"""

import os
import sys
import warnings
import textwrap
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib

from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
    classification_report,
)

warnings.filterwarnings("ignore")

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR    = os.path.join(ROOT, "reports", "phase11")

# ---------------------------------------------------------------------------
# Paths -- read-only sources
# ---------------------------------------------------------------------------
PATH_LOCAL_V3  = os.path.join(ROOT, "data", "processed", "local_v3",
                               "coimbatore_longdistance_v3.csv")
PATH_REAL_V2   = os.path.join(ROOT, "data", "processed", "real_v2",
                               "ac_transit_benchmark_anonymized.csv")

MODEL_A = os.path.join(ROOT, "models", "local", "best_boardings_model.joblib")
MODEL_B = os.path.join(ROOT, "models", "local", "best_occupancy_pct_model.joblib")
MODEL_C = os.path.join(ROOT, "models", "local", "best_demand_level_model.joblib")
MODEL_D = os.path.join(ROOT, "models", "real",  "best_boardings_model.joblib")
MODEL_E = os.path.join(ROOT, "models", "real",  "best_alightings_model.joblib")

# ---------------------------------------------------------------------------
# Feature schemas -- verified from src/train_phase8_models.py source code
# ---------------------------------------------------------------------------
LOCAL_NUM = ["stop_sequence", "hour", "day_of_week", "is_weekend"]
LOCAL_CAT = ["route_id", "stop_id", "time_of_day"]   # route_id = proxy col
LOCAL_ALL = LOCAL_NUM + LOCAL_CAT

REAL_NUM  = ["hour", "day_of_week", "is_weekend", "passenger_load"]
REAL_CAT  = ["route_id", "stop_id", "time_of_day"]
REAL_ALL  = REAL_NUM + REAL_CAT

# Demand thresholds
PHASE8_LOW_T  = 40   # from src/config.py CROWD_LOW_THRESHOLD
PHASE8_HIGH_T = 70   # from src/config.py CROWD_HIGH_THRESHOLD
V3_HIGH_T     = 75   # used in generate_phase10_v3.py


# ---------------------------------------------------------------------------
# Output guard
# ---------------------------------------------------------------------------
def _guard_outputs():
    if os.path.exists(OUT_DIR) and os.listdir(OUT_DIR):
        print("ERROR: reports/phase11/ already exists and is non-empty.")
        print("Remove it manually before re-running.")
        sys.exit(1)
    os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _reg_metrics(y_true, y_pred):
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(mean_squared_error(y_true, y_pred) ** 0.5)
    r2   = float(r2_score(y_true, y_pred))
    return mae, rmse, r2


def _demand_label_phase8(occ_pct):
    """Re-derive demand label using Phase 8 training thresholds (High>=70%)."""
    if occ_pct < PHASE8_LOW_T:  return "Low"
    if occ_pct < PHASE8_HIGH_T: return "Medium"
    return "High"


def _demand_label_v3(occ_pct):
    """Native v3 threshold (High>=75%)."""
    if occ_pct < PHASE8_LOW_T: return "Low"
    if occ_pct < V3_HIGH_T:    return "Medium"
    return "High"


def _print_section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


# ---------------------------------------------------------------------------
# PART 1 -- AC Transit real_v2 evaluation
# ---------------------------------------------------------------------------

def _inspect_real_schema(df):
    """Print schema compatibility report for real_v2 vs Model D/E."""
    print("\n  Schema inspection (real_v2 vs Model D/E feature schema):")
    print(f"    Model expects numeric : {REAL_NUM}")
    print(f"    Model expects cat     : {REAL_CAT}")
    present = [c for c in REAL_ALL if c in df.columns]
    missing = [c for c in REAL_ALL if c not in df.columns]
    print(f"    Present in real_v2    : {present}")
    print(f"    Missing from real_v2  : {missing}")
    # Check route_id / stop_id encoding
    sample_routes = df["route_id"].unique()[:5].tolist()
    sample_stops  = df["stop_id"].unique()[:5].tolist()
    print(f"    route_id sample (anonymized): {sample_routes}")
    print(f"    stop_id  sample (anonymized): {sample_stops}")
    print("    WARNING: All route_id and stop_id values are anonymized")
    print("    (R0001-R1244, S0001-S4344). The OrdinalEncoder in Models D/E")
    print("    was fitted on original integer-string IDs from Phase 8.")
    print("    All real_v2 categorical IDs will be encoded as unknown=-1.")
    print("    Models rely entirely on numeric features for these rows.")
    # quality_flag check
    qf = df["quality_flag"].value_counts().to_dict()
    print(f"    quality_flag distribution: {qf}")
    non_ok = (df["quality_flag"] != "ok").sum()
    print(f"    Rows with quality_flag != 'ok': {non_ok}  (filtered out if any)")


def _split_real_v2(df):
    """
    Chronological split by service_date (matching Phase 8 approach).
    Last 20% of unique dates -> test set.
    No trip_id exists in real_v2; date-based split is the only
    leakage-safe option. Documented limitation.
    """
    df = df[df["quality_flag"] == "ok"].copy()
    dates  = sorted(pd.to_datetime(df["service_date"]).unique())
    n_test = max(1, int(round(len(dates) * 0.20)))
    cutoff = dates[-n_test]
    train  = df[pd.to_datetime(df["service_date"]) < cutoff].copy()
    test   = df[pd.to_datetime(df["service_date"]) >= cutoff].copy()
    print(f"\n  Split: chronological by service_date (last {n_test} of "
          f"{len(dates)} dates = test)")
    print(f"  Cutoff date : {cutoff.date()}")
    print(f"  Train rows  : {len(train):,}  |  Test rows: {len(test):,}")
    print("  NOTE: No trip_id in real_v2. Date-based split is the only")
    print("  defensible chronological grouping available.")
    return train, test, str(cutoff.date())


def evaluate_real_v2(model_d, model_e):
    _print_section("PART 1 -- AC Transit real_v2 Evaluation")

    df = pd.read_csv(PATH_REAL_V2)
    df["route_id"] = df["route_id"].astype(str)
    df["stop_id"]  = df["stop_id"].astype(str)
    print(f"  Loaded real_v2: {len(df):,} rows x {len(df.columns)} cols")

    _inspect_real_schema(df)
    train, test, cutoff = _split_real_v2(df)

    results = {}

    for target, model, model_name in [
        ("boardings",  model_d, "HistGradientBoostingRegressor (Model D)"),
        ("alightings", model_e, "RandomForestRegressor (Model E)"),
    ]:
        print(f"\n  --- Target: {target} ---")
        X_tr = train[REAL_ALL]
        y_tr = train[target]
        X_te = test[REAL_ALL]
        y_te = test[target]

        # Baseline
        dummy = DummyRegressor(strategy="mean")
        dummy.fit(X_tr, y_tr)
        d_pred = dummy.predict(X_te)
        d_mae, d_rmse, d_r2 = _reg_metrics(y_te, d_pred)

        # Saved model
        m_pred = model.predict(X_te)
        m_mae, m_rmse, m_r2 = _reg_metrics(y_te, m_pred)

        print(f"    DummyRegressor (mean baseline): "
              f"MAE={d_mae:.3f}  RMSE={d_rmse:.3f}  R2={d_r2:.3f}")
        print(f"    {model_name}: "
              f"MAE={m_mae:.3f}  RMSE={m_rmse:.3f}  R2={m_r2:.3f}")

        # Non-zero rows MAPE
        nz_mask = y_te > 0
        nz_count = int(nz_mask.sum())
        if nz_count > 0:
            mape = float(np.mean(np.abs(
                (y_te[nz_mask].values - m_pred[nz_mask]) /
                y_te[nz_mask].values)) * 100)
            print(f"    MAPE on non-zero rows ({nz_count:,}): {mape:.1f}%")
        else:
            mape = float("nan")

        # Save eval CSV
        eval_df = pd.DataFrame([
            {"Model": "DummyRegressor_mean", "MAE": round(d_mae, 4),
             "RMSE": round(d_rmse, 4), "R2": round(d_r2, 4),
             "n_test_rows": len(y_te), "split_cutoff_date": cutoff,
             "MAPE_nonzero_pct": "N/A"},
            {"Model": model_name, "MAE": round(m_mae, 4),
             "RMSE": round(m_rmse, 4), "R2": round(m_r2, 4),
             "n_test_rows": len(y_te), "split_cutoff_date": cutoff,
             "MAPE_nonzero_pct": round(mape, 2) if not np.isnan(mape) else "N/A"},
        ])
        csv_path = os.path.join(OUT_DIR, f"real_v2_{target}_eval.csv")
        eval_df.to_csv(csv_path, index=False)
        print(f"    Saved: {csv_path}")

        # Save residuals CSV (capped at 20k rows to keep file size reasonable)
        res_df = pd.DataFrame({
            "actual":    y_te.values,
            "predicted": m_pred.round(4),
            "residual":  (m_pred - y_te.values).round(4),
            "route_id":  test["route_id"].values,
            "stop_id":   test["stop_id"].values,
            "hour":      test["hour"].values,
        }).head(20000)
        res_path = os.path.join(OUT_DIR, f"real_v2_residuals_{target}.csv")
        res_df.to_csv(res_path, index=False)
        print(f"    Saved residuals ({len(res_df):,} rows): {res_path}")

        results[target] = {
            "dummy_mae": d_mae, "dummy_rmse": d_rmse,
            "model_mae": m_mae, "model_rmse": m_rmse, "model_r2": m_r2,
            "n_test": len(y_te), "cutoff": cutoff,
            "model_name": model_name,
        }

    return results


# ---------------------------------------------------------------------------
# PART 2 -- Coimbatore local_v3 evaluation
# ---------------------------------------------------------------------------

def _inspect_local_schema(df):
    """Print schema compatibility report for local_v3 vs Model A/B/C."""
    print("\n  Schema inspection (local_v3 vs Model A/B/C feature schema):")
    print(f"    Model expects numeric : {LOCAL_NUM}")
    print(f"    Model expects cat     : {LOCAL_CAT}")
    # route_id is absent; corridor_id is the proxy
    has_route_id   = "route_id"   in df.columns
    has_corridor   = "corridor_id" in df.columns
    has_stop_id    = "stop_id"    in df.columns
    has_stop_seq   = "stop_sequence" in df.columns
    has_time_of_day= "time_of_day" in df.columns
    print(f"    route_id present      : {has_route_id}  "
          f"(corridor_id present: {has_corridor})")
    print(f"    stop_id present       : {has_stop_id}")
    print(f"    stop_sequence present : {has_stop_seq}")
    print(f"    time_of_day present   : {has_time_of_day}")
    print("    PROXY MAPPING: corridor_id -> route_id column for model input.")
    print("    All corridor_id values (LD-1..LD-5) are UNKNOWN to the")
    print("    OrdinalEncoder (trained on CBE-1..CBE-10). Encoded as -1.")
    print("    All stop_id values (LD-1-S01..) are UNKNOWN to the encoder.")
    print("    Encoded as -1. Numeric features carry all available signal.")
    tod_vals = sorted(df["time_of_day"].unique().tolist())
    print(f"    time_of_day values in v3: {tod_vals}")
    print("    NOTE: 'Night' is absent from v3 (all trips 06-19h).")
    print("    Phase 8 training data included Night. No impact on inference.")
    print(f"    bus_capacity in v3: {df['bus_capacity'].unique().tolist()}")
    print(f"    CAPACITY MISMATCH: Phase 8 trained on capacity=60; v3 uses 50.")
    print("    occupancy_pct values in v3 are systematically higher for the")
    print("    same absolute load. Distributional shift is expected.")


def _split_local_v3(df):
    """
    Trip-grouped chronological split.
    Sort trips by their earliest service_date, assign last 20% to test.
    Verifies zero overlap between train and test trip sets.
    """
    trip_first = (
        df.groupby("trip_id")["service_date"]
        .min()
        .reset_index()
        .sort_values("service_date")
    )
    n_trips  = len(trip_first)
    n_test   = max(1, int(round(n_trips * 0.20)))
    n_train  = n_trips - n_test

    train_trips = set(trip_first.iloc[:n_train]["trip_id"])
    test_trips  = set(trip_first.iloc[n_train:]["trip_id"])

    # Verify zero overlap
    overlap = train_trips & test_trips
    assert len(overlap) == 0, f"Trip overlap detected: {len(overlap)} trips"

    train = df[df["trip_id"].isin(train_trips)].copy()
    test  = df[df["trip_id"].isin(test_trips)].copy()

    cutoff = trip_first.iloc[n_train]["service_date"]
    print(f"\n  Split: trip-grouped chronological (last {n_test} of "
          f"{n_trips} trips = test)")
    print(f"  Cutoff service_date : {cutoff}")
    print(f"  Train trips : {n_train:,}  |  Test trips : {n_test:,}")
    print(f"  Train rows  : {len(train):,}  |  Test rows  : {len(test):,}")
    print(f"  Trip overlap between train and test: {len(overlap)}  [OK]")
    return train, test, str(cutoff)


def evaluate_local_v3_regression(model_a, model_b, train, test, cutoff):
    """Evaluate Models A and B on local_v3 test split."""
    _print_section("PART 2a -- local_v3 Regression (boardings, occupancy_pct)")

    # Build feature frame: rename corridor_id -> route_id for model input
    def _build_X(df):
        X = df[["stop_sequence", "hour", "day_of_week", "is_weekend",
                "corridor_id", "stop_id", "time_of_day"]].copy()
        X = X.rename(columns={"corridor_id": "route_id"})
        return X

    X_tr = _build_X(train)
    X_te = _build_X(test)

    reg_results = {}
    corridor_rows = []

    for target, model, model_name in [
        ("boardings",    model_a, "HistGradientBoostingRegressor (Model A)"),
        ("occupancy_pct",model_b, "HistGradientBoostingRegressor (Model B)"),
    ]:
        print(f"\n  --- Target: {target} ---")
        y_tr = train[target]
        y_te = test[target]

        # Baseline
        dummy = DummyRegressor(strategy="mean")
        dummy.fit(X_tr, y_tr)
        d_pred = dummy.predict(X_te)
        d_mae, d_rmse, d_r2 = _reg_metrics(y_te, d_pred)

        # Saved model
        m_pred = model.predict(X_te)
        m_mae, m_rmse, m_r2 = _reg_metrics(y_te, m_pred)

        print(f"    DummyRegressor (mean baseline): "
              f"MAE={d_mae:.3f}  RMSE={d_rmse:.3f}  R2={d_r2:.3f}")
        print(f"    {model_name}: "
              f"MAE={m_mae:.3f}  RMSE={m_rmse:.3f}  R2={m_r2:.3f}")

        if target == "occupancy_pct":
            print("    CAPACITY MISMATCH NOTE: Model B trained on capacity=60 data.")
            print("    v3 occupancy_pct computed with capacity=50. Distributional")
            print("    shift expected. Higher RMSE vs Phase 8 test is anticipated.")

        # Save eval CSV
        eval_df = pd.DataFrame([
            {"Model": "DummyRegressor_mean", "MAE": round(d_mae, 4),
             "RMSE": round(d_rmse, 4), "R2": round(d_r2, 4),
             "n_test_rows": len(y_te), "split_cutoff_date": cutoff},
            {"Model": model_name, "MAE": round(m_mae, 4),
             "RMSE": round(m_rmse, 4), "R2": round(m_r2, 4),
             "n_test_rows": len(y_te), "split_cutoff_date": cutoff},
        ])
        csv_path = os.path.join(OUT_DIR, f"local_v3_{target}_eval.csv")
        eval_df.to_csv(csv_path, index=False)
        print(f"    Saved: {csv_path}")

        # Per-corridor breakdown
        for cid in sorted(test["corridor_id"].unique()):
            mask = test["corridor_id"] == cid
            yt_c = y_te[mask]
            yp_c = m_pred[mask]
            if len(yt_c) == 0:
                continue
            c_mae  = float(mean_absolute_error(yt_c, yp_c))
            c_rmse = float(mean_squared_error(yt_c, yp_c) ** 0.5)
            corridor_rows.append({
                "corridor_id": cid,
                "target": target,
                "n_rows": int(mask.sum()),
                "MAE": round(c_mae, 4),
                "RMSE": round(c_rmse, 4),
            })

        reg_results[target] = {
            "dummy_mae": d_mae, "dummy_rmse": d_rmse,
            "model_mae": m_mae, "model_rmse": m_rmse, "model_r2": m_r2,
            "n_test": len(y_te), "cutoff": cutoff,
            "model_name": model_name,
        }

    # Save corridor breakdown
    corr_df = pd.DataFrame(corridor_rows)
    corr_path = os.path.join(OUT_DIR, "local_v3_corridor_breakdown.csv")
    corr_df.to_csv(corr_path, index=False)
    print(f"\n  Saved corridor breakdown: {corr_path}")

    return reg_results


def evaluate_local_v3_classification(model_c, train, test, cutoff):
    """Evaluate Model C on local_v3 test split with dual threshold reporting."""
    _print_section("PART 2b -- local_v3 Classification (demand_level)")

    print("\n  THRESHOLD DISCLOSURE:")
    print(f"    Phase 8 training threshold : High >= {PHASE8_HIGH_T}%  "
          f"(src/config.py CROWD_HIGH_THRESHOLD=70)")
    print(f"    Phase 10 v3 native threshold: High >= {V3_HIGH_T}%  "
          f"(generate_phase10_v3.py HIGH_THRESHOLD=75)")
    print("    Evaluation uses BOTH thresholds separately.")
    print("    The v3 demand_level column is NOT used as the target directly.")
    print("    Targets are re-derived from occupancy_pct for each threshold.")

    print("\n  TRAINING DATA CLASS IMBALANCE DISCLOSURE:")
    print("    Phase 8 training set (11,096 rows, capacity=60):")
    print("      Low=10,031 (90.4%)  Medium=1,059 (9.5%)  High=6 (0.05%)")
    print("    *** CRITICAL: Only 6 High-class training examples. ***")
    print("    High-class recall is expected to be near zero.")
    print("    Macro F1 will be dominated by Low/Medium performance.")

    def _build_X(df):
        X = df[["stop_sequence", "hour", "day_of_week", "is_weekend",
                "corridor_id", "stop_id", "time_of_day"]].copy()
        X = X.rename(columns={"corridor_id": "route_id"})
        return X

    X_tr_raw = _build_X(train)
    X_te     = _build_X(test)

    clf_results = []
    per_class_rows = []

    for thresh_name, thresh_val, label_fn in [
        ("phase8_70pct", PHASE8_HIGH_T, _demand_label_phase8),
        ("v3_native_75pct", V3_HIGH_T,  _demand_label_v3),
    ]:
        print(f"\n  -- Threshold: {thresh_name} (High >= {thresh_val}%) --")

        y_tr = train["occupancy_pct"].apply(label_fn)
        y_te = test["occupancy_pct"].apply(label_fn)

        # Class distribution in test set
        te_dist = y_te.value_counts().to_dict()
        print(f"    Test class distribution: {te_dist}")

        classes = ["Low", "Medium", "High"]

        # Baseline
        dummy = DummyClassifier(strategy="most_frequent", random_state=42)
        dummy.fit(X_tr_raw, y_tr)
        d_pred = dummy.predict(X_te)
        d_acc  = float(accuracy_score(y_te, d_pred))
        d_mf1  = float(f1_score(y_te, d_pred, average="macro", zero_division=0))
        d_wf1  = float(f1_score(y_te, d_pred, average="weighted", zero_division=0))
        print(f"    DummyClassifier (most_frequent): "
              f"Acc={d_acc:.3f}  MacroF1={d_mf1:.3f}  WeightedF1={d_wf1:.3f}")

        # Saved model
        m_pred = model_c.predict(X_te)
        m_acc  = float(accuracy_score(y_te, m_pred))
        m_mf1  = float(f1_score(y_te, m_pred, average="macro", zero_division=0))
        m_wf1  = float(f1_score(y_te, m_pred, average="weighted", zero_division=0))
        m_mp   = float(precision_score(y_te, m_pred, average="macro", zero_division=0))
        m_mr   = float(recall_score(y_te, m_pred, average="macro", zero_division=0))
        print(f"    HistGradientBoostingClassifier (Model C): "
              f"Acc={m_acc:.3f}  MacroF1={m_mf1:.3f}  WeightedF1={m_wf1:.3f}")

        # Per-class metrics
        for cls in classes:
            support = int((y_te == cls).sum())
            if support == 0:
                print(f"    Class '{cls}': support=0 -- metrics UNDEFINED")
                per_class_rows.append({
                    "threshold": thresh_name, "Model": "HistGBC_ModelC",
                    "class": cls, "precision": "UNDEFINED",
                    "recall": "UNDEFINED", "f1": "UNDEFINED",
                    "support": 0,
                })
                continue
            prec = float(precision_score(y_te, m_pred, labels=[cls],
                                         average="macro", zero_division=0))
            rec  = float(recall_score(y_te, m_pred, labels=[cls],
                                      average="macro", zero_division=0))
            f1v  = float(f1_score(y_te, m_pred, labels=[cls],
                                  average="macro", zero_division=0))
            print(f"    Class '{cls}': P={prec:.3f}  R={rec:.3f}  "
                  f"F1={f1v:.3f}  support={support}")
            if cls == "High":
                print(f"    *** High-class recall={rec:.3f} "
                      f"(expected near-zero given 6 training examples) ***")
            per_class_rows.append({
                "threshold": thresh_name, "Model": "HistGBC_ModelC",
                "class": cls, "precision": round(prec, 4),
                "recall": round(rec, 4), "f1": round(f1v, 4),
                "support": support,
            })

        clf_results.append({
            "threshold_used": thresh_name,
            "High_threshold_pct": thresh_val,
            "Model": "DummyClassifier_most_frequent",
            "Accuracy": round(d_acc, 4), "Macro_Precision": "N/A",
            "Macro_Recall": "N/A", "Macro_F1": round(d_mf1, 4),
            "Weighted_F1": round(d_wf1, 4),
            "n_test_rows": len(y_te), "split_cutoff_date": cutoff,
        })
        clf_results.append({
            "threshold_used": thresh_name,
            "High_threshold_pct": thresh_val,
            "Model": "HistGBC_ModelC",
            "Accuracy": round(m_acc, 4), "Macro_Precision": round(m_mp, 4),
            "Macro_Recall": round(m_mr, 4), "Macro_F1": round(m_mf1, 4),
            "Weighted_F1": round(m_wf1, 4),
            "n_test_rows": len(y_te), "split_cutoff_date": cutoff,
        })

        # Confusion matrix for phase8 threshold only (primary evaluation)
        if thresh_name == "phase8_70pct":
            present_classes = [c for c in classes if c in y_te.values]
            cm = confusion_matrix(y_te, m_pred, labels=present_classes)
            fig, ax = plt.subplots(figsize=(6, 5))
            disp = ConfusionMatrixDisplay(
                confusion_matrix=cm, display_labels=present_classes)
            disp.plot(ax=ax, colorbar=False, cmap="Blues")
            ax.set_title(
                "Model C -- demand_level (Phase 8 threshold: High>=70%)\n"
                "[SYNTHETIC DATA -- local_v3 test set]", fontsize=9)
            plt.tight_layout()
            cm_path = os.path.join(OUT_DIR,
                                   "local_v3_demand_confusion_matrix.png")
            plt.savefig(cm_path, dpi=120, bbox_inches="tight")
            plt.close()
            print(f"\n    Confusion matrix saved: {cm_path}")

    # Save CSVs
    clf_df = pd.DataFrame(clf_results)
    clf_path = os.path.join(OUT_DIR, "local_v3_demand_clf_eval.csv")
    clf_df.to_csv(clf_path, index=False)
    print(f"\n  Saved classification eval: {clf_path}")

    pc_df = pd.DataFrame(per_class_rows)
    pc_path = os.path.join(OUT_DIR, "local_v3_demand_per_class.csv")
    pc_df.to_csv(pc_path, index=False)
    print(f"  Saved per-class metrics  : {pc_path}")

    return clf_results, per_class_rows


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

def write_report(real_res, local_reg_res, local_clf_res, local_pc_res,
                 local_v3_test_rows, real_v2_test_rows,
                 local_cutoff, real_cutoff):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    # ── helpers ──────────────────────────────────────────────────────────────
    def _reg_block(res, label):
        r = res
        lines = [
            f"  Target          : {label}",
            f"  Model           : {r['model_name']}",
            f"  Test rows       : {r['n_test']:,}",
            f"  Split cutoff    : {r['cutoff']}",
            f"  Baseline (mean) : MAE={r['dummy_mae']:.3f}  "
            f"RMSE={r['dummy_rmse']:.3f}",
            f"  Model           : MAE={r['model_mae']:.3f}  "
            f"RMSE={r['model_rmse']:.3f}  R2={r['model_r2']:.3f}",
            f"  MAE improvement vs baseline: "
            f"{r['dummy_mae'] - r['model_mae']:+.3f}",
        ]
        return "\n".join(lines)

    # ── full report ───────────────────────────────────────────────────────────
    lines = []
    def w(s=""): lines.append(s)

    w("SmartBus AI -- Phase 11 Evaluation Report")
    w("=" * 65)
    w(f"Generated  : {ts}")
    w(f"Script     : src/evaluate_phase11.py")
    w()
    w("SCOPE")
    w("-" * 40)
    w("Out-of-sample evaluation of five Phase 8 saved models against")
    w("the two Phase 10 datasets. No model retraining. No dataset")
    w("modification. No changes to app.py or src/config.py.")
    w()
    w("MODELS EVALUATED")
    w("-" * 40)
    w("  A  models/local/best_boardings_model.joblib")
    w("       HistGradientBoostingRegressor | target: boardings")
    w("       Trained on: coimbatore_smartbus_dataset.csv (11,096 rows, cap=60)")
    w("  B  models/local/best_occupancy_pct_model.joblib")
    w("       HistGradientBoostingRegressor | target: occupancy_pct")
    w("       Trained on: same as A")
    w("  C  models/local/best_demand_level_model.joblib")
    w("       HistGradientBoostingClassifier | target: demand_level")
    w("       Trained on: same as A  |  High class: only 6 training examples")
    w("  D  models/real/best_boardings_model.joblib")
    w("       HistGradientBoostingRegressor | target: boardings")
    w("       Trained on: ac_transit_sample_40k.csv (39,999 rows, real data)")
    w("  E  models/real/best_alightings_model.joblib")
    w("       RandomForestRegressor | target: alightings")
    w("       Trained on: same as D")
    w()
    w("MODELS EXCLUDED")
    w("-" * 40)
    w("  models/realistic/best_regression_model.joblib")
    w("  models/realistic/best_classification_model.joblib")
    w("  REASON: These models require lag features (lag_occ_after,")
    w("  lag_passengers_on/off, lag_occ_change, stop_progress,")
    w("  n_stops_in_trip) that do not exist in either Phase 10 dataset.")
    w("  Applying them would require feature re-engineering that would")
    w("  alter the evaluation semantics. Excluded to preserve integrity.")
    w()
    w("=" * 65)
    w("PART 1 -- AC TRANSIT BENCHMARK (real_v2)")
    w("=" * 65)
    w()
    w("Dataset : data/processed/real_v2/ac_transit_benchmark_anonymized.csv")
    w("  39,999 rows | 16 cols | service_date: 2019-02-01 to 2019-02-28")
    w("  All quality_flag = 'ok'")
    w("  data_source: ac_transit_apc_feb2019_anonymized_CC_BY_4.0")
    w()
    w("SCHEMA COMPATIBILITY")
    w("-" * 40)
    w("  Model D/E expect: hour, day_of_week, is_weekend, passenger_load,")
    w("                    route_id, stop_id, time_of_day")
    w("  All required columns present in real_v2.")
    w("  CRITICAL: route_id (R0001-R1244) and stop_id (S0001-S4344) are")
    w("  anonymized. The OrdinalEncoder in Models D/E was fitted on original")
    w("  integer-string IDs from Phase 8. All real_v2 categorical IDs are")
    w("  encoded as unknown=-1. Models rely entirely on numeric features")
    w("  (hour, day_of_week, is_weekend, passenger_load) for these rows.")
    w()
    w("SPLIT STRATEGY")
    w("-" * 40)
    w(f"  Method  : Chronological by service_date (last 20% of dates = test)")
    w(f"  Cutoff  : {real_cutoff}")
    w(f"  Test rows: {real_v2_test_rows:,}")
    w("  NOTE: No trip_id or stop_sequence in real_v2. Date-based split")
    w("  is the only defensible chronological grouping available.")
    w()
    w("RESULTS -- boardings")
    w("-" * 40)
    if "boardings" in real_res:
        w(_reg_block(real_res["boardings"], "boardings"))
    w()
    w("RESULTS -- alightings")
    w("-" * 40)
    if "alightings" in real_res:
        w(_reg_block(real_res["alightings"], "alightings"))
    w()
    w("PHASE 8 REFERENCE METRICS (original test set, same models)")
    w("-" * 40)
    w("  boardings  (Model D): MAE=0.799  RMSE=1.991  R2=0.138")
    w("  alightings (Model E): MAE=0.789  RMSE=1.654  R2=0.169")
    w("  NOTE: Phase 8 test used original (non-anonymized) IDs, so the")
    w("  OrdinalEncoder had seen those route/stop IDs during training.")
    w("  Phase 11 test uses anonymized IDs (all unknown=-1), so any")
    w("  metric difference reflects both dataset shift AND ID anonymization.")
    w()
    w("LIMITATIONS (real_v2)")
    w("-" * 40)
    w("  1. All route_id and stop_id values unknown to encoder (unknown=-1).")
    w("  2. APC partial fleet coverage: raw counts undercount actual ridership.")
    w("  3. No bus capacity: occupancy % and crowd level cannot be evaluated.")
    w("  4. Sparse (route, stop, hour) cells: low R2 is expected and honest.")
    w("  5. passenger_load is an APC running counter with drift.")
    w()
    w("=" * 65)
    w("PART 2 -- COIMBATORE SYNTHETIC PROTOTYPE V3 (local_v3)")
    w("=" * 65)
    w()
    w("Dataset : data/processed/local_v3/coimbatore_longdistance_v3.csv")
    w("  52,800 rows | 21 cols | service_date: 2024-01-01 to 2024-03-30")
    w("  5 corridors | 20 buses | 8,000 trips | capacity=50")
    w("  data_source: synthetic_prototype_coimbatore_v3")
    w()
    w("DISCLAIMER: All metrics in Part 2 are from SYNTHETIC data.")
    w("They do NOT establish real-world predictive validity for any")
    w("bus network. The v3 dataset was generated with a Poisson demand")
    w("model, not calibrated against real Coimbatore ridership surveys.")
    w()
    w("SCHEMA COMPATIBILITY")
    w("-" * 40)
    w("  Model A/B/C expect: stop_sequence, hour, day_of_week, is_weekend,")
    w("                      route_id, stop_id, time_of_day")
    w("  PROXY: corridor_id (LD-1..LD-5) used as route_id input.")
    w("  All corridor_id and stop_id values unknown to OrdinalEncoder")
    w("  (trained on CBE-1..CBE-10 and CBE-*-S* IDs). Encoded as -1.")
    w("  Numeric features carry all available signal.")
    w("  CAPACITY MISMATCH: Models A/B/C trained on capacity=60 data.")
    w("  v3 uses capacity=50. occupancy_pct values are systematically")
    w("  higher in v3 for the same absolute load. Distributional shift.")
    w()
    w("SPLIT STRATEGY")
    w("-" * 40)
    w(f"  Method  : Trip-grouped chronological (last 20% of trips = test)")
    w(f"  Cutoff  : {local_cutoff}")
    w(f"  Test rows: {local_v3_test_rows:,}")
    w("  Trip overlap between train and test: 0  [verified]")
    w()
    w("RESULTS -- boardings (Model A)")
    w("-" * 40)
    if "boardings" in local_reg_res:
        w(_reg_block(local_reg_res["boardings"], "boardings"))
    w()
    w("RESULTS -- occupancy_pct (Model B)")
    w("-" * 40)
    if "occupancy_pct" in local_reg_res:
        w(_reg_block(local_reg_res["occupancy_pct"], "occupancy_pct"))
        w("  CAPACITY MISMATCH: Higher RMSE vs Phase 8 (9.617) is expected")
        w("  due to capacity=50 vs training capacity=60.")
    w()
    w("PHASE 8 REFERENCE METRICS (original test set, same models)")
    w("-" * 40)
    w("  boardings    (Model A): MAE=1.118  RMSE=1.457  R2=0.354")
    w("  occupancy_pct(Model B): MAE=7.497  RMSE=9.617  R2=0.456")
    w()
    w("RESULTS -- demand_level classification (Model C)")
    w("-" * 40)
    w("  TRAINING DATA IMBALANCE:")
    w("    Phase 8 training: Low=10,031 (90.4%)  Medium=1,059 (9.5%)")
    w("                      High=6 (0.05%)  <-- CRITICAL LIMITATION")
    w()
    w("  TWO THRESHOLD EVALUATIONS:")
    w(f"  (1) phase8_70pct  : High >= {PHASE8_HIGH_T}%  "
      "(matches model training definition)")
    w(f"  (2) v3_native_75pct: High >= {V3_HIGH_T}%  "
      "(native v3 label definition)")
    w()
    for row in local_clf_res:
        if row["Model"] == "HistGBC_ModelC":
            w(f"  Threshold={row['threshold_used']}:")
            w(f"    Accuracy={row['Accuracy']}  MacroF1={row['Macro_F1']}  "
              f"WeightedF1={row['Weighted_F1']}")
    w()
    w("  Per-class metrics (phase8_70pct threshold, Model C):")
    for row in local_pc_res:
        if row["threshold"] == "phase8_70pct":
            w(f"    {row['class']:<8}: P={row['precision']}  "
              f"R={row['recall']}  F1={row['f1']}  support={row['support']}")
    w()
    w("  PHASE 8 REFERENCE: Accuracy=0.869  Macro_F1=0.419")
    w()
    w("=" * 65)
    w("SUMMARY")
    w("=" * 65)
    w()
    w("Models successfully evaluated : A, B, C (local_v3), D, E (real_v2)")
    w("Models excluded               : realistic/best_regression_model,")
    w("                                realistic/best_classification_model")
    w("                                (incompatible lag feature schema)")
    w()
    w("Key warnings:")
    w("  1. All route_id/stop_id values unknown to encoders in all 5 models.")
    w("  2. Model C trained with only 6 High-class examples.")
    w("     High-class recall is expected near zero.")
    w("  3. Models A/B/C trained on capacity=60; v3 uses capacity=50.")
    w("     Distributional shift in occupancy_pct is expected.")
    w("  4. All local_v3 metrics are from SYNTHETIC data only.")
    w("  5. real_v2 uses anonymized IDs; Phase 8 used original IDs.")
    w("     Metric differences reflect both dataset shift and ID anonymization.")
    w()
    w("Output files:")
    for fname in sorted(os.listdir(OUT_DIR)):
        w(f"  reports/phase11/{fname}")
    w()
    w("=" * 65)
    w("No existing project assets were modified.")
    w("=" * 65)

    report_text = "\n".join(lines)

    rpt_path = os.path.join(OUT_DIR, "phase11_evaluation_report.txt")
    with open(rpt_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n  Full report saved: {rpt_path}")

    # ── one-page summary ──────────────────────────────────────────────────────
    def _fmt(res, key):
        if key not in res: return "N/A"
        r = res[key]
        return (f"MAE={r['model_mae']:.3f} RMSE={r['model_rmse']:.3f} "
                f"R2={r['model_r2']:.3f} "
                f"(baseline MAE={r['dummy_mae']:.3f})")

    clf_row_p8 = next((r for r in local_clf_res
                       if r["Model"] == "HistGBC_ModelC"
                       and r["threshold_used"] == "phase8_70pct"), {})
    clf_row_v3 = next((r for r in local_clf_res
                       if r["Model"] == "HistGBC_ModelC"
                       and r["threshold_used"] == "v3_native_75pct"), {})

    summary = textwrap.dedent(f"""\
    SmartBus AI -- Phase 11 Evaluation Summary
    ===========================================
    Generated: {ts}

    REAL DATA (AC Transit real_v2, CC BY 4.0)
    ------------------------------------------
    boardings  (Model D): {_fmt(real_res, 'boardings')}
    alightings (Model E): {_fmt(real_res, 'alightings')}
    Split: chronological by service_date, cutoff={real_cutoff}
    WARNING: All route/stop IDs anonymized -> encoded as unknown=-1.

    SYNTHETIC DATA (Coimbatore local_v3) -- NOT real-world performance
    -------------------------------------------------------------------
    boardings    (Model A): {_fmt(local_reg_res, 'boardings')}
    occupancy_pct(Model B): {_fmt(local_reg_res, 'occupancy_pct')}
    demand_level (Model C, High>=70%):
      Acc={clf_row_p8.get('Accuracy','N/A')}  MacroF1={clf_row_p8.get('Macro_F1','N/A')}  WeightedF1={clf_row_p8.get('Weighted_F1','N/A')}
    demand_level (Model C, High>=75% native v3):
      Acc={clf_row_v3.get('Accuracy','N/A')}  MacroF1={clf_row_v3.get('Macro_F1','N/A')}  WeightedF1={clf_row_v3.get('Weighted_F1','N/A')}
    Split: trip-grouped chronological, cutoff={local_cutoff}
    WARNING: capacity mismatch (train=60, v3=50). High class: 6 training examples.

    EXCLUDED: realistic models (lag features not available in Phase 10 datasets).
    """)

    sum_path = os.path.join(OUT_DIR, "phase11_evaluation_report_summary.txt")
    with open(sum_path, "w", encoding="utf-8") as f:
        f.write(summary)
    print(f"  Summary saved    : {sum_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("SmartBus AI -- Phase 11 Evaluation")
    print("=" * 65)
    print("Read-only. No models retrained. No datasets modified.")

    _guard_outputs()

    # Load models
    _print_section("Loading models")
    models = {}
    for key, path in [("A", MODEL_A), ("B", MODEL_B), ("C", MODEL_C),
                      ("D", MODEL_D), ("E", MODEL_E)]:
        if not os.path.exists(path):
            print(f"  FATAL: Model {key} not found at {path}")
            sys.exit(1)
        models[key] = joblib.load(path)
        print(f"  Model {key}: loaded  ({os.path.getsize(path)//1024} KB)")

    # ── PART 1: real_v2 ──────────────────────────────────────────────────────
    real_res = evaluate_real_v2(models["D"], models["E"])
    real_cutoff   = real_res["boardings"]["cutoff"]
    real_test_rows= real_res["boardings"]["n_test"]

    # ── PART 2: local_v3 ─────────────────────────────────────────────────────
    _print_section("Loading local_v3")
    df_v3 = pd.read_csv(PATH_LOCAL_V3)
    df_v3["route_id"] = df_v3["corridor_id"]   # proxy column for model input
    print(f"  Loaded: {len(df_v3):,} rows")
    _inspect_local_schema(df_v3)

    train_v3, test_v3, local_cutoff = _split_local_v3(df_v3)

    local_reg_res = evaluate_local_v3_regression(
        models["A"], models["B"], train_v3, test_v3, local_cutoff)

    local_clf_res, local_pc_res = evaluate_local_v3_classification(
        models["C"], train_v3, test_v3, local_cutoff)

    # ── Report ────────────────────────────────────────────────────────────────
    _print_section("Writing reports")
    write_report(
        real_res, local_reg_res, local_clf_res, local_pc_res,
        len(test_v3), real_test_rows,
        local_cutoff, real_cutoff,
    )

    print("\n" + "=" * 65)
    print("Phase 11 evaluation complete.")
    print(f"Outputs: {OUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
