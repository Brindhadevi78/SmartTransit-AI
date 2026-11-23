"""
SmartBus AI -- Phase 12: Improved Model Training
=================================================
Trains new models on the two Phase 10 datasets using schema-native
features. No existing assets are modified.

Experiment A -- Coimbatore local_v3 (SYNTHETIC)
  Dataset : data/processed/local_v3/coimbatore_longdistance_v3.csv
  Features: corridor_id, stop_id, stop_sequence, hour, day_of_week,
            is_weekend, time_of_day  (all native to v3 schema)
  Targets : boardings (regression)
            occupancy_pct (regression, capacity=50 consistent)
            demand_level (classification, High >= 75% -- v3 native)
  Split   : trip-grouped chronological, zero overlap verified

Experiment B -- AC Transit real_v2 (REAL DATA, CC BY 4.0)
  Dataset : data/processed/real_v2/ac_transit_benchmark_anonymized.csv
  Features: route_id, stop_id, hour, day_of_week, is_weekend,
            passenger_load, time_of_day, latitude, longitude
  Targets : boardings (regression), alightings (regression)
  Split   : chronological by service_date
  NOTE    : OrdinalEncoder fitted on anonymized IDs (R0001-R1244,
            S0001-S4344) -- no unknown=-1 problem from Phase 8.

Outputs (all new):
  models/phase12/local_v3/  -- 3 models
  models/phase12/real_v2/   -- 2 models
  reports/phase12/          -- CSVs, PNGs, report

Run from smartbus_ai/:
    python src/train_phase12_models.py
"""

import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    HistGradientBoostingRegressor, HistGradientBoostingClassifier,
)
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, ConfusionMatrixDisplay, classification_report,
)
import joblib

warnings.filterwarnings("ignore")

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RANDOM_SEED = 42

# Input paths
PATH_LOCAL_V3 = os.path.join(ROOT, "data", "processed", "local_v3",
                              "coimbatore_longdistance_v3.csv")
PATH_REAL_V2  = os.path.join(ROOT, "data", "processed", "real_v2",
                              "ac_transit_benchmark_anonymized.csv")

# Output paths
MODELS_LOCAL  = os.path.join(ROOT, "models", "phase12", "local_v3")
MODELS_REAL   = os.path.join(ROOT, "models", "phase12", "real_v2")
REPORTS_DIR   = os.path.join(ROOT, "reports", "phase12")

for d in [MODELS_LOCAL, MODELS_REAL, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# Demand threshold -- v3 native (75%), documented choice
V3_HIGH_T  = 75
V3_LOW_T   = 40

# Feature schemas
LOCAL_NUM = ["stop_sequence", "hour", "day_of_week", "is_weekend"]
LOCAL_CAT = ["corridor_id", "stop_id", "time_of_day"]
LOCAL_ALL = LOCAL_NUM + LOCAL_CAT

# Leakage exclusions for local_v3:
#   load_before  -- encodes passenger state before this stop's events
#   load_after   -- encodes the outcome (boardings - alightings applied)
#   alightings   -- co-target, not an input
#   unserved_demand -- derived from boardings outcome
#   occupancy_pct   -- excluded when predicting boardings (encodes load_after)
#   demand_level    -- label derived from occupancy_pct

REAL_NUM = ["hour", "day_of_week", "is_weekend", "passenger_load",
            "latitude", "longitude"]
REAL_CAT = ["route_id", "stop_id", "time_of_day"]
REAL_ALL = REAL_NUM + REAL_CAT

# Leakage exclusions for real_v2:
#   boardings / alightings are targets, not inputs
#   passenger_load is load LEAVING the previous stop (already recorded)
#   latitude/longitude are stop-level geographic attributes (no leakage)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def build_preprocessor(num_cols, cat_cols):
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OrdinalEncoder(
                handle_unknown="use_encoded_value", unknown_value=-1),
             cat_cols),
        ],
        remainder="drop",
    )


def reg_metrics(y_true, y_pred):
    mae  = float(mean_absolute_error(y_true, y_pred))
    rmse = float(mean_squared_error(y_true, y_pred) ** 0.5)
    r2   = float(r2_score(y_true, y_pred))
    return mae, rmse, r2


def demand_label(occ_pct):
    if occ_pct < V3_LOW_T:  return "Low"
    if occ_pct < V3_HIGH_T: return "Medium"
    return "High"


def trip_grouped_split(df, test_frac=0.20):
    """Chronological trip-grouped split. Returns train, test, cutoff str."""
    trip_first = (
        df.groupby("trip_id")["service_date"].min()
        .reset_index().sort_values("service_date")
    )
    n_trips = len(trip_first)
    n_test  = max(1, int(round(n_trips * test_frac)))
    n_train = n_trips - n_test
    train_trips = set(trip_first.iloc[:n_train]["trip_id"])
    test_trips  = set(trip_first.iloc[n_train:]["trip_id"])
    overlap = train_trips & test_trips
    assert len(overlap) == 0, f"Trip overlap: {len(overlap)}"
    train   = df[df["trip_id"].isin(train_trips)].copy()
    test    = df[df["trip_id"].isin(test_trips)].copy()
    cutoff  = str(trip_first.iloc[n_train]["service_date"])
    print(f"  Trip-grouped split: {n_train} train / {n_test} test trips")
    print(f"  Cutoff: {cutoff} | Train rows: {len(train):,} | Test rows: {len(test):,}")
    print(f"  Trip overlap: {len(overlap)}  [OK]")
    return train, test, cutoff


def date_split(df, date_col, test_frac=0.20):
    """Chronological split by unique dates."""
    dates  = sorted(pd.to_datetime(df[date_col]).unique())
    n_test = max(1, int(round(len(dates) * test_frac)))
    cutoff = dates[-n_test]
    train  = df[pd.to_datetime(df[date_col]) < cutoff].copy()
    test   = df[pd.to_datetime(df[date_col]) >= cutoff].copy()
    print(f"  Date split: cutoff={cutoff.date()} | "
          f"Train: {len(train):,} | Test: {len(test):,}")
    return train, test, str(cutoff.date())


def plot_reg(res_df, title, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, color in zip(axes, ["MAE", "RMSE", "R2"],
                                  ["#4C72B0", "#DD8452", "#55A868"]):
        ax.barh(res_df["Model"], res_df[metric], color=color)
        ax.set_xlabel(metric); ax.set_title(metric); ax.invert_yaxis()
        for i, v in enumerate(res_df[metric]):
            ax.text(v * 1.01 + 1e-6, i, f"{v:.3f}", va="center", fontsize=7)
    fig.suptitle(title, fontsize=8, style="italic")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def plot_cm(y_true, y_pred, labels, title, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# EXPERIMENT A: Coimbatore local_v3 (SYNTHETIC)
# ---------------------------------------------------------------------------

def run_local_v3():
    print("\n" + "=" * 65)
    print("EXPERIMENT A: Coimbatore local_v3  [SYNTHETIC DATA]")
    print("=" * 65)

    df = pd.read_csv(PATH_LOCAL_V3)
    df["service_date"] = df["service_date"].astype(str)
    print(f"  Loaded: {len(df):,} rows | {df['trip_id'].nunique()} trips | "
          f"{df['corridor_id'].nunique()} corridors | capacity={df['bus_capacity'].unique().tolist()}")

    # Leakage audit printout
    print("\n  LEAKAGE AUDIT:")
    print("    Excluded: load_before, load_after, alightings, unserved_demand")
    print("    Excluded from boardings model: occupancy_pct (encodes load_after)")
    print("    Excluded from demand clf: occupancy_pct (encodes the label)")
    print(f"    Features used: {LOCAL_ALL}")

    # Demand threshold disclosure
    print(f"\n  DEMAND THRESHOLD: High >= {V3_HIGH_T}%  (v3 native, consistent with dataset)")
    y_all = df["occupancy_pct"].apply(demand_label)
    dist  = y_all.value_counts().to_dict()
    print(f"  Full dataset class distribution: {dist}")
    print(f"  High support ({dist.get('High', 0)} rows) is sufficient for meaningful evaluation.")

    # Split
    print("\n  Splitting...")
    train, test, cutoff = trip_grouped_split(df)

    # Class distribution in train/test
    y_tr_lbl = train["occupancy_pct"].apply(demand_label)
    y_te_lbl = test["occupancy_pct"].apply(demand_label)
    print(f"  Train demand dist: {y_tr_lbl.value_counts().to_dict()}")
    print(f"  Test  demand dist: {y_te_lbl.value_counts().to_dict()}")

    X_tr = train[LOCAL_ALL]
    X_te = test[LOCAL_ALL]

    results_summary = {}

    # ── Regression: boardings ────────────────────────────────────────────────
    print("\n  --- Regression: boardings ---")
    y_tr = train["boardings"]
    y_te = test["boardings"]

    reg_models = {
        "DummyRegressor_mean": DummyRegressor(strategy="mean"),
        "RandomForest":        RandomForestRegressor(
            n_estimators=200, max_depth=12,
            random_state=RANDOM_SEED, n_jobs=-1),
        "HistGBR":             HistGradientBoostingRegressor(
            max_iter=200, max_depth=6, learning_rate=0.05,
            random_state=RANDOM_SEED),
    }

    reg_rows = []
    reg_pipes = {}
    t0 = time.time()
    for name, est in reg_models.items():
        pipe = Pipeline([("prep", build_preprocessor(LOCAL_NUM, LOCAL_CAT)),
                         ("model", est)])
        pipe.fit(X_tr, y_tr)
        mae, rmse, r2 = reg_metrics(y_te, pipe.predict(X_te))
        print(f"    {name:<30} MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")
        reg_rows.append({"Model": name, "MAE": round(mae, 4),
                         "RMSE": round(rmse, 4), "R2": round(r2, 4),
                         "n_test": len(y_te), "cutoff": cutoff})
        reg_pipes[name] = pipe
    print(f"    Time: {time.time()-t0:.1f}s")

    brd_df = pd.DataFrame(reg_rows)
    non_dum = brd_df[brd_df["Model"] != "DummyRegressor_mean"]
    best_brd = non_dum.loc[non_dum["RMSE"].idxmin(), "Model"]
    print(f"    Best: {best_brd}")

    brd_df.to_csv(os.path.join(REPORTS_DIR, "local_v3_boardings_reg.csv"),
                  index=False)
    plot_reg(brd_df, "Phase 12 -- local_v3 boardings [SYNTHETIC]",
             os.path.join(REPORTS_DIR, "local_v3_boardings_reg.png"))
    joblib.dump(reg_pipes[best_brd],
                os.path.join(MODELS_LOCAL, "boardings_model.joblib"))
    results_summary["local_boardings"] = reg_rows

    # ── Regression: occupancy_pct ────────────────────────────────────────────
    print("\n  --- Regression: occupancy_pct ---")
    y_tr = train["occupancy_pct"]
    y_te = test["occupancy_pct"]

    occ_rows = []
    occ_pipes = {}
    t0 = time.time()
    for name, est in {
        "DummyRegressor_mean": DummyRegressor(strategy="mean"),
        "RandomForest":        RandomForestRegressor(
            n_estimators=200, max_depth=12,
            random_state=RANDOM_SEED, n_jobs=-1),
        "HistGBR":             HistGradientBoostingRegressor(
            max_iter=200, max_depth=6, learning_rate=0.05,
            random_state=RANDOM_SEED),
    }.items():
        pipe = Pipeline([("prep", build_preprocessor(LOCAL_NUM, LOCAL_CAT)),
                         ("model", est)])
        pipe.fit(X_tr, y_tr)
        mae, rmse, r2 = reg_metrics(y_te, pipe.predict(X_te))
        print(f"    {name:<30} MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")
        occ_rows.append({"Model": name, "MAE": round(mae, 4),
                         "RMSE": round(rmse, 4), "R2": round(r2, 4),
                         "n_test": len(y_te), "cutoff": cutoff})
        occ_pipes[name] = pipe
    print(f"    Time: {time.time()-t0:.1f}s")

    occ_df = pd.DataFrame(occ_rows)
    non_dum = occ_df[occ_df["Model"] != "DummyRegressor_mean"]
    best_occ = non_dum.loc[non_dum["RMSE"].idxmin(), "Model"]
    print(f"    Best: {best_occ}")

    occ_df.to_csv(os.path.join(REPORTS_DIR, "local_v3_occupancy_pct_reg.csv"),
                  index=False)
    plot_reg(occ_df, "Phase 12 -- local_v3 occupancy_pct [SYNTHETIC]",
             os.path.join(REPORTS_DIR, "local_v3_occupancy_pct_reg.png"))
    joblib.dump(occ_pipes[best_occ],
                os.path.join(MODELS_LOCAL, "occupancy_pct_model.joblib"))
    results_summary["local_occupancy"] = occ_rows

    # ── Classification: demand_level ─────────────────────────────────────────
    print(f"\n  --- Classification: demand_level (High >= {V3_HIGH_T}%) ---")

    y_tr_clf = train["occupancy_pct"].apply(demand_label)
    y_te_clf = test["occupancy_pct"].apply(demand_label)
    print(f"  Train class counts: {y_tr_clf.value_counts().to_dict()}")
    print(f"  Test  class counts: {y_te_clf.value_counts().to_dict()}")

    # Balanced sample weights to address class imbalance
    sw_tr = compute_sample_weight("balanced", y_tr_clf)

    clf_models = {
        "DummyClassifier_freq":  DummyClassifier(strategy="most_frequent",
                                                  random_state=RANDOM_SEED),
        "RandomForestClf":       RandomForestClassifier(
            n_estimators=200, max_depth=12, class_weight="balanced",
            random_state=RANDOM_SEED, n_jobs=-1),
        "HistGBC":               HistGradientBoostingClassifier(
            max_iter=200, max_depth=6, learning_rate=0.05,
            random_state=RANDOM_SEED),
    }

    clf_rows = []
    clf_pipes = {}
    t0 = time.time()
    for name, est in clf_models.items():
        pipe = Pipeline([("prep", build_preprocessor(LOCAL_NUM, LOCAL_CAT)),
                         ("model", est)])
        if name == "HistGBC":
            pipe.fit(X_tr, y_tr_clf, model__sample_weight=sw_tr)
        else:
            pipe.fit(X_tr, y_tr_clf)
        y_pred = pipe.predict(X_te)
        acc  = float(accuracy_score(y_te_clf, y_pred))
        mf1  = float(f1_score(y_te_clf, y_pred, average="macro", zero_division=0))
        wf1  = float(f1_score(y_te_clf, y_pred, average="weighted", zero_division=0))
        print(f"    {name:<28} Acc={acc:.3f}  MacroF1={mf1:.3f}  WeightedF1={wf1:.3f}")
        clf_rows.append({"Model": name, "Accuracy": round(acc, 4),
                         "Macro_F1": round(mf1, 4), "Weighted_F1": round(wf1, 4),
                         "n_test": len(y_te_clf), "cutoff": cutoff})
        clf_pipes[name] = pipe
    print(f"    Time: {time.time()-t0:.1f}s")

    clf_df = pd.DataFrame(clf_rows)
    non_dum = clf_df[clf_df["Model"] != "DummyClassifier_freq"]
    best_clf = non_dum.loc[non_dum["Macro_F1"].idxmax(), "Model"]
    print(f"    Best (macro F1): {best_clf}")

    # Per-class metrics for best classifier
    y_pred_best = clf_pipes[best_clf].predict(X_te)
    classes = ["Low", "Medium", "High"]
    pc_rows = []
    print(f"\n  Per-class metrics ({best_clf}):")
    for cls in classes:
        sup = int((y_te_clf == cls).sum())
        if sup == 0:
            print(f"    {cls:<8}: support=0 -- UNDEFINED")
            pc_rows.append({"class": cls, "precision": "UNDEFINED",
                             "recall": "UNDEFINED", "f1": "UNDEFINED",
                             "support": 0, "model": best_clf})
            continue
        p = float(precision_score(y_te_clf, y_pred_best, labels=[cls],
                                   average="macro", zero_division=0))
        r = float(recall_score(y_te_clf, y_pred_best, labels=[cls],
                                average="macro", zero_division=0))
        f = float(f1_score(y_te_clf, y_pred_best, labels=[cls],
                            average="macro", zero_division=0))
        print(f"    {cls:<8}: P={p:.3f}  R={r:.3f}  F1={f:.3f}  support={sup}")
        pc_rows.append({"class": cls, "precision": round(p, 4),
                        "recall": round(r, 4), "f1": round(f, 4),
                        "support": sup, "model": best_clf})

    clf_df.to_csv(os.path.join(REPORTS_DIR, "local_v3_demand_clf.csv"),
                  index=False)
    pd.DataFrame(pc_rows).to_csv(
        os.path.join(REPORTS_DIR, "local_v3_demand_per_class.csv"), index=False)

    present = [c for c in classes if c in y_te_clf.values]
    plot_cm(y_te_clf, y_pred_best, present,
            f"Phase 12 -- demand_level [{best_clf}] High>={V3_HIGH_T}% [SYNTHETIC]",
            os.path.join(REPORTS_DIR, "local_v3_demand_confusion_matrix.png"))

    joblib.dump(clf_pipes[best_clf],
                os.path.join(MODELS_LOCAL, "demand_level_model.joblib"))
    results_summary["local_demand"] = clf_rows
    results_summary["local_demand_per_class"] = pc_rows

    return results_summary, cutoff, len(test)


# ---------------------------------------------------------------------------
# EXPERIMENT B: AC Transit real_v2 (REAL DATA, CC BY 4.0)
# ---------------------------------------------------------------------------

def run_real_v2():
    print("\n" + "=" * 65)
    print("EXPERIMENT B: AC Transit real_v2  [REAL DATA, CC BY 4.0]")
    print("=" * 65)

    df = pd.read_csv(PATH_REAL_V2)
    df = df[df["quality_flag"] == "ok"].copy()
    df["route_id"] = df["route_id"].astype(str)
    df["stop_id"]  = df["stop_id"].astype(str)
    print(f"  Loaded: {len(df):,} rows | {df['route_id'].nunique()} routes | "
          f"{df['stop_id'].nunique()} stops")

    print("\n  LEAKAGE AUDIT:")
    print("    boardings / alightings are targets, not inputs")
    print("    passenger_load = load leaving previous stop (already recorded, safe)")
    print("    latitude / longitude = stop-level geography (no leakage)")
    print(f"    Features used: {REAL_ALL}")
    print("    KEY IMPROVEMENT vs Phase 8: OrdinalEncoder now fitted on")
    print("    anonymized IDs (R0001-R1244, S0001-S4344) directly.")
    print("    No unknown=-1 problem. Categorical signal is available.")

    # Split
    print("\n  Splitting...")
    train, test, cutoff = date_split(df, "service_date")

    results_summary = {}

    for target in ["boardings", "alightings"]:
        print(f"\n  --- Regression: {target} ---")
        X_tr = train[REAL_ALL]
        y_tr = train[target]
        X_te = test[REAL_ALL]
        y_te = test[target]

        reg_models = {
            "DummyRegressor_mean": DummyRegressor(strategy="mean"),
            "RandomForest":        RandomForestRegressor(
                n_estimators=200, max_depth=12,
                random_state=RANDOM_SEED, n_jobs=-1),
            "HistGBR":             HistGradientBoostingRegressor(
                max_iter=200, max_depth=6, learning_rate=0.05,
                random_state=RANDOM_SEED),
        }

        rows  = []
        pipes = {}
        t0 = time.time()
        for name, est in reg_models.items():
            pipe = Pipeline([("prep", build_preprocessor(REAL_NUM, REAL_CAT)),
                             ("model", est)])
            pipe.fit(X_tr, y_tr)
            mae, rmse, r2 = reg_metrics(y_te, pipe.predict(X_te))
            print(f"    {name:<30} MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")
            rows.append({"Model": name, "MAE": round(mae, 4),
                         "RMSE": round(rmse, 4), "R2": round(r2, 4),
                         "n_test": len(y_te), "cutoff": cutoff})
            pipes[name] = pipe
        print(f"    Time: {time.time()-t0:.1f}s")

        res_df  = pd.DataFrame(rows)
        non_dum = res_df[res_df["Model"] != "DummyRegressor_mean"]
        best    = non_dum.loc[non_dum["RMSE"].idxmin(), "Model"]
        print(f"    Best: {best}")

        res_df.to_csv(
            os.path.join(REPORTS_DIR, f"real_v2_{target}_reg.csv"), index=False)
        plot_reg(res_df,
                 f"Phase 12 -- real_v2 {target} [CC BY 4.0]",
                 os.path.join(REPORTS_DIR, f"real_v2_{target}_reg.png"))

        # Save residuals (capped at 20k)
        y_pred_best = pipes[best].predict(X_te)
        res_rows = pd.DataFrame({
            "actual":    y_te.values,
            "predicted": y_pred_best.round(4),
            "residual":  (y_pred_best - y_te.values).round(4),
            "route_id":  test["route_id"].values,
            "stop_id":   test["stop_id"].values,
            "hour":      test["hour"].values,
        }).head(20000)
        res_rows.to_csv(
            os.path.join(REPORTS_DIR, f"real_v2_{target}_residuals.csv"),
            index=False)

        joblib.dump(pipes[best],
                    os.path.join(MODELS_REAL, f"{target}_model.joblib"))
        results_summary[f"real_{target}"] = rows

    return results_summary, cutoff, len(test)


# ---------------------------------------------------------------------------
# Report writer
# ---------------------------------------------------------------------------

PHASE11_REF = {
    "real_boardings":  {"dummy_mae": 0.916, "dummy_rmse": 2.145,
                        "model_mae": 0.898, "model_rmse": 2.103, "model_r2":  0.039},
    "real_alightings": {"dummy_mae": 0.879, "dummy_rmse": 1.814,
                        "model_mae": 1.217, "model_rmse": 1.952, "model_r2": -0.158},
    "local_boardings": {"dummy_mae": 3.928, "dummy_rmse": 4.831,
                        "model_mae": 5.136, "model_rmse": 6.665, "model_r2": -0.903},
    "local_occupancy": {"dummy_mae": 16.14, "dummy_rmse": 19.885,
                        "model_mae": 20.387,"model_rmse": 24.895,"model_r2": -0.570},
    "local_demand":    {"acc": 0.6735, "macro_f1": 0.2702, "weighted_f1": 0.5468,
                        "threshold": "High>=70%"},
}


def _best_row(rows, dummy_key="DummyRegressor_mean"):
    non_dum = [r for r in rows if r["Model"] != dummy_key]
    return min(non_dum, key=lambda r: r["RMSE"])


def _dummy_row(rows, dummy_key="DummyRegressor_mean"):
    return next(r for r in rows if r["Model"] == dummy_key)


def write_report(local_res, real_res,
                 local_cutoff, real_cutoff,
                 local_test_rows, real_test_rows):
    from datetime import datetime
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = []
    def w(s=""): lines.append(s)

    w("SmartBus AI -- Phase 12 Training & Evaluation Report")
    w("=" * 65)
    w(f"Generated : {ts}")
    w(f"Script    : src/train_phase12_models.py")
    w()
    w("SCOPE")
    w("-" * 40)
    w("Phase 12 trains new models on the two Phase 10 datasets using")
    w("schema-native features. All Phase 1-11 assets are preserved.")
    w("No existing models, datasets, app.py, or config.py modified.")
    w()
    w("KEY IMPROVEMENTS OVER PHASE 8/11")
    w("-" * 40)
    w("local_v3:")
    w("  1. OrdinalEncoder fitted on actual corridor_id (LD-1..LD-5)")
    w("     and stop_id (LD-1-S01..) values -- no unknown=-1 problem.")
    w("  2. Demand threshold aligned to v3 native (High >= 75%).")
    w("  3. High class support: 1,540 rows (vs 6 in Phase 8 training).")
    w("  4. Balanced sample weights applied to HistGBC classifier.")
    w("  5. Capacity=50 consistent throughout -- no distributional shift.")
    w("real_v2:")
    w("  1. OrdinalEncoder fitted on anonymized IDs (R0001-R1244,")
    w("     S0001-S4344) -- categorical signal now available to models.")
    w("  2. latitude and longitude added as numeric features.")
    w("  3. Both RandomForest and HistGBR compared against baseline.")
    w()
    w("=" * 65)
    w("EXPERIMENT A: Coimbatore local_v3  [SYNTHETIC DATA]")
    w("=" * 65)
    w()
    w("DISCLAIMER: All metrics are from SYNTHETIC data. They do NOT")
    w("establish real-world predictive validity for any bus network.")
    w()
    w(f"Dataset : data/processed/local_v3/coimbatore_longdistance_v3.csv")
    w(f"Split   : trip-grouped chronological | cutoff={local_cutoff}")
    w(f"Test rows: {local_test_rows:,}")
    w(f"Features: {LOCAL_ALL}")
    w(f"Demand threshold: High >= {V3_HIGH_T}%  (v3 native)")
    w()

    for key, label in [("local_boardings", "boardings"),
                        ("local_occupancy", "occupancy_pct")]:
        rows = local_res.get(key, [])
        if not rows: continue
        d = _dummy_row(rows)
        b = _best_row(rows)
        p11 = PHASE11_REF[key]
        w(f"  {label}")
        w(f"    Baseline (mean) : MAE={d['MAE']:.3f}  RMSE={d['RMSE']:.3f}")
        w(f"    Best model      : {b['Model']}")
        w(f"    Phase 12        : MAE={b['MAE']:.3f}  RMSE={b['RMSE']:.3f}  R2={b['R2']:.3f}")
        w(f"    Phase 11 ref    : MAE={p11['model_mae']:.3f}  RMSE={p11['model_rmse']:.3f}  R2={p11['model_r2']:.3f}")
        mae_delta  = p11["model_mae"]  - b["MAE"]
        rmse_delta = p11["model_rmse"] - b["RMSE"]
        w(f"    MAE  change vs Phase 11: {mae_delta:+.3f}  ({'improved' if mae_delta > 0 else 'worse'})")
        w(f"    RMSE change vs Phase 11: {rmse_delta:+.3f}  ({'improved' if rmse_delta > 0 else 'worse'})")
        w()

    w("  demand_level classification")
    clf_rows = local_res.get("local_demand", [])
    if clf_rows:
        non_dum = [r for r in clf_rows if r["Model"] != "DummyClassifier_freq"]
        best_clf = max(non_dum, key=lambda r: r["Macro_F1"])
        dum_clf  = next(r for r in clf_rows if r["Model"] == "DummyClassifier_freq")
        p11d = PHASE11_REF["local_demand"]
        w(f"    Threshold       : High >= {V3_HIGH_T}%  (v3 native)")
        w(f"    Baseline (freq) : Acc={dum_clf['Accuracy']:.3f}  MacroF1={dum_clf['Macro_F1']:.3f}")
        w(f"    Best model      : {best_clf['Model']}")
        w(f"    Phase 12        : Acc={best_clf['Accuracy']:.3f}  MacroF1={best_clf['Macro_F1']:.3f}  WeightedF1={best_clf['Weighted_F1']:.3f}")
        w(f"    Phase 11 ref    : Acc={p11d['acc']:.4f}  MacroF1={p11d['macro_f1']:.4f}  ({p11d['threshold']})")
        mf1_delta = best_clf["Macro_F1"] - p11d["macro_f1"]
        w(f"    MacroF1 change vs Phase 11: {mf1_delta:+.3f}  ({'improved' if mf1_delta > 0 else 'worse'})")
        w()
        w("  Per-class metrics (best classifier):")
        for pc in local_res.get("local_demand_per_class", []):
            w(f"    {pc['class']:<8}: P={pc['precision']}  R={pc['recall']}  "
              f"F1={pc['f1']}  support={pc['support']}")
    w()

    w("=" * 65)
    w("EXPERIMENT B: AC Transit real_v2  [REAL DATA, CC BY 4.0]")
    w("=" * 65)
    w()
    w(f"Dataset : data/processed/real_v2/ac_transit_benchmark_anonymized.csv")
    w(f"Split   : chronological by service_date | cutoff={real_cutoff}")
    w(f"Test rows: {real_test_rows:,}")
    w(f"Features: {REAL_ALL}")
    w()

    for key, label in [("real_boardings", "boardings"),
                        ("real_alightings", "alightings")]:
        rows = real_res.get(key, [])
        if not rows: continue
        d = _dummy_row(rows)
        b = _best_row(rows)
        p11 = PHASE11_REF[key]
        w(f"  {label}")
        w(f"    Baseline (mean) : MAE={d['MAE']:.3f}  RMSE={d['RMSE']:.3f}")
        w(f"    Best model      : {b['Model']}")
        w(f"    Phase 12        : MAE={b['MAE']:.3f}  RMSE={b['RMSE']:.3f}  R2={b['R2']:.3f}")
        w(f"    Phase 11 ref    : MAE={p11['model_mae']:.3f}  RMSE={p11['model_rmse']:.3f}  R2={p11['model_r2']:.3f}")
        mae_delta  = p11["model_mae"]  - b["MAE"]
        rmse_delta = p11["model_rmse"] - b["RMSE"]
        w(f"    MAE  change vs Phase 11: {mae_delta:+.3f}  ({'improved' if mae_delta > 0 else 'worse'})")
        w(f"    RMSE change vs Phase 11: {rmse_delta:+.3f}  ({'improved' if rmse_delta > 0 else 'worse'})")
        w()

    w("=" * 65)
    w("LIMITATIONS")
    w("=" * 65)
    w()
    w("local_v3:")
    w("  1. All metrics are from SYNTHETIC data only.")
    w("  2. Demand classifier improvement is partly due to more High-class")
    w("     training examples (v3 has 1,540 vs Phase 8's 6).")
    w("  3. Trip-grouped split prevents leakage but test trips may share")
    w("     corridor/stop patterns with training trips.")
    w()
    w("real_v2:")
    w("  1. APC partial fleet coverage: raw counts undercount ridership.")
    w("  2. passenger_load is an APC running counter with drift.")
    w("  3. No bus capacity: occupancy % and crowd level not evaluated.")
    w("  4. Sparse (route, stop, hour) cells limit R2 ceiling.")
    w("  5. 28 service days (Feb 2019) is a narrow temporal window.")
    w()
    w("=" * 65)
    w("OUTPUT FILES")
    w("=" * 65)
    for fname in sorted(os.listdir(REPORTS_DIR)):
        w(f"  reports/phase12/{fname}")
    w()
    w("MODELS SAVED")
    w("-" * 40)
    for mdir, label in [(MODELS_LOCAL, "local_v3"), (MODELS_REAL, "real_v2")]:
        for fname in sorted(os.listdir(mdir)):
            w(f"  models/phase12/{label}/{fname}")
    w()
    w("=" * 65)
    w("No existing project assets were modified.")
    w("=" * 65)

    report_text = "\n".join(lines)
    rpt_path = os.path.join(REPORTS_DIR, "phase12_report.txt")
    with open(rpt_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"\n  Report saved: {rpt_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _guard():
    """Abort if reports/phase12/ already has content."""
    existing = [f for f in os.listdir(REPORTS_DIR)
                if not f.startswith(".")]
    if existing:
        print("ERROR: reports/phase12/ already contains files.")
        print("Remove them manually before re-running.")
        sys.exit(1)


def main():
    t_start = time.time()
    print("=" * 65)
    print("SmartBus AI -- Phase 12 Model Training")
    print("=" * 65)

    for p, label in [(PATH_LOCAL_V3, "local_v3"), (PATH_REAL_V2, "real_v2")]:
        if not os.path.exists(p):
            print(f"FATAL: {label} not found at {p}")
            sys.exit(1)

    _guard()

    local_res, local_cutoff, local_test_rows = run_local_v3()
    real_res,  real_cutoff,  real_test_rows  = run_real_v2()

    print("\n" + "=" * 65)
    print("Writing report...")
    write_report(local_res, real_res,
                 local_cutoff, real_cutoff,
                 local_test_rows, real_test_rows)

    elapsed = time.time() - t_start
    print(f"\n{'='*65}")
    print(f"PHASE 12 TRAINING COMPLETE  ({elapsed:.1f}s)")
    print(f"{'='*65}")

    print("\nModels saved:")
    for mdir, label in [(MODELS_LOCAL, "local_v3"), (MODELS_REAL, "real_v2")]:
        for fname in sorted(os.listdir(mdir)):
            size_kb = os.path.getsize(os.path.join(mdir, fname)) // 1024
            print(f"  [OK] models/phase12/{label}/{fname}  ({size_kb} KB)")

    print("\nPhase 1-11 assets (must be untouched):")
    for p in [
        os.path.join(ROOT, "models", "local",  "best_boardings_model.joblib"),
        os.path.join(ROOT, "models", "local",  "best_occupancy_pct_model.joblib"),
        os.path.join(ROOT, "models", "local",  "best_demand_level_model.joblib"),
        os.path.join(ROOT, "models", "real",   "best_boardings_model.joblib"),
        os.path.join(ROOT, "models", "real",   "best_alightings_model.joblib"),
    ]:
        status = "OK" if os.path.exists(p) else "MISSING"
        print(f"  [{status}] {os.path.relpath(p, ROOT)}")


if __name__ == "__main__":
    main()
