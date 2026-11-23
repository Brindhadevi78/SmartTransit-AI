"""
SmartBus AI -- Phase 8: Model Training
=======================================
Trains models on two separate experiments:

  Experiment A -- AC Transit real sample (~40k records, CC BY 4.0)
    Targets: boardings (regression), alightings (regression)
    Note: no capacity in dataset, so occupancy % and crowd level not computed.

  Experiment B -- Coimbatore local prototype (11k rows, SYNTHETIC)
    Targets: boardings (regression), demand_level (classification),
             occupancy_pct (regression, capacity known)
    Disclaimer: scores on synthetic data do not establish real-world accuracy.

Run from smartbus_ai/:
    python src/train_phase8_models.py

Outputs:
    models/real/   -- AC Transit models
    models/local/  -- Coimbatore models
    reports/real_data/  -- AC Transit metrics + plots
    reports/local/      -- Coimbatore metrics + plots
    reports/real_data/dataset_strategy_report.txt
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
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay,
)
import joblib

warnings.filterwarnings("ignore")

ROOT        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

# --- Input paths ---
REAL_SAMPLE = os.path.join(ROOT, "data", "processed", "real", "ac_transit_sample_40k.csv")
LOCAL_DATA  = os.path.join(ROOT, "data", "processed", "local", "coimbatore_smartbus_dataset.csv")

# --- Output paths ---
MODELS_REAL   = os.path.join(ROOT, "models", "real")
MODELS_LOCAL  = os.path.join(ROOT, "models", "local")
REPORTS_REAL  = os.path.join(ROOT, "reports", "real_data")
REPORTS_LOCAL = os.path.join(ROOT, "reports", "local")

for d in [MODELS_REAL, MODELS_LOCAL, REPORTS_REAL, REPORTS_LOCAL]:
    os.makedirs(d, exist_ok=True)

RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# Shared: preprocessor builder
# Uses OrdinalEncoder (memory-efficient vs OHE for high-cardinality stop_id)
# ---------------------------------------------------------------------------

def build_preprocessor(num_cols, cat_cols):
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_cols),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                                   unknown_value=-1), cat_cols),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------------------
# Shared: chronological split by date
# ---------------------------------------------------------------------------

def chrono_split(df, date_col, test_frac=0.20):
    dates = sorted(df[date_col].unique())
    n_test = max(1, int(round(len(dates) * test_frac)))
    cutoff = dates[-(n_test)]
    train = df[df[date_col] < cutoff].copy()
    test  = df[df[date_col] >= cutoff].copy()
    return train, test, cutoff


# ---------------------------------------------------------------------------
# Shared: regression evaluation
# ---------------------------------------------------------------------------

def eval_reg(pipe, X_te, y_te, name):
    y_pred = pipe.predict(X_te)
    mae  = mean_absolute_error(y_te, y_pred)
    rmse = mean_squared_error(y_te, y_pred) ** 0.5
    r2   = r2_score(y_te, y_pred)
    print(f"    {name:<35} MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")
    return {"Model": name, "MAE": round(mae, 3),
            "RMSE": round(rmse, 3), "R2": round(r2, 3)}


# ---------------------------------------------------------------------------
# Shared: classification evaluation
# ---------------------------------------------------------------------------

def eval_clf(pipe, X_te, y_te, name):
    y_pred = pipe.predict(X_te)
    acc = accuracy_score(y_te, y_pred)
    f1  = f1_score(y_te, y_pred, average="macro", zero_division=0)
    print(f"    {name:<35} Acc={acc:.3f}  MacroF1={f1:.3f}")
    return {"Model": name, "Accuracy": round(acc, 3), "Macro_F1": round(f1, 3)}


# ---------------------------------------------------------------------------
# Shared: regression bar chart
# ---------------------------------------------------------------------------

def plot_reg_comparison(res_df, title, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, color in zip(axes,
                                  ["MAE", "RMSE", "R2"],
                                  ["#4C72B0", "#DD8452", "#55A868"]):
        ax.barh(res_df["Model"], res_df[metric], color=color)
        ax.set_xlabel(metric)
        ax.set_title(metric)
        ax.invert_yaxis()
        for i, v in enumerate(res_df[metric]):
            ax.text(v * 1.01 + 1e-6, i, f"{v:.3f}", va="center", fontsize=7)
    fig.suptitle(title, fontsize=9, style="italic")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"    Plot saved: {out_path}")


# ---------------------------------------------------------------------------
# Shared: confusion matrix plot
# ---------------------------------------------------------------------------

def plot_cm(pipe, X_te, y_te, title, out_path):
    y_pred = pipe.predict(X_te)
    labels = sorted(y_te.unique())
    cm = confusion_matrix(y_te, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(title, fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"    Plot saved: {out_path}")


# ---------------------------------------------------------------------------
# EXPERIMENT A: AC Transit real sample
# ---------------------------------------------------------------------------

# Features available without trip sequencing (no trip_id in dataset)
REAL_NUM = ["hour", "day_of_week", "is_weekend", "passenger_load"]
REAL_CAT = ["route_id", "stop_id", "time_of_day"]
REAL_ALL = REAL_NUM + REAL_CAT

# Leakage check: boardings/alightings are the targets, not inputs.
# passenger_load is the load LEAVING the previous stop (already recorded),
# so it is available as context when predicting boardings at the current stop.
# This is a stop-level aggregate prediction, not a sequential lag model.

REAL_REG_TARGETS = ["boardings", "alightings"]


def run_real_experiment():
    print("\n" + "=" * 60)
    print("EXPERIMENT A: AC Transit Real Sample")
    print("Source: somemone/ac-transit-apc, Feb 2019, CC BY 4.0")
    print("Task  : Stop-level boarding and alighting count prediction")
    print("=" * 60)

    df = pd.read_csv(REAL_SAMPLE)
    df["event_timestamp"] = pd.to_datetime(df["event_timestamp"], errors="coerce")
    df["service_date"]    = pd.to_datetime(df["service_date"], errors="coerce")
    df["route_id"]        = df["route_id"].astype(str)
    df["stop_id"]         = df["stop_id"].astype(str)

    print(f"  Loaded: {len(df):,} rows, {df['route_id'].nunique()} routes, "
          f"{df['stop_id'].nunique()} stops")

    # Duplicate check
    n_dup = df.duplicated(subset=["route_id", "stop_id", "event_timestamp"]).sum()
    print(f"  Duplicates: {n_dup}")
    if n_dup:
        df = df.drop_duplicates(subset=["route_id", "stop_id", "event_timestamp"])

    # Missing values
    missing = df[REAL_ALL + REAL_REG_TARGETS].isna().sum()
    if missing.sum():
        print(f"  Missing values:\n{missing[missing > 0]}")
        df = df.dropna(subset=REAL_ALL + REAL_REG_TARGETS)

    # Impossible counts
    for col in REAL_REG_TARGETS + ["passenger_load"]:
        n_neg = (df[col] < 0).sum()
        if n_neg:
            print(f"  WARNING: {n_neg} negative values in {col} -- removing")
            df = df[df[col] >= 0]

    # Chronological split by service_date
    train, test, cutoff = chrono_split(df, "service_date", test_frac=0.20)
    print(f"  Chronological split: cutoff={cutoff}")
    print(f"  Train: {len(train):,} rows  |  Test: {len(test):,} rows")

    all_results = {}
    best_pipes  = {}

    for target in REAL_REG_TARGETS:
        print(f"\n  --- Regression target: {target} ---")
        X_tr = train[REAL_ALL]
        y_tr = train[target]
        X_te = test[REAL_ALL]
        y_te = test[target]

        models = {
            "DummyRegressor":          DummyRegressor(strategy="mean"),
            "RandomForestRegressor":   RandomForestRegressor(
                n_estimators=100, max_depth=12,
                random_state=RANDOM_SEED, n_jobs=-1),
            "HistGradientBoosting":    HistGradientBoostingRegressor(
                max_iter=100, max_depth=6,
                random_state=RANDOM_SEED),
        }

        results = []
        pipes   = {}
        t0 = time.time()
        for name, est in models.items():
            pipe = Pipeline([
                ("prep",  build_preprocessor(REAL_NUM, REAL_CAT)),
                ("model", est),
            ])
            pipe.fit(X_tr, y_tr)
            row = eval_reg(pipe, X_te, y_te, name)
            results.append(row)
            pipes[name] = pipe

        elapsed = time.time() - t0
        print(f"    Training time: {elapsed:.1f}s")

        res_df = pd.DataFrame(results)
        non_dum = res_df[res_df["Model"] != "DummyRegressor"]
        best_name = non_dum.loc[non_dum["RMSE"].idxmin(), "Model"]
        print(f"    Best (lowest RMSE): {best_name}")

        # Save
        csv_path = os.path.join(REPORTS_REAL, f"real_{target}_regression.csv")
        res_df.to_csv(csv_path, index=False, encoding="utf-8")

        plot_reg_comparison(
            res_df,
            f"AC Transit Real Sample -- {target} prediction [CC BY 4.0]",
            os.path.join(REPORTS_REAL, f"real_{target}_regression.png")
        )

        model_path = os.path.join(MODELS_REAL, f"best_{target}_model.joblib")
        joblib.dump(pipes[best_name], model_path)
        print(f"    Model saved: {model_path}")

        all_results[target] = res_df
        best_pipes[target]  = (best_name, pipes[best_name])

    return all_results, best_pipes, len(train), len(test)


# ---------------------------------------------------------------------------
# EXPERIMENT B: Coimbatore local prototype (SYNTHETIC)
# ---------------------------------------------------------------------------

LOCAL_NUM = ["stop_sequence", "hour", "day_of_week", "is_weekend"]
LOCAL_CAT = ["route_id", "stop_id", "time_of_day"]
LOCAL_ALL = LOCAL_NUM + LOCAL_CAT

LOCAL_REG_TARGETS = ["boardings", "occupancy_pct"]
LOCAL_CLF_TARGET  = "demand_level"

# Leakage check:
# - boardings/alightings are targets, not inputs
# - occupancy_pct is derived from passenger_load and bus_capacity
#   passenger_load at the CURRENT stop is the target's basis, so it is
#   excluded from features to avoid leakage
# - demand_level is derived from occupancy_pct, so occupancy_pct is
#   excluded from classification features


def run_local_experiment():
    print("\n" + "=" * 60)
    print("EXPERIMENT B: Coimbatore Local Prototype")
    print("DISCLAIMER: All data is SYNTHETIC. Scores do not reflect")
    print("real-world accuracy for any bus network.")
    print("=" * 60)

    df = pd.read_csv(LOCAL_DATA)
    df["event_date"] = pd.to_datetime(df["event_date"], errors="coerce")
    print(f"  Loaded: {len(df):,} rows, {df['route_id'].nunique()} routes, "
          f"{df['stop_id'].nunique()} stops")

    # Validation
    assert (df["boardings"] >= 0).all(),      "Negative boardings"
    assert (df["alightings"] >= 0).all(),     "Negative alightings"
    assert (df["passenger_load"] >= 0).all(), "Negative load"
    assert (df["occupancy_pct"] <= 100).all(),"Occupancy > 100%"
    print("  Validation checks: passed")

    n_dup = df.duplicated(subset=["trip_id", "stop_sequence"]).sum()
    print(f"  Duplicates: {n_dup}")

    # Chronological split by event_date
    train, test, cutoff = chrono_split(df, "event_date", test_frac=0.20)
    print(f"  Chronological split: cutoff={cutoff.date()}")
    print(f"  Train: {len(train):,} rows  |  Test: {len(test):,} rows")

    # Verify crowd level coverage
    print(f"  Train demand levels: {sorted(train[LOCAL_CLF_TARGET].unique())}")
    print(f"  Test  demand levels: {sorted(test[LOCAL_CLF_TARGET].unique())}")

    all_reg_results = {}
    best_reg_pipes  = {}

    # --- Regression ---
    for target in LOCAL_REG_TARGETS:
        print(f"\n  --- Regression target: {target} ---")
        X_tr = train[LOCAL_ALL]
        y_tr = train[target]
        X_te = test[LOCAL_ALL]
        y_te = test[target]

        models = {
            "DummyRegressor":        DummyRegressor(strategy="mean"),
            "RandomForestRegressor": RandomForestRegressor(
                n_estimators=100, max_depth=10,
                random_state=RANDOM_SEED, n_jobs=-1),
            "HistGradientBoosting":  HistGradientBoostingRegressor(
                max_iter=100, max_depth=5,
                random_state=RANDOM_SEED),
        }

        results = []
        pipes   = {}
        t0 = time.time()
        for name, est in models.items():
            pipe = Pipeline([
                ("prep",  build_preprocessor(LOCAL_NUM, LOCAL_CAT)),
                ("model", est),
            ])
            pipe.fit(X_tr, y_tr)
            row = eval_reg(pipe, X_te, y_te, name)
            results.append(row)
            pipes[name] = pipe

        elapsed = time.time() - t0
        print(f"    Training time: {elapsed:.1f}s")

        res_df   = pd.DataFrame(results)
        non_dum  = res_df[res_df["Model"] != "DummyRegressor"]
        best_name = non_dum.loc[non_dum["RMSE"].idxmin(), "Model"]
        print(f"    Best (lowest RMSE): {best_name}")

        csv_path = os.path.join(REPORTS_LOCAL, f"local_{target}_regression.csv")
        res_df.to_csv(csv_path, index=False, encoding="utf-8")

        plot_reg_comparison(
            res_df,
            f"Coimbatore Prototype -- {target} [SYNTHETIC DATA]",
            os.path.join(REPORTS_LOCAL, f"local_{target}_regression.png")
        )

        model_path = os.path.join(MODELS_LOCAL, f"best_{target}_model.joblib")
        joblib.dump(pipes[best_name], model_path)
        print(f"    Model saved: {model_path}")

        all_reg_results[target] = res_df
        best_reg_pipes[target]  = (best_name, pipes[best_name])

    # --- Classification: demand_level ---
    print(f"\n  --- Classification target: {LOCAL_CLF_TARGET} ---")
    print(f"  Thresholds: Low<40%  Medium 40-70%  High>=70%")
    print(f"  Excluded from features: occupancy_pct (encodes the label)")

    X_tr = train[LOCAL_ALL]
    y_tr = train[LOCAL_CLF_TARGET]
    X_te = test[LOCAL_ALL]
    y_te = test[LOCAL_CLF_TARGET]

    clf_models = {
        "DummyClassifier":           DummyClassifier(strategy="most_frequent",
                                         random_state=RANDOM_SEED),
        "RandomForestClassifier":    RandomForestClassifier(
                                         n_estimators=100, max_depth=10,
                                         random_state=RANDOM_SEED, n_jobs=-1),
        "HistGradientBoostingClf":   HistGradientBoostingClassifier(
                                         max_iter=100, max_depth=5,
                                         random_state=RANDOM_SEED),
    }

    clf_results = []
    clf_pipes   = {}
    t0 = time.time()
    for name, est in clf_models.items():
        pipe = Pipeline([
            ("prep",  build_preprocessor(LOCAL_NUM, LOCAL_CAT)),
            ("model", est),
        ])
        pipe.fit(X_tr, y_tr)
        row = eval_clf(pipe, X_te, y_te, name)
        clf_results.append(row)
        clf_pipes[name] = pipe

    elapsed = time.time() - t0
    print(f"    Training time: {elapsed:.1f}s")

    clf_df   = pd.DataFrame(clf_results)
    non_dum  = clf_df[clf_df["Model"] != "DummyClassifier"]
    best_clf = non_dum.loc[non_dum["Macro_F1"].idxmax(), "Model"]
    print(f"    Best (highest macro F1): {best_clf}")

    clf_df.to_csv(os.path.join(REPORTS_LOCAL, "local_demand_classification.csv"),
                  index=False, encoding="utf-8")

    plot_cm(
        clf_pipes[best_clf], X_te, y_te,
        f"Coimbatore -- demand_level [{best_clf}] [SYNTHETIC]",
        os.path.join(REPORTS_LOCAL, "local_demand_confusion_matrix.png")
    )

    clf_model_path = os.path.join(MODELS_LOCAL, "best_demand_level_model.joblib")
    joblib.dump(clf_pipes[best_clf], clf_model_path)
    print(f"    Model saved: {clf_model_path}")

    return all_reg_results, best_reg_pipes, clf_df, best_clf, len(train), len(test)


# ---------------------------------------------------------------------------
# Strategy report
# ---------------------------------------------------------------------------

def write_strategy_report(real_results, local_reg_results, local_clf_df,
                           best_local_clf, n_real_tr, n_real_te,
                           n_local_tr, n_local_te):
    path = os.path.join(REPORTS_REAL, "dataset_strategy_report.txt")
    lines = []
    def w(s=""): lines.append(s)

    w("=" * 70)
    w("SmartBus AI -- Phase 8 Dataset Strategy Report")
    w("=" * 70)
    w()
    w("DATA SOURCES")
    w("-" * 40)
    w("1. AC Transit APC (REAL DATA)")
    w("   Source : https://huggingface.co/datasets/somemone/ac-transit-apc")
    w("   Licence: CC BY 4.0")
    w("   Agency : Alameda-Contra Costa Transit District, California")
    w("   Partition: February 2019 (3,075,567 total records)")
    w()
    w("2. Coimbatore Local Prototype (SYNTHETIC)")
    w("   All route names, stop names, passenger counts, and coordinates")
    w("   are SIMULATED. No official data is claimed.")
    w("   Purpose: demonstrate the pipeline in a local context.")
    w()
    w("SAMPLING STRATEGY (AC Transit)")
    w("-" * 40)
    w("Method : Stratified row-group sampling (Parquet, never loads full file)")
    w("Strata : (route_id, hour_bin, is_weekend) within each row-group")
    w("Target : 40,000 records")
    w("Actual : 39,999 records")
    w("Saved  : data/processed/real/ac_transit_sample_40k.csv")
    w("Original raw Parquet: unchanged")
    w()
    w("WHY EXPERIMENTS ARE KEPT SEPARATE")
    w("-" * 40)
    w("AC Transit records are from California. They are NOT relabelled as")
    w("Coimbatore observations. The two experiments use different feature")
    w("schemas, different targets, and are saved to separate model dirs.")
    w()
    w("EXPERIMENT A: AC Transit Real Sample")
    w("-" * 40)
    w("Records : 39,999 (after dedup)")
    w(f"Train   : {n_real_tr:,}  |  Test: {n_real_te:,}")
    w("Split   : Chronological by service_date (80/20)")
    w("Features: route_id, stop_id, hour, day_of_week, is_weekend,")
    w("          time_of_day, passenger_load")
    w("Targets : boardings (regression), alightings (regression)")
    w("NOT done: occupancy % (no capacity in dataset)")
    w("          crowd level (no capacity in dataset)")
    w("          sequential lag prediction (no trip_id or stop_sequence)")
    w()
    w("Regression results (boardings):")
    if "boardings" in real_results:
        w(real_results["boardings"].to_string(index=False))
    w()
    w("Regression results (alightings):")
    if "alightings" in real_results:
        w(real_results["alightings"].to_string(index=False))
    w()
    w("EXPERIMENT B: Coimbatore Local Prototype [SYNTHETIC]")
    w("-" * 40)
    w("Records : 11,096")
    w(f"Train   : {n_local_tr:,}  |  Test: {n_local_te:,}")
    w("Split   : Chronological by event_date (80/20)")
    w("Features: route_id, stop_id, stop_sequence, hour, day_of_week,")
    w("          is_weekend, time_of_day")
    w("Targets : boardings (regression), occupancy_pct (regression),")
    w("          demand_level (classification: Low/Medium/High)")
    w("Capacity: 60 seats (explicitly defined in prototype)")
    w()
    w("Regression results (boardings):")
    if "boardings" in local_reg_results:
        w(local_reg_results["boardings"].to_string(index=False))
    w()
    w("Regression results (occupancy_pct):")
    if "occupancy_pct" in local_reg_results:
        w(local_reg_results["occupancy_pct"].to_string(index=False))
    w()
    w("Classification results (demand_level):")
    w(local_clf_df.to_string(index=False))
    w(f"Best classifier: {best_local_clf}")
    w()
    w("LEAKAGE PREVENTION")
    w("-" * 40)
    w("AC Transit: boardings/alightings are targets, not inputs.")
    w("  passenger_load is the load LEAVING the stop (already recorded),")
    w("  used as context only.")
    w("Coimbatore: passenger_load and occupancy_pct excluded from features")
    w("  when predicting boardings (they encode the outcome).")
    w("  occupancy_pct excluded from demand_level classification features.")
    w("  Encoders fitted on training split only.")
    w()
    w("LIMITATIONS")
    w("-" * 40)
    w("1. AC Transit APC has partial fleet coverage. Raw counts undercount")
    w("   actual ridership unevenly by route.")
    w("2. passenger_load is a running APC estimate with drift.")
    w("3. No trip_id or stop_sequence in AC Transit data -- sequential")
    w("   prediction is not implemented.")
    w("4. Coimbatore scores reflect simulated patterns only.")
    w("   They do NOT establish real-world accuracy.")
    w("5. 40k sample covers all 28 service days and 1,244 routes but")
    w("   each (route, stop, hour) cell has very few records -- models")
    w("   may not generalise well to unseen route/stop combinations.")
    w()
    w("=" * 70)
    w("Generated by src/train_phase8_models.py")
    w("=" * 70)

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  Strategy report saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t_start = time.time()
    print("=" * 60)
    print("SmartBus AI -- Phase 8 Model Training")
    print("=" * 60)

    # Verify inputs exist
    for p, label in [(REAL_SAMPLE, "AC Transit sample"),
                     (LOCAL_DATA,  "Coimbatore dataset")]:
        if not os.path.exists(p):
            print(f"FATAL: {label} not found at {p}")
            print("Run sample_real_data.py and generate_local_data.py first.")
            sys.exit(1)

    # Experiment A
    real_results, real_best, n_real_tr, n_real_te = run_real_experiment()

    # Experiment B
    local_reg, local_reg_best, local_clf_df, best_local_clf, \
        n_local_tr, n_local_te = run_local_experiment()

    # Strategy report
    write_strategy_report(
        real_results, local_reg, local_clf_df, best_local_clf,
        n_real_tr, n_real_te, n_local_tr, n_local_te
    )

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"PHASE 8 COMPLETE  (total time: {elapsed:.1f}s)")
    print(f"{'='*60}")

    print("\nFiles created:")
    check_paths = [
        os.path.join(MODELS_REAL,  "best_boardings_model.joblib"),
        os.path.join(MODELS_REAL,  "best_alightings_model.joblib"),
        os.path.join(MODELS_LOCAL, "best_boardings_model.joblib"),
        os.path.join(MODELS_LOCAL, "best_occupancy_pct_model.joblib"),
        os.path.join(MODELS_LOCAL, "best_demand_level_model.joblib"),
        os.path.join(REPORTS_REAL, "real_boardings_regression.csv"),
        os.path.join(REPORTS_REAL, "real_alightings_regression.csv"),
        os.path.join(REPORTS_REAL, "dataset_strategy_report.txt"),
        os.path.join(REPORTS_LOCAL,"local_boardings_regression.csv"),
        os.path.join(REPORTS_LOCAL,"local_occupancy_pct_regression.csv"),
        os.path.join(REPORTS_LOCAL,"local_demand_classification.csv"),
    ]
    for p in check_paths:
        status = "OK" if os.path.exists(p) else "MISSING"
        print(f"  [{status}] {os.path.relpath(p, ROOT)}")

    print("\nOriginal synthetic models (must be untouched):")
    for p in [
        os.path.join(ROOT, "models", "best_regression_model.joblib"),
        os.path.join(ROOT, "models", "best_classification_model.joblib"),
        os.path.join(ROOT, "models", "realistic", "best_regression_model.joblib"),
        os.path.join(ROOT, "models", "realistic", "best_classification_model.joblib"),
    ]:
        status = "OK" if os.path.exists(p) else "MISSING"
        print(f"  [{status}] {os.path.relpath(p, ROOT)}")


if __name__ == "__main__":
    main()
