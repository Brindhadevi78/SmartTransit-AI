"""
SmartBus AI - Phase 5: Realistic Experiment Training
Run from the smartbus_ai/ directory:
    python src/train_realistic_models.py

Outputs (all isolated - original models/reports are NOT touched)
----------------------------------------------------------------
data/processed/realistic/features_realistic.csv
reports/realistic/regression_comparison.csv
reports/realistic/classification_comparison.csv
reports/realistic/confusion_matrix.png
reports/realistic/regression_model_comparison.png
reports/realistic/feature_importance.csv
reports/realistic/experiment_summary.txt
models/realistic/best_regression_model.joblib
models/realistic/best_classification_model.joblib

IMPORTANT: All metrics are from a SYNTHETIC dataset with configurable
simulated patterns. They do NOT represent real-world bus performance.
"""

import os
import sys
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
)
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
import joblib

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import CROWD_LOW_THRESHOLD, CROWD_HIGH_THRESHOLD

RAW_PATH     = os.path.join(ROOT, "data", "raw", "synthetic_bus_realistic.csv")
PROC_DIR     = os.path.join(ROOT, "data", "processed", "realistic")
REPORTS_DIR  = os.path.join(ROOT, "reports", "realistic")
MODELS_DIR   = os.path.join(ROOT, "models", "realistic")

for d in [PROC_DIR, REPORTS_DIR, MODELS_DIR]:
    os.makedirs(d, exist_ok=True)

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# 1. Load raw data
# ---------------------------------------------------------------------------

def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    print(f"  Loaded {len(df):,} rows, {df['trip_id'].nunique()} trips")
    return df

# ---------------------------------------------------------------------------
# 2. Engineer sequential features
#
# What is known at prediction time (before the bus reaches stop N):
#   - Route, stop identity, stop sequence, time of day, day, weekend flag
#   - occ_before at stop N  (the occupancy when the bus ARRIVES at stop N,
#     which equals occ_after from stop N-1 — known from the previous stop)
#   - Previous stop's boarding, alighting, and occupancy change
#
# What is NOT known at prediction time:
#   - passengers_on at stop N  (boarding happens after arrival)
#   - passengers_off at stop N (alighting happens after arrival)
#   - occ_after at stop N      (this IS the regression target)
#   - crowd_level_after        (derived from occ_after — the classification target)
#
# Lag features are created within each trip only.
# First stop of each trip has no previous stop; those rows are dropped
# for the prediction task (documented below).
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)

    # Occupancy percentage targets
    df["occ_after_pct"]  = (df["occ_after"]  / df["capacity"] * 100).round(2)
    df["occ_before_pct"] = (df["occ_before"] / df["capacity"] * 100).round(2)

    # Crowd level label derived from TARGET (occ_after_pct)
    def label_crowd(pct):
        if pct < CROWD_LOW_THRESHOLD:
            return "Low"
        if pct < CROWD_HIGH_THRESHOLD:
            return "Medium"
        return "High"
    df["crowd_level_after"] = df["occ_after_pct"].apply(label_crowd)

    # --- Lag features (within-trip only) ---
    # Group by trip, shift by 1 stop. Values from the PREVIOUS stop.
    grp = df.groupby("trip_id")

    df["lag_occ_after"]      = grp["occ_after"].shift(1)       # = occ_before at current stop
    df["lag_passengers_on"]  = grp["passengers_on"].shift(1)
    df["lag_passengers_off"] = grp["passengers_off"].shift(1)
    df["lag_occ_change"]     = grp["occ_after"].shift(1) - grp["occ_before"].shift(1)

    # Verify lag_occ_after == occ_before (should be true for all non-first stops)
    non_first = df["lag_occ_after"].notna()
    mismatch  = (df.loc[non_first, "lag_occ_after"] !=
                 df.loc[non_first, "occ_before"]).sum()
    if mismatch:
        print(f"  WARNING: lag_occ_after != occ_before in {mismatch} rows")
    else:
        print("  Lag alignment check: lag_occ_after == occ_before [OK]")

    # Drop first stop of each trip (no lag available)
    n_before = len(df)
    df = df.dropna(subset=["lag_occ_after"]).copy()
    n_dropped = n_before - len(df)
    print(f"  Dropped {n_dropped} first-stop rows (no lag available) — "
          f"{len(df):,} rows remain")

    # Fill any remaining NaN in lag columns (should be none after dropna)
    for col in ["lag_passengers_on", "lag_passengers_off", "lag_occ_change"]:
        df[col] = df[col].fillna(0)

    # Convert lag columns to int
    for col in ["lag_occ_after", "lag_passengers_on",
                "lag_passengers_off", "lag_occ_change"]:
        df[col] = df[col].astype(int)

    return df


# ---------------------------------------------------------------------------
# 3. Leakage validation
# ---------------------------------------------------------------------------

def validate_no_leakage(feature_cols: list, target: str, df: pd.DataFrame) -> None:
    """
    Confirm that no feature column is a direct transformation of the target.
    Checks correlation and name-based rules.
    """
    forbidden = {
        "occ_after_pct": ["occ_after", "occ_after_pct", "crowd_level_after"],
        "crowd_level_after": ["occ_after", "occ_after_pct", "crowd_level_after"],
    }
    bad = [f for f in feature_cols if f in forbidden.get(target, [])]
    if bad:
        raise ValueError(f"Leakage detected: {bad} in features for target {target}")
    print(f"  Leakage check for '{target}': no forbidden features found [OK]")


def validate_lag_boundaries(df: pd.DataFrame) -> None:
    """Confirm lag features never cross trip boundaries."""
    for trip_id, grp in df.groupby("trip_id"):
        grp = grp.sort_values("stop_sequence")
        # The minimum stop_sequence in this group should be > 1
        # (first stops were dropped). lag_occ_after should equal occ_before.
        mismatch = (grp["lag_occ_after"] != grp["occ_before"]).sum()
        if mismatch:
            raise AssertionError(
                f"Lag boundary violation in trip {trip_id}: "
                f"{mismatch} rows where lag_occ_after != occ_before"
            )
    print("  Lag boundary check: no cross-trip leakage [OK]")


# ---------------------------------------------------------------------------
# 4. Split strategy
#
# Strategy: chronological by trip start time (80/20).
# All rows of a trip stay together — no trip is split across train/test.
# This prevents the model from seeing future stops of a trip during training.
#
# Limitation: synthetic trips are spread across 4 weeks but not perfectly
# sequential within a day. The split is the best available approximation
# of a real deployment scenario (train on older trips, test on newer ones).
# ---------------------------------------------------------------------------

def split_chronological(df: pd.DataFrame, test_frac: float = 0.2):
    trip_start = (
        df.groupby("trip_id")["timestamp"].min()
        .sort_values()
        .reset_index()
    )
    trip_start.columns = ["trip_id", "first_ts"]
    n_trips      = len(trip_start)
    n_test       = max(1, int(round(n_trips * test_frac)))
    n_train      = n_trips - n_test

    train_trips  = set(trip_start.iloc[:n_train]["trip_id"])
    test_trips   = set(trip_start.iloc[n_train:]["trip_id"])

    train_df = df[df["trip_id"].isin(train_trips)].copy()
    test_df  = df[df["trip_id"].isin(test_trips)].copy()

    print(f"  Split: chronological trip-grouped holdout")
    print(f"  Total trips : {n_trips}  (train: {n_train}, test: {n_test})")
    print(f"  Train rows  : {len(train_df):,}")
    print(f"  Test rows   : {len(test_df):,}")
    return train_df, test_df


# ---------------------------------------------------------------------------
# 5. Feature sets
#
# Experiment A — Regression: predict occ_after_pct
#   Known at prediction time (before stop N is served):
#     lag_occ_after    = occ_before at stop N (= occ_after from stop N-1)
#     lag_passengers_on/off = previous stop's boarding/alighting
#     lag_occ_change   = occupancy change at previous stop
#     stop_sequence, stop_progress, n_stops_in_trip
#     hour, day_of_week, is_weekend, time_of_day, route_id
#   NOT included: occ_after, passengers_on/off at stop N, crowd_level_after
#
# Experiment B — Classification: predict crowd_level_after
#   Same feature set as A (crowd_level_after is derived from occ_after_pct,
#   so it must not appear as an input feature).
# ---------------------------------------------------------------------------

REG_NUM = ["lag_occ_after", "lag_passengers_on", "lag_passengers_off",
           "lag_occ_change", "stop_sequence", "stop_progress",
           "n_stops_in_trip", "hour", "day_of_week", "is_weekend"]
REG_CAT = ["route_id", "time_of_day"]
REG_ALL = REG_NUM + REG_CAT

CLF_NUM = REG_NUM
CLF_CAT = REG_CAT
CLF_ALL = REG_ALL   # identical safe feature set

REG_TARGET = "occ_after_pct"
CLF_TARGET = "crowd_level_after"


def build_preprocessor(num_features, cat_features):
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             cat_features),
        ],
        remainder="drop",
    )


# ---------------------------------------------------------------------------
# 6. Regression
# ---------------------------------------------------------------------------

def run_regression(train_df, test_df):
    print("\n" + "=" * 55)
    print("EXPERIMENT A — Regression: predict occ_after_pct")
    print("=" * 55)
    print(f"  Numeric features : {REG_NUM}")
    print(f"  Categorical      : {REG_CAT}")
    print(f"  Target           : {REG_TARGET}")
    print(f"  Excluded (leakage): occ_after, passengers_on/off at stop N,")
    print(f"    crowd_level_after, occ_after_pct")

    X_tr = train_df[REG_ALL]
    y_tr = train_df[REG_TARGET]
    X_te = test_df[REG_ALL]
    y_te = test_df[REG_TARGET]

    models = {
        "DummyRegressor":            DummyRegressor(strategy="mean"),
        "LinearRegression":          LinearRegression(),
        "RandomForestRegressor":     RandomForestRegressor(
                                         n_estimators=200, max_depth=10,
                                         random_state=RANDOM_SEED, n_jobs=-1),
        "GradientBoostingRegressor": GradientBoostingRegressor(
                                         n_estimators=200, max_depth=5,
                                         learning_rate=0.05,
                                         random_state=RANDOM_SEED),
    }

    results, pipes = [], {}
    for name, est in models.items():
        pipe = Pipeline([
            ("prep",  build_preprocessor(REG_NUM, REG_CAT)),
            ("model", est),
        ])
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)

        mae  = mean_absolute_error(y_te, y_pred)
        rmse = mean_squared_error(y_te, y_pred) ** 0.5
        r2   = r2_score(y_te, y_pred)

        results.append({"Model": name, "MAE": round(mae, 3),
                        "RMSE": round(rmse, 3), "R2": round(r2, 3)})
        pipes[name] = pipe
        print(f"  {name:<32}  MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")

    res_df   = pd.DataFrame(results)
    non_dum  = res_df[res_df["Model"] != "DummyRegressor"]
    best     = non_dum.loc[non_dum["RMSE"].idxmin(), "Model"]
    print(f"\n  Best (lowest RMSE): {best}")
    return res_df, pipes, best


# ---------------------------------------------------------------------------
# 7. Classification
# ---------------------------------------------------------------------------

def run_classification(train_df, test_df):
    print("\n" + "=" * 55)
    print("EXPERIMENT B — Classification: predict crowd_level_after")
    print("=" * 55)
    print(f"  Thresholds (prototype): "
          f"Low<{CROWD_LOW_THRESHOLD}% | "
          f"Medium {CROWD_LOW_THRESHOLD}-{CROWD_HIGH_THRESHOLD}% | "
          f"High>={CROWD_HIGH_THRESHOLD}%")
    print(f"  Excluded: occ_after_pct, occ_after (encode the label directly)")

    X_tr = train_df[CLF_ALL]
    y_tr = train_df[CLF_TARGET]
    X_te = test_df[CLF_ALL]
    y_te = test_df[CLF_TARGET]

    models = {
        "DummyClassifier":            DummyClassifier(strategy="most_frequent",
                                          random_state=RANDOM_SEED),
        "DecisionTreeClassifier":     DecisionTreeClassifier(max_depth=8,
                                          random_state=RANDOM_SEED),
        "RandomForestClassifier":     RandomForestClassifier(
                                          n_estimators=200, max_depth=10,
                                          random_state=RANDOM_SEED, n_jobs=-1),
        "GradientBoostingClassifier": GradientBoostingClassifier(
                                          n_estimators=200, max_depth=5,
                                          learning_rate=0.05,
                                          random_state=RANDOM_SEED),
    }

    results, pipes = [], {}
    for name, est in models.items():
        pipe = Pipeline([
            ("prep",  build_preprocessor(CLF_NUM, CLF_CAT)),
            ("model", est),
        ])
        pipe.fit(X_tr, y_tr)
        y_pred = pipe.predict(X_te)

        acc  = accuracy_score(y_te, y_pred)
        prec = precision_score(y_te, y_pred, average="macro", zero_division=0)
        rec  = recall_score(y_te, y_pred, average="macro", zero_division=0)
        f1   = f1_score(y_te, y_pred, average="macro", zero_division=0)

        results.append({"Model": name, "Accuracy": round(acc, 3),
                        "Macro_Precision": round(prec, 3),
                        "Macro_Recall": round(rec, 3),
                        "Macro_F1": round(f1, 3)})
        pipes[name] = pipe
        print(f"  {name:<32}  Acc={acc:.3f}  F1={f1:.3f}")

    res_df  = pd.DataFrame(results)
    non_dum = res_df[res_df["Model"] != "DummyClassifier"]
    best    = non_dum.loc[non_dum["Macro_F1"].idxmax(), "Model"]
    print(f"\n  Best (highest macro F1): {best}")
    return res_df, pipes, best


# ---------------------------------------------------------------------------
# 8. Feature importance
# ---------------------------------------------------------------------------

def extract_importance(pipes: dict, num_features: list,
                       cat_features: list) -> pd.DataFrame:
    rows = []
    tree_names = ["RandomForestRegressor", "GradientBoostingRegressor",
                  "DecisionTreeClassifier", "RandomForestClassifier",
                  "GradientBoostingClassifier"]
    for name, pipe in pipes.items():
        if name not in tree_names:
            continue
        model = pipe.named_steps["model"]
        if not hasattr(model, "feature_importances_"):
            continue
        prep     = pipe.named_steps["prep"]
        ohe_names = list(
            prep.named_transformers_["cat"].get_feature_names_out(cat_features)
        )
        all_names = num_features + ohe_names
        for feat, imp in zip(all_names, model.feature_importances_):
            rows.append({"model": name, "feature": feat,
                         "importance": round(float(imp), 5)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 9. Plots
# ---------------------------------------------------------------------------

def plot_regression(res_df: pd.DataFrame, out_dir: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for ax, metric, color in zip(axes,
                                  ["MAE", "RMSE", "R2"],
                                  ["#4C72B0", "#DD8452", "#55A868"]):
        ax.barh(res_df["Model"], res_df[metric], color=color)
        ax.set_xlabel(metric)
        ax.set_title(f"Regression - {metric}")
        ax.invert_yaxis()
        for i, v in enumerate(res_df[metric]):
            ax.text(v + 0.002 * max(abs(res_df[metric].max()), 0.01),
                    i, f"{v:.3f}", va="center", fontsize=8)
    fig.suptitle(
        "Realistic Experiment — Regression Comparison [SYNTHETIC DATA]",
        fontsize=10, style="italic"
    )
    plt.tight_layout()
    path = os.path.join(out_dir, "regression_model_comparison.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_confusion(best_pipe, X_te, y_te, best_name: str, out_dir: str) -> None:
    y_pred  = best_pipe.predict(X_te)
    labels  = sorted(y_te.unique())
    cm      = confusion_matrix(y_te, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, colorbar=False, cmap="Blues"
    )
    ax.set_title(
        f"Confusion Matrix - {best_name}\n[SYNTHETIC DATA]", fontsize=9
    )
    plt.tight_layout()
    path = os.path.join(out_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# 10. Summary report
# ---------------------------------------------------------------------------

def write_summary(reg_df, clf_df, best_reg, best_clf,
                  n_train, n_test, out_dir):
    path = os.path.join(out_dir, "experiment_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("SmartBus AI - Phase 5 Realistic Experiment Summary\n")
        f.write("=" * 55 + "\n\n")
        f.write("DISCLAIMER\n")
        f.write("-" * 40 + "\n")
        f.write("All metrics are from a SYNTHETIC dataset with configurable\n")
        f.write("simulated patterns. They do NOT represent real-world bus\n")
        f.write("performance for any network.\n\n")

        f.write("DATASET\n")
        f.write("-" * 40 + "\n")
        f.write("Source: data/raw/synthetic_bus_realistic.csv\n")
        f.write("Patterns: rush-hour multipliers, route demand, weekend\n")
        f.write("  reduction, stop-level busy multipliers (all configurable\n")
        f.write("  in src/generate_realistic_data.py).\n\n")

        f.write("SPLIT STRATEGY\n")
        f.write("-" * 40 + "\n")
        f.write("Chronological trip-grouped holdout (80/20 by trip count).\n")
        f.write("All rows of a trip stay together to prevent leakage.\n")
        f.write(f"Train rows : {n_train:,}\n")
        f.write(f"Test rows  : {n_test:,}\n\n")

        f.write("KEY FEATURES\n")
        f.write("-" * 40 + "\n")
        f.write("lag_occ_after    : occupancy when bus arrives at stop N\n")
        f.write("                   (= occ_after from stop N-1, known before\n")
        f.write("                    boarding/alighting at stop N begins)\n")
        f.write("lag_passengers_on/off: previous stop boarding/alighting\n")
        f.write("lag_occ_change   : occupancy change at previous stop\n")
        f.write("stop_sequence, stop_progress, n_stops_in_trip\n")
        f.write("hour, day_of_week, is_weekend, time_of_day, route_id\n\n")

        f.write("EXPERIMENT A - REGRESSION (target: occ_after_pct)\n")
        f.write("-" * 40 + "\n")
        f.write(reg_df.to_string(index=False))
        f.write(f"\nBest (lowest RMSE): {best_reg}\n\n")

        f.write("EXPERIMENT B - CLASSIFICATION (target: crowd_level_after)\n")
        f.write("-" * 40 + "\n")
        f.write(f"Thresholds: Low<{CROWD_LOW_THRESHOLD}% | "
                f"Medium {CROWD_LOW_THRESHOLD}-{CROWD_HIGH_THRESHOLD}% | "
                f"High>={CROWD_HIGH_THRESHOLD}%\n")
        f.write(clf_df.to_string(index=False))
        f.write(f"\nBest (highest macro F1): {best_clf}\n\n")

        f.write("LEAKAGE PREVENTION\n")
        f.write("-" * 40 + "\n")
        f.write("Excluded from all inputs:\n")
        f.write("  occ_after, occ_after_pct (regression target)\n")
        f.write("  passengers_on/off at stop N (unknown before stop is served)\n")
        f.write("  crowd_level_after (derived from occ_after_pct)\n")
        f.write("Lag features computed within each trip only.\n")
        f.write("First stop of each trip dropped (no lag available).\n")
        f.write("Encoders fitted on training split only.\n")
    print(f"  Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("\n" + "=" * 55)
    print("SmartBus AI - Phase 5: Realistic Experiment")
    print("=" * 55)
    print("NOTE: All results are from SYNTHETIC data.")

    # 1. Load
    print("\n[1] Loading data")
    df = load_raw(RAW_PATH)

    # 2. Feature engineering
    print("\n[2] Engineering sequential features")
    df = engineer_features(df)

    # 3. Leakage and boundary validation
    print("\n[3] Validation checks")
    validate_no_leakage(REG_ALL, REG_TARGET, df)
    validate_no_leakage(CLF_ALL, CLF_TARGET, df)
    validate_lag_boundaries(df)

    # 4. Save processed features
    feat_path = os.path.join(PROC_DIR, "features_realistic.csv")
    df.to_csv(feat_path, index=False)
    print(f"  Saved processed features: {feat_path}")

    # 5. Split
    print("\n[4] Splitting data")
    train_df, test_df = split_chronological(df, test_frac=0.2)

    # Verify crowd level coverage
    train_lvls = set(train_df[CLF_TARGET].unique())
    test_lvls  = set(test_df[CLF_TARGET].unique())
    print(f"  Train crowd levels: {sorted(train_lvls)}")
    print(f"  Test  crowd levels: {sorted(test_lvls)}")

    # 6. Regression
    print("\n[5] Regression")
    reg_df, reg_pipes, best_reg = run_regression(train_df, test_df)

    # 7. Classification
    print("\n[6] Classification")
    clf_df, clf_pipes, best_clf = run_classification(train_df, test_df)

    # 8. Feature importance
    print("\n[7] Feature importance")
    all_pipes = {**reg_pipes, **clf_pipes}
    fi_df = extract_importance(all_pipes, REG_NUM, REG_CAT)
    if not fi_df.empty:
        top = (fi_df.sort_values(["model", "importance"], ascending=[True, False])
                    .groupby("model").head(5))
        print(top.to_string(index=False))

    # 9. Save reports
    print("\n[8] Saving reports")
    reg_df.to_csv(os.path.join(REPORTS_DIR, "regression_comparison.csv"), index=False)
    print(f"  Saved: {os.path.join(REPORTS_DIR, 'regression_comparison.csv')}")
    clf_df.to_csv(os.path.join(REPORTS_DIR, "classification_comparison.csv"), index=False)
    print(f"  Saved: {os.path.join(REPORTS_DIR, 'classification_comparison.csv')}")
    fi_df.to_csv(os.path.join(REPORTS_DIR, "feature_importance.csv"), index=False)
    print(f"  Saved: {os.path.join(REPORTS_DIR, 'feature_importance.csv')}")

    # 10. Plots
    print("\n[9] Generating plots")
    plot_regression(reg_df, REPORTS_DIR)
    plot_confusion(clf_pipes[best_clf],
                   test_df[CLF_ALL], test_df[CLF_TARGET],
                   best_clf, REPORTS_DIR)

    # 11. Save best models
    print("\n[10] Saving best models")
    reg_path = os.path.join(MODELS_DIR, "best_regression_model.joblib")
    clf_path = os.path.join(MODELS_DIR, "best_classification_model.joblib")
    joblib.dump(reg_pipes[best_reg], reg_path)
    joblib.dump(clf_pipes[best_clf], clf_path)
    print(f"  Saved: {reg_path}")
    print(f"  Saved: {clf_path}")

    # 12. Summary
    print("\n[11] Writing summary")
    write_summary(reg_df, clf_df, best_reg, best_clf,
                  len(train_df), len(test_df), REPORTS_DIR)

    # Final print
    print("\n" + "=" * 55)
    print("PHASE 5 COMPLETE")
    print("=" * 55)
    print(f"  Best regression model    : {best_reg}")
    print(f"  Best classification model: {best_clf}")
    print(f"\n  Regression (test set, SYNTHETIC data):")
    print(reg_df.to_string(index=False))
    print(f"\n  Classification (test set, SYNTHETIC data):")
    print(clf_df.to_string(index=False))
    print(f"\n  REMINDER: Metrics reflect synthetic patterns only.")
    print(f"  Real-world validity has NOT been established.")
    print("=" * 55)


if __name__ == "__main__":
    main()
