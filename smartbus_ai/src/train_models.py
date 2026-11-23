"""
SmartBus AI - Phase 3: Model Training, Evaluation and Comparison
Run from the smartbus_ai/ directory:  python src/train_models.py

Outputs
-------
reports/regression_comparison.csv
reports/classification_comparison.csv
reports/confusion_matrix.png
reports/regression_model_comparison.png
reports/feature_importance.csv
reports/clustering_summary.csv
reports/anomaly_summary.csv
reports/model_evaluation_summary.txt
models/best_regression_model.joblib
models/best_classification_model.joblib

IMPORTANT: All metrics in this script are measured on SYNTHETIC data.
They demonstrate that the pipeline runs correctly and that the models
learn patterns in the synthetic dataset. They do NOT represent real-world
predictive validity for any bus network.
"""

import os
import sys
import warnings
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend - safe on all platforms
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
    IsolationForest,
)
from sklearn.cluster import KMeans
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, ConfusionMatrixDisplay,
)
import joblib

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import FEATURES_CSV, CROWD_LOW_THRESHOLD, CROWD_HIGH_THRESHOLD

REPORTS_DIR = os.path.join(ROOT, "reports")
MODELS_DIR  = os.path.join(ROOT, "models")
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR,  exist_ok=True)

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# 1. Load and filter
# ---------------------------------------------------------------------------

def load_and_filter(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    total = len(df)
    flagged = df[df["quality_flag"] != "ok"]
    if len(flagged):
        print(f"  Excluding {len(flagged)} flagged records (quality_flag != 'ok'):")
        print(f"  {flagged['quality_flag'].value_counts().to_dict()}")
    else:
        print(f"  No flagged records found - all {total} rows are quality_flag='ok'.")
    df = df[df["quality_flag"] == "ok"].copy()
    print(f"  Records available for training: {len(df)} / {total}")
    return df

# ---------------------------------------------------------------------------
# 2. Split strategy
# ---------------------------------------------------------------------------

def split_by_trip(df: pd.DataFrame, test_frac: float = 0.2):
    """
    Trip-grouped chronological split.

    Strategy: rank trips by their EARLIEST timestamp, then assign the last
    test_frac of trips (by first-appearance order) to the test set.
    This ensures:
      - No trip's rows are split across train and test (prevents leakage).
      - The test set represents later time periods (chronological integrity).

    Limitation on synthetic data: trips are randomly generated and span
    both days, so 'later trips' does not perfectly equal 'later time'.
    This is the best available split given the dataset structure.
    """
    trip_first_ts = (
        df.groupby("trip_id")["timestamp"]
        .min()
        .sort_values()
        .reset_index()
    )
    trip_first_ts.columns = ["trip_id", "first_ts"]
    n_trips = len(trip_first_ts)
    n_test_trips = max(1, int(round(n_trips * test_frac)))
    n_train_trips = n_trips - n_test_trips

    train_trips = set(trip_first_ts.iloc[:n_train_trips]["trip_id"])
    test_trips  = set(trip_first_ts.iloc[n_train_trips:]["trip_id"])

    train_df = df[df["trip_id"].isin(train_trips)].copy()
    test_df  = df[df["trip_id"].isin(test_trips)].copy()

    print(f"\n  Split strategy : Trip-grouped chronological holdout")
    print(f"  Total trips    : {n_trips}  (train: {n_train_trips}, test: {n_test_trips})")
    print(f"  Train rows     : {len(train_df)}")
    print(f"  Test rows      : {len(test_df)}")
    print(f"  NOTE: Synthetic trips span both days, so this split approximates")
    print(f"  chronological order but cannot guarantee strict temporal separation.")
    return train_df, test_df

# ---------------------------------------------------------------------------
# 3. Feature definitions
# ---------------------------------------------------------------------------

# Categorical columns that need OneHotEncoding
CAT_FEATURES = ["route_id", "time_of_day"]

# Numeric columns safe for regression (no leakage of target occupancy_pct)
# Excluded: load, occupancy_pct, crowd_level, passengers_on, passengers_off,
#           passenger_change (derived from on/off at the same stop),
#           trip_id (grouping ID), stop_id (high-cardinality nominal ID),
#           capacity (constant=80 in this dataset - zero variance)
REG_NUM_FEATURES = ["stop_sequence", "stop_progress", "hour",
                    "day_of_week", "is_weekend"]

# Same exclusions apply for classification target crowd_level
CLF_NUM_FEATURES = REG_NUM_FEATURES   # identical safe set

REG_TARGET = "occupancy_pct"
CLF_TARGET = "crowd_level"

def build_preprocessor(num_features: list, cat_features: list) -> ColumnTransformer:
    """ColumnTransformer fitted on training data only."""
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", num_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             cat_features),
        ],
        remainder="drop",
    )

# ---------------------------------------------------------------------------
# 4. Regression
# ---------------------------------------------------------------------------

def run_regression(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    print("\n" + "=" * 55)
    print("REGRESSION  -  Target: occupancy_pct")
    print("=" * 55)
    print(f"  Input features : {REG_NUM_FEATURES + CAT_FEATURES}")
    print(f"  Excluded (leakage prevention): load, occupancy_pct,")
    print(f"    passengers_on, passengers_off, passenger_change,")
    print(f"    crowd_level, capacity, trip_id, stop_id")

    X_train = train_df[REG_NUM_FEATURES + CAT_FEATURES]
    y_train = train_df[REG_TARGET]
    X_test  = test_df[REG_NUM_FEATURES + CAT_FEATURES]
    y_test  = test_df[REG_TARGET]

    preprocessor = build_preprocessor(REG_NUM_FEATURES, CAT_FEATURES)

    models = {
        "DummyRegressor":          DummyRegressor(strategy="mean"),
        "LinearRegression":        LinearRegression(),
        "DecisionTreeRegressor":   DecisionTreeRegressor(max_depth=6,
                                       random_state=RANDOM_SEED),
        "RandomForestRegressor":   RandomForestRegressor(n_estimators=100,
                                       max_depth=8, random_state=RANDOM_SEED),
        "GradientBoostingRegressor": GradientBoostingRegressor(
                                       n_estimators=100, max_depth=4,
                                       learning_rate=0.1, random_state=RANDOM_SEED),
    }

    results = []
    fitted_pipelines = {}

    for name, estimator in models.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(REG_NUM_FEATURES, CAT_FEATURES)),
            ("model", estimator),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        mae  = mean_absolute_error(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred) ** 0.5
        r2   = r2_score(y_test, y_pred)

        results.append({"Model": name, "MAE": round(mae, 3),
                        "RMSE": round(rmse, 3), "R2": round(r2, 3)})
        fitted_pipelines[name] = pipe
        print(f"  {name:<30}  MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")

    results_df = pd.DataFrame(results)

    # Best model = lowest RMSE (excluding Dummy)
    non_dummy = results_df[results_df["Model"] != "DummyRegressor"]
    best_name = non_dummy.loc[non_dummy["RMSE"].idxmin(), "Model"]
    print(f"\n  Best regression model (lowest RMSE): {best_name}")

    return results_df, fitted_pipelines, best_name

# ---------------------------------------------------------------------------
# 5. Classification
# ---------------------------------------------------------------------------

def run_classification(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    print("\n" + "=" * 55)
    print("CLASSIFICATION  -  Target: crowd_level")
    print("=" * 55)
    print(f"  Crowd thresholds (prototype, not real-world validated):")
    print(f"    Low < {CROWD_LOW_THRESHOLD}%  |  "
          f"Medium {CROWD_LOW_THRESHOLD}-{CROWD_HIGH_THRESHOLD}%  |  "
          f"High >= {CROWD_HIGH_THRESHOLD}%")
    print(f"  Input features : {CLF_NUM_FEATURES + CAT_FEATURES}")
    print(f"  Excluded: load, occupancy_pct (directly encode the label)")

    X_train = train_df[CLF_NUM_FEATURES + CAT_FEATURES]
    y_train = train_df[CLF_TARGET]
    X_test  = test_df[CLF_NUM_FEATURES + CAT_FEATURES]
    y_test  = test_df[CLF_TARGET]

    models = {
        "DummyClassifier":            DummyClassifier(strategy="most_frequent",
                                          random_state=RANDOM_SEED),
        "DecisionTreeClassifier":     DecisionTreeClassifier(max_depth=6,
                                          random_state=RANDOM_SEED),
        "RandomForestClassifier":     RandomForestClassifier(n_estimators=100,
                                          max_depth=8, random_state=RANDOM_SEED),
        "GradientBoostingClassifier": GradientBoostingClassifier(
                                          n_estimators=100, max_depth=4,
                                          learning_rate=0.1,
                                          random_state=RANDOM_SEED),
    }

    results = []
    fitted_pipelines = {}

    for name, estimator in models.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(CLF_NUM_FEATURES, CAT_FEATURES)),
            ("model", estimator),
        ])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average="macro", zero_division=0)
        rec  = recall_score(y_test, y_pred, average="macro", zero_division=0)
        f1   = f1_score(y_test, y_pred, average="macro", zero_division=0)

        results.append({"Model": name, "Accuracy": round(acc, 3),
                        "Macro_Precision": round(prec, 3),
                        "Macro_Recall": round(rec, 3),
                        "Macro_F1": round(f1, 3)})
        fitted_pipelines[name] = pipe
        print(f"  {name:<32}  Acc={acc:.3f}  F1={f1:.3f}")

    results_df = pd.DataFrame(results)

    # Best = highest macro F1 (excluding Dummy)
    non_dummy = results_df[results_df["Model"] != "DummyClassifier"]
    best_name = non_dummy.loc[non_dummy["Macro_F1"].idxmax(), "Model"]
    print(f"\n  Best classification model (highest macro F1): {best_name}")

    return results_df, fitted_pipelines, best_name

# ---------------------------------------------------------------------------
# 6. Feature importance
# ---------------------------------------------------------------------------

def extract_feature_importance(fitted_pipelines: dict,
                                num_features: list,
                                cat_features: list) -> pd.DataFrame:
    """
    Extract feature importances from tree-based models.
    Reconstructs readable feature names from the OneHotEncoder.
    """
    rows = []
    tree_models = ["DecisionTreeRegressor", "RandomForestRegressor",
                   "GradientBoostingRegressor", "DecisionTreeClassifier",
                   "RandomForestClassifier", "GradientBoostingClassifier"]

    for name, pipe in fitted_pipelines.items():
        if name not in tree_models:
            continue
        prep  = pipe.named_steps["prep"]
        model = pipe.named_steps["model"]

        if not hasattr(model, "feature_importances_"):
            continue

        # Reconstruct feature names
        ohe_names = list(
            prep.named_transformers_["cat"]
            .get_feature_names_out(cat_features)
        )
        all_names = num_features + ohe_names
        importances = model.feature_importances_

        for feat, imp in zip(all_names, importances):
            rows.append({"model": name, "feature": feat,
                         "importance": round(float(imp), 5)})

    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# 7. K-Means clustering
# ---------------------------------------------------------------------------

def run_clustering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cluster records by demand-related numeric features.
    Uses only features that do not directly encode the supervised target.
    Scaler fitted on the full clean dataset (unsupervised - no train/test
    split required, but target columns are excluded).
    """
    print("\n" + "=" * 55)
    print("K-MEANS CLUSTERING")
    print("=" * 55)

    cluster_features = ["stop_sequence", "stop_progress", "hour",
                        "day_of_week", "is_weekend", "passenger_change"]
    print(f"  Clustering features: {cluster_features}")
    print(f"  NOTE: occupancy_pct and load excluded to avoid encoding")
    print(f"  the supervised target into the unsupervised analysis.")

    X = df[cluster_features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Choose k=4: enough to reveal time-of-day / weekday patterns
    # without overfitting to 500 rows. Inertia printed for transparency.
    k = 4
    km = KMeans(n_clusters=k, random_state=RANDOM_SEED, n_init=10)
    labels = km.fit_predict(X_scaled)
    df = df.copy()
    df["cluster"] = labels

    print(f"  k={k}  |  Inertia: {km.inertia_:.1f}")

    summary_rows = []
    for c in range(k):
        mask = df["cluster"] == c
        sub  = df[mask]
        row  = {"cluster": c, "size": int(mask.sum())}
        for f in cluster_features:
            row[f"mean_{f}"] = round(sub[f].mean(), 2)
        row["dominant_crowd"] = sub["crowd_level"].value_counts().idxmax()
        summary_rows.append(row)
        print(f"  Cluster {c}: {mask.sum():>3} rows  "
              f"hour_mean={sub['hour'].mean():.1f}  "
              f"dominant_crowd={row['dominant_crowd']}")

    return pd.DataFrame(summary_rows)

# ---------------------------------------------------------------------------
# 8. Isolation Forest anomaly detection
# ---------------------------------------------------------------------------

def run_anomaly_detection(df: pd.DataFrame) -> pd.DataFrame:
    """
    Flag algorithmically anomalous passenger-flow records.
    These are statistical outliers in the feature space - NOT confirmed
    data errors. They should be investigated, not automatically removed.
    """
    print("\n" + "=" * 55)
    print("ISOLATION FOREST - Anomaly Detection")
    print("=" * 55)

    anomaly_features = ["passengers_on", "passengers_off",
                        "load", "passenger_change", "stop_sequence"]
    print(f"  Features used: {anomaly_features}")
    print(f"  contamination=0.05 means ~5% of records flagged as anomalies.")
    print(f"  These are ALGORITHMIC FLAGS, not confirmed errors.")

    X = df[anomaly_features].copy()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(contamination=0.05, random_state=RANDOM_SEED)
    preds = iso.fit_predict(X_scaled)   # -1 = anomaly, 1 = normal
    scores = iso.decision_function(X_scaled)

    df = df.copy()
    df["anomaly_flag"]  = preds
    df["anomaly_score"] = scores.round(4)

    n_anomalies = (preds == -1).sum()
    print(f"  Records flagged as anomalous: {n_anomalies} / {len(df)} "
          f"({100 * n_anomalies / len(df):.1f}%)")

    anomalies = df[df["anomaly_flag"] == -1][
        ["trip_id", "route_id", "stop_id", "timestamp",
         "passengers_on", "passengers_off", "load",
         "passenger_change", "anomaly_score"]
    ].sort_values("anomaly_score")

    return anomalies

# ---------------------------------------------------------------------------
# 9. Plots
# ---------------------------------------------------------------------------

def plot_regression_comparison(results_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    metrics = ["MAE", "RMSE", "R2"]
    colors  = ["#4C72B0", "#DD8452", "#55A868"]

    for ax, metric, color in zip(axes, metrics, colors):
        ax.barh(results_df["Model"], results_df[metric], color=color)
        ax.set_xlabel(metric)
        ax.set_title(f"Regression - {metric}")
        ax.invert_yaxis()
        for i, v in enumerate(results_df[metric]):
            ax.text(v + 0.002 * abs(results_df[metric].max()),
                    i, f"{v:.3f}", va="center", fontsize=8)

    fig.suptitle(
        "Regression Model Comparison  [SYNTHETIC DATA - not real-world performance]",
        fontsize=10, style="italic"
    )
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "regression_model_comparison.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")


def plot_confusion_matrix(best_pipe, X_test: pd.DataFrame,
                          y_test: pd.Series, best_name: str) -> None:
    y_pred  = best_pipe.predict(X_test)
    labels  = sorted(y_test.unique())
    cm      = confusion_matrix(y_test, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp    = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(
        f"Confusion Matrix - {best_name}\n"
        "[SYNTHETIC DATA - not real-world performance]",
        fontsize=9
    )
    plt.tight_layout()
    path = os.path.join(REPORTS_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {path}")

# ---------------------------------------------------------------------------
# 10. Summary report
# ---------------------------------------------------------------------------

def write_summary(reg_results: pd.DataFrame, clf_results: pd.DataFrame,
                  best_reg: str, best_clf: str,
                  n_train: int, n_test: int,
                  n_anomalies: int, n_total: int) -> None:
    path = os.path.join(REPORTS_DIR, "model_evaluation_summary.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write("SmartBus AI - Phase 3 Model Evaluation Summary\n")
        f.write("=" * 55 + "\n\n")
        f.write("IMPORTANT DISCLAIMER\n")
        f.write("-" * 40 + "\n")
        f.write("All metrics below are measured on SYNTHETIC data.\n")
        f.write("They confirm the pipeline runs correctly and that\n")
        f.write("models learn patterns in the synthetic dataset.\n")
        f.write("They do NOT represent real-world predictive validity\n")
        f.write("for any bus network.\n\n")

        f.write("SPLIT STRATEGY\n")
        f.write("-" * 40 + "\n")
        f.write("Trip-grouped chronological holdout (80/20 by trip count)\n")
        f.write(f"Train rows : {n_train}\n")
        f.write(f"Test rows  : {n_test}\n\n")

        f.write("REGRESSION RESULTS (target: occupancy_pct)\n")
        f.write("-" * 40 + "\n")
        f.write(reg_results.to_string(index=False))
        f.write(f"\nBest model (lowest RMSE): {best_reg}\n\n")

        f.write("CLASSIFICATION RESULTS (target: crowd_level)\n")
        f.write("-" * 40 + "\n")
        f.write(f"Crowd thresholds: Low<{CROWD_LOW_THRESHOLD}% | "
                f"Medium {CROWD_LOW_THRESHOLD}-{CROWD_HIGH_THRESHOLD}% | "
                f"High>={CROWD_HIGH_THRESHOLD}%\n")
        f.write("(Prototype thresholds - edit src/config.py to change)\n")
        f.write(clf_results.to_string(index=False))
        f.write(f"\nBest model (highest macro F1): {best_clf}\n\n")

        f.write("ANOMALY DETECTION\n")
        f.write("-" * 40 + "\n")
        f.write(f"Isolation Forest flagged {n_anomalies}/{n_total} records\n")
        f.write("as statistically anomalous (contamination=0.05).\n")
        f.write("These are algorithmic flags, NOT confirmed errors.\n\n")

        f.write("LEAKAGE PREVENTION NOTES\n")
        f.write("-" * 40 + "\n")
        f.write("Regression: load, occupancy_pct, passengers_on,\n")
        f.write("  passengers_off, passenger_change, crowd_level\n")
        f.write("  excluded from input features.\n")
        f.write("Classification: load, occupancy_pct excluded\n")
        f.write("  (they directly encode the crowd_level label).\n")
        f.write("Encoders/scalers fitted on training split only.\n")
    print(f"  Saved: {path}")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("\n" + "=" * 55)
    print("SmartBus AI - Phase 3: Model Training & Evaluation")
    print("=" * 55)
    print("NOTE: All results are from SYNTHETIC data.")

    # 1. Load
    print("\n[1] Loading data")
    features_path = os.path.join(ROOT, FEATURES_CSV)
    df = load_and_filter(features_path)

    # 2. Split
    print("\n[2] Splitting data")
    train_df, test_df = split_by_trip(df, test_frac=0.2)

    # Verify both splits have all crowd levels for classification
    train_levels = set(train_df[CLF_TARGET].unique())
    test_levels  = set(test_df[CLF_TARGET].unique())
    print(f"  Train crowd levels: {sorted(train_levels)}")
    print(f"  Test  crowd levels: {sorted(test_levels)}")
    if not test_levels.issubset(train_levels):
        print("  WARNING: Test set contains crowd levels not seen in training.")

    # 3. Regression
    print("\n[3] Regression")
    reg_results, reg_pipes, best_reg = run_regression(train_df, test_df)

    # 4. Classification
    print("\n[4] Classification")
    clf_results, clf_pipes, best_clf = run_classification(train_df, test_df)

    # 5. Feature importance
    print("\n[5] Feature importance")
    all_pipes = {**reg_pipes, **clf_pipes}
    fi_df = extract_feature_importance(all_pipes, REG_NUM_FEATURES, CAT_FEATURES)
    if not fi_df.empty:
        top = (fi_df.sort_values(["model", "importance"], ascending=[True, False])
                    .groupby("model").head(5))
        print(top.to_string(index=False))

    # 6. Clustering
    print("\n[6] Clustering")
    cluster_summary = run_clustering(df)

    # 7. Anomaly detection
    print("\n[7] Anomaly detection")
    anomaly_df = run_anomaly_detection(df)

    # 8. Save reports
    print("\n[8] Saving reports")
    reg_results.to_csv(
        os.path.join(REPORTS_DIR, "regression_comparison.csv"), index=False)
    print(f"  Saved: {os.path.join(REPORTS_DIR, 'regression_comparison.csv')}")

    clf_results.to_csv(
        os.path.join(REPORTS_DIR, "classification_comparison.csv"), index=False)
    print(f"  Saved: {os.path.join(REPORTS_DIR, 'classification_comparison.csv')}")

    fi_df.to_csv(
        os.path.join(REPORTS_DIR, "feature_importance.csv"), index=False)
    print(f"  Saved: {os.path.join(REPORTS_DIR, 'feature_importance.csv')}")

    cluster_summary.to_csv(
        os.path.join(REPORTS_DIR, "clustering_summary.csv"), index=False)
    print(f"  Saved: {os.path.join(REPORTS_DIR, 'clustering_summary.csv')}")

    anomaly_df.to_csv(
        os.path.join(REPORTS_DIR, "anomaly_summary.csv"), index=False)
    print(f"  Saved: {os.path.join(REPORTS_DIR, 'anomaly_summary.csv')}")

    # 9. Plots
    print("\n[9] Generating plots")
    plot_regression_comparison(reg_results)
    X_test_clf = test_df[CLF_NUM_FEATURES + CAT_FEATURES]
    y_test_clf = test_df[CLF_TARGET]
    plot_confusion_matrix(clf_pipes[best_clf], X_test_clf, y_test_clf, best_clf)

    # 10. Save best models as full pipelines
    print("\n[10] Saving best models")
    reg_model_path = os.path.join(MODELS_DIR, "best_regression_model.joblib")
    clf_model_path = os.path.join(MODELS_DIR, "best_classification_model.joblib")
    joblib.dump(reg_pipes[best_reg], reg_model_path)
    joblib.dump(clf_pipes[best_clf], clf_model_path)
    print(f"  Saved: {reg_model_path}")
    print(f"  Saved: {clf_model_path}")

    # 11. Summary text report
    print("\n[11] Writing summary report")
    write_summary(
        reg_results, clf_results, best_reg, best_clf,
        len(train_df), len(test_df),
        len(anomaly_df), len(df),
    )

    # Final summary
    print("\n" + "=" * 55)
    print("PHASE 3 COMPLETE")
    print("=" * 55)
    print(f"  Best regression model    : {best_reg}")
    print(f"  Best classification model: {best_clf}")
    print(f"\n  Regression results (test set, SYNTHETIC data):")
    print(reg_results.to_string(index=False))
    print(f"\n  Classification results (test set, SYNTHETIC data):")
    print(clf_results.to_string(index=False))
    print(f"\n  Anomalies flagged: {len(anomaly_df)} / {len(df)}")
    print(f"\n  Outputs saved to:")
    print(f"    {REPORTS_DIR}")
    print(f"    {MODELS_DIR}")
    print(f"\n  REMINDER: These metrics reflect synthetic data only.")
    print(f"  Real-world validity has NOT been established.")
    print("=" * 55)


if __name__ == "__main__":
    main()
