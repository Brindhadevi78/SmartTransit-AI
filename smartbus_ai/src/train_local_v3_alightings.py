"""
Train and evaluate Random Forest Regressor for alightings on Coimbatore local_v3 dataset.
Outputs:
  - models/phase12/local_v3/alightings_model.joblib
  - reports/phase12/eval_local_v3_alightings.csv
  - reports/phase12/local_v3_alightings_reg.png
"""
import os
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "processed", "local_v3", "coimbatore_longdistance_v3.csv")
MODELS_DIR = os.path.join(ROOT, "models", "phase12", "local_v3")
REPORTS_DIR = os.path.join(ROOT, "reports", "phase12")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

LOCAL_NUM = ["stop_sequence", "hour", "day_of_week", "is_weekend"]
LOCAL_CAT = ["corridor_id", "stop_id", "time_of_day"]
LOCAL_ALL = LOCAL_NUM + LOCAL_CAT

def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", LOCAL_NUM),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), LOCAL_CAT),
        ],
        remainder="drop",
    )

def trip_grouped_split(df, test_frac=0.20):
    trip_first = df.groupby("trip_id")["service_date"].min().reset_index().sort_values("service_date")
    n_trips = len(trip_first)
    n_test = max(1, int(round(n_trips * test_frac)))
    n_train = n_trips - n_test
    train_trips = set(trip_first.iloc[:n_train]["trip_id"])
    test_trips = set(trip_first.iloc[n_train:]["trip_id"])
    train = df[df["trip_id"].isin(train_trips)].copy()
    test = df[df["trip_id"].isin(test_trips)].copy()
    cutoff = str(trip_first.iloc[n_train]["service_date"])
    return train, test, cutoff

def main():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    train, test, cutoff = trip_grouped_split(df)
    print(f"Train: {len(train):,} rows | Test: {len(test):,} rows | Cutoff: {cutoff}")

    X_tr = train[LOCAL_ALL]
    y_tr = train["alightings"]
    X_te = test[LOCAL_ALL]
    y_te = test["alightings"]

    models = {
        "DummyRegressor_mean": DummyRegressor(strategy="mean"),
        "HistGBR": HistGradientBoostingRegressor(max_iter=200, max_depth=6, learning_rate=0.05, random_state=42),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=-1),
    }

    results = []
    trained_pipes = {}
    for name, est in models.items():
        print(f"Training {name}...")
        t0 = time.time()
        pipe = Pipeline([("prep", build_preprocessor()), ("model", est)])
        pipe.fit(X_tr, y_tr)
        preds = pipe.predict(X_te)
        mae = float(mean_absolute_error(y_te, preds))
        rmse = float(mean_squared_error(y_te, preds) ** 0.5)
        r2 = float(r2_score(y_te, preds))
        elapsed = time.time() - t0
        print(f"  {name}: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f} ({elapsed:.1f}s)")
        results.append({
            "Model": name,
            "MAE": round(mae, 4),
            "RMSE": round(rmse, 4),
            "R2": round(r2, 4),
            "n_test": len(y_te),
            "cutoff": cutoff,
        })
        trained_pipes[name] = pipe

    res_df = pd.DataFrame(results)
    csv_path = os.path.join(REPORTS_DIR, "eval_local_v3_alightings.csv")
    res_df.to_csv(csv_path, index=False)
    print(f"Saved evaluation metrics to {csv_path}")

    # Plot metrics
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric, color in zip(axes, ["MAE", "RMSE", "R2"], ["#4C72B0", "#DD8452", "#55A868"]):
        ax.barh(res_df["Model"], res_df[metric], color=color)
        ax.set_xlabel(metric)
        ax.set_title(metric)
        ax.invert_yaxis()
        for i, v in enumerate(res_df[metric]):
            ax.text(v * 1.01 + 1e-6, i, f"{v:.3f}", va="center", fontsize=7)
    fig.suptitle("Phase 12 -- local_v3 alightings [SYNTHETIC]", fontsize=8, style="italic")
    plt.tight_layout()
    plot_path = os.path.join(REPORTS_DIR, "local_v3_alightings_reg.png")
    plt.savefig(plot_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"Saved plot to {plot_path}")

    # Save RandomForest as the primary alightings model as specified in ML Techniques
    rf_pipe = trained_pipes["RandomForest"]
    out_model_path = os.path.join(MODELS_DIR, "alightings_model.joblib")
    joblib.dump(rf_pipe, out_model_path)
    print(f"Saved primary alightings model to {out_model_path}")

if __name__ == "__main__":
    main()
