"""
SmartTransit AI — Retrain Coimbatore Local Models on Realistic Dataset
======================================================================
Trains:
  1. boardings_model.joblib (HistGradientBoostingRegressor)
  2. alightings_model.joblib (RandomForestRegressor)
  3. occupancy_pct_model.joblib (HistGradientBoostingRegressor)
  4. demand_level_model.joblib (RandomForestClassifier with balanced weights)

Saves all 4 models directly into models/phase12/local_v3/ for seamless integration.
"""

import os
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier, RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score, classification_report
import joblib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "processed", "local_v3", "coimbatore_longdistance_v3.csv")
MODELS_DIR = os.path.join(ROOT, "models", "phase12", "local_v3")
os.makedirs(MODELS_DIR, exist_ok=True)

LOCAL_NUM = ["stop_sequence", "hour", "day_of_week", "is_weekend"]
LOCAL_CAT = ["corridor_id", "stop_id", "time_of_day"]
LOCAL_ALL = LOCAL_NUM + LOCAL_CAT
RANDOM_SEED = 42

def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", LOCAL_NUM),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), LOCAL_CAT),
        ],
        remainder="drop",
    )

def train_realistic_models():
    print(f"Loading data from {DATA_PATH}...")
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} records.")

    # Chronological trip-grouped train/test split (80/20)
    trip_first = df.groupby("trip_id")["service_date"].min().reset_index().sort_values("service_date")
    n_trips = len(trip_first)
    n_test = max(1, int(round(n_trips * 0.20)))
    n_train = n_trips - n_test
    train_trips = set(trip_first.iloc[:n_train]["trip_id"])
    test_trips = set(trip_first.iloc[n_train:]["trip_id"])

    train_df = df[df["trip_id"].isin(train_trips)].copy()
    test_df = df[df["trip_id"].isin(test_trips)].copy()
    print(f"Train split: {len(train_df):,} rows | Test split: {len(test_df):,} rows")

    X_train = train_df[LOCAL_ALL]
    X_test = test_df[LOCAL_ALL]

    # 1. Occupancy % Regressor
    print("\n1. Training Occupancy % Model (HistGBR)...")
    y_train_occ = train_df["occupancy_pct"]
    y_test_occ = test_df["occupancy_pct"]
    pipe_occ = Pipeline([
        ("prep", build_preprocessor()),
        ("model", HistGradientBoostingRegressor(max_iter=250, max_depth=8, learning_rate=0.06, random_state=RANDOM_SEED))
    ])
    pipe_occ.fit(X_train, y_train_occ)
    occ_preds = pipe_occ.predict(X_test)
    print(f"   Occupancy MAE: {mean_absolute_error(y_test_occ, occ_preds):.2f}% | R2: {r2_score(y_test_occ, occ_preds):.3f}")
    joblib.dump(pipe_occ, os.path.join(MODELS_DIR, "occupancy_pct_model.joblib"))

    # 2. Demand Level Classifier
    print("\n2. Training Demand Level Model (RandomForestClf)...")
    y_train_clf = train_df["demand_level"]
    y_test_clf = test_df["demand_level"]
    pipe_clf = Pipeline([
        ("prep", build_preprocessor()),
        ("model", RandomForestClassifier(n_estimators=150, max_depth=14, class_weight="balanced", random_state=RANDOM_SEED, n_jobs=-1))
    ])
    pipe_clf.fit(X_train, y_train_clf)
    clf_preds = pipe_clf.predict(X_test)
    print(f"   Classification Accuracy: {accuracy_score(y_test_clf, clf_preds):.3f}")
    print(classification_report(y_test_clf, clf_preds))
    joblib.dump(pipe_clf, os.path.join(MODELS_DIR, "demand_level_model.joblib"))

    # 3. Boardings Regressor
    print("\n3. Training Boardings Model (HistGBR)...")
    y_train_brd = train_df["boardings"]
    y_test_brd = test_df["boardings"]
    pipe_brd = Pipeline([
        ("prep", build_preprocessor()),
        ("model", HistGradientBoostingRegressor(max_iter=250, max_depth=8, learning_rate=0.06, random_state=RANDOM_SEED))
    ])
    pipe_brd.fit(X_train, y_train_brd)
    brd_preds = pipe_brd.predict(X_test)
    print(f"   Boardings MAE: {mean_absolute_error(y_test_brd, brd_preds):.2f} pax | R2: {r2_score(y_test_brd, brd_preds):.3f}")
    joblib.dump(pipe_brd, os.path.join(MODELS_DIR, "boardings_model.joblib"))

    # 4. Alightings Regressor
    print("\n4. Training Alightings Model (RandomForestRegressor)...")
    y_train_alg = train_df["alightings"]
    y_test_alg = test_df["alightings"]
    pipe_alg = Pipeline([
        ("prep", build_preprocessor()),
        ("model", RandomForestRegressor(n_estimators=120, max_depth=12, random_state=RANDOM_SEED, n_jobs=-1))
    ])
    pipe_alg.fit(X_train, y_train_alg)
    alg_preds = pipe_alg.predict(X_test)
    print(f"   Alightings MAE: {mean_absolute_error(y_test_alg, alg_preds):.2f} pax | R2: {r2_score(y_test_alg, alg_preds):.3f}")
    joblib.dump(pipe_alg, os.path.join(MODELS_DIR, "alightings_model.joblib"))

    print("\nAll 4 models successfully trained and saved into models/phase12/local_v3/!")

if __name__ == "__main__":
    t0 = time.time()
    train_realistic_models()
    print(f"Total training time: {time.time() - t0:.1f} seconds")
