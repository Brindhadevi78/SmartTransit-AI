"""
SmartBus AI -- Phase 12 label correction
=========================================
Fixes the hardcoded classifier label in:
  reports/phase12/eval_local_v3_demand_clf.csv

The label "Phase12-C (RandomForestClf)" is replaced with "RandomForestClf"
to match the label used in the training report (local_v3_demand_clf.csv)
and the actual model class stored in the saved pipeline.

Only the Model column value in the non-baseline row is changed.
All metric values (Accuracy, Macro_F1, Weighted_F1, n_test, cutoff,
threshold) are preserved exactly.

No models are retrained. No other files are modified.

Run from smartbus_ai/:
    python src/fix_phase12_clf_label.py
"""

import os
import sys
import joblib
import pandas as pd

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH   = os.path.join(ROOT, "reports", "phase12", "eval_local_v3_demand_clf.csv")
MODEL_PATH = os.path.join(ROOT, "models", "phase12", "local_v3", "demand_level_model.joblib")

OLD_LABEL = "Phase12-C (RandomForestClf)"
BASELINE  = "DummyClassifier_freq"

# --- 1. Verify the CSV exists ---
if not os.path.exists(CSV_PATH):
    print(f"FATAL: CSV not found: {CSV_PATH}")
    sys.exit(1)

# --- 2. Derive the correct label from the saved model ---
if not os.path.exists(MODEL_PATH):
    print(f"FATAL: Model not found: {MODEL_PATH}")
    sys.exit(1)

pipeline   = joblib.load(MODEL_PATH)
model_cls  = type(pipeline.named_steps["model"]).__name__   # e.g. RandomForestClassifier
# Shorten to match the training-report convention: drop "Classifier" suffix
correct_label = model_cls.replace("Classifier", "Clf")     # -> RandomForestClf

print(f"Saved model class : {model_cls}")
print(f"Correct label     : {correct_label}")

# --- 3. Load and inspect the CSV ---
df = pd.read_csv(CSV_PATH)
print(f"\nCurrent CSV ({os.path.relpath(CSV_PATH, ROOT)}):")
print(df.to_string(index=False))

# --- 4. Confirm the old label is present ---
if OLD_LABEL not in df["Model"].values:
    print(f"\nNothing to fix: '{OLD_LABEL}' not found in Model column.")
    sys.exit(0)

# --- 5. Snapshot metrics before change for verification ---
before = df.loc[df["Model"] == OLD_LABEL, ["Accuracy","Macro_F1","Weighted_F1","n_test"]].iloc[0].to_dict()

# --- 6. Apply the label fix ---
df["Model"] = df["Model"].replace(OLD_LABEL, correct_label)

# --- 7. Verify metrics are unchanged ---
after = df.loc[df["Model"] == correct_label, ["Accuracy","Macro_F1","Weighted_F1","n_test"]].iloc[0].to_dict()
assert before == after, f"Metric mismatch after rename: {before} vs {after}"

# --- 8. Write back ---
df.to_csv(CSV_PATH, index=False)

print(f"\nFixed CSV:")
print(df.to_string(index=False))
print(f"\nLabel changed : '{OLD_LABEL}'  ->  '{correct_label}'")
print(f"Metrics       : unchanged  {before}")
print(f"File written  : {os.path.relpath(CSV_PATH, ROOT)}")
print("No other files modified.")
