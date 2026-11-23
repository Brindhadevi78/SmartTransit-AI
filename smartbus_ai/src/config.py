"""
SmartBus AI — Central Configuration
All tunable thresholds live here. Edit this file to change behaviour
across the entire pipeline without touching model or preprocessing code.

NOTE: These are prototype settings chosen for a synthetic dataset with
capacity=80. They are NOT validated against real-world bus operations.
"""

# ---------------------------------------------------------------------------
# Crowd-level thresholds (occupancy %)
# Low  : [0, LOW_THRESHOLD)
# Medium: [LOW_THRESHOLD, HIGH_THRESHOLD)
# High : [HIGH_THRESHOLD, 100]
# ---------------------------------------------------------------------------
CROWD_LOW_THRESHOLD = 40      # below this → Low
CROWD_HIGH_THRESHOLD = 70     # at or above this → High

# ---------------------------------------------------------------------------
# Time-of-day bands (hour, 24-h clock, inclusive lower bound)
# ---------------------------------------------------------------------------
TIME_BANDS = {
    "Morning":   (5, 11),    # 05:00 – 11:59
    "Afternoon": (12, 16),   # 12:00 – 16:59
    "Evening":   (17, 20),   # 17:00 – 20:59
    "Night":     (21, 4),    # 21:00 – 04:59  (wraps midnight)
}

# ---------------------------------------------------------------------------
# File paths (relative to the smartbus_ai/ root)
# ---------------------------------------------------------------------------
RAW_DATA_FILE   = "data/raw/synthetic_bus_sample.csv"
PROCESSED_DIR   = "data/processed"
FEATURES_CSV    = "data/processed/features.csv"
QUALITY_REPORT  = "data/processed/data_quality_report.txt"
FEATURE_COLUMNS = "data/processed/feature_columns.json"
