# SMARTTRANSIT AI - An AI-Driven Bus Crowding Prediction System

## 1. Project Description
**SmartTransit AI** is a machine learning-based public transit crowd forecasting and bus allocation platform. The system leverages historical and simulated transit telemetry, spatial corridor layouts, stop sequences, and temporal indicators to predict boarding counts, alighting counts, and overall seat occupancy before passengers board.

It features an interactive, modern web dashboard where users can plan trips across Coimbatore, check real-time crowd forecasts, view 3D crowd maps, explore corridor analytics, and manage transit datasets.

---

## 2. Machine Learning Architecture

The system deploys 4 specialized machine learning models wrapped in Scikit-Learn pipelines (`sklearn.pipeline.Pipeline`):

| Model Target | Task | Machine Learning Estimator | Features Used | Performance |
| :--- | :--- | :--- | :--- | :--- |
| **Occupancy Percentage** (`occupancy_pct`) | Regression (0% - 100%) | `HistGradientBoostingRegressor` | `stop_sequence, hour, day_of_week, is_weekend, corridor_id, stop_id, time_of_day` | $R^2 \approx 0.739$, MAE $\approx 5.8\%$ |
| **Crowd Demand Level** (`demand_level`) | Multi-Class Classification (Low, Medium, High) | `RandomForestClassifier` (balanced weights) | `stop_sequence, hour, day_of_week, is_weekend, corridor_id, stop_id, time_of_day` | Accuracy $\approx 71.0\%$, Macro F1 $\approx 0.70$ |
| **Passenger Boardings** (`boardings`) | Regression (Pax count) | `HistGradientBoostingRegressor` | `stop_sequence, hour, day_of_week, is_weekend, corridor_id, stop_id, time_of_day` | $R^2 \approx 0.607$, MAE $\approx 1.8$ pax |
| **Passenger Alightings** (`alightings`) | Regression (Pax count) | `RandomForestRegressor` | `stop_sequence, hour, day_of_week, is_weekend, corridor_id, stop_id, time_of_day` | $R^2 \approx 0.860$, MAE $\approx 1.2$ pax |

### Crowd Level Categorization:
- **Low (Green)**: Occupancy $< 40\%$ (plenty of seats expected)
- **Medium (Amber)**: Occupancy $40\% - 70\%$ (some seats available)
- **High (Red)**: Occupancy $> 70\%$ (standing room only / heavy peak rush)

---

## 3. Key Modules & Capabilities

1. **Plan Your Journey**: Find the best bus service between any two stops in Coimbatore. Features 100% network connectivity via direct bidirectional corridors (`LD-1` to `LD-5`, `LD-1R` to `LD-5R`) or connecting services via central transit hubs (Gandhipuram, Ukkadam, Railway Station).
2. **Check Bus Crowding**: Detailed stop-by-stop crowd level breakdown with estimated onboard passengers vs. capacity.
3. **Live 3D Crowd Map**: Interactive geospatial map with color-coded stop nodes and route paths rendered via PyDeck.
4. **Route Insights**: In-depth analytics comparing peak-hour surges, weekday vs. weekend patterns, and stop-level passenger exchange.
5. **Dataset Management**: Minimal, juror-friendly dataset switcher with drag-and-drop CSV upload, validation, and real-time model compatibility.
6. **Technical Details**: Complete transparency into feature importance, model architectures, and evaluation matrices.

---

## 4. Project Directory Structure

```
smartbus_ai/
├── app.py                     # Streamlit multi-page web application
├── requirements.txt           # Python dependency requirements
├── README.md                  # Detailed documentation
├── assets/                    # Graphic assets and icons
│   ├── bus_side.png
│   ├── hero_clean_bg.jpg
│   └── hero_illustration.png
├── data/
│   ├── active_dataset_config.json   # JSON runtime configuration
│   ├── template/                    # Baseline template CSV
│   ├── uploads/                     # User-uploaded dataset store (.gitkeep)
│   └── processed/
│       ├── local_v3/                # Calibrated Coimbatore dataset (130,560 rows)
│       └── real/                    # 40k benchmark sample
├── models/
│   ├── phase12/local_v3/            # Calibrated Coimbatore models (.joblib)
│   └── template/                    # Baseline template models
├── reports/                         # Evaluation charts, confusion matrices, and summaries
└── src/
    ├── routing_helpers.py           # Universal bus allocation & transfer resolution
    ├── dataset_manager.py           # Dataset switching & validation logic
    ├── dashboard_helpers.py         # Card UI markup and visual components
    ├── map_helpers.py               # 3D PyDeck map builder
    ├── train_realistic_coimbatore_models.py # Model training script
    └── generate_coimbatore_realistic.py    # Realistic dataset generator
```

---

## 5. Installation & Execution

### Install Dependencies:
```bash
pip install -r requirements.txt
```

### Run the Dashboard:
```bash
streamlit run app.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.
