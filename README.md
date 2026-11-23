# SMARTTRANSIT AI - An AI-Driven Bus Crowding Prediction System

## Overview
**SmartTransit AI** is an intelligent public transit demand forecasting and crowd prediction platform. The system leverages machine learning pipelines to predict passenger boardings, alightings, occupancy rates, and crowd categories across urban and suburban bus corridors in Coimbatore.

### Core Prediction Models:
1. **Passenger Boardings**: Continuous count via Histogram-Based Gradient Boosting Regressor (`HistGradientBoostingRegressor`)
2. **Passenger Alightings**: Continuous count via Random Forest Regressor (`RandomForestRegressor`)
3. **Bus Occupancy Percentage**: Seat utilization rate (0% - 100%) via Histogram-Based Gradient Boosting Regressor (`HistGradientBoostingRegressor`)
4. **Crowd Demand Categories**: Multi-class categorization (**Low**, **Medium**, **High**) via balanced Random Forest Classifier (`RandomForestClassifier`)

---

## Key Highlights & Innovations
- **Realistic Urban Demand Dynamics**: Modeled on real-world Coimbatore commuter travel patterns including morning rush hours (07:30–09:30), evening peak return rush (16:30–19:30), weekend leisure trips, and festival surge modeling (Pongal, Diwali).
- **Universal Bus Allocation**: 100% route coverage across all network stops ($26 \times 25 = 650$ OD pairs), featuring bidirectional corridors (`LD-1` to `LD-5` and `LD-1R` to `LD-5R`) and automatic connecting service resolution via major transit interchange hubs (Gandhipuram Bus Stand, Ukkadam Bus Stand, and Coimbatore Railway Station).
- **Dataset Management Architecture**: Clean, non-technical dynamic dataset switcher supporting the calibrated Coimbatore Prototype, default template baselines, and custom CSV uploads with real-time validation.
- **Interactive Geospatial Visualization**: 3D interactive GIS crowd mapping powered by PyDeck and Plotly.

---

## Quick Start

### 1. Requirements
Ensure Python 3.10+ is installed. Install all dependencies:
```bash
cd smartbus_ai
pip install -r requirements.txt
```

### 2. Launch the Application
Run via the provided Windows launcher:
```cmd
run_app.bat
```
Or directly using Streamlit:
```bash
cd smartbus_ai
streamlit run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your web browser.

---

## Repository Structure

```
├── README.md                      # Project overview and quick start guide
├── run_app.bat                    # One-click Windows startup script
├── .gitignore                     # Git ignore rules for Python, models, and cache
├── reference images/              # Interface screenshots and design references
└── smartbus_ai/                   # Core application directory
    ├── app.py                     # Streamlit web application dashboard
    ├── requirements.txt           # Python library dependencies
    ├── README.md                  # Comprehensive technical documentation
    ├── assets/                    # Static branding, logo, and clean hero graphics
    ├── src/                       # Production algorithms, routing engine, and ML pipelines
    │   ├── routing_helpers.py     # Universal bus allocation & hub transfer resolution
    │   ├── dataset_manager.py     # Multi-dataset loader, validation, and config manager
    │   ├── dashboard_helpers.py   # UI metrics, card renderers, and custom CSS
    │   ├── map_helpers.py         # PyDeck 3D geospatial map builder
    │   ├── train_realistic_coimbatore_models.py # Calibrated model training pipeline
    │   └── generate_coimbatore_realistic.py    # Realistic transit dataset generator
    ├── data/                      # Processed datasets, template, and upload store
    │   ├── processed/local_v3/    # Calibrated Coimbatore dataset (130,560 rows)
    │   ├── template/              # Baseline template dataset
    │   └── active_dataset_config.json # Runtime active dataset configuration
    └── models/                    # Serialized Scikit-Learn pipelines (.joblib)
        └── phase12/local_v3/      # Production trained models
```

See [smartbus_ai/README.md](file:///c:/Users/brindha/OneDrive/Desktop/machine%20learning%20project/smartbus_ai/README.md) for full architecture and evaluation reports.
