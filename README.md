# COVID-19 Tracer — ML Surveillance, Forecasting & Patient Triage Platform

An end-to-end epidemiological tracking, machine learning prediction, patient precaution advisory, and live global surveillance platform built with **Python, Pandas, NumPy, Scikit-Learn, Matplotlib, and FastAPI**.

1. **Time-Series Forecasting (`Linear Regression`, `Random Forest`, `LSTM`)**: Predicts daily COVID-19 case trajectories and generates 14-day ahead forecasts across tracked regions.
2. **Patient Identification & Precaution Advisory (`Linear Regression`, `Random Forest`, `LSTM`)**: Screens clinical symptoms, vitals, and 5-day symptom trajectories to identify COVID-19 positive patients, classify risk (`LOW`, `MODERATE`, `HIGH`, `CRITICAL`), prescribe precautions, and escalate severe cases live to a restricted Admin World Map.

---

## 1. Problem Statement

Public health teams and clinics need both **macro-level outbreak trend forecasting** and **patient-level triage screening** connected in real time. Unifying Pandas/NumPy data cleaning, classical & sequential ML models (`Linear Regression`, `Random Forest`, `LSTM`), Matplotlib reporting, and a role-protected FastAPI + WebSocket web portal bridges patient intake directly to live regional surveillance.

---

## 2. Dataset & Preprocessing

- **Our World in Data Snapshot (`data/raw/owid_world_latest_raw.csv`):** `247` raw global rows cleaned into `234` sovereign countries (`data/processed/world_map_baseline.csv`), computing Case Fatality Rates and baseline severity tiers for the Admin World Map.
- **Public COVID-19 Symptom Cohort (`data/raw/public_covid_symptoms_raw.csv`):** `5,434` real symptom records normalized (whitespace stripping, `Yes/No` binary encoding, deduplication into `466` unique clinical patterns in `data/processed/public_covid_symptoms_cleaned.csv`).
- **Multi-Country Epidemiological Time-Series (`data/raw/covid_timeseries_raw.csv`):** `4,451` raw daily records across `6` countries (`2024–2025`) cleaned to `4,386` records (`65` duplicates removed, `35` negative reporting anomalies repaired, `362` missing entries interpolated, rolling 7-day/14-day averages & lag features engineered).
- **Clinical Patient Screening Cohort (`data/raw/covid_patients_raw.csv`):** `2,525` raw records cleaned to `2,500` patients (`25` duplicates removed, `12` temperature/SpO2 outliers fixed, `186` missing vitals imputed, hypoxia flags and 5-day symptom trend slopes engineered).

---

## 3. Model Architecture & Live System Flow

- **Pure-NumPy LSTM (`src/models/lstm_numpy.py`):** Implemented from scratch with forget/input/candidate/output gates, Backpropagation Through Time (BPTT), gradient norm clipping, and Adam optimization for both regression and binary classification.

```mermaid
flowchart LR
    D["Raw Datasets\n(OWID + Symptom Cohort + Time-Series)"] --> C["Pandas & NumPy Cleaner\n(Imputation, Outlier Fix, Features)"]
    C --> F["Forecasting Models\n(Linear Regression, Random Forest, LSTM)"]
    C --> P["Patient Identification Models\n(LR, Random Forest, 5-Day LSTM)"]
    P --> R["Precaution Engine & Risk Tier\n(LOW / MODERATE / HIGH / CRITICAL)"]
    R -->|Severe Alert + Live Signup| W["FastAPI + WebSocket Hub\n(Restricted Admin Live World Map)"]
```

---

## 4. Results

### Time-Series Forecasting (`Global` Daily Cases, Held-Out 20% Chronological Split)

| Model | MAE | RMSE | MAPE (%) | R² |
| :--- | ---: | ---: | ---: | ---: |
| **Linear Regression** | **489.97** | **608.81** | **3.91%** | **0.9785** |
| **LSTM (NumPy BPTT)** | 643.36 | 759.20 | 5.34% | 0.9666 |
| **Random Forest** | 1124.70 | 1373.31 | 10.58% | 0.8908 |

### Patient Identification (`covid_positive`, Stratified 20% Test Split)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Linear Regression** | **99.40%** | **99.40%** | 98.80% | **99.10%** | 0.9990 |
| **Random Forest** | 99.00% | 97.65% | **99.40%** | 98.52% | **0.9995** |
| **LSTM (5-Day Sequence)** | 88.60% | 86.18% | 78.44% | 82.13% | 0.9671 |
| **Ensemble** | 98.80% | 99.39% | 97.01% | 98.18% | **0.9995** |

- Full per-dataset cleaning audit, top clinical predictors, and sample screening outputs are documented in [results/results.md](results/results.md).

| Overview & Trends | Country Benchmarks & Correlations |
| :---: | :---: |
| ![Global Trends Overview](results/01_covid_trends_overview.png) | ![Country Benchmarks](results/02_country_comparison_and_correlations.png) |

| ML Forecasting Comparison | Patient Identification & Clinical Vitals |
| :---: | :---: |
| ![ML Forecasting Comparison](results/03_ml_forecasting_comparison.png) | ![Patient Identification](results/04_patient_identification_and_precautions.png) |

---

## 5. How to Train, Evaluate, and Run the Web App

See [RUNNING.md](RUNNING.md) for full setup instructions. Quick commands:

```powershell
# 1. Prepare & clean datasets
python scripts\prepare_data.py

# 2. Train forecasting & patient identification models
python scripts\train.py

# 3. Evaluate & generate Matplotlib charts + results/results.md
python scripts\evaluate.py

# 4. Launch the live web portal (one command -> http://127.0.0.1:8000)
python -m app.main
```

### Live Web Portal Features
- **Patient Sign Up & Login (`/`):** Public sign-up strictly enforces `role="patient"` server-side. Patients enter their chief health problem, symptoms, and vitals (`/patient`) to get instant LR/RF/LSTM predictions and medical precautions.
- **Restricted Admin Command Center (`/admin`):** Role-protected login (public admin signup is disabled; additional admins require `COVID_TRACER_ADMIN_INVITE_CODE`). Features a **keyless Leaflet Live World Map** (Street, OpenStreetMap, Satellite, Dark layers) with pulsing **Red** (severe) and **Yellow** (medium) beacons, click-to-zoom country patient inspector, live WebSocket alerts, and live registered-patient directory.

---

## 6. Project Structure

```text
├── app/
│   ├── main.py                # FastAPI + WebSocket server (`python -m app.main`)
│   ├── auth.py                # PBKDF2 password hashing, HMAC session cookies & RBAC
│   ├── database.py            # MongoDB persistence (pymongo) for users, screenings & triage
│   ├── countries.py           # Country ISO-3 & centroid resolver from world.geojson
│   └── static/                # Login/Signup, Patient Portal, Admin Live Map & Leaflet assets
├── data/
│   ├── raw/                   # Raw OWID snapshot, public symptom CSV, time-series & patient CSVs
│   └── processed/             # Cleaned & feature-engineered CSV datasets
├── models/                    # Trained Linear Regression, Random Forest & LSTM checkpoints
├── results/                   # Matplotlib charts, JSON summaries & results.md
├── scripts/
│   ├── prepare_data.py        # Phase 1: collect, clean & run EDA
│   ├── train.py               # Phase 2: train LR, Random Forest & LSTM models
│   └── evaluate.py            # Phase 3: evaluate, generate figures & results.md
├── src/
│   ├── config.py              # Paths, features & hyperparameters
│   ├── data_collector.py      # Dataset collection & OWID/GitHub downloads
│   ├── data_cleaner.py        # Pandas/NumPy cleaning & feature engineering
│   ├── eda_analyzer.py        # Statistical & epidemiological EDA
│   ├── precautions.py         # Clinical risk tiering & precaution engine
│   ├── visualizer.py          # Matplotlib 4-panel chart suite
│   └── models/                # lstm_numpy.py, forecasting.py, patient_classifier.py
├── tests/                     # Pytest suite (data, BPTT gradients, ML, viz, web RBAC & map)
├── main.py                    # Unified CLI wrapper (`--web`, `--screen-patient`, pipeline)
├── README.md
├── RUNNING.md
└── requirements.txt
```

---

## 7. Limitations & Future Work

- **Clinical Validation:** Patient screening models combine synthetic vital-sign trajectories with real public symptom patterns; clinical deployment requires prospective validation on hospital EHR cohorts and regulatory clearance.
- **Live Map Tile Connectivity:** Street/Satellite basemaps stream from keyless Esri and OpenStreetMap tile servers; in fully air-gapped environments, the GeoJSON country polygons and severity overlays continue operating offline.
- **Future Work:** Add multi-step Seq2Seq uncertainty intervals, hospital bed capacity overlays, and automated clinician SMS/email dispatch hooks for `CRITICAL` alerts.
