# COVID-19 Tracer

An end-to-end epidemiological tracking, machine learning prediction, patient screening, and live global surveillance web platform built with **Python, FastAPI, Pandas, NumPy, Scikit-Learn, and Matplotlib**.

## Project Highlights

- **Real Downloaded Datasets + Data Cleaning (`Pandas`, `NumPy`)**:
  - Downloads and cleans **Our World in Data** global country snapshots ([owid_world_latest_raw.csv](data/raw/owid_world_latest_raw.csv) — 234 sovereign countries cleaned into `world_map_baseline.csv`), a public 5,434-row COVID-19 symptom dataset ([public_covid_symptoms_raw.csv](data/raw/public_covid_symptoms_raw.csv)), plus 2024–2025 multi-country time-series (4,386 cleaned daily rows) and 2,500 clinical patient screening records.
  - Normalizes mixed date formats and gender labels, deduplicates rows, repairs negative reporting glitches and vital outliers, imputes missing values, and engineers rolling averages, growth rates, Case Fatality Rates (CFR), recovery rates, hypoxia flags, and 5-day symptom progression slopes.
- **Machine Learning Prediction & Trend Analysis (`Linear Regression`, `Random Forest`, `LSTM`)**:
  - **Epidemiological Forecasting**: Trains Linear Regression, Random Forest Regressor, and a custom **pure-NumPy LSTM** (BPTT + Adam) on 14-day sliding windows to predict daily cases and produce 14-day ahead forecasts.
  - **Patient Identification & Precaution Advisory**: Trains Linear Regression, Random Forest Classifier, and LSTM (on 5-day symptom trajectories) to identify COVID-19 positive patients, assign clinical risk tiers (`LOW`, `MODERATE`, `HIGH`, `CRITICAL`), and prescribe tailored medical precautions.
- **Full-Stack Web Platform (`FastAPI` + `WebSockets`)**:
  - **Patient Sign Up & Login (`/`)**: Public registration creates `patient` accounts only (server-side RBAC enforced).
  - **Patient Intake & Precautions (`/patient`)**: Patients describe their chief health problem, select symptoms, enter vitals (`Temp`, `SpO2`, `Heart Rate`), receive instant LR / RF / LSTM predictions and tailored precautions, and automatically escalate `HIGH` / `CRITICAL` cases to the Admin team.
  - **Restricted Admin Command Center (`/admin`)**: Separate role-protected login (public admin signup is disabled; new admins require a secret `COVID_TRACER_ADMIN_INVITE_CODE` env var). Features a **Live Interactive World Map** highlighting most severe regions in **pulsing Red light** and medium severity in **pulsing Yellow light**, powered by real-time WebSocket updates and OWID global country data.
- **Data Visualizations (`Matplotlib`)**: Generates 4 multi-panel analytical charts in `outputs/figures/`.

## Observed Benchmark Results

### 1. Time-Series Forecasting (`Global` Daily Cases, Held-Out 20% Test Split)

| Model | MAE | RMSE | MAPE (%) | R² |
| --- | ---: | ---: | ---: | ---: |
| Linear Regression | 489.97 | 608.81 | 3.91% | 0.9785 |
| LSTM (NumPy BPTT) | 643.36 | 759.20 | 5.34% | 0.9666 |
| Random Forest | 1124.70 | 1373.31 | 10.58% | 0.8908 |

### 2. Patient Identification (`covid_positive`, Stratified 20% Test Split)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Linear Regression | 99.40% | 99.40% | 98.80% | 99.10% | 0.9990 |
| Random Forest | 99.00% | 97.65% | 99.40% | 98.52% | 0.9995 |
| LSTM (5-Day Sequence) | 88.60% | 86.18% | 78.44% | 82.13% | 0.9671 |
| Ensemble | 98.80% | 99.39% | 97.01% | 98.18% | 0.9995 |

## Visual Results

| Overview & Trends | Country Benchmarks & Correlations |
| :---: | :---: |
| ![Global Trends](outputs/figures/01_covid_trends_overview.png) | ![Country Benchmarks](outputs/figures/02_country_comparison_and_correlations.png) |

| ML Forecasting Comparison | Patient Identification & Clinical Vitals |
| :---: | :---: |
| ![ML Forecasting](outputs/figures/03_ml_forecasting_comparison.png) | ![Patient Identification](outputs/figures/04_patient_identification_and_precautions.png) |

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the ML pipeline & data processing**:
   ```bash
   python main.py
   ```

3. **Launch the interactive Web Portal** (Login, Patient Sign Up & Questionnaire, Admin Live World Map):
   ```bash
   python main.py --web
   ```
   Then open **http://127.0.0.1:8000** in your browser:
   - **Patient Demo Account**: `demo.patient@covidtracer.local` / `Patient@2025!` (or sign up a new patient account)
   - **Restricted Admin Account**: Configured via `COVID_TRACER_ADMIN_EMAIL` and `COVID_TRACER_ADMIN_PASSWORD` environment variables (local default for first-run setup: `admin@covidtracer.local` / `Admin@Tracer2025!`; set custom env vars before deployment).

4. **CLI Patient Screening**:
   ```bash
   python main.py --screen-patient --age 58 --temp 38.9 --spo2 91 --cough 1 --fatigue 1 --sob 1 --loss-taste 1
   ```

5. **Run automated tests**:
   ```bash
   python -m pytest -v
   ```
