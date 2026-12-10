# COVID-19 Tracer

An end-to-end epidemiological tracking, machine learning forecasting, and patient identification system built with **Python, Pandas, NumPy, Scikit-Learn, and Matplotlib**.

## Project Highlights

- **Data Collection & Cleaning (`Pandas`, `NumPy`)**:
  - Collects multi-country COVID-19 time-series tracking data (2024–2025 across 6 countries, 4,386 cleaned daily records) and clinical patient screening records (2,500 cleaned patients).
  - Normalizes mixed date formats and gender strings, deduplicates records, repairs negative reporting anomalies and physiological outliers, imputes missing values, and engineers 7-day/14-day moving averages, weekly growth rates, Case Fatality Rates (CFR), recovery rates, hypoxia flags, and 5-day symptom progression slopes.
- **Machine Learning Prediction & Trend Analysis (`Linear Regression`, `Random Forest`, `LSTM`)**:
  - **Epidemiological Forecasting**: Trains Linear Regression, Random Forest Regressor, and a custom **pure-NumPy LSTM** (with Backpropagation Through Time and Adam optimization) on 14-day sliding windows to predict daily cases and produce 14-day ahead forecasts.
  - **Patient Identification & Precaution Advisory**: Trains Linear Regression, Random Forest Classifier, and LSTM (on 5-day clinical symptom sequences) to identify COVID-19 positive patients, stratify risk tiers (`LOW`, `MODERATE`, `HIGH`, `CRITICAL`), and generate tailored medical precautions.
- **Data Visualizations (`Matplotlib`)**: Generates 4 multi-panel analytical figures presenting global/country curves, CFR vs. vaccination coverage, correlation matrices, ML forecast comparisons, LSTM convergence, and clinical vital separation.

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

## Repository Structure

```text
Covid-19 Tracer/
├── main.py                         # CLI & end-to-end pipeline orchestrator
├── requirements.txt                # Project dependencies
├── data/
│   ├── raw/                        # Raw collected CSV datasets
│   └── processed/                  # Cleaned & feature-engineered CSV datasets
├── outputs/
│   ├── figures/                    # Matplotlib visualizations (.png)
│   ├── models/                     # Trained model artifacts (.joblib / .npz)
│   └── reports/                    # JSON summary & evaluation reports
├── src/
│   ├── config.py                   # Paths, features, and hyperparameters
│   ├── data_collector.py           # Dataset collection & optional OWID live fetch
│   ├── data_cleaner.py           # Pandas/NumPy cleaning & feature engineering
│   ├── eda_analyzer.py             # Statistical & epidemiological analysis
│   ├── precautions.py              # Risk stratification & precaution engine
│   ├── visualizer.py               # Matplotlib visualization suite
│   └── models/
│       ├── lstm_numpy.py           # Pure-NumPy LSTM with BPTT + Adam
│       ├── forecasting.py          # LR, Random Forest, LSTM case forecasters
│       └── patient_classifier.py   # LR, Random Forest, LSTM patient classifiers
└── tests/                          # Pytest suite (data, BPTT gradients, ML, viz)
```

## Quick Start

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the full pipeline**:
   ```bash
   python main.py
   ```
   Optional flags:
   - `python main.py --country "India"` — run forecasting focused on a specific country
   - `python main.py --fetch-online` — attempt to fetch live COVID-19 data from Our World in Data
   - `python main.py --force-regenerate` — regenerate raw datasets from scratch

3. **Screen a patient & get tailored precautions**:
   ```bash
   python main.py --screen-patient --age 58 --temp 38.9 --spo2 91 --cough 1 --fatigue 1 --sob 1 --loss-taste 1
   ```

4. **Run automated tests**:
   ```bash
   python -m pytest -v
   ```
