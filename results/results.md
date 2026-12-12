# Evaluation Results — COVID-19 Tracer

> **Scope:** Epidemiological tracking (2024–2025 multi-country time-series), real downloaded Our World in Data (234 countries) & public symptom datasets (5,434 records), and clinical patient screening across Linear Regression, Random Forest, and pure-NumPy LSTM.

## 1. Data Cleaning Summary (`Pandas` & `NumPy`)

| Dataset | Initial Rows | Final Cleaned Rows | Duplicates Removed | Anomalies / Outliers Fixed | Missing Values Imputed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Time-Series Tracking | 4451 | 4386 | 65 | 35 negative spikes | 362 |
| Patient Clinical Records | 2525 | 2500 | 25 | 12 vital outliers | 186 |
| OWID Global Snapshot | 247 | 234 sovereign countries | — | Aggregate `OWID_*` filtered | Numeric gaps filled |
| Public Symptom Cohort | 5434 | 466 unique patterns | 4968 | Column whitespace & Yes/No encoded | 0 remaining |

![Global Trends Overview](01_covid_trends_overview.png)

![Country Benchmarks and Correlations](02_country_comparison_and_correlations.png)

## 2. Time-Series Forecasting Comparison (Held-Out 20% Chronological Split)

| Model | MAE | RMSE | MAPE (%) | R² |
| :--- | ---: | ---: | ---: | ---: |
| **Linear Regression** | 489.97 | 608.81 | 3.91% | 0.9785 |
| **LSTM** | 643.36 | 759.2 | 5.34% | 0.9666 |
| **Random Forest** | 1124.7 | 1373.31 | 10.58% | 0.8908 |

![ML Forecasting Comparison](03_ml_forecasting_comparison.png)

## 3. Patient Identification Performance (Stratified 20% Test Split)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Linear Regression** | 99.40% | 99.40% | 98.80% | 99.10% | 0.999 |
| **Random Forest** | 99.00% | 97.65% | 99.40% | 98.52% | 0.9995 |
| **LSTM** | 88.60% | 86.18% | 78.44% | 82.13% | 0.9671 |
| **Ensemble** | 98.80% | 99.39% | 97.01% | 98.18% | 0.9995 |

### Top Clinical Predictors (Random Forest Feature Importance)

| Rank | Feature | Importance |
| ---: | :--- | ---: |
| 1 | `symptom_trend_slope` | 0.2295 |
| 2 | `symptom_count` | 0.1872 |
| 3 | `oxygen_saturation_spo2` | 0.1852 |
| 4 | `hypoxia_flag` | 0.1059 |
| 5 | `loss_of_taste_smell` | 0.093 |
| 6 | `heart_rate_bpm` | 0.0823 |
| 7 | `cough` | 0.0267 |
| 8 | `fatigue` | 0.0262 |

![Patient Identification and Precautions](04_patient_identification_and_precautions.png)

## 4. Sample Patient Screening & Precaution Output

- **High-Risk Symptomatic Patient** → Risk Tier: **CRITICAL** (Ensemble `100.0%`, LR `100.0%`, RF `100.0%`, LSTM `99.8%`)
- **Low-Risk Mild Cold Profile** → Risk Tier: **LOW** (Ensemble `1.8%`, LR `0.0%`, RF `0.1%`, LSTM `5.8%`)

## 5. Global Epidemiological Totals (Cleaned 6-Country Cohort)

- **Total Confirmed:** `15,399,379` | **Total Deaths:** `182,282` | **Total Recovered:** `15,139,341`
- **Peak Global Daily Cases:** `40,457.0` on `2024-01-31`
