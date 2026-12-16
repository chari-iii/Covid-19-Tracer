# Running the Project

## 1. Environment Setup

Requires **Python 3.11+** (verified on Python 3.14).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Phase 1 — Prepare Data & Run Cleaning Pipeline

Collects raw time-series and patient datasets, cleans the downloaded **Our World in Data** global country snapshot (`data/raw/owid_world_latest_raw.csv`) and public symptom cohort (`data/raw/public_covid_symptoms_raw.csv`), and saves processed CSVs + EDA summary to `data/processed/` and `results/eda_summary.json`:

```powershell
python scripts\prepare_data.py
```

Optional flags:
- `python scripts\prepare_data.py --fetch-online` — refresh live Our World in Data metrics
- `python scripts\prepare_data.py --force-regenerate` — regenerate raw simulation datasets

## 3. Phase 2 — Train Machine Learning Models

Trains **Linear Regression**, **Random Forest**, and **pure-NumPy LSTM** models for both epidemiological case forecasting and clinical patient identification, saving checkpoints to `models/`:

```powershell
# Train with Global aggregated time-series (default)
python scripts\train.py

# Or train forecasting on a specific country
python scripts\train.py --country "India"
```

## 4. Phase 3 — Evaluate & Generate Report Figures

Runs end-to-end evaluation, exports the four **Matplotlib** figures to `results/`, and generates `results/pipeline_report.json` + `results/results.md`:

```powershell
python scripts\evaluate.py
```

Outputs `results/01_covid_trends_overview.png`, `results/02_country_comparison_and_correlations.png`, `results/03_ml_forecasting_comparison.png`, `results/04_patient_identification_and_precautions.png`, `results/pipeline_report.json`, and `results/results.md`.

## 5. Phase 4 — Run the Live Surveillance Web App (One Command)

Requires **MongoDB** running locally (`mongodb://127.0.0.1:27017`, database `covid_tracer`, configurable via `MONGODB_URI` and `MONGODB_DB_NAME` environment variables):

```powershell
python -m app.main
```

*(Or `python main.py --web`.)*

Then open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser:
- **Patient Portal:** Sign up or click **Fill Demo Patient** (`demo.patient@covidtracer.local` / `Patient@2025!`) to submit clinical problems, symptoms, and vitals for instant ML predictions and precautions.
- **Restricted Admin Command Center:** Switch to **Admin Portal** (default local credentials: `admin@covidtracer.local` / `Admin@Tracer2025!`, configurable via `COVID_TRACER_ADMIN_EMAIL` / `COVID_TRACER_ADMIN_PASSWORD`) to view the live interactive world map with pulsing **Red** (severe) and **Yellow** (medium) alerts, click countries to zoom and inspect all patient data, and track live patient registrations.

## 6. Run Tests

```powershell
python -m pytest -v
```
