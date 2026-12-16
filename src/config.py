"""Centralized configuration for the COVID-19 Tracer project."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

# Backward-compatible aliases pointing to models/ and results/
OUTPUT_FIGURES_DIR = RESULTS_DIR
OUTPUT_MODELS_DIR = MODELS_DIR
OUTPUT_REPORTS_DIR = RESULTS_DIR

RAW_TIMESERIES_PATH = DATA_RAW_DIR / "covid_timeseries_raw.csv"
RAW_PATIENTS_PATH = DATA_RAW_DIR / "covid_patients_raw.csv"
PUBLIC_SYMPTOMS_RAW_PATH = DATA_RAW_DIR / "public_covid_symptoms_raw.csv"
OWID_WORLD_RAW_PATH = DATA_RAW_DIR / "owid_world_latest_raw.csv"

CLEAN_TIMESERIES_PATH = DATA_PROCESSED_DIR / "covid_timeseries_cleaned.csv"
CLEAN_PATIENTS_PATH = DATA_PROCESSED_DIR / "covid_patients_cleaned.csv"
PUBLIC_SYMPTOMS_CLEAN_PATH = DATA_PROCESSED_DIR / "public_covid_symptoms_cleaned.csv"
WORLD_MAP_BASELINE_PATH = DATA_PROCESSED_DIR / "world_map_baseline.csv"

MONGODB_URI = os.environ.get("MONGODB_URI", "mongodb://127.0.0.1:27017")
MONGODB_DB_NAME = os.environ.get("MONGODB_DB_NAME", "covid_tracer")
WEB_STATIC_DIR = BASE_DIR / "app" / "static"
WORLD_GEOJSON_PATH = WEB_STATIC_DIR / "world.geojson"

RANDOM_SEED = 42

TRACKED_COUNTRIES = [
    "India",
    "United States",
    "Brazil",
    "United Kingdom",
    "Germany",
    "Japan",
]

START_DATE = "2024-01-01"
END_DATE = "2025-12-31"

FORECAST_WINDOW = 14
FORECAST_HORIZON = 14

PATIENT_TABULAR_FEATURES = [
    "age",
    "gender_encoded",
    "fever_temp_c",
    "cough",
    "fatigue",
    "shortness_of_breath",
    "loss_of_taste_smell",
    "sore_throat",
    "oxygen_saturation_spo2",
    "heart_rate_bpm",
    "comorbidity_count",
    "days_since_onset",
    "vaccination_doses",
    "prior_exposure",
    "fever_severity",
    "hypoxia_flag",
    "symptom_count",
    "symptom_trend_slope",
]

PATIENT_SEQUENCE_FEATURES = [
    "symptom_d1",
    "symptom_d2",
    "symptom_d3",
    "symptom_d4",
    "symptom_d5",
]


def ensure_directories() -> None:
    """Create required project data, models, results, and web static directories."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        MODELS_DIR,
        RESULTS_DIR,
        WEB_STATIC_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
