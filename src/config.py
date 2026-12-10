"""Centralized configuration for the COVID-19 Tracer project."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
OUTPUT_FIGURES_DIR = BASE_DIR / "outputs" / "figures"
OUTPUT_MODELS_DIR = BASE_DIR / "outputs" / "models"
OUTPUT_REPORTS_DIR = BASE_DIR / "outputs" / "reports"

RAW_TIMESERIES_PATH = DATA_RAW_DIR / "covid_timeseries_raw.csv"
RAW_PATIENTS_PATH = DATA_RAW_DIR / "covid_patients_raw.csv"

CLEAN_TIMESERIES_PATH = DATA_PROCESSED_DIR / "covid_timeseries_cleaned.csv"
CLEAN_PATIENTS_PATH = DATA_PROCESSED_DIR / "covid_patients_cleaned.csv"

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
    """Create required project data and output directories if they do not exist."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        OUTPUT_FIGURES_DIR,
        OUTPUT_MODELS_DIR,
        OUTPUT_REPORTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
