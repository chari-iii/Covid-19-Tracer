"""Phase 2: Train Linear Regression, Random Forest, and LSTM forecasting & patient models."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.config import (
    CLEAN_PATIENTS_PATH,
    CLEAN_TIMESERIES_PATH,
    RESULTS_DIR,
    ensure_directories,
)
from src.models.forecasting import train_and_evaluate_forecasters
from src.models.patient_classifier import train_and_evaluate_patient_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("scripts.train")


def run_training(country: str = "Global") -> dict:
    """Execute Phase 2 model training and checkpoint persistence in models/."""
    ensure_directories()
    if not CLEAN_TIMESERIES_PATH.exists() or not CLEAN_PATIENTS_PATH.exists():
        from scripts.prepare_data import run_prepare_data

        run_prepare_data()

    clean_ts = pd.read_csv(CLEAN_TIMESERIES_PATH)
    clean_pat = pd.read_csv(CLEAN_PATIENTS_PATH)

    logger.info("Training forecasting models (Linear Regression, Random Forest, LSTM) for %s...", country)
    forecast_results = train_and_evaluate_forecasters(clean_ts, country=country, save_models=True)

    logger.info("Training patient identification models (Linear Regression, Random Forest, LSTM)...")
    patient_results = train_and_evaluate_patient_models(clean_pat, save_models=True)

    summary = {
        "country": country,
        "forecast_metrics": forecast_results["metrics"],
        "patient_identification_metrics": patient_results["metrics"],
        "top_patient_features": patient_results["feature_importance"][:10],
    }
    (RESULTS_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Phase 2 complete. Model artifacts saved to models/.")
    return {"forecast": forecast_results, "patient": patient_results}


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2: Train COVID-19 Tracer ML models.")
    parser.add_argument("--country", type=str, default="Global", help="Target region for forecasting.")
    args = parser.parse_args()

    out = run_training(country=args.country)
    print("\nForecast Metrics:", json.dumps(out["forecast"]["metrics"], indent=2))
    print("\nPatient Identification Metrics:", json.dumps(out["patient"]["metrics"], indent=2))


if __name__ == "__main__":
    main()
