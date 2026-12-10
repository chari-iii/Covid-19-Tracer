"""CLI entry point and end-to-end orchestrator for the COVID-19 Tracer project."""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any, Dict

from src.config import OUTPUT_MODELS_DIR, OUTPUT_REPORTS_DIR, ensure_directories
from src.data_cleaner import run_cleaning_pipeline
from src.data_collector import collect_datasets
from src.eda_analyzer import run_eda
from src.models.forecasting import train_and_evaluate_forecasters
from src.models.patient_classifier import (
    PatientIdentifier,
    train_and_evaluate_patient_models,
)
from src.precautions import assess_risk_and_precautions
from src.visualizer import generate_all_visualizations

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("covid19_tracer")


def run_full_pipeline(
    country: str = "Global",
    fetch_online: bool = False,
    force_regenerate: bool = False,
) -> Dict[str, Any]:
    """Execute the complete COVID-19 Tracer pipeline end-to-end."""
    ensure_directories()

    logger.info("Step 1/6: Collecting COVID-19 datasets...")
    raw_ts, raw_pat = collect_datasets(
        fetch_online=fetch_online,
        force_regenerate=force_regenerate,
    )

    logger.info("Step 2/6: Cleaning and engineering features (Pandas & NumPy)...")
    clean_ts, clean_pat, cleaning_audit = run_cleaning_pipeline(raw_ts, raw_pat, save=True)

    logger.info("Step 3/6: Running Exploratory Data Analysis...")
    eda_summary = run_eda(clean_ts, clean_pat, save=True)

    logger.info("Step 4/6: Training forecasting models (Linear Regression, Random Forest, LSTM)...")
    forecast_results = train_and_evaluate_forecasters(
        clean_ts, country=country, save_models=True
    )

    logger.info("Step 5/6: Training patient identification models (LR, RF, LSTM)...")
    patient_results = train_and_evaluate_patient_models(clean_pat, save_models=True)

    logger.info("Step 6/6: Generating Matplotlib visualizations & screening sample patients...")
    figure_paths = generate_all_visualizations(
        clean_ts=clean_ts,
        clean_pat=clean_pat,
        eda_summary=eda_summary,
        forecast_results=forecast_results,
        patient_results=patient_results,
    )

    identifier = PatientIdentifier.load(OUTPUT_MODELS_DIR)
    sample_profiles = [
        {
            "label": "High-Risk Symptomatic Patient",
            "age": 64,
            "gender": "Male",
            "fever_temp_c": 39.1,
            "cough": 1,
            "fatigue": 1,
            "shortness_of_breath": 1,
            "loss_of_taste_smell": 1,
            "sore_throat": 1,
            "oxygen_saturation_spo2": 90.5,
            "heart_rate_bpm": 108,
            "comorbidity_count": 2,
            "days_since_onset": 5,
            "vaccination_doses": 1,
            "prior_exposure": 1,
        },
        {
            "label": "Low-Risk Mild Cold Profile",
            "age": 27,
            "gender": "Female",
            "fever_temp_c": 36.9,
            "cough": 0,
            "fatigue": 0,
            "shortness_of_breath": 0,
            "loss_of_taste_smell": 0,
            "sore_throat": 1,
            "oxygen_saturation_spo2": 98.5,
            "heart_rate_bpm": 72,
            "comorbidity_count": 0,
            "days_since_onset": 2,
            "vaccination_doses": 3,
            "prior_exposure": 0,
        },
    ]

    sample_assessments = []
    for profile in sample_profiles:
        pred = identifier.predict_patient(profile)
        advisory = assess_risk_and_precautions(pred)
        advisory["label"] = profile["label"]
        sample_assessments.append(advisory)

    report = {
        "cleaning_audit": cleaning_audit,
        "forecast_metrics": forecast_results["metrics"],
        "future_forecast_14d": {
            "dates": forecast_results["future_dates"],
            "predictions": forecast_results["future_forecast"],
        },
        "patient_identification_metrics": patient_results["metrics"],
        "top_patient_features": patient_results["feature_importance"][:8],
        "generated_figures": [str(p) for p in figure_paths],
        "sample_patient_screenings": sample_assessments,
    }

    report_path = OUTPUT_REPORTS_DIR / "pipeline_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved full pipeline report to %s", report_path)
    return report


def screen_single_patient(args: argparse.Namespace) -> Dict[str, Any]:
    """Screen a single patient from CLI flags using saved LR, RF, and LSTM models."""
    if not (OUTPUT_MODELS_DIR / "patient_random_forest.joblib").exists():
        logger.info("Trained models not found; running pipeline first...")
        run_full_pipeline()

    identifier = PatientIdentifier.load(OUTPUT_MODELS_DIR)
    patient = {
        "age": args.age,
        "gender": args.gender,
        "fever_temp_c": args.temp,
        "cough": args.cough,
        "fatigue": args.fatigue,
        "shortness_of_breath": args.sob,
        "loss_of_taste_smell": args.loss_taste,
        "sore_throat": args.sore_throat,
        "oxygen_saturation_spo2": args.spo2,
        "heart_rate_bpm": args.hr,
        "comorbidity_count": args.comorbidities,
        "days_since_onset": args.days_onset,
        "vaccination_doses": args.vax_doses,
        "prior_exposure": args.exposure,
    }
    prediction = identifier.predict_patient(patient)
    advisory = assess_risk_and_precautions(prediction)
    return advisory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="COVID-19 Tracer: Data Analysis, ML Prediction & Patient Precaution Advisor"
    )
    parser.add_argument(
        "--country",
        type=str,
        default="Global",
        help="Target region for time-series forecasting ('Global' or country name, e.g. 'India').",
    )
    parser.add_argument(
        "--fetch-online",
        action="store_true",
        help="Attempt to fetch live COVID-19 data from Our World in Data before running.",
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Regenerate raw datasets even if they already exist.",
    )
    parser.add_argument(
        "--screen-patient",
        action="store_true",
        help="Run patient identification and precaution recommendation from CLI inputs.",
    )
    parser.add_argument("--age", type=float, default=45.0)
    parser.add_argument("--gender", type=str, default="Male")
    parser.add_argument("--temp", type=float, default=38.4, help="Body temperature in Celsius")
    parser.add_argument("--spo2", type=float, default=94.0, help="Oxygen saturation SpO2 (percent)")
    parser.add_argument("--hr", type=float, default=92.0, help="Heart rate (bpm)")
    parser.add_argument("--cough", type=int, choices=[0, 1], default=1)
    parser.add_argument("--fatigue", type=int, choices=[0, 1], default=1)
    parser.add_argument("--sob", type=int, choices=[0, 1], default=0, help="Shortness of breath")
    parser.add_argument("--loss-taste", type=int, choices=[0, 1], default=1)
    parser.add_argument("--sore-throat", type=int, choices=[0, 1], default=0)
    parser.add_argument("--comorbidities", type=int, default=1)
    parser.add_argument("--days-onset", type=int, default=4)
    parser.add_argument("--vax-doses", type=int, default=2)
    parser.add_argument("--exposure", type=int, choices=[0, 1], default=1)
    parser.add_argument(
        "--web",
        action="store_true",
        help="Launch the interactive COVID-19 Tracer web portal (Login, Patient Intake, Admin Live Map).",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.web:
        import uvicorn

        uvicorn.run("src.web.app:app", host=args.host, port=args.port, reload=False)
        return

    if args.screen_patient:
        advisory = screen_single_patient(args)
        print(json.dumps(advisory, indent=2))
        return

    report = run_full_pipeline(
        country=args.country,
        fetch_online=args.fetch_online,
        force_regenerate=args.force_regenerate,
    )
    print("\n=== COVID-19 Tracer Pipeline Summary ===")
    print("Cleaning Audit:", json.dumps(report["cleaning_audit"], indent=2))
    print("\nForecasting Metrics:", json.dumps(report["forecast_metrics"], indent=2))
    print(
        "\nPatient Identification Metrics:",
        json.dumps(report["patient_identification_metrics"], indent=2),
    )
    print("\nGenerated Figures:")
    for fig in report["generated_figures"]:
        print(f"  - {fig}")


if __name__ == "__main__":
    main()
