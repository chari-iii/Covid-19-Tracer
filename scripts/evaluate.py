"""Phase 3: Evaluate trained models, generate Matplotlib charts, and write results/results.md."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from main import run_full_pipeline
from src.config import RESULTS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("scripts.evaluate")


def write_results_markdown(report: dict, eda_path: Path) -> Path:
    """Write a comprehensive evaluation report at results/results.md."""
    eda = json.loads(eda_path.read_text(encoding="utf-8")) if eda_path.exists() else {}
    audit = report["cleaning_audit"]
    fm = report["forecast_metrics"]
    pm = report["patient_identification_metrics"]
    top_feats = report["top_patient_features"]

    lines = [
        "# Evaluation Results — COVID-19 Tracer",
        "",
        "> **Scope:** Epidemiological tracking (2024–2025 multi-country time-series), real downloaded Our World in Data (234 countries) & public symptom datasets (5,434 records), and clinical patient screening across Linear Regression, Random Forest, and pure-NumPy LSTM.",
        "",
        "## 1. Data Cleaning Summary (`Pandas` & `NumPy`)",
        "",
        "| Dataset | Initial Rows | Final Cleaned Rows | Duplicates Removed | Anomalies / Outliers Fixed | Missing Values Imputed |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| Time-Series Tracking | {audit['timeseries']['initial_rows']} | {audit['timeseries']['final_rows']} | {audit['timeseries']['duplicates_removed']} | {audit['timeseries']['negative_case_anomalies_fixed']} negative spikes | {audit['timeseries']['missing_values_imputed']} |",
        f"| Patient Clinical Records | {audit['patients']['initial_rows']} | {audit['patients']['final_rows']} | {audit['patients']['duplicates_removed']} | {audit['patients']['temperature_outliers_fixed'] + audit['patients']['spo2_outliers_fixed']} vital outliers | {audit['patients']['missing_values_imputed']} |",
    ]

    if "owid_world" in audit:
        lines.append(
            f"| OWID Global Snapshot | {audit['owid_world']['initial_rows']} | {audit['owid_world']['countries_cleaned']} sovereign countries | — | Aggregate `OWID_*` filtered | Numeric gaps filled |"
        )
    if "public_symptoms" in audit:
        lines.append(
            f"| Public Symptom Cohort | {audit['public_symptoms']['initial_rows']} | {audit['public_symptoms']['unique_patterns']} unique patterns | {audit['public_symptoms']['duplicates_removed']} | Column whitespace & Yes/No encoded | 0 remaining |"
        )

    lines.extend(
        [
            "",
            "![Global Trends Overview](01_covid_trends_overview.png)",
            "",
            "![Country Benchmarks and Correlations](02_country_comparison_and_correlations.png)",
            "",
            "## 2. Time-Series Forecasting Comparison (Held-Out 20% Chronological Split)",
            "",
            "| Model | MAE | RMSE | MAPE (%) | R² |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_name in ("Linear Regression", "LSTM", "Random Forest"):
        m = fm[model_name]
        lines.append(
            f"| **{model_name}** | {m['mae']} | {m['rmse']} | {m['mape_pct']}% | {m['r2']} |"
        )

    lines.extend(
        [
            "",
            "![ML Forecasting Comparison](03_ml_forecasting_comparison.png)",
            "",
            "## 3. Patient Identification Performance (Stratified 20% Test Split)",
            "",
            "| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_name in ("Linear Regression", "Random Forest", "LSTM", "Ensemble"):
        m = pm[model_name]
        lines.append(
            f"| **{model_name}** | {m['accuracy'] * 100:.2f}% | {m['precision'] * 100:.2f}% | {m['recall'] * 100:.2f}% | {m['f1_score'] * 100:.2f}% | {m['roc_auc']} |"
        )

    lines.extend(
        [
            "",
            "### Top Clinical Predictors (Random Forest Feature Importance)",
            "",
            "| Rank | Feature | Importance |",
            "| ---: | :--- | ---: |",
        ]
    )
    for idx, feat in enumerate(top_feats, start=1):
        lines.append(f"| {idx} | `{feat['feature']}` | {feat['importance']} |")

    lines.extend(
        [
            "",
            "![Patient Identification and Precautions](04_patient_identification_and_precautions.png)",
            "",
            "## 4. Sample Patient Screening & Precaution Output",
            "",
        ]
    )
    for sample in report.get("sample_patient_screenings", []):
        lines.append(
            f"- **{sample['label']}** → Risk Tier: **{sample['risk_tier']}** "
            f"(Ensemble `{sample['ensemble_probability'] * 100:.1f}%`, "
            f"LR `{sample['model_probabilities']['Linear Regression'] * 100:.1f}%`, "
            f"RF `{sample['model_probabilities']['Random Forest'] * 100:.1f}%`, "
            f"LSTM `{sample['model_probabilities']['LSTM'] * 100:.1f}%`)"
        )

    if eda and "timeseries_eda" in eda:
        gs = eda["timeseries_eda"]["global_summary"]
        lines.extend(
            [
                "",
                "## 5. Global Epidemiological Totals (Cleaned 6-Country Cohort)",
                "",
                f"- **Total Confirmed:** `{gs['total_confirmed']:,}` | **Total Deaths:** `{gs['total_deaths']:,}` | **Total Recovered:** `{gs['total_recovered']:,}`",
                f"- **Peak Global Daily Cases:** `{gs['global_peak_daily_cases']:,}` on `{gs['global_peak_date']}`",
            ]
        )

    out_path = RESULTS_DIR / "results.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Wrote evaluation markdown report to %s", out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3: Evaluate models and generate results/results.md.")
    parser.add_argument("--country", type=str, default="Global")
    args = parser.parse_args()

    report = run_full_pipeline(country=args.country)
    write_results_markdown(report, RESULTS_DIR / "eda_summary.json")


if __name__ == "__main__":
    main()
