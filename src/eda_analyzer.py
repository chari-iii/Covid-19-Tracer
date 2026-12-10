"""Exploratory Data Analysis (EDA) for COVID-19 time-series and patient datasets."""

from __future__ import annotations

import json
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.config import OUTPUT_REPORTS_DIR, ensure_directories


def analyze_timeseries(clean_ts: pd.DataFrame) -> Dict[str, Any]:
    """Compute country-level and global epidemiological summary metrics."""
    latest = clean_ts.sort_values("date").groupby("country", as_index=False).last()
    country_stats = {}
    for _, row in latest.iterrows():
        country = row["country"]
        sub = clean_ts[clean_ts["country"] == country]
        peak_idx = sub["new_cases"].idxmax()
        peak_row = sub.loc[peak_idx]
        country_stats[country] = {
            "total_confirmed": int(row["confirmed"]),
            "total_deaths": int(row["deaths"]),
            "total_recovered": int(row["recovered"]),
            "current_active": int(row["active"]),
            "avg_daily_cases": round(float(sub["new_cases"].mean()), 2),
            "peak_daily_cases": round(float(peak_row["new_cases"]), 1),
            "peak_date": str(peak_row["date"]),
            "case_fatality_rate_pct": round(float(row["case_fatality_rate_pct"]), 3),
            "recovery_rate_pct": round(float(row["recovery_rate_pct"]), 3),
            "latest_vaccination_pct": round(float(row["vaccination_rate_pct"]), 2),
        }

    # Global daily aggregation
    global_daily = (
        clean_ts.groupby("date", as_index=False)[
            ["confirmed", "deaths", "recovered", "active", "new_cases", "new_deaths"]
        ]
        .sum()
        .sort_values("date")
    )
    global_latest = global_daily.iloc[-1]
    global_peak = global_daily.loc[global_daily["new_cases"].idxmax()]

    corr_cols = [
        "new_cases",
        "new_deaths",
        "cases_7d_ma",
        "testing_rate_per_1k",
        "vaccination_rate_pct",
    ]
    corr_matrix = clean_ts[corr_cols].corr().round(3).to_dict()

    return {
        "date_range": {
            "start": str(clean_ts["date"].min()),
            "end": str(clean_ts["date"].max()),
            "total_records": int(len(clean_ts)),
            "countries_tracked": sorted(clean_ts["country"].unique().tolist()),
        },
        "global_summary": {
            "total_confirmed": int(global_latest["confirmed"]),
            "total_deaths": int(global_latest["deaths"]),
            "total_recovered": int(global_latest["recovered"]),
            "current_active": int(global_latest["active"]),
            "global_peak_daily_cases": round(float(global_peak["new_cases"]), 1),
            "global_peak_date": str(global_peak["date"]),
            "mean_daily_global_cases": round(float(global_daily["new_cases"].mean()), 2),
        },
        "country_summary": country_stats,
        "feature_correlations": corr_matrix,
    }


def analyze_patients(clean_pat: pd.DataFrame) -> Dict[str, Any]:
    """Compute clinical summary statistics and symptom prevalence for patient records."""
    pos = clean_pat[clean_pat["covid_positive"] == 1]
    neg = clean_pat[clean_pat["covid_positive"] == 0]

    symptom_cols = [
        "cough",
        "fatigue",
        "shortness_of_breath",
        "loss_of_taste_smell",
        "sore_throat",
    ]
    symptom_prevalence = {
        col: {
            "positive_pct": round(float(pos[col].mean() * 100.0), 1),
            "negative_pct": round(float(neg[col].mean() * 100.0), 1),
        }
        for col in symptom_cols
    }

    severity_counts = clean_pat["severity_level"].value_counts().to_dict()

    return {
        "total_patients": int(len(clean_pat)),
        "covid_positive_count": int(len(pos)),
        "covid_negative_count": int(len(neg)),
        "positivity_rate_pct": round(float(clean_pat["covid_positive"].mean() * 100.0), 2),
        "mean_age_positive": round(float(pos["age"].mean()), 1),
        "mean_spo2_positive": round(float(pos["oxygen_saturation_spo2"].mean()), 2),
        "mean_spo2_negative": round(float(neg["oxygen_saturation_spo2"].mean()), 2),
        "mean_temp_positive_c": round(float(pos["fever_temp_c"].mean()), 2),
        "severity_distribution": {str(k): int(v) for k, v in severity_counts.items()},
        "symptom_prevalence_pct": symptom_prevalence,
    }


def run_eda(
    clean_ts: pd.DataFrame,
    clean_pat: pd.DataFrame,
    save: bool = True,
) -> Dict[str, Any]:
    """Run complete EDA across both datasets and optionally persist JSON report."""
    ensure_directories()
    summary = {
        "timeseries_eda": analyze_timeseries(clean_ts),
        "patient_eda": analyze_patients(clean_pat),
    }
    if save:
        report_path = OUTPUT_REPORTS_DIR / "eda_summary.json"
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
