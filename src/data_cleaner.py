"""Data cleaning and feature engineering pipeline using Pandas and NumPy."""

from __future__ import annotations

import logging
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from src.config import (
    CLEAN_PATIENTS_PATH,
    CLEAN_TIMESERIES_PATH,
    OWID_WORLD_RAW_PATH,
    PUBLIC_SYMPTOMS_CLEAN_PATH,
    PUBLIC_SYMPTOMS_RAW_PATH,
    WORLD_MAP_BASELINE_PATH,
    ensure_directories,
)

logger = logging.getLogger(__name__)


def clean_timeseries_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean, validate, impute, and engineer features for COVID-19 time-series data.

    Steps:
    1. Strip whitespace in country names and normalize mixed date formats.
    2. Deduplicate records on (country, date).
    3. Fix negative reporting anomalies and interpolate missing metrics per country.
    4. Recompute cumulative totals and active cases consistently.
    5. Engineer rolling averages, growth rates, CFR, recovery rate, and lag features.
    """
    df = raw_df.copy()
    initial_rows = len(df)

    # Normalize strings & mixed dates (%Y-%m-%d or %d/%m/%Y)
    df["country"] = df["country"].astype(str).str.strip()
    date_str = df["date"].astype(str).str.strip()
    parsed_iso = pd.to_datetime(date_str, format="%Y-%m-%d", errors="coerce")
    parsed_dmy = pd.to_datetime(date_str, format="%d/%m/%Y", errors="coerce")
    df["date"] = parsed_iso.fillna(parsed_dmy)
    invalid_dates = int(df["date"].isna().sum())
    df = df.dropna(subset=["date", "country"])

    # Deduplicate (country, date)
    before_dedup = len(df)
    df = df.sort_values(["country", "date"]).drop_duplicates(
        subset=["country", "date"], keep="first"
    )
    duplicates_removed = before_dedup - len(df)

    # Fix negative reporting corrections by setting them to NaN prior to interpolation
    neg_cases_count = int((df["new_cases"] < 0).sum())
    neg_deaths_count = int((df["new_deaths"] < 0).sum())
    df.loc[df["new_cases"] < 0, "new_cases"] = np.nan
    df.loc[df["new_deaths"] < 0, "new_deaths"] = np.nan

    missing_before = int(
        df[["new_cases", "new_deaths", "testing_rate_per_1k", "vaccination_rate_pct"]]
        .isna()
        .sum()
        .sum()
    )

    # Group-wise interpolation & edge fills per country
    numeric_cols = [
        "new_cases",
        "new_deaths",
        "testing_rate_per_1k",
        "vaccination_rate_pct",
    ]
    for col in numeric_cols:
        df[col] = (
            df.groupby("country", group_keys=False)[col]
            .apply(lambda s: s.interpolate(method="linear").ffill().bfill())
        )

    df["new_cases"] = np.maximum(0.0, df["new_cases"]).round(1)
    df["new_deaths"] = np.maximum(0.0, df["new_deaths"]).round(1)
    df["testing_rate_per_1k"] = np.clip(df["testing_rate_per_1k"], 0.0, 200.0).round(2)
    df["vaccination_rate_pct"] = np.clip(df["vaccination_rate_pct"], 0.0, 100.0).round(2)

    # Ensure cumulative monotonicity per country
    for cum_col in ("confirmed", "deaths", "recovered"):
        df[cum_col] = (
            df.groupby("country")[cum_col]
            .cummax()
            .astype(int)
        )
    df["active"] = np.maximum(0, df["confirmed"] - df["deaths"] - df["recovered"]).astype(int)

    # Feature engineering using Pandas & NumPy
    grouped = df.groupby("country", group_keys=False)
    df["cases_7d_ma"] = grouped["new_cases"].transform(
        lambda s: s.rolling(window=7, min_periods=1).mean()
    ).round(2)
    df["cases_14d_ma"] = grouped["new_cases"].transform(
        lambda s: s.rolling(window=14, min_periods=1).mean()
    ).round(2)
    df["deaths_7d_ma"] = grouped["new_deaths"].transform(
        lambda s: s.rolling(window=7, min_periods=1).mean()
    ).round(2)

    prev_7d = grouped["cases_7d_ma"].shift(7)
    df["weekly_growth_rate_pct"] = np.where(
        (prev_7d.notna()) & (prev_7d > 0),
        ((df["cases_7d_ma"] - prev_7d) / prev_7d) * 100.0,
        0.0,
    ).round(2)

    df["case_fatality_rate_pct"] = np.where(
        df["confirmed"] > 0,
        (df["deaths"] / df["confirmed"]) * 100.0,
        0.0,
    ).round(3)
    df["recovery_rate_pct"] = np.where(
        df["confirmed"] > 0,
        (df["recovered"] / df["confirmed"]) * 100.0,
        0.0,
    ).round(3)
    df["active_ratio_pct"] = np.where(
        df["confirmed"] > 0,
        (df["active"] / df["confirmed"]) * 100.0,
        0.0,
    ).round(3)

    df["cases_lag_1"] = grouped["new_cases"].shift(1).bfill().round(1)
    df["cases_lag_7"] = grouped["new_cases"].shift(7).bfill().round(1)
    df["cases_lag_14"] = grouped["new_cases"].shift(14).bfill().round(1)

    df = df.sort_values(["country", "date"]).reset_index(drop=True)
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")

    audit = {
        "initial_rows": initial_rows,
        "final_rows": len(df),
        "invalid_dates_dropped": invalid_dates,
        "duplicates_removed": duplicates_removed,
        "negative_case_anomalies_fixed": neg_cases_count,
        "negative_death_anomalies_fixed": neg_deaths_count,
        "missing_values_imputed": missing_before,
    }
    return df, audit


def _normalize_gender(val: Any) -> str:
    """Normalize inconsistent gender string representations."""
    text = str(val).strip().lower()
    if text in {"m", "male", "man"}:
        return "Male"
    if text in {"f", "female", "woman"}:
        return "Female"
    return "Other"


def clean_patient_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean, validate, and engineer clinical features for patient screening data."""
    df = raw_df.copy()
    initial_rows = len(df)

    # Deduplicate by patient_id
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["patient_id"], keep="first").copy()
    duplicates_removed = before_dedup - len(df)

    # Normalize gender strings and encode numerically
    df["gender"] = df["gender"].apply(_normalize_gender)
    gender_encoding = {"Male": 0, "Female": 1, "Other": 2}
    df["gender_encoded"] = df["gender"].map(gender_encoding).astype(int)

    # Convert physiological outliers to NaN before imputation
    temp_outliers = int(((df["fever_temp_c"] < 34.0) | (df["fever_temp_c"] > 43.0)).sum())
    spo2_outliers = int(
        ((df["oxygen_saturation_spo2"] < 60.0) | (df["oxygen_saturation_spo2"] > 100.0)).sum()
    )
    df.loc[(df["fever_temp_c"] < 34.0) | (df["fever_temp_c"] > 43.0), "fever_temp_c"] = np.nan
    df.loc[
        (df["oxygen_saturation_spo2"] < 60.0) | (df["oxygen_saturation_spo2"] > 100.0),
        "oxygen_saturation_spo2",
    ] = np.nan

    missing_before = int(
        df[["age", "fever_temp_c", "oxygen_saturation_spo2"]].isna().sum().sum()
    )

    # Median imputation (group median for vitals by covid status if available, else global median)
    df["age"] = df["age"].fillna(df["age"].median()).clip(1, 105).round(0)
    df["fever_temp_c"] = df["fever_temp_c"].fillna(df["fever_temp_c"].median()).round(1)
    df["oxygen_saturation_spo2"] = (
        df["oxygen_saturation_spo2"]
        .fillna(df["oxygen_saturation_spo2"].median())
        .round(1)
    )
    df["heart_rate_bpm"] = df["heart_rate_bpm"].fillna(df["heart_rate_bpm"].median()).round(0)

    # Feature engineering using NumPy & Pandas
    df["fever_severity"] = np.maximum(0.0, df["fever_temp_c"] - 37.2).round(2)
    df["hypoxia_flag"] = (df["oxygen_saturation_spo2"] < 94.0).astype(int)
    df["symptom_count"] = (
        (df["fever_temp_c"] >= 37.5).astype(int)
        + df["cough"].astype(int)
        + df["fatigue"].astype(int)
        + df["shortness_of_breath"].astype(int)
        + df["loss_of_taste_smell"].astype(int)
        + df["sore_throat"].astype(int)
    )

    # Vectorized linear slope across 5-day symptom trajectory using NumPy
    seq_matrix = df[
        ["symptom_d1", "symptom_d2", "symptom_d3", "symptom_d4", "symptom_d5"]
    ].to_numpy(dtype=float)
    days_x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    seq_centered = seq_matrix - seq_matrix.mean(axis=1, keepdims=True)
    df["symptom_trend_slope"] = ((seq_centered @ days_x) / np.sum(days_x**2)).round(3)

    df = df.reset_index(drop=True)

    audit = {
        "initial_rows": initial_rows,
        "final_rows": len(df),
        "duplicates_removed": duplicates_removed,
        "temperature_outliers_fixed": temp_outliers,
        "spo2_outliers_fixed": spo2_outliers,
        "missing_values_imputed": missing_before,
    }
    return df, audit


def clean_world_baseline(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean Our World in Data latest country snapshot for live world map visualization."""
    df = raw_df.copy()
    initial_rows = len(df)

    # Exclude aggregate OWID_* regions (keep sovereign territories with continent & 3-letter ISO code)
    df = df[df["continent"].notna() & (~df["iso_code"].astype(str).str.startswith("OWID_"))].copy()

    numeric_cols = [
        "total_cases",
        "new_cases",
        "total_deaths",
        "total_cases_per_million",
        "new_cases_smoothed_per_million",
        "people_vaccinated_per_hundred",
        "population",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    df["cfr_pct"] = np.where(
        df["total_cases"] > 0, (df["total_deaths"] / df["total_cases"]) * 100.0, 0.0
    ).round(2)

    # Compute normalized baseline risk index (0..100) from cases per million & CFR
    cases_pm = df["total_cases_per_million"].to_numpy(dtype=float)
    q_high = float(np.percentile(cases_pm[cases_pm > 0], 80)) if np.any(cases_pm > 0) else 1.0
    q_med = float(np.percentile(cases_pm[cases_pm > 0], 45)) if np.any(cases_pm > 0) else 0.5
    df["baseline_tier"] = np.where(
        cases_pm >= q_high,
        "HIGH",
        np.where(cases_pm >= q_med, "MODERATE", "LOW"),
    )

    keep_cols = [
        "iso_code",
        "continent",
        "location",
        "last_updated_date",
        "population",
        "total_cases",
        "new_cases",
        "total_deaths",
        "total_cases_per_million",
        "new_cases_smoothed_per_million",
        "people_vaccinated_per_hundred",
        "cfr_pct",
        "baseline_tier",
    ]
    cleaned = df[keep_cols].sort_values("total_cases", ascending=False).reset_index(drop=True)
    return cleaned, {"initial_rows": initial_rows, "countries_cleaned": len(cleaned)}


def clean_public_symptoms(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean downloaded public COVID-19 Yes/No symptom dataset (trailing spaces, encoding)."""
    df = raw_df.copy()
    initial_rows = len(df)
    df.columns = [
        col.strip().lower().replace(" ", "_").replace("-", "_")
        for col in df.columns
    ]
    for col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({"yes": 1, "no": 0, "1": 1, "0": 0})
        )
    df = df.dropna().astype(int)
    before_dedup = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    return df, {
        "initial_rows": initial_rows,
        "unique_patterns": len(df),
        "duplicates_removed": before_dedup - len(df),
    }


def run_cleaning_pipeline(
    raw_ts_df: pd.DataFrame,
    raw_pat_df: pd.DataFrame,
    save: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run full cleaning pipeline on both datasets and persist to data/processed/."""
    ensure_directories()
    clean_ts, ts_audit = clean_timeseries_data(raw_ts_df)
    clean_pat, pat_audit = clean_patient_data(raw_pat_df)

    audits: Dict[str, Any] = {"timeseries": ts_audit, "patients": pat_audit}

    if OWID_WORLD_RAW_PATH.exists():
        clean_world, world_audit = clean_world_baseline(pd.read_csv(OWID_WORLD_RAW_PATH))
        audits["owid_world"] = world_audit
        if save:
            clean_world.to_csv(WORLD_MAP_BASELINE_PATH, index=False)

    if PUBLIC_SYMPTOMS_RAW_PATH.exists():
        clean_symp, symp_audit = clean_public_symptoms(pd.read_csv(PUBLIC_SYMPTOMS_RAW_PATH))
        audits["public_symptoms"] = symp_audit
        if save:
            clean_symp.to_csv(PUBLIC_SYMPTOMS_CLEAN_PATH, index=False)

    if save:
        clean_ts.to_csv(CLEAN_TIMESERIES_PATH, index=False)
        clean_pat.to_csv(CLEAN_PATIENTS_PATH, index=False)
        logger.info("Saved cleaned time-series to %s", CLEAN_TIMESERIES_PATH)
        logger.info("Saved cleaned patient records to %s", CLEAN_PATIENTS_PATH)

    return clean_ts, clean_pat, audits
