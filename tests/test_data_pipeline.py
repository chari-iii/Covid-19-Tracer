"""Tests for COVID-19 data collection, Pandas/NumPy cleaning, and EDA."""

import numpy as np
import pandas as pd

from src.config import OWID_WORLD_RAW_PATH, PUBLIC_SYMPTOMS_RAW_PATH
from src.data_cleaner import (
    clean_patient_data,
    clean_public_symptoms,
    clean_timeseries_data,
    clean_world_baseline,
)
from src.data_collector import generate_raw_patients, generate_raw_timeseries
from src.eda_analyzer import analyze_patients, analyze_timeseries


def test_timeseries_cleaning_fixes_anomalies_and_engineers_features():
    raw_ts = generate_raw_timeseries(seed=7)
    clean_ts, audit = clean_timeseries_data(raw_ts)

    assert audit["duplicates_removed"] > 0
    assert audit["negative_case_anomalies_fixed"] > 0
    assert audit["missing_values_imputed"] > 0
    assert clean_ts.isna().sum().sum() == 0
    assert (clean_ts["new_cases"] >= 0).all()
    assert (clean_ts["new_deaths"] >= 0).all()
    assert (clean_ts["active"] >= 0).all()

    for col in ("cases_7d_ma", "cases_14d_ma", "case_fatality_rate_pct", "recovery_rate_pct"):
        assert col in clean_ts.columns

    # Verify country whitespace was stripped
    assert all(c == c.strip() for c in clean_ts["country"].unique())


def test_patient_cleaning_normalizes_and_computes_slope():
    raw_pat = generate_raw_patients(n_patients=400, seed=11)
    clean_pat, audit = clean_patient_data(raw_pat)

    assert audit["duplicates_removed"] > 0
    assert audit["missing_values_imputed"] > 0
    assert set(clean_pat["gender"].unique()).issubset({"Male", "Female", "Other"})
    assert clean_pat["fever_temp_c"].between(34.0, 43.0).all()
    assert clean_pat["oxygen_saturation_spo2"].between(60.0, 100.0).all()
    assert np.isfinite(clean_pat["symptom_trend_slope"]).all()


def test_eda_summary_outputs_expected_sections():
    clean_ts, _ = clean_timeseries_data(generate_raw_timeseries(seed=5))
    clean_pat, _ = clean_patient_data(generate_raw_patients(n_patients=300, seed=5))

    ts_eda = analyze_timeseries(clean_ts)
    pat_eda = analyze_patients(clean_pat)

    assert ts_eda["global_summary"]["total_confirmed"] > 0
    assert len(ts_eda["country_summary"]) == 6
    assert 0.0 <= pat_eda["positivity_rate_pct"] <= 100.0
    assert "loss_of_taste_smell" in pat_eda["symptom_prevalence_pct"]


def test_real_downloaded_datasets_clean_properly():
    assert OWID_WORLD_RAW_PATH.exists()
    assert PUBLIC_SYMPTOMS_RAW_PATH.exists()

    world_df, world_audit = clean_world_baseline(pd.read_csv(OWID_WORLD_RAW_PATH))
    assert world_audit["countries_cleaned"] > 180
    assert set(world_df["baseline_tier"].unique()).issubset({"LOW", "MODERATE", "HIGH"})
    assert not world_df["iso_code"].str.startswith("OWID_").any()

    symp_df, symp_audit = clean_public_symptoms(pd.read_csv(PUBLIC_SYMPTOMS_RAW_PATH))
    assert symp_audit["initial_rows"] == 5434
    assert "covid_19" in symp_df.columns
    assert "fatigue" in symp_df.columns
    assert symp_df.isna().sum().sum() == 0
