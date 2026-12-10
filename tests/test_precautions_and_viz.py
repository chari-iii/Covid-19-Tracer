"""Tests for precaution advisory logic and Matplotlib visualizations."""

from src.data_cleaner import clean_patient_data, clean_timeseries_data
from src.data_collector import generate_raw_patients, generate_raw_timeseries
from src.eda_analyzer import run_eda
from src.models.forecasting import train_and_evaluate_forecasters
from src.models.patient_classifier import train_and_evaluate_patient_models
from src.precautions import assess_risk_and_precautions
from src.visualizer import generate_all_visualizations


def test_precaution_risk_tiers():
    critical_case = {
        "covid_positive_predicted": True,
        "ensemble_probability": 0.91,
        "model_probabilities": {"Linear Regression": 0.85, "Random Forest": 0.94, "LSTM": 0.92},
        "clinical_summary": {
            "age": 68,
            "fever_temp_c": 39.2,
            "oxygen_saturation_spo2": 89.5,
            "symptom_count": 5,
            "hypoxia_flag": True,
            "shortness_of_breath": True,
            "loss_of_taste_smell": True,
            "comorbidity_count": 2,
        },
    }
    low_case = {
        "covid_positive_predicted": False,
        "ensemble_probability": 0.12,
        "model_probabilities": {"Linear Regression": 0.10, "Random Forest": 0.11, "LSTM": 0.15},
        "clinical_summary": {
            "age": 25,
            "fever_temp_c": 36.8,
            "oxygen_saturation_spo2": 99.0,
            "symptom_count": 1,
            "hypoxia_flag": False,
            "shortness_of_breath": False,
            "loss_of_taste_smell": False,
            "comorbidity_count": 0,
        },
    }

    crit_out = assess_risk_and_precautions(critical_case)
    low_out = assess_risk_and_precautions(low_case)

    assert crit_out["risk_tier"] == "CRITICAL"
    assert any("emergency" in p.lower() for p in crit_out["recommended_precautions"])
    assert low_out["risk_tier"] == "LOW"
    assert len(low_out["recommended_precautions"]) >= 3


def test_matplotlib_visualizations_generated(tmp_path):
    clean_ts, _ = clean_timeseries_data(generate_raw_timeseries(seed=42))
    clean_pat, _ = clean_patient_data(generate_raw_patients(n_patients=400, seed=42))
    eda = run_eda(clean_ts, clean_pat, save=False)
    forecast_res = train_and_evaluate_forecasters(clean_ts, country="Global", save_models=False)
    patient_res = train_and_evaluate_patient_models(clean_pat, save_models=False)

    paths = generate_all_visualizations(
        clean_ts=clean_ts,
        clean_pat=clean_pat,
        eda_summary=eda,
        forecast_results=forecast_res,
        patient_results=patient_res,
        save_dir=tmp_path,
    )

    assert len(paths) == 4
    for path in paths:
        assert path.exists()
        assert path.stat().st_size > 10_000
