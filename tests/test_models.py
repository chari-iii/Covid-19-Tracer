"""Tests for NumpyLSTM BPTT gradients, forecasting models, and patient identification."""

import numpy as np

from src.data_cleaner import clean_patient_data, clean_timeseries_data
from src.data_collector import generate_raw_patients, generate_raw_timeseries
from src.models.forecasting import train_and_evaluate_forecasters
from src.models.lstm_numpy import NumpyLSTM
from src.models.patient_classifier import (
    PatientIdentifier,
    train_and_evaluate_patient_models,
)


def test_lstm_bptt_gradients_match_finite_differences():
    rng = np.random.default_rng(123)
    X = rng.normal(0.0, 1.0, size=(4, 5, 2))
    y_reg = rng.normal(0.0, 1.0, size=(4,))
    y_clf = np.array([0.0, 1.0, 0.0, 1.0])

    for task, y in (("regression", y_reg), ("classification", y_clf)):
        model = NumpyLSTM(input_dim=2, hidden_dim=4, task=task, seed=9)
        _, cache = model.forward(X)
        grads = model.backward(y, cache)

        eps = 1e-5
        for name, param in model._params().items():
            analytic = grads[name]
            numeric = np.zeros_like(param)
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            while not it.finished:
                idx = it.multi_index
                orig = float(param[idx])
                param[idx] = orig + eps
                p_plus, _ = model.forward(X)
                loss_plus = model.compute_loss(p_plus, y)

                param[idx] = orig - eps
                p_minus, _ = model.forward(X)
                loss_minus = model.compute_loss(p_minus, y)

                param[idx] = orig
                numeric[idx] = (loss_plus - loss_minus) / (2.0 * eps)
                it.iternext()

            rel_err = np.max(np.abs(analytic - numeric)) / max(
                1.0, np.max(np.abs(analytic) + np.abs(numeric))
            )
            assert rel_err < 1e-6, f"Gradient mismatch for {task}/{name}: rel_err={rel_err}"


def test_lstm_save_and_load_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 1.0, size=(20, 4, 2))
    y = (X[:, -1, 0] > 0).astype(float)

    model = NumpyLSTM(input_dim=2, hidden_dim=8, task="classification", seed=42)
    model.fit(X, y, epochs=15, batch_size=10)
    preds_before = model.predict(X)

    ckpt = tmp_path / "lstm_test.npz"
    model.save(ckpt)
    loaded = NumpyLSTM.load(ckpt)
    preds_after = loaded.predict(X)

    assert np.allclose(preds_before, preds_after)


def test_forecasting_pipeline_trains_all_three_models():
    clean_ts, _ = clean_timeseries_data(generate_raw_timeseries(seed=42))
    results = train_and_evaluate_forecasters(
        clean_ts, country="India", window=14, horizon=14, save_models=False
    )

    for model_name in ("Linear Regression", "Random Forest", "LSTM"):
        assert model_name in results["metrics"]
        assert results["metrics"][model_name]["rmse"] >= 0.0
        assert len(results["future_forecast"][model_name]) == 14
        assert all(val >= 0.0 for val in results["future_forecast"][model_name])


def test_patient_models_and_single_prediction(tmp_path):
    clean_pat, _ = clean_patient_data(generate_raw_patients(n_patients=600, seed=42))
    results = train_and_evaluate_patient_models(clean_pat, save_models=True)

    for model_name in ("Linear Regression", "Random Forest", "LSTM", "Ensemble"):
        acc = results["metrics"][model_name]["accuracy"]
        assert acc > 0.70, f"Unexpectedly low accuracy for {model_name}: {acc}"

    identifier = PatientIdentifier.load()
    pred = identifier.predict_patient(
        {
            "age": 62,
            "gender": "Male",
            "fever_temp_c": 39.0,
            "cough": 1,
            "fatigue": 1,
            "shortness_of_breath": 1,
            "loss_of_taste_smell": 1,
            "sore_throat": 1,
            "oxygen_saturation_spo2": 91.0,
            "heart_rate_bpm": 105,
            "comorbidity_count": 2,
            "days_since_onset": 5,
            "vaccination_doses": 1,
            "prior_exposure": 1,
        }
    )
    assert pred["covid_positive_predicted"] is True
    assert 0.0 <= pred["ensemble_probability"] <= 1.0
