"""Patient COVID-19 identification using Linear Regression, Random Forest, and LSTM."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    OUTPUT_MODELS_DIR,
    PATIENT_SEQUENCE_FEATURES,
    PATIENT_TABULAR_FEATURES,
    RANDOM_SEED,
    ensure_directories,
)
from src.models.lstm_numpy import NumpyLSTM

logger = logging.getLogger(__name__)


def _classification_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5
) -> Dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, and confusion matrix."""
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(y_true, preds).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "confusion_matrix": cm,
    }


def _build_patient_sequences(seq_values: np.ndarray) -> np.ndarray:
    """Convert (N, 5) daily symptom scores into (N, 5, 2) [score, step_delta] sequences."""
    n_samples, seq_len = seq_values.shape
    deltas = np.zeros_like(seq_values)
    deltas[:, 1:] = seq_values[:, 1:] - seq_values[:, :-1]
    return np.stack([seq_values / 10.0, deltas / 5.0], axis=-1).reshape(
        n_samples, seq_len, 2
    )


def train_and_evaluate_patient_models(
    clean_pat: pd.DataFrame,
    save_models: bool = True,
) -> Dict[str, Any]:
    """Train Linear Regression, Random Forest, and LSTM to identify COVID-19 patients."""
    ensure_directories()

    X_tab = clean_pat[PATIENT_TABULAR_FEATURES].to_numpy(dtype=float)
    X_seq_raw = clean_pat[PATIENT_SEQUENCE_FEATURES].to_numpy(dtype=float)
    X_seq = _build_patient_sequences(X_seq_raw)
    y = clean_pat["covid_positive"].to_numpy(dtype=int)

    indices = np.arange(len(clean_pat))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )

    X_tab_train, X_tab_test = X_tab[train_idx], X_tab[test_idx]
    X_seq_train, X_seq_test = X_seq[train_idx], X_seq[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # 1. Linear Regression (continuous risk estimator thresholded at 0.5)
    tab_scaler = StandardScaler()
    X_tab_train_scaled = tab_scaler.fit_transform(X_tab_train)
    X_tab_test_scaled = tab_scaler.transform(X_tab_test)

    lr_clf = LinearRegression()
    lr_clf.fit(X_tab_train_scaled, y_train.astype(float))
    lr_probs_test = np.clip(lr_clf.predict(X_tab_test_scaled), 0.0, 1.0)

    # 2. Random Forest Classifier
    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf_clf.fit(X_tab_train, y_train)
    rf_probs_test = rf_clf.predict_proba(X_tab_test)[:, 1]

    # 3. Pure-NumPy LSTM Binary Classifier on 5-day symptom trajectory
    val_cut = int(len(X_seq_train) * 0.85)
    lstm_clf = NumpyLSTM(
        input_dim=2,
        hidden_dim=20,
        task="classification",
        lr=0.01,
        seed=RANDOM_SEED,
    )
    lstm_history = lstm_clf.fit(
        X_seq_train[:val_cut],
        y_train[:val_cut].astype(float),
        epochs=70,
        batch_size=32,
        X_val=X_seq_train[val_cut:],
        y_val=y_train[val_cut:].astype(float),
    )
    lstm_probs_test = lstm_clf.predict(X_seq_test)

    # Ensemble average across all three models
    ensemble_probs_test = (
        0.25 * lr_probs_test + 0.45 * rf_probs_test + 0.30 * lstm_probs_test
    )

    metrics = {
        "Linear Regression": _classification_metrics(y_test, lr_probs_test),
        "Random Forest": _classification_metrics(y_test, rf_probs_test),
        "LSTM": _classification_metrics(y_test, lstm_probs_test),
        "Ensemble": _classification_metrics(y_test, ensemble_probs_test),
    }

    feature_importance = sorted(
        [
            {"feature": feat, "importance": round(float(imp), 4)}
            for feat, imp in zip(PATIENT_TABULAR_FEATURES, rf_clf.feature_importances_)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )

    if save_models:
        joblib.dump(
            {"model": lr_clf, "scaler": tab_scaler},
            OUTPUT_MODELS_DIR / "patient_linear_regression.joblib",
        )
        joblib.dump(rf_clf, OUTPUT_MODELS_DIR / "patient_random_forest.joblib")
        lstm_clf.save(OUTPUT_MODELS_DIR / "patient_lstm.npz")
        logger.info("Saved patient identification models to %s", OUTPUT_MODELS_DIR)

    return {
        "metrics": metrics,
        "feature_importance": feature_importance,
        "lstm_history": lstm_history,
        "test_size": int(len(y_test)),
        "test_positive_count": int(y_test.sum()),
    }


class PatientIdentifier:
    """Loaded ensemble of Linear Regression, Random Forest, and LSTM for patient screening."""

    def __init__(
        self,
        lr_model: LinearRegression,
        lr_scaler: StandardScaler,
        rf_model: RandomForestClassifier,
        lstm_model: NumpyLSTM,
    ) -> None:
        self.lr_model = lr_model
        self.lr_scaler = lr_scaler
        self.rf_model = rf_model
        self.lstm_model = lstm_model

    @classmethod
    def load(cls, models_dir: Path = OUTPUT_MODELS_DIR) -> "PatientIdentifier":
        """Load trained Linear Regression, Random Forest, and LSTM patient models."""
        lr_bundle = joblib.load(models_dir / "patient_linear_regression.joblib")
        rf_model = joblib.load(models_dir / "patient_random_forest.joblib")
        lstm_model = NumpyLSTM.load(models_dir / "patient_lstm.npz")
        return cls(
            lr_model=lr_bundle["model"],
            lr_scaler=lr_bundle["scaler"],
            rf_model=rf_model,
            lstm_model=lstm_model,
        )

    @staticmethod
    def prepare_single_patient(patient: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """Normalize a single patient dictionary into tabular and 5-day sequence arrays."""
        gender_str = str(patient.get("gender", "Male")).strip().lower()
        gender_encoded = 0 if gender_str.startswith("m") else (1 if gender_str.startswith("f") else 2)

        age = float(patient.get("age", 35))
        temp = float(patient.get("fever_temp_c", 37.0))
        cough = int(patient.get("cough", 0))
        fatigue = int(patient.get("fatigue", 0))
        sob = int(patient.get("shortness_of_breath", 0))
        loss_taste = int(patient.get("loss_of_taste_smell", 0))
        sore_throat = int(patient.get("sore_throat", 0))
        spo2 = float(patient.get("oxygen_saturation_spo2", 98.0))
        hr = float(patient.get("heart_rate_bpm", 76.0))
        comorbidities = int(patient.get("comorbidity_count", 0))
        days_onset = int(patient.get("days_since_onset", 3))
        vax_doses = int(patient.get("vaccination_doses", 2))
        prior_exp = int(patient.get("prior_exposure", 0))

        fever_severity = max(0.0, temp - 37.2)
        hypoxia_flag = int(spo2 < 94.0)
        symptom_count = (
            int(temp >= 37.5) + cough + fatigue + sob + loss_taste + sore_throat
        )

        # Use explicit 5-day sequence if supplied; otherwise derive progression from current clinical state
        if all(k in patient for k in PATIENT_SEQUENCE_FEATURES):
            seq_5d = np.array(
                [float(patient[k]) for k in PATIENT_SEQUENCE_FEATURES], dtype=float
            )
        else:
            current_load = min(
                9.5,
                1.2
                + 1.1 * symptom_count
                + 1.3 * fever_severity
                + 1.8 * sob
                + 1.5 * loss_taste,
            )
            start_load = max(0.5, current_load * 0.42)
            seq_5d = np.linspace(start_load, current_load, 5).round(2)

        days_x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
        seq_centered = seq_5d - seq_5d.mean()
        slope = float((seq_centered @ days_x) / np.sum(days_x**2))

        tab_vector = np.array(
            [
                age,
                gender_encoded,
                temp,
                cough,
                fatigue,
                sob,
                loss_taste,
                sore_throat,
                spo2,
                hr,
                comorbidities,
                days_onset,
                vax_doses,
                prior_exp,
                fever_severity,
                hypoxia_flag,
                symptom_count,
                slope,
            ],
            dtype=float,
        ).reshape(1, -1)

        seq_tensor = _build_patient_sequences(seq_5d.reshape(1, 5))
        enriched = {
            **patient,
            "fever_severity": round(fever_severity, 2),
            "hypoxia_flag": hypoxia_flag,
            "symptom_count": symptom_count,
            "symptom_trend_slope": round(slope, 3),
            "oxygen_saturation_spo2": spo2,
            "fever_temp_c": temp,
            "shortness_of_breath": sob,
            "loss_of_taste_smell": loss_taste,
            "age": age,
            "comorbidity_count": comorbidities,
        }
        return tab_vector, seq_tensor, enriched

    def predict_patient(self, patient: Dict[str, Any]) -> Dict[str, Any]:
        """Predict COVID-19 positivity probabilities from LR, RF, and LSTM models."""
        tab_vec, seq_ten, enriched = self.prepare_single_patient(patient)

        lr_prob = float(
            np.clip(self.lr_model.predict(self.lr_scaler.transform(tab_vec))[0], 0.0, 1.0)
        )
        rf_prob = float(self.rf_model.predict_proba(tab_vec)[0, 1])
        lstm_prob = float(self.lstm_model.predict(seq_ten)[0])

        ensemble_prob = 0.25 * lr_prob + 0.45 * rf_prob + 0.30 * lstm_prob
        is_positive = ensemble_prob >= 0.5

        return {
            "covid_positive_predicted": bool(is_positive),
            "ensemble_probability": round(ensemble_prob, 4),
            "model_probabilities": {
                "Linear Regression": round(lr_prob, 4),
                "Random Forest": round(rf_prob, 4),
                "LSTM": round(lstm_prob, 4),
            },
            "clinical_summary": {
                "age": enriched["age"],
                "fever_temp_c": enriched["fever_temp_c"],
                "oxygen_saturation_spo2": enriched["oxygen_saturation_spo2"],
                "symptom_count": enriched["symptom_count"],
                "hypoxia_flag": bool(enriched["hypoxia_flag"]),
                "shortness_of_breath": bool(enriched["shortness_of_breath"]),
                "loss_of_taste_smell": bool(enriched["loss_of_taste_smell"]),
                "comorbidity_count": enriched["comorbidity_count"],
            },
        }
