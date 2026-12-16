"""Tests for authentication, role protection, patient intake, and Admin live world map."""

import uuid

import pytest
from fastapi.testclient import TestClient

from app import database as db_mod
from app.main import app


@pytest.fixture()
def isolated_client(tmp_path, monkeypatch):
    test_db_name = f"covid_tracer_test_{uuid.uuid4().hex[:10]}"
    secret_file = tmp_path / ".session_secret"
    monkeypatch.setattr(db_mod, "MONGODB_DB_NAME", test_db_name)
    monkeypatch.setattr("app.auth.SECRET_FILE", secret_file)

    try:
        with TestClient(app) as client:
            yield client
    finally:
        db_mod.get_client().drop_database(test_db_name)


def test_patient_signup_enforces_patient_role_and_blocks_admin_routes(isolated_client):
    # Even if an attacker tries to send role='admin', public signup creates a patient only
    resp = isolated_client.post(
        "/api/auth/signup",
        json={
            "full_name": "Test Patient",
            "email": "test.patient@example.com",
            "password": "Password123!",
            "role": "admin",
            "age": 48,
            "gender": "Female",
            "country": "India",
            "city": "Pune",
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    assert data["user"]["role"] == "patient"
    assert data["redirect"] == "/patient"

    # Patient must NOT be able to access Admin world map, alerts, or registered patients
    assert isolated_client.get("/api/admin/world-map").status_code == 403
    assert isolated_client.get("/api/admin/alerts").status_code == 403
    assert isolated_client.get("/api/admin/patients").status_code == 403

    # Patient cannot log into admin-login endpoint
    admin_login = isolated_client.post(
        "/api/auth/admin-login",
        json={"email": "test.patient@example.com", "password": "Password123!"},
    )
    assert admin_login.status_code == 403

    # Admin registration without valid invite code is rejected
    reg_attempt = isolated_client.post(
        "/api/auth/admin-register",
        json={
            "full_name": "Rogue Admin",
            "email": "rogue@example.com",
            "password": "Password123!",
            "invite_code": "guess123",
        },
    )
    assert reg_attempt.status_code == 403


def test_severe_patient_screening_escalates_to_admin_world_map(isolated_client):
    # 1. Patient signs up
    signup = isolated_client.post(
        "/api/auth/signup",
        json={
            "full_name": "Asha Nair",
            "email": "asha@example.com",
            "password": "Password123!",
            "age": 66,
            "gender": "Female",
            "country": "France",
            "city": "Lyon",
            "vaccination_doses": 1,
            "comorbidity_count": 2,
        },
    )
    assert signup.status_code == 201

    # 2. Patient submits severe symptoms
    screen = isolated_client.post(
        "/api/patient/screen",
        json={
            "chief_problem": "High fever, severe breathlessness and low oxygen",
            "country": "France",
            "city": "Lyon",
            "fever_temp_c": 39.3,
            "oxygen_saturation_spo2": 89.0,
            "heart_rate_bpm": 114,
            "days_since_onset": 5,
            "prior_exposure": 1,
            "cough": 1,
            "fatigue": 1,
            "shortness_of_breath": 1,
            "loss_of_taste_smell": 1,
            "sore_throat": 1,
        },
    )
    assert screen.status_code == 200
    s_data = screen.json()["screening"]
    assert s_data["risk_tier"] == "CRITICAL"
    assert s_data["is_severe_alert"] is True
    assert len(s_data["precautions"]) >= 3

    # 3. Logout and login as Admin
    isolated_client.post("/api/auth/logout")
    admin_res = isolated_client.post(
        "/api/auth/admin-login",
        json={"email": "admin@covidtracer.local", "password": "Admin@Tracer2025!"},
    )
    assert admin_res.status_code == 200
    assert admin_res.json()["redirect"] == "/admin"

    # 4. Verify severe France alert appears on Admin World Map (RED), Alerts feed, and Registered Patients
    world_map = isolated_client.get("/api/admin/world-map").json()
    assert world_map["countries"]["FRA"]["severity_color"] == "RED"
    assert world_map["countries"]["FRA"]["live_critical"] >= 1
    assert world_map["totals"]["registered_patients"] >= 2

    patients_list = isolated_client.get("/api/admin/patients").json()["patients"]
    assert any(
        p["full_name"] == "Asha Nair"
        and p["screening_count"] == 1
        and p["latest_risk_tier"] == "CRITICAL"
        for p in patients_list
    )

    alerts = isolated_client.get("/api/admin/alerts?severity=SEVERE&country_code=FRA").json()["alerts"]
    assert any(
        a["patient_name"] == "Asha Nair"
        and a["risk_tier"] == "CRITICAL"
        and a["patient_age"] == 66
        for a in alerts
    )

    # 5. Admin marks alert as DISPATCHED
    patch = isolated_client.patch(
        f"/api/admin/alerts/{s_data['id']}",
        json={"admin_status": "DISPATCHED"},
    )
    assert patch.status_code == 200
    assert patch.json()["screening"]["admin_status"] == "DISPATCHED"

    # 6. Verify cleaned datasets sync into MongoDB collections idempotently
    synced = db_mod.sync_datasets_to_mongodb()
    assert synced["world_baseline"] > 180
    assert synced["timeseries_records"] == 4386
    assert synced["patient_training_cohort"] == 2500
    assert synced["public_symptom_patterns"] == 466
