"""SQLite persistence layer for users, patient screenings, and live admin alerts."""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import DATABASE_PATH
from src.web.auth import hash_password


def _connect(db_path: Path = DATABASE_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path = DATABASE_PATH) -> None:
    """Create tables and seed protected admin account + initial global triage alerts."""
    with _connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('patient', 'admin')) DEFAULT 'patient',
                age INTEGER DEFAULT 35,
                gender TEXT DEFAULT 'Male',
                country TEXT DEFAULT 'India',
                city TEXT DEFAULT '',
                vaccination_doses INTEGER DEFAULT 2,
                comorbidity_count INTEGER DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS patient_screenings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                patient_name TEXT NOT NULL,
                country TEXT NOT NULL,
                country_code TEXT NOT NULL,
                city TEXT DEFAULT '',
                lon REAL NOT NULL,
                lat REAL NOT NULL,
                chief_problem TEXT NOT NULL,
                fever_temp_c REAL NOT NULL,
                oxygen_saturation_spo2 REAL NOT NULL,
                heart_rate_bpm REAL NOT NULL,
                days_since_onset INTEGER NOT NULL,
                prior_exposure INTEGER NOT NULL,
                cough INTEGER NOT NULL,
                fatigue INTEGER NOT NULL,
                shortness_of_breath INTEGER NOT NULL,
                loss_of_taste_smell INTEGER NOT NULL,
                sore_throat INTEGER NOT NULL,
                headache INTEGER DEFAULT 0,
                gastrointestinal INTEGER DEFAULT 0,
                running_nose INTEGER DEFAULT 0,
                symptom_notes TEXT DEFAULT '',
                lr_prob REAL NOT NULL,
                rf_prob REAL NOT NULL,
                lstm_prob REAL NOT NULL,
                ensemble_prob REAL NOT NULL,
                covid_positive_predicted INTEGER NOT NULL,
                risk_tier TEXT NOT NULL,
                is_severe_alert INTEGER NOT NULL,
                precautions_json TEXT NOT NULL,
                admin_status TEXT NOT NULL DEFAULT 'PENDING',
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
            );
            """
        )

        # Seed single protected administrator account if none exists
        admin_email = os.environ.get("COVID_TRACER_ADMIN_EMAIL", "admin@covidtracer.local").strip().lower()
        admin_password = os.environ.get("COVID_TRACER_ADMIN_PASSWORD", "Admin@Tracer2025!")
        existing_admin = conn.execute(
            "SELECT id FROM users WHERE role = 'admin' LIMIT 1"
        ).fetchone()
        now_iso = datetime.now(timezone.utc).isoformat()
        if not existing_admin:
            conn.execute(
                """
                INSERT INTO users (
                    full_name, email, password_hash, role, age, gender, country, city, created_at
                ) VALUES (?, ?, ?, 'admin', 40, 'Other', 'Global HQ', 'Command Center', ?)
                """,
                ("Chief Medical Admin", admin_email, hash_password(admin_password), now_iso),
            )

        # Seed initial demo triage cases across the globe if table is empty so live map has realistic activity
        existing_screenings = conn.execute(
            "SELECT COUNT(*) AS cnt FROM patient_screenings"
        ).fetchone()["cnt"]
        if existing_screenings == 0:
            demo_user = conn.execute(
                "SELECT id FROM users WHERE email = ?", ("demo.patient@covidtracer.local",)
            ).fetchone()
            if not demo_user:
                cur = conn.execute(
                    """
                    INSERT INTO users (
                        full_name, email, password_hash, role, age, gender, country, city, created_at
                    ) VALUES (?, ?, ?, 'patient', 52, 'Male', 'India', 'Bengaluru', ?)
                    """,
                    (
                        "Arjun Mehta",
                        "demo.patient@covidtracer.local",
                        hash_password("Patient@2025!"),
                        now_iso,
                    ),
                )
                demo_uid = cur.lastrowid
            else:
                demo_uid = demo_user["id"]

            seed_cases = [
                {
                    "patient_name": "Arjun Mehta",
                    "country": "India",
                    "country_code": "IND",
                    "city": "Bengaluru",
                    "lon": 77.59,
                    "lat": 12.97,
                    "chief_problem": "High fever for 4 days with dropping oxygen and breathlessness",
                    "fever_temp_c": 39.2,
                    "oxygen_saturation_spo2": 89.5,
                    "heart_rate_bpm": 112,
                    "days_since_onset": 5,
                    "prior_exposure": 1,
                    "cough": 1,
                    "fatigue": 1,
                    "shortness_of_breath": 1,
                    "loss_of_taste_smell": 1,
                    "sore_throat": 1,
                    "lr_prob": 0.96,
                    "rf_prob": 0.99,
                    "lstm_prob": 0.95,
                    "ensemble_prob": 0.97,
                    "covid_positive_predicted": 1,
                    "risk_tier": "CRITICAL",
                    "is_severe_alert": 1,
                    "precautions": [
                        "URGENT: Seek immediate emergency medical evaluation due to low oxygen saturation.",
                        "Monitor SpO2 continuously with a pulse oximeter; avoid physical exertion.",
                    ],
                },
                {
                    "patient_name": "Emily Carter",
                    "country": "United States",
                    "country_code": "USA",
                    "city": "Chicago",
                    "lon": -87.63,
                    "lat": 41.88,
                    "chief_problem": "Severe chest tightness, dry cough, and loss of smell",
                    "fever_temp_c": 38.9,
                    "oxygen_saturation_spo2": 91.2,
                    "heart_rate_bpm": 106,
                    "days_since_onset": 4,
                    "prior_exposure": 1,
                    "cough": 1,
                    "fatigue": 1,
                    "shortness_of_breath": 1,
                    "loss_of_taste_smell": 1,
                    "sore_throat": 0,
                    "lr_prob": 0.91,
                    "rf_prob": 0.96,
                    "lstm_prob": 0.92,
                    "ensemble_prob": 0.94,
                    "covid_positive_predicted": 1,
                    "risk_tier": "CRITICAL",
                    "is_severe_alert": 1,
                    "precautions": [
                        "URGENT: Seek immediate emergency medical evaluation due to low oxygen saturation.",
                        "Wear an N95 respirator during transport and notify clinic staff ahead.",
                    ],
                },
                {
                    "patient_name": "Lucas Silva",
                    "country": "Brazil",
                    "country_code": "BRA",
                    "city": "Sao Paulo",
                    "lon": -46.63,
                    "lat": -23.55,
                    "chief_problem": "Persistent fever, body aches, and fatigue after family exposure",
                    "fever_temp_c": 38.7,
                    "oxygen_saturation_spo2": 93.8,
                    "heart_rate_bpm": 98,
                    "days_since_onset": 4,
                    "prior_exposure": 1,
                    "cough": 1,
                    "fatigue": 1,
                    "shortness_of_breath": 0,
                    "loss_of_taste_smell": 1,
                    "sore_throat": 1,
                    "lr_prob": 0.84,
                    "rf_prob": 0.89,
                    "lstm_prob": 0.82,
                    "ensemble_prob": 0.86,
                    "covid_positive_predicted": 1,
                    "risk_tier": "HIGH",
                    "is_severe_alert": 1,
                    "precautions": [
                        "Isolate immediately in a ventilated room for 5-7 days.",
                        "Check SpO2 every 4-6 hours and confirm via RT-PCR.",
                    ],
                },
                {
                    "patient_name": "Hannah Weber",
                    "country": "Germany",
                    "country_code": "DEU",
                    "city": "Munich",
                    "lon": 11.58,
                    "lat": 48.14,
                    "chief_problem": "Mild fever, sore throat, and dry cough for 2 days",
                    "fever_temp_c": 37.9,
                    "oxygen_saturation_spo2": 96.2,
                    "heart_rate_bpm": 84,
                    "days_since_onset": 2,
                    "prior_exposure": 1,
                    "cough": 1,
                    "fatigue": 1,
                    "shortness_of_breath": 0,
                    "loss_of_taste_smell": 0,
                    "sore_throat": 1,
                    "lr_prob": 0.56,
                    "rf_prob": 0.61,
                    "lstm_prob": 0.54,
                    "ensemble_prob": 0.58,
                    "covid_positive_predicted": 1,
                    "risk_tier": "MODERATE",
                    "is_severe_alert": 0,
                    "precautions": [
                        "Self-isolate and take a confirmatory COVID-19 antigen or RT-PCR test.",
                        "Track temperature and SpO2 twice daily.",
                    ],
                },
                {
                    "patient_name": "Kenji Sato",
                    "country": "Japan",
                    "country_code": "JPN",
                    "city": "Osaka",
                    "lon": 135.50,
                    "lat": 34.69,
                    "chief_problem": "Moderate fatigue and sore throat after transit exposure",
                    "fever_temp_c": 37.8,
                    "oxygen_saturation_spo2": 96.8,
                    "heart_rate_bpm": 82,
                    "days_since_onset": 3,
                    "prior_exposure": 1,
                    "cough": 1,
                    "fatigue": 1,
                    "shortness_of_breath": 0,
                    "loss_of_taste_smell": 0,
                    "sore_throat": 1,
                    "lr_prob": 0.51,
                    "rf_prob": 0.58,
                    "lstm_prob": 0.49,
                    "ensemble_prob": 0.53,
                    "covid_positive_predicted": 1,
                    "risk_tier": "MODERATE",
                    "is_severe_alert": 0,
                    "precautions": [
                        "Wear an N95/KN95 mask indoors and confirm via rapid test.",
                        "Stay hydrated and monitor symptoms for 5 days.",
                    ],
                },
                {
                    "patient_name": "Oliver Grant",
                    "country": "United Kingdom",
                    "country_code": "GBR",
                    "city": "London",
                    "lon": -0.13,
                    "lat": 51.51,
                    "chief_problem": "Mild runny nose and occasional cough, normal temperature",
                    "fever_temp_c": 36.8,
                    "oxygen_saturation_spo2": 98.7,
                    "heart_rate_bpm": 72,
                    "days_since_onset": 1,
                    "prior_exposure": 0,
                    "cough": 1,
                    "fatigue": 0,
                    "shortness_of_breath": 0,
                    "loss_of_taste_smell": 0,
                    "sore_throat": 1,
                    "lr_prob": 0.14,
                    "rf_prob": 0.11,
                    "lstm_prob": 0.18,
                    "ensemble_prob": 0.14,
                    "covid_positive_predicted": 0,
                    "risk_tier": "LOW",
                    "is_severe_alert": 0,
                    "precautions": [
                        "Low predicted probability; continue routine monitoring for 48 hours.",
                    ],
                },
            ]

            for offset, item in enumerate(seed_cases):
                ts = (datetime.now(timezone.utc) - timedelta(minutes=35 - offset * 5)).isoformat()
                conn.execute(
                    """
                    INSERT INTO patient_screenings (
                        user_id, patient_name, country, country_code, city, lon, lat,
                        chief_problem, fever_temp_c, oxygen_saturation_spo2, heart_rate_bpm,
                        days_since_onset, prior_exposure, cough, fatigue, shortness_of_breath,
                        loss_of_taste_smell, sore_throat, lr_prob, rf_prob, lstm_prob,
                        ensemble_prob, covid_positive_predicted, risk_tier, is_severe_alert,
                        precautions_json, admin_status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
                    """,
                    (
                        demo_uid,
                        item["patient_name"],
                        item["country"],
                        item["country_code"],
                        item["city"],
                        item["lon"],
                        item["lat"],
                        item["chief_problem"],
                        item["fever_temp_c"],
                        item["oxygen_saturation_spo2"],
                        item["heart_rate_bpm"],
                        item["days_since_onset"],
                        item["prior_exposure"],
                        item["cough"],
                        item["fatigue"],
                        item["shortness_of_breath"],
                        item["loss_of_taste_smell"],
                        item["sore_throat"],
                        item["lr_prob"],
                        item["rf_prob"],
                        item["lstm_prob"],
                        item["ensemble_prob"],
                        item["covid_positive_predicted"],
                        item["risk_tier"],
                        item["is_severe_alert"],
                        json.dumps(item["precautions"]),
                        ts,
                    ),
                )


def create_user(
    full_name: str,
    email: str,
    password: str,
    role: str = "patient",
    age: int = 35,
    gender: str = "Male",
    country: str = "India",
    city: str = "",
    vaccination_doses: int = 2,
    comorbidity_count: int = 0,
    db_path: Path = DATABASE_PATH,
) -> Dict[str, Any]:
    """Insert a new user record and return its public dictionary."""
    clean_email = email.strip().lower()
    now_iso = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO users (
                full_name, email, password_hash, role, age, gender, country, city,
                vaccination_doses, comorbidity_count, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                full_name.strip(),
                clean_email,
                hash_password(password),
                role,
                int(age),
                gender,
                country.strip(),
                city.strip(),
                int(vaccination_doses),
                int(comorbidity_count),
                now_iso,
            ),
        )
        row = conn.execute("SELECT * FROM users WHERE id = ?", (cur.lastrowid,)).fetchone()
        return _user_row_to_dict(row)


def get_user_by_email(email: str, db_path: Path = DATABASE_PATH) -> Optional[Dict[str, Any]]:
    """Fetch user record (including password_hash) by normalized email."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM users WHERE email = ?", (email.strip().lower(),)
        ).fetchone()
        return dict(row) if row else None


def get_user_by_id(user_id: int, db_path: Path = DATABASE_PATH) -> Optional[Dict[str, Any]]:
    """Fetch public user profile by id."""
    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
        return _user_row_to_dict(row) if row else None


def _user_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d.pop("password_hash", None)
    return d


def insert_screening(record: Dict[str, Any], db_path: Path = DATABASE_PATH) -> Dict[str, Any]:
    """Persist a patient questionnaire & ML screening result."""
    now_iso = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO patient_screenings (
                user_id, patient_name, country, country_code, city, lon, lat,
                chief_problem, fever_temp_c, oxygen_saturation_spo2, heart_rate_bpm,
                days_since_onset, prior_exposure, cough, fatigue, shortness_of_breath,
                loss_of_taste_smell, sore_throat, headache, gastrointestinal, running_nose,
                symptom_notes, lr_prob, rf_prob, lstm_prob, ensemble_prob,
                covid_positive_predicted, risk_tier, is_severe_alert, precautions_json,
                admin_status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?)
            """,
            (
                record["user_id"],
                record["patient_name"],
                record["country"],
                record["country_code"],
                record.get("city", ""),
                float(record["lon"]),
                float(record["lat"]),
                record["chief_problem"],
                float(record["fever_temp_c"]),
                float(record["oxygen_saturation_spo2"]),
                float(record["heart_rate_bpm"]),
                int(record["days_since_onset"]),
                int(record["prior_exposure"]),
                int(record["cough"]),
                int(record["fatigue"]),
                int(record["shortness_of_breath"]),
                int(record["loss_of_taste_smell"]),
                int(record["sore_throat"]),
                int(record.get("headache", 0)),
                int(record.get("gastrointestinal", 0)),
                int(record.get("running_nose", 0)),
                record.get("symptom_notes", ""),
                float(record["lr_prob"]),
                float(record["rf_prob"]),
                float(record["lstm_prob"]),
                float(record["ensemble_prob"]),
                int(record["covid_positive_predicted"]),
                record["risk_tier"],
                int(record["is_severe_alert"]),
                json.dumps(record["precautions"]),
                now_iso,
            ),
        )
        row = conn.execute(
            """
            SELECT ps.*, u.email AS patient_email, u.age AS patient_age, u.gender AS patient_gender,
                   u.vaccination_doses, u.comorbidity_count
            FROM patient_screenings ps
            LEFT JOIN users u ON ps.user_id = u.id
            WHERE ps.id = ?
            """,
            (cur.lastrowid,),
        ).fetchone()
        return _screening_row_to_dict(row)


def list_patient_screenings(user_id: int, db_path: Path = DATABASE_PATH) -> List[Dict[str, Any]]:
    """Return all screenings submitted by a specific patient, newest first."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM patient_screenings WHERE user_id = ? ORDER BY id DESC",
            (user_id,),
        ).fetchall()
        return [_screening_row_to_dict(r) for r in rows]


def list_registered_patients(db_path: Path = DATABASE_PATH) -> List[Dict[str, Any]]:
    """Return all registered patient accounts with screening count and latest risk tier."""
    query = """
        SELECT u.id, u.full_name, u.email, u.role, u.age, u.gender, u.country, u.city,
               u.vaccination_doses, u.comorbidity_count, u.created_at,
               COUNT(ps.id) AS screening_count,
               (
                   SELECT ps2.risk_tier
                   FROM patient_screenings ps2
                   WHERE ps2.user_id = u.id
                   ORDER BY ps2.id DESC
                   LIMIT 1
               ) AS latest_risk_tier
        FROM users u
        LEFT JOIN patient_screenings ps ON ps.user_id = u.id
        WHERE u.role = 'patient'
        GROUP BY u.id
        ORDER BY u.id DESC
    """
    with _connect(db_path) as conn:
        rows = conn.execute(query).fetchall()
        return [dict(r) for r in rows]


def list_all_screenings(
    only_alerts: bool = False, db_path: Path = DATABASE_PATH
) -> List[Dict[str, Any]]:
    """Return screenings with full patient demographics for Admin triage."""
    query = """
        SELECT ps.*, u.email AS patient_email, u.age AS patient_age, u.gender AS patient_gender,
               u.vaccination_doses, u.comorbidity_count
        FROM patient_screenings ps
        LEFT JOIN users u ON ps.user_id = u.id
    """
    if only_alerts:
        query += " WHERE ps.risk_tier IN ('CRITICAL', 'HIGH', 'MODERATE')"
    query += " ORDER BY ps.is_severe_alert DESC, ps.id DESC"
    with _connect(db_path) as conn:
        rows = conn.execute(query).fetchall()
        return [_screening_row_to_dict(r) for r in rows]


def update_screening_admin_status(
    screening_id: int, new_status: str, db_path: Path = DATABASE_PATH
) -> Optional[Dict[str, Any]]:
    """Update triage status ('PENDING', 'REVIEWED', 'DISPATCHED') for a screening."""
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE patient_screenings SET admin_status = ? WHERE id = ?",
            (new_status, screening_id),
        )
        row = conn.execute(
            """
            SELECT ps.*, u.email AS patient_email, u.age AS patient_age, u.gender AS patient_gender,
                   u.vaccination_doses, u.comorbidity_count
            FROM patient_screenings ps
            LEFT JOIN users u ON ps.user_id = u.id
            WHERE ps.id = ?
            """,
            (screening_id,),
        ).fetchone()
        return _screening_row_to_dict(row) if row else None


def _screening_row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["precautions"] = json.loads(d.pop("precautions_json", "[]"))
    d["covid_positive_predicted"] = bool(d["covid_positive_predicted"])
    d["is_severe_alert"] = bool(d["is_severe_alert"])
    return d
