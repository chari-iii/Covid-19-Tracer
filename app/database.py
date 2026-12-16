"""MongoDB persistence layer for users, patient screenings, and live admin alerts."""

from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

import pandas as pd
from pymongo import ASCENDING, DESCENDING, MongoClient, ReturnDocument, ReplaceOne
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError

from app.auth import hash_password
from src.config import (
    CLEAN_PATIENTS_PATH,
    CLEAN_TIMESERIES_PATH,
    MONGODB_DB_NAME,
    MONGODB_URI,
    PUBLIC_SYMPTOMS_CLEAN_PATH,
    WORLD_MAP_BASELINE_PATH,
)

_CLIENT_CACHE: Dict[str, MongoClient] = {}


class DuplicateEmailError(Exception):
    """Raised when attempting to register an email that already exists."""


def get_client(uri: str = MONGODB_URI) -> MongoClient:
    """Return a cached thread-safe MongoClient instance for the given URI."""
    client = _CLIENT_CACHE.get(uri)
    if client is None:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        _CLIENT_CACHE[uri] = client
    return client


def get_db(
    db_name: Optional[str] = None,
    uri: Optional[str] = None,
) -> Database:
    """Return the configured MongoDB database handle."""
    resolved_uri = uri or MONGODB_URI
    resolved_name = db_name or MONGODB_DB_NAME
    return get_client(resolved_uri)[resolved_name]


def _next_sequence(db: Database, counter_name: str) -> int:
    """Atomically increment and return an integer sequence ID for a collection."""
    doc = db["counters"].find_one_and_update(
        {"_id": counter_name},
        {"$inc": {"seq": 1}},
        upsert=True,
        return_document=ReturnDocument.AFTER,
    )
    return int(doc["seq"])


def init_db(
    db_name: Optional[str] = None,
    uri: Optional[str] = None,
) -> None:
    """Ensure indexes exist and seed protected admin account + initial triage alerts."""
    db = get_db(db_name=db_name, uri=uri)
    users_col = db["users"]
    screenings_col = db["patient_screenings"]

    users_col.create_index([("email", ASCENDING)], unique=True)
    users_col.create_index([("id", ASCENDING)], unique=True)
    screenings_col.create_index([("id", ASCENDING)], unique=True)
    screenings_col.create_index([("user_id", ASCENDING), ("id", DESCENDING)])
    screenings_col.create_index([("is_severe_alert", DESCENDING), ("id", DESCENDING)])

    now_iso = datetime.now(timezone.utc).isoformat()

    # Seed single protected administrator account if none exists
    admin_email = (
        os.environ.get("COVID_TRACER_ADMIN_EMAIL", "admin@covidtracer.local")
        .strip()
        .lower()
    )
    admin_password = os.environ.get("COVID_TRACER_ADMIN_PASSWORD", "Admin@Tracer2025!")
    if not users_col.find_one({"role": "admin"}):
        users_col.insert_one(
            {
                "id": _next_sequence(db, "users"),
                "full_name": "Chief Medical Admin",
                "email": admin_email,
                "password_hash": hash_password(admin_password),
                "role": "admin",
                "age": 40,
                "gender": "Other",
                "country": "Global HQ",
                "city": "Command Center",
                "vaccination_doses": 3,
                "comorbidity_count": 0,
                "created_at": now_iso,
            }
        )

    # Seed initial demo triage cases across the globe if screenings collection is empty
    if screenings_col.count_documents({}) == 0:
        demo_user = users_col.find_one({"email": "demo.patient@covidtracer.local"})
        if not demo_user:
            demo_uid = _next_sequence(db, "users")
            users_col.insert_one(
                {
                    "id": demo_uid,
                    "full_name": "Arjun Mehta",
                    "email": "demo.patient@covidtracer.local",
                    "password_hash": hash_password("Patient@2025!"),
                    "role": "patient",
                    "age": 52,
                    "gender": "Male",
                    "country": "India",
                    "city": "Bengaluru",
                    "vaccination_doses": 2,
                    "comorbidity_count": 1,
                    "created_at": now_iso,
                }
            )
        else:
            demo_uid = int(demo_user["id"])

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
                "heart_rate_bpm": 112.0,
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
                "covid_positive_predicted": True,
                "risk_tier": "CRITICAL",
                "is_severe_alert": True,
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
                "heart_rate_bpm": 106.0,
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
                "covid_positive_predicted": True,
                "risk_tier": "CRITICAL",
                "is_severe_alert": True,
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
                "heart_rate_bpm": 98.0,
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
                "covid_positive_predicted": True,
                "risk_tier": "HIGH",
                "is_severe_alert": True,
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
                "heart_rate_bpm": 84.0,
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
                "covid_positive_predicted": True,
                "risk_tier": "MODERATE",
                "is_severe_alert": False,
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
                "heart_rate_bpm": 82.0,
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
                "covid_positive_predicted": True,
                "risk_tier": "MODERATE",
                "is_severe_alert": False,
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
                "heart_rate_bpm": 72.0,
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
                "covid_positive_predicted": False,
                "risk_tier": "LOW",
                "is_severe_alert": False,
                "precautions": [
                    "Low predicted probability; continue routine monitoring for 48 hours.",
                ],
            },
        ]

        docs = []
        for offset, item in enumerate(seed_cases):
            ts = (datetime.now(timezone.utc) - timedelta(minutes=35 - offset * 5)).isoformat()
            docs.append(
                {
                    "id": _next_sequence(db, "patient_screenings"),
                    "user_id": demo_uid,
                    "patient_name": item["patient_name"],
                    "country": item["country"],
                    "country_code": item["country_code"],
                    "city": item["city"],
                    "lon": item["lon"],
                    "lat": item["lat"],
                    "chief_problem": item["chief_problem"],
                    "fever_temp_c": item["fever_temp_c"],
                    "oxygen_saturation_spo2": item["oxygen_saturation_spo2"],
                    "heart_rate_bpm": item["heart_rate_bpm"],
                    "days_since_onset": item["days_since_onset"],
                    "prior_exposure": item["prior_exposure"],
                    "cough": item["cough"],
                    "fatigue": item["fatigue"],
                    "shortness_of_breath": item["shortness_of_breath"],
                    "loss_of_taste_smell": item["loss_of_taste_smell"],
                    "sore_throat": item["sore_throat"],
                    "headache": 0,
                    "gastrointestinal": 0,
                    "running_nose": 0,
                    "symptom_notes": "",
                    "lr_prob": item["lr_prob"],
                    "rf_prob": item["rf_prob"],
                    "lstm_prob": item["lstm_prob"],
                    "ensemble_prob": item["ensemble_prob"],
                    "covid_positive_predicted": item["covid_positive_predicted"],
                    "risk_tier": item["risk_tier"],
                    "is_severe_alert": item["is_severe_alert"],
                    "precautions": item["precautions"],
                    "admin_status": "PENDING",
                    "created_at": ts,
                }
            )
        screenings_col.insert_many(docs)


def _clean_doc(doc: Optional[Dict[str, Any]], strip_password: bool = True) -> Optional[Dict[str, Any]]:
    if not doc:
        return None
    cleaned = {k: v for k, v in doc.items() if k != "_id"}
    if strip_password:
        cleaned.pop("password_hash", None)
    return cleaned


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
) -> Dict[str, Any]:
    """Insert a new user document into MongoDB and return its public dictionary."""
    db = get_db()
    clean_email = email.strip().lower()
    now_iso = datetime.now(timezone.utc).isoformat()
    doc = {
        "id": _next_sequence(db, "users"),
        "full_name": full_name.strip(),
        "email": clean_email,
        "password_hash": hash_password(password),
        "role": role,
        "age": int(age),
        "gender": gender,
        "country": country.strip(),
        "city": city.strip(),
        "vaccination_doses": int(vaccination_doses),
        "comorbidity_count": int(comorbidity_count),
        "created_at": now_iso,
    }
    try:
        db["users"].insert_one(doc)
    except DuplicateKeyError as exc:
        raise DuplicateEmailError("An account with this email already exists.") from exc
    return _clean_doc(doc, strip_password=True)  # type: ignore[return-value]


def get_user_by_email(email: str) -> Optional[Dict[str, Any]]:
    """Fetch user document (including password_hash) by normalized email."""
    db = get_db()
    doc = db["users"].find_one({"email": email.strip().lower()})
    return _clean_doc(doc, strip_password=False)


def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Fetch public user profile by integer id."""
    db = get_db()
    doc = db["users"].find_one({"id": int(user_id)})
    return _clean_doc(doc, strip_password=True)


def _enrich_screenings(db: Database, docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Attach patient demographic fields from users collection onto screening documents."""
    if not docs:
        return []
    user_ids = list({int(d["user_id"]) for d in docs})
    users_by_id = {
        int(u["id"]): u
        for u in db["users"].find({"id": {"$in": user_ids}})
    }
    enriched: List[Dict[str, Any]] = []
    for raw in docs:
        item = _clean_doc(raw, strip_password=False) or {}
        u = users_by_id.get(int(item["user_id"]))
        if u:
            item["patient_email"] = u.get("email")
            item["patient_age"] = u.get("age")
            item["patient_gender"] = u.get("gender")
            item["vaccination_doses"] = u.get("vaccination_doses")
            item["comorbidity_count"] = u.get("comorbidity_count")
        item["covid_positive_predicted"] = bool(item.get("covid_positive_predicted", False))
        item["is_severe_alert"] = bool(item.get("is_severe_alert", False))
        enriched.append(item)
    return enriched


def insert_screening(record: Dict[str, Any]) -> Dict[str, Any]:
    """Persist a patient questionnaire & ML screening result into MongoDB."""
    db = get_db()
    now_iso = datetime.now(timezone.utc).isoformat()
    doc = {
        "id": _next_sequence(db, "patient_screenings"),
        "user_id": int(record["user_id"]),
        "patient_name": record["patient_name"],
        "country": record["country"],
        "country_code": record["country_code"],
        "city": record.get("city", ""),
        "lon": float(record["lon"]),
        "lat": float(record["lat"]),
        "chief_problem": record["chief_problem"],
        "fever_temp_c": float(record["fever_temp_c"]),
        "oxygen_saturation_spo2": float(record["oxygen_saturation_spo2"]),
        "heart_rate_bpm": float(record["heart_rate_bpm"]),
        "days_since_onset": int(record["days_since_onset"]),
        "prior_exposure": int(record["prior_exposure"]),
        "cough": int(record["cough"]),
        "fatigue": int(record["fatigue"]),
        "shortness_of_breath": int(record["shortness_of_breath"]),
        "loss_of_taste_smell": int(record["loss_of_taste_smell"]),
        "sore_throat": int(record["sore_throat"]),
        "headache": int(record.get("headache", 0)),
        "gastrointestinal": int(record.get("gastrointestinal", 0)),
        "running_nose": int(record.get("running_nose", 0)),
        "symptom_notes": record.get("symptom_notes", ""),
        "lr_prob": float(record["lr_prob"]),
        "rf_prob": float(record["rf_prob"]),
        "lstm_prob": float(record["lstm_prob"]),
        "ensemble_prob": float(record["ensemble_prob"]),
        "covid_positive_predicted": bool(record["covid_positive_predicted"]),
        "risk_tier": record["risk_tier"],
        "is_severe_alert": bool(record["is_severe_alert"]),
        "precautions": list(record["precautions"]),
        "admin_status": "PENDING",
        "created_at": now_iso,
    }
    db["patient_screenings"].insert_one(doc)
    return _enrich_screenings(db, [doc])[0]


def list_patient_screenings(user_id: int) -> List[Dict[str, Any]]:
    """Return all screenings submitted by a specific patient, newest first."""
    db = get_db()
    docs = list(
        db["patient_screenings"]
        .find({"user_id": int(user_id)})
        .sort("id", DESCENDING)
    )
    return _enrich_screenings(db, docs)


def list_registered_patients() -> List[Dict[str, Any]]:
    """Return all registered patient accounts with screening count and latest risk tier."""
    db = get_db()
    patients = list(db["users"].find({"role": "patient"}).sort("id", DESCENDING))
    if not patients:
        return []

    user_ids = [int(p["id"]) for p in patients]
    screenings = list(
        db["patient_screenings"]
        .find({"user_id": {"$in": user_ids}})
        .sort("id", DESCENDING)
    )
    counts: Dict[int, int] = {}
    latest_tier: Dict[int, str] = {}
    for s in screenings:
        uid = int(s["user_id"])
        counts[uid] = counts.get(uid, 0) + 1
        if uid not in latest_tier:
            latest_tier[uid] = s["risk_tier"]

    result: List[Dict[str, Any]] = []
    for p in patients:
        clean = _clean_doc(p, strip_password=True) or {}
        uid = int(clean["id"])
        clean["screening_count"] = counts.get(uid, 0)
        clean["latest_risk_tier"] = latest_tier.get(uid)
        result.append(clean)
    return result


def list_all_screenings(only_alerts: bool = False) -> List[Dict[str, Any]]:
    """Return screenings with full patient demographics for Admin triage."""
    db = get_db()
    filt: Dict[str, Any] = {}
    if only_alerts:
        filt["risk_tier"] = {"$in": ["CRITICAL", "HIGH", "MODERATE"]}
    docs = list(
        db["patient_screenings"]
        .find(filt)
        .sort([("is_severe_alert", DESCENDING), ("id", DESCENDING)])
    )
    return _enrich_screenings(db, docs)


def update_screening_admin_status(
    screening_id: int, new_status: str
) -> Optional[Dict[str, Any]]:
    """Update triage status ('PENDING', 'REVIEWED', 'DISPATCHED') for a screening."""
    db = get_db()
    updated = db["patient_screenings"].find_one_and_update(
        {"id": int(screening_id)},
        {"$set": {"admin_status": new_status}},
        return_document=ReturnDocument.AFTER,
    )
    if not updated:
        return None
    return _enrich_screenings(db, [updated])[0]


def sync_datasets_to_mongodb(
    db_name: Optional[str] = None,
    uri: Optional[str] = None,
) -> Dict[str, int]:
    """Sync cleaned COVID-19 datasets from data/processed/ into MongoDB collections."""
    db = get_db(db_name=db_name, uri=uri)
    synced: Dict[str, int] = {}

    if WORLD_MAP_BASELINE_PATH.exists():
        world_df = pd.read_csv(WORLD_MAP_BASELINE_PATH).fillna("")
        col = db["world_baseline"]
        col.create_index([("iso_code", ASCENDING)], unique=True)
        ops = [
            ReplaceOne({"iso_code": row["iso_code"]}, row, upsert=True)
            for row in world_df.to_dict(orient="records")
        ]
        if ops:
            col.bulk_write(ops, ordered=False)
        synced["world_baseline"] = int(col.count_documents({}))

    if CLEAN_TIMESERIES_PATH.exists():
        ts_df = pd.read_csv(CLEAN_TIMESERIES_PATH)
        col = db["timeseries_records"]
        col.create_index([("country", ASCENDING), ("date", ASCENDING)], unique=True)
        ops = [
            ReplaceOne(
                {"country": row["country"], "date": row["date"]}, row, upsert=True
            )
            for row in ts_df.to_dict(orient="records")
        ]
        if ops:
            col.bulk_write(ops, ordered=False)
        synced["timeseries_records"] = int(col.count_documents({}))

    if CLEAN_PATIENTS_PATH.exists():
        pat_df = pd.read_csv(CLEAN_PATIENTS_PATH)
        col = db["patient_training_cohort"]
        col.create_index([("patient_id", ASCENDING)], unique=True)
        ops = [
            ReplaceOne({"patient_id": row["patient_id"]}, row, upsert=True)
            for row in pat_df.to_dict(orient="records")
        ]
        if ops:
            col.bulk_write(ops, ordered=False)
        synced["patient_training_cohort"] = int(col.count_documents({}))

    if PUBLIC_SYMPTOMS_CLEAN_PATH.exists():
        symp_df = pd.read_csv(PUBLIC_SYMPTOMS_CLEAN_PATH)
        col = db["public_symptom_patterns"]
        col.delete_many({})
        records = symp_df.to_dict(orient="records")
        if records:
            col.insert_many(records)
        synced["public_symptom_patterns"] = int(col.count_documents({}))

    return synced


def get_world_baseline_records() -> List[Dict[str, Any]]:
    """Fetch world map baseline records from MongoDB (auto-syncing if empty)."""
    db = get_db()
    col = db["world_baseline"]
    if col.count_documents({}) == 0 and WORLD_MAP_BASELINE_PATH.exists():
        sync_datasets_to_mongodb()
    docs = list(col.find({}, {"_id": 0}).sort("total_cases", DESCENDING))
    return docs
