"""FastAPI web server for COVID-19 Tracer (Auth, Patient Screening, Admin Live World Map)."""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Set

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    OUTPUT_FIGURES_DIR,
    OUTPUT_MODELS_DIR,
    OUTPUT_REPORTS_DIR,
    OWID_WORLD_RAW_PATH,
    WEB_STATIC_DIR,
    WORLD_GEOJSON_PATH,
    WORLD_MAP_BASELINE_PATH,
    ensure_directories,
)
from src.data_cleaner import clean_world_baseline
from src.data_collector import download_real_public_datasets
from src.models.patient_classifier import PatientIdentifier
from src.precautions import assess_risk_and_precautions
from app.auth import (
    SESSION_COOKIE_NAME,
    create_session_token,
    get_current_session,
    require_admin_user,
    require_authenticated_user,
    verify_admin_invite_code,
    verify_password,
    verify_session_token,
)
from app.countries import load_country_directory, resolve_country
from app.database import (
    DuplicateEmailError,
    create_user,
    get_user_by_email,
    get_user_by_id,
    get_world_baseline_records,
    init_db,
    insert_screening,
    list_all_screenings,
    list_patient_screenings,
    list_registered_patients,
    sync_datasets_to_mongodb,
    update_screening_admin_status,
)

logger = logging.getLogger("covid19_tracer.web")


class AdminWebSocketHub:
    """Manages active WebSocket connections for live Admin dashboard broadcasts."""

    def __init__(self) -> None:
        self.connections: Set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.connections.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.connections.discard(ws)

    async def broadcast(self, message: Dict[str, Any]) -> None:
        dead: List[WebSocket] = []
        payload = json.dumps(message)
        for ws in list(self.connections):
            try:
                await ws.send_text(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


ws_hub = AdminWebSocketHub()
_identifier_cache: Optional[PatientIdentifier] = None


def _get_identifier() -> PatientIdentifier:
    """Lazy-load trained LR, RF, and LSTM patient identification ensemble."""
    global _identifier_cache
    if _identifier_cache is None:
        if not (OUTPUT_MODELS_DIR / "patient_random_forest.joblib").exists():
            from main import run_full_pipeline

            run_full_pipeline()
        _identifier_cache = PatientIdentifier.load(OUTPUT_MODELS_DIR)
    return _identifier_cache


def _load_world_baseline_df() -> pd.DataFrame:
    """Load cleaned OWID global country baseline data from MongoDB for the live world map."""
    if not WORLD_MAP_BASELINE_PATH.exists():
        if not OWID_WORLD_RAW_PATH.exists():
            download_real_public_datasets(force=False)
        if OWID_WORLD_RAW_PATH.exists():
            cleaned, _ = clean_world_baseline(pd.read_csv(OWID_WORLD_RAW_PATH))
            WORLD_MAP_BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
            cleaned.to_csv(WORLD_MAP_BASELINE_PATH, index=False)
            sync_datasets_to_mongodb()
    records = get_world_baseline_records()
    if records:
        return pd.DataFrame(records)
    return pd.read_csv(WORLD_MAP_BASELINE_PATH) if WORLD_MAP_BASELINE_PATH.exists() else pd.DataFrame()


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_directories()
    init_db()
    sync_datasets_to_mongodb()
    _get_identifier()
    _load_world_baseline_df()
    yield


app = FastAPI(title="COVID-19 Tracer Web Platform", lifespan=lifespan)
ensure_directories()
app.mount("/static", StaticFiles(directory=str(WEB_STATIC_DIR)), name="static")
app.mount("/figures", StaticFiles(directory=str(OUTPUT_FIGURES_DIR)), name="figures")


# --- Pydantic Schemas ---


class SignupRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100)
    email: str = Field(..., min_length=5, max_length=150)
    password: str = Field(..., min_length=6, max_length=128)
    age: int = Field(default=35, ge=1, le=110)
    gender: str = Field(default="Male")
    country: str = Field(default="India", min_length=2, max_length=100)
    city: str = Field(default="", max_length=100)
    vaccination_doses: int = Field(default=2, ge=0, le=10)
    comorbidity_count: int = Field(default=0, ge=0, le=10)


class AdminRegisterRequest(SignupRequest):
    invite_code: str = Field(..., min_length=4)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=4, max_length=150)
    password: str = Field(..., min_length=4, max_length=128)


class PatientScreenRequest(BaseModel):
    chief_problem: str = Field(..., min_length=3, max_length=400)
    country: Optional[str] = None
    city: Optional[str] = None
    fever_temp_c: float = Field(default=37.2, ge=34.0, le=43.0)
    oxygen_saturation_spo2: float = Field(default=97.0, ge=60.0, le=100.0)
    heart_rate_bpm: float = Field(default=78.0, ge=40.0, le=200.0)
    days_since_onset: int = Field(default=2, ge=0, le=60)
    prior_exposure: int = Field(default=0, ge=0, le=1)
    cough: int = Field(default=0, ge=0, le=1)
    fatigue: int = Field(default=0, ge=0, le=1)
    shortness_of_breath: int = Field(default=0, ge=0, le=1)
    loss_of_taste_smell: int = Field(default=0, ge=0, le=1)
    sore_throat: int = Field(default=0, ge=0, le=1)
    headache: int = Field(default=0, ge=0, le=1)
    gastrointestinal: int = Field(default=0, ge=0, le=1)
    running_nose: int = Field(default=0, ge=0, le=1)
    symptom_notes: str = Field(default="", max_length=600)


class AdminStatusUpdate(BaseModel):
    admin_status: str = Field(..., pattern="^(PENDING|REVIEWED|DISPATCHED)$")


def _set_auth_cookie(response: JSONResponse, user: Dict[str, Any]) -> None:
    token = create_session_token(user["id"], user["email"], user["role"])
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24,
    )


# --- HTML Pages ---


@app.get("/", response_class=HTMLResponse)
def index_page(request: Request):
    session = get_current_session(request)
    if session:
        target = "/admin" if session.get("role") == "admin" else "/patient"
        return RedirectResponse(url=target, status_code=302)
    return FileResponse(WEB_STATIC_DIR / "index.html")


@app.get("/patient", response_class=HTMLResponse)
def patient_page(request: Request):
    session = get_current_session(request)
    if not session:
        return RedirectResponse(url="/", status_code=302)
    return FileResponse(WEB_STATIC_DIR / "patient.html")


@app.get("/admin", response_class=HTMLResponse)
def admin_page(request: Request):
    session = get_current_session(request)
    if not session:
        return RedirectResponse(url="/", status_code=302)
    if session.get("role") != "admin":
        return RedirectResponse(url="/patient", status_code=302)
    return FileResponse(WEB_STATIC_DIR / "admin.html")


# --- Auth API ---


@app.post("/api/auth/signup")
async def api_patient_signup(payload: SignupRequest):
    """Public sign-up route strictly restricted to creating 'patient' accounts."""
    try:
        user = create_user(
            full_name=payload.full_name,
            email=payload.email,
            password=payload.password,
            role="patient",  # Enforced server-side; public users cannot register as admin
            age=payload.age,
            gender=payload.gender,
            country=payload.country,
            city=payload.city,
            vaccination_doses=payload.vaccination_doses,
            comorbidity_count=payload.comorbidity_count,
        )
    except DuplicateEmailError:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="An account with this email already exists.",
        )

    await ws_hub.broadcast({"type": "new_patient_registered", "patient": user})
    resp = JSONResponse({"user": user, "redirect": "/patient"}, status_code=201)
    _set_auth_cookie(resp, user)
    return resp


@app.post("/api/auth/admin-register")
def api_admin_register(payload: AdminRegisterRequest):
    """Protected admin registration requiring a valid server-side invite code."""
    if not verify_admin_invite_code(payload.invite_code):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or disabled administrator invite code.",
        )
    try:
        user = create_user(
            full_name=payload.full_name,
            email=payload.email,
            password=payload.password,
            role="admin",
            age=payload.age,
            gender=payload.gender,
            country=payload.country,
            city=payload.city,
        )
    except DuplicateEmailError:
        raise HTTPException(status_code=409, detail="Email already registered.")

    resp = JSONResponse({"user": user, "redirect": "/admin"}, status_code=201)
    _set_auth_cookie(resp, user)
    return resp


@app.post("/api/auth/login")
def api_login(payload: LoginRequest):
    """Authenticate a patient or administrator account."""
    record = get_user_by_email(payload.email)
    if not record or not verify_password(payload.password, record["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    user = {k: v for k, v in record.items() if k != "password_hash"}
    target = "/admin" if user["role"] == "admin" else "/patient"
    resp = JSONResponse({"user": user, "redirect": target})
    _set_auth_cookie(resp, user)
    return resp


@app.post("/api/auth/admin-login")
def api_admin_login(payload: LoginRequest):
    """Dedicated administrator login that rejects non-admin accounts with 403."""
    record = get_user_by_email(payload.email)
    if not record or not verify_password(payload.password, record["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid administrator credentials.",
        )
    if record["role"] != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: This account does not have administrator privileges.",
        )
    user = {k: v for k, v in record.items() if k != "password_hash"}
    resp = JSONResponse({"user": user, "redirect": "/admin"})
    _set_auth_cookie(resp, user)
    return resp


@app.post("/api/auth/logout")
def api_logout():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(SESSION_COOKIE_NAME)
    return resp


@app.get("/api/auth/me")
def api_me(session: Dict[str, Any] = Depends(require_authenticated_user)):
    user = get_user_by_id(session["uid"])
    if not user:
        raise HTTPException(status_code=401, detail="Session user no longer exists.")
    return {"user": user}


# --- Public / Shared Metadata ---


@app.get("/api/countries")
def api_countries():
    return {"countries": load_country_directory()}


# --- Patient Questionnaire & Screening API ---


@app.post("/api/patient/screen")
async def api_patient_screen(
    payload: PatientScreenRequest,
    session: Dict[str, Any] = Depends(require_authenticated_user),
):
    """Evaluate patient symptoms with LR, RF, and LSTM, generate precautions, and notify Admin if severe."""
    user = get_user_by_id(session["uid"])
    if not user:
        raise HTTPException(status_code=401, detail="User not found.")

    country_name = (payload.country or user.get("country") or "India").strip()
    city_name = (payload.city if payload.city is not None else user.get("city", "")).strip()
    geo_info = resolve_country(country_name)

    model_input = {
        "age": user.get("age", 35),
        "gender": user.get("gender", "Male"),
        "fever_temp_c": payload.fever_temp_c,
        "cough": payload.cough,
        "fatigue": payload.fatigue,
        "shortness_of_breath": payload.shortness_of_breath,
        "loss_of_taste_smell": payload.loss_of_taste_smell,
        "sore_throat": payload.sore_throat,
        "oxygen_saturation_spo2": payload.oxygen_saturation_spo2,
        "heart_rate_bpm": payload.heart_rate_bpm,
        "comorbidity_count": user.get("comorbidity_count", 0),
        "days_since_onset": payload.days_since_onset,
        "vaccination_doses": user.get("vaccination_doses", 2),
        "prior_exposure": payload.prior_exposure,
    }

    identifier = _get_identifier()
    prediction = identifier.predict_patient(model_input)
    advisory = assess_risk_and_precautions(prediction)

    risk_tier = advisory["risk_tier"]
    is_severe = 1 if risk_tier in {"HIGH", "CRITICAL"} else 0
    probs = advisory["model_probabilities"]

    saved = insert_screening(
        {
            "user_id": user["id"],
            "patient_name": user["full_name"],
            "country": geo_info["name"],
            "country_code": geo_info["iso_code"],
            "city": city_name,
            "lon": geo_info["lon"],
            "lat": geo_info["lat"],
            "chief_problem": payload.chief_problem.strip(),
            "fever_temp_c": payload.fever_temp_c,
            "oxygen_saturation_spo2": payload.oxygen_saturation_spo2,
            "heart_rate_bpm": payload.heart_rate_bpm,
            "days_since_onset": payload.days_since_onset,
            "prior_exposure": payload.prior_exposure,
            "cough": payload.cough,
            "fatigue": payload.fatigue,
            "shortness_of_breath": payload.shortness_of_breath,
            "loss_of_taste_smell": payload.loss_of_taste_smell,
            "sore_throat": payload.sore_throat,
            "headache": payload.headache,
            "gastrointestinal": payload.gastrointestinal,
            "running_nose": payload.running_nose,
            "symptom_notes": payload.symptom_notes.strip(),
            "lr_prob": probs["Linear Regression"],
            "rf_prob": probs["Random Forest"],
            "lstm_prob": probs["LSTM"],
            "ensemble_prob": advisory["ensemble_probability"],
            "covid_positive_predicted": int(advisory["covid_positive_predicted"]),
            "risk_tier": risk_tier,
            "is_severe_alert": is_severe,
            "precautions": advisory["recommended_precautions"],
        }
    )

    # Broadcast live to Admin World Map & Alert Console
    await ws_hub.broadcast({"type": "new_screening", "screening": saved})
    return {"screening": saved}


@app.get("/api/patient/history")
def api_patient_history(session: Dict[str, Any] = Depends(require_authenticated_user)):
    return {"screenings": list_patient_screenings(session["uid"])}


# --- Restricted Admin API & Live World Map ---


@app.get("/api/admin/geojson")
def api_admin_geojson(_: Dict[str, Any] = Depends(require_admin_user)):
    if not WORLD_GEOJSON_PATH.exists():
        raise HTTPException(status_code=404, detail="World GeoJSON not found.")
    return FileResponse(WORLD_GEOJSON_PATH, media_type="application/json")


@app.get("/api/admin/world-map")
def api_admin_world_map(_: Dict[str, Any] = Depends(require_admin_user)):
    """Aggregate OWID global country stats + live patient screenings by severity tier."""
    baseline_df = _load_world_baseline_df()
    screenings = list_all_screenings(only_alerts=False)

    # Aggregate live patient counts per country ISO3
    live_by_iso: Dict[str, Dict[str, Any]] = {}
    for s in screenings:
        iso = s["country_code"]
        bucket = live_by_iso.setdefault(
            iso,
            {
                "iso_code": iso,
                "country": s["country"],
                "lon": s["lon"],
                "lat": s["lat"],
                "critical_count": 0,
                "high_count": 0,
                "moderate_count": 0,
                "low_count": 0,
                "total_screenings": 0,
                "latest_alert": None,
            },
        )
        bucket["total_screenings"] += 1
        tier = s["risk_tier"]
        if tier == "CRITICAL":
            bucket["critical_count"] += 1
        elif tier == "HIGH":
            bucket["high_count"] += 1
        elif tier == "MODERATE":
            bucket["moderate_count"] += 1
        else:
            bucket["low_count"] += 1
        if bucket["latest_alert"] is None:
            bucket["latest_alert"] = s

    country_states: Dict[str, Dict[str, Any]] = {}
    if not baseline_df.empty:
        for _, row in baseline_df.iterrows():
            iso = str(row["iso_code"])
            live = live_by_iso.get(iso, {})
            crit = int(live.get("critical_count", 0))
            high = int(live.get("high_count", 0))
            mod = int(live.get("moderate_count", 0))

            # Highlight rule: Most Severe (Red) -> CRITICAL/HIGH live alerts or OWID HIGH baseline;
            # Medium (Yellow) -> MODERATE live alerts or OWID MODERATE baseline; else LOW
            if crit + high > 0:
                severity_color = "RED"
            elif mod > 0:
                severity_color = "YELLOW"
            elif row["baseline_tier"] == "HIGH":
                severity_color = "RED_BASELINE"
            elif row["baseline_tier"] == "MODERATE":
                severity_color = "YELLOW_BASELINE"
            else:
                severity_color = "GREEN"

            country_states[iso] = {
                "iso_code": iso,
                "name": str(row["location"]),
                "continent": str(row["continent"]),
                "total_cases": int(row["total_cases"]),
                "new_cases": int(row["new_cases"]),
                "total_deaths": int(row["total_deaths"]),
                "cases_per_million": round(float(row["total_cases_per_million"]), 1),
                "vaccination_pct": round(float(row["people_vaccinated_per_hundred"]), 1),
                "cfr_pct": round(float(row["cfr_pct"]), 2),
                "baseline_tier": str(row["baseline_tier"]),
                "live_critical": crit,
                "live_high": high,
                "live_moderate": mod,
                "live_total": int(live.get("total_screenings", 0)),
                "severity_color": severity_color,
            }

    hotspots = []
    for iso, bucket in live_by_iso.items():
        severe_n = bucket["critical_count"] + bucket["high_count"]
        if severe_n > 0:
            light = "RED"
        elif bucket["moderate_count"] > 0:
            light = "YELLOW"
        else:
            light = "GREEN"
        hotspots.append({**bucket, "light": light, "severe_count": severe_n})

    registered_patients = list_registered_patients()
    totals = {
        "total_screenings": len(screenings),
        "registered_patients": len(registered_patients),
        "critical_alerts": sum(1 for s in screenings if s["risk_tier"] == "CRITICAL"),
        "high_alerts": sum(1 for s in screenings if s["risk_tier"] == "HIGH"),
        "moderate_alerts": sum(1 for s in screenings if s["risk_tier"] == "MODERATE"),
        "pending_severe": sum(
            1 for s in screenings if s["is_severe_alert"] and s["admin_status"] == "PENDING"
        ),
        "countries_monitored": len(country_states),
    }

    return {
        "totals": totals,
        "countries": country_states,
        "hotspots": hotspots,
    }


@app.get("/api/admin/patients")
def api_admin_patients(_: Dict[str, Any] = Depends(require_admin_user)):
    """Return all registered patient accounts for live Admin tracking."""
    return {"patients": list_registered_patients()}


@app.get("/api/admin/alerts")
def api_admin_alerts(
    severity: Optional[str] = None,
    country_code: Optional[str] = None,
    _: Dict[str, Any] = Depends(require_admin_user),
):
    """Return patient alerts for the Admin triage queue."""
    rows = list_all_screenings(only_alerts=False)
    if severity == "SEVERE":
        rows = [r for r in rows if r["risk_tier"] in {"CRITICAL", "HIGH"}]
    elif severity == "MEDIUM":
        rows = [r for r in rows if r["risk_tier"] == "MODERATE"]
    if country_code:
        code_upper = country_code.strip().upper()
        rows = [r for r in rows if r["country_code"].upper() == code_upper]
    return {"alerts": rows}


@app.patch("/api/admin/alerts/{screening_id}")
async def api_admin_update_alert(
    screening_id: int,
    payload: AdminStatusUpdate,
    _: Dict[str, Any] = Depends(require_admin_user),
):
    updated = update_screening_admin_status(screening_id, payload.admin_status)
    if not updated:
        raise HTTPException(status_code=404, detail="Screening alert not found.")
    await ws_hub.broadcast({"type": "status_updated", "screening": updated})
    return {"screening": updated}


@app.get("/api/admin/analytics")
def api_admin_analytics(_: Dict[str, Any] = Depends(require_admin_user)):
    report_path = OUTPUT_REPORTS_DIR / "pipeline_report.json"
    eda_path = OUTPUT_REPORTS_DIR / "eda_summary.json"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    eda = json.loads(eda_path.read_text(encoding="utf-8")) if eda_path.exists() else {}
    return {"pipeline_report": report, "eda_summary": eda}


@app.websocket("/ws/admin")
async def admin_websocket(ws: WebSocket):
    """Authenticated WebSocket stream pushing live patient severe/medium alerts to Admins."""
    token = ws.cookies.get(SESSION_COOKIE_NAME)
    session = verify_session_token(token)
    if not session or session.get("role") != "admin":
        await ws.close(code=1008)
        return

    await ws_hub.connect(ws)
    try:
        while True:
            # Keep connection alive; ignore client pings
            await ws.receive_text()
    except WebSocketDisconnect:
        ws_hub.disconnect(ws)
    except Exception:
        ws_hub.disconnect(ws)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
