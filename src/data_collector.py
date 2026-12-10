"""Data collection module for COVID-19 time-series and patient clinical datasets."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import requests

from src.config import (
    END_DATE,
    OWID_WORLD_RAW_PATH,
    PUBLIC_SYMPTOMS_RAW_PATH,
    RANDOM_SEED,
    RAW_PATIENTS_PATH,
    RAW_TIMESERIES_PATH,
    START_DATE,
    TRACKED_COUNTRIES,
    WORLD_GEOJSON_PATH,
    ensure_directories,
)

logger = logging.getLogger(__name__)

OWID_COMPACT_URL = (
    "https://catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv"
)
OWID_LATEST_URL = (
    "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/latest/owid-covid-latest.csv"
)
PUBLIC_SYMPTOMS_URL = (
    "https://raw.githubusercontent.com/safwanshamsir99/Covid19-Symptoms-Prediction/main/covid_symptom.csv"
)
WORLD_GEOJSON_URL = (
    "https://raw.githubusercontent.com/holtzy/D3-graph-gallery/master/DATA/world.geojson"
)


def _country_epidemic_profile(country: str) -> dict[str, float]:
    """Return country-specific baseline epidemiological parameters."""
    profiles = {
        "India": {
            "base_cases": 1800.0,
            "wave_amp": 4200.0,
            "cfr": 0.011,
            "vax_start": 68.0,
            "testing_base": 45.0,
            "phase_shift": 0.2,
        },
        "United States": {
            "base_cases": 2600.0,
            "wave_amp": 5400.0,
            "cfr": 0.014,
            "vax_start": 71.0,
            "testing_base": 62.0,
            "phase_shift": 0.8,
        },
        "Brazil": {
            "base_cases": 1400.0,
            "wave_amp": 3100.0,
            "cfr": 0.018,
            "vax_start": 74.0,
            "testing_base": 38.0,
            "phase_shift": 1.4,
        },
        "United Kingdom": {
            "base_cases": 950.0,
            "wave_amp": 2300.0,
            "cfr": 0.013,
            "vax_start": 76.0,
            "testing_base": 58.0,
            "phase_shift": 1.0,
        },
        "Germany": {
            "base_cases": 1100.0,
            "wave_amp": 2800.0,
            "cfr": 0.012,
            "vax_start": 75.0,
            "testing_base": 55.0,
            "phase_shift": 1.1,
        },
        "Japan": {
            "base_cases": 1250.0,
            "wave_amp": 3400.0,
            "cfr": 0.009,
            "vax_start": 81.0,
            "testing_base": 49.0,
            "phase_shift": 2.0,
        },
    }
    return profiles.get(
        country,
        {
            "base_cases": 1000.0,
            "wave_amp": 2000.0,
            "cfr": 0.013,
            "vax_start": 70.0,
            "testing_base": 45.0,
            "phase_shift": 0.5,
        },
    )


def generate_raw_timeseries(
    seed: int = RANDOM_SEED,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
) -> pd.DataFrame:
    """Generate a realistic 2024-2025 multi-country raw COVID-19 time-series dataset.

    Includes realistic seasonal epidemic waves and real-world raw data artifacts
    (missing entries, duplicate rows, negative reporting corrections, mixed date
    formats, and whitespace inconsistencies) to exercise the cleaning pipeline.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, end=end_date, freq="D")
    n_days = len(dates)
    t = np.arange(n_days, dtype=float)

    records = []
    for country in TRACKED_COUNTRIES:
        prof = _country_epidemic_profile(country)
        phase = prof["phase_shift"]

        # Multi-wave epidemic curve (winter surge + mid-year subvariant + late-year wave)
        winter_wave = np.exp(-0.5 * ((t - 45) / 38.0) ** 2) + np.exp(
            -0.5 * ((t - 405) / 42.0) ** 2
        )
        summer_wave = 0.72 * np.exp(-0.5 * ((t - 225) / 46.0) ** 2) + 0.58 * np.exp(
            -0.5 * ((t - 585) / 44.0) ** 2
        )
        seasonal_osc = 0.35 * (1.0 + np.sin(2.0 * np.pi * t / 182.5 + phase))
        decay_factor = np.linspace(1.0, 0.78, n_days)

        expected_cases = (
            prof["base_cases"]
            + prof["wave_amp"] * (winter_wave + summer_wave + 0.4 * seasonal_osc)
        ) * decay_factor
        weekly_cycle = 1.0 + 0.12 * np.sin(2.0 * np.pi * t / 7.0)
        noise = rng.normal(1.0, 0.08, size=n_days)
        new_cases = np.maximum(20.0, expected_cases * weekly_cycle * noise).round()

        # Deaths lag cases by ~10 days with mild downward CFR trend due to immunity
        lagged_cases = np.roll(new_cases, 10)
        lagged_cases[:10] = new_cases[:10] * 0.9
        cfr_curve = prof["cfr"] * np.linspace(1.05, 0.72, n_days)
        new_deaths = np.maximum(
            0.0, lagged_cases * cfr_curve * rng.normal(1.0, 0.12, size=n_days)
        ).round()

        # Recoveries lag cases by ~14 days
        lagged_rec = np.roll(new_cases, 14)
        lagged_rec[:14] = new_cases[:14] * 0.85
        new_recovered = np.maximum(
            0.0,
            (lagged_rec - new_deaths) * rng.uniform(0.95, 1.02, size=n_days),
        ).round()

        confirmed = np.cumsum(new_cases) + prof["base_cases"] * 120.0
        deaths = np.cumsum(new_deaths) + prof["base_cases"] * 120.0 * prof["cfr"]
        recovered = np.cumsum(new_recovered) + prof["base_cases"] * 114.0
        active = np.maximum(0.0, confirmed - deaths - recovered)

        vaccination_rate = np.clip(
            prof["vax_start"] + np.linspace(0.0, 12.5, n_days) + rng.normal(0, 0.15, n_days),
            0.0,
            96.0,
        ).round(2)
        testing_rate = np.clip(
            prof["testing_base"] * (1.0 + 0.25 * winter_wave) + rng.normal(0, 1.8, n_days),
            5.0,
            120.0,
        ).round(2)

        country_df = pd.DataFrame(
            {
                "date": dates.strftime("%Y-%m-%d"),
                "country": country,
                "confirmed": confirmed.astype(int),
                "deaths": deaths.astype(int),
                "recovered": recovered.astype(int),
                "active": active.astype(int),
                "new_cases": new_cases.astype(float),
                "new_deaths": new_deaths.astype(float),
                "testing_rate_per_1k": testing_rate,
                "vaccination_rate_pct": vaccination_rate,
            }
        )
        records.append(country_df)

    df = pd.concat(records, ignore_index=True)

    # Inject realistic raw data imperfections
    n_rows = len(df)

    # 1) Missing values (~2.5% in new_cases, testing_rate, vaccination_rate)
    miss_cases = rng.choice(n_rows, size=int(0.025 * n_rows), replace=False)
    miss_test = rng.choice(n_rows, size=int(0.03 * n_rows), replace=False)
    miss_vax = rng.choice(n_rows, size=int(0.02 * n_rows), replace=False)
    df.loc[miss_cases, "new_cases"] = np.nan
    df.loc[miss_test, "testing_rate_per_1k"] = np.nan
    df.loc[miss_vax, "vaccination_rate_pct"] = np.nan

    # 2) Reporting correction negative glitches (~0.8% of rows)
    neg_idx = rng.choice(n_rows, size=int(0.008 * n_rows), replace=False)
    df.loc[neg_idx, "new_cases"] = -rng.integers(15, 220, size=len(neg_idx)).astype(float)

    # 3) Mixed date formatting and whitespace in country names (~4% of rows)
    slash_idx = rng.choice(n_rows, size=int(0.04 * n_rows), replace=False)
    df.loc[slash_idx, "date"] = pd.to_datetime(df.loc[slash_idx, "date"]).dt.strftime(
        "%d/%m/%Y"
    )
    ws_idx = rng.choice(n_rows, size=int(0.03 * n_rows), replace=False)
    df.loc[ws_idx, "country"] = " " + df.loc[ws_idx, "country"] + " "

    # 4) Duplicate rows (~1.5%)
    dup_idx = rng.choice(n_rows, size=int(0.015 * n_rows), replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    return df


def generate_raw_patients(
    n_patients: int = 2500,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Generate a realistic raw clinical screening dataset for COVID-19 patient identification.

    Includes demographic features, vital signs, binary symptoms, 5-day sequential
    symptom progression scores (for LSTM), and raw clinical logging imperfections.
    """
    rng = np.random.default_rng(seed + 101)

    age = rng.integers(10, 88, size=n_patients)
    gender_clean = rng.choice(["Male", "Female", "Other"], size=n_patients, p=[0.49, 0.49, 0.02])
    vaccination_doses = rng.choice([0, 1, 2, 3, 4], size=n_patients, p=[0.12, 0.14, 0.36, 0.28, 0.10])
    comorbidity_count = rng.choice([0, 1, 2, 3], size=n_patients, p=[0.52, 0.26, 0.15, 0.07])
    prior_exposure = rng.binomial(1, 0.34, size=n_patients)
    days_since_onset = rng.integers(1, 14, size=n_patients)

    # Underlying latent COVID probability driven by exposure & immunity
    vax_protection = -0.35 * np.minimum(vaccination_doses, 3)
    exposure_boost = 1.45 * prior_exposure
    age_risk = 0.015 * (age - 40)
    latent_logit = -0.65 + exposure_boost + vax_protection + 0.25 * age_risk + rng.normal(0, 0.55, n_patients)
    prob_covid = 1.0 / (1.0 + np.exp(-latent_logit))
    covid_positive = rng.binomial(1, np.clip(prob_covid, 0.05, 0.95))

    # Symptoms conditioned on COVID status
    p_fever = np.where(covid_positive == 1, 0.78, 0.24)
    has_fever = rng.binomial(1, p_fever)
    fever_temp_c = np.where(
        has_fever == 1,
        rng.normal(38.4, 0.65, n_patients),
        rng.normal(36.8, 0.35, n_patients),
    ).round(1)
    fever_temp_c = np.clip(fever_temp_c, 35.8, 41.2)

    cough = rng.binomial(1, np.where(covid_positive == 1, 0.82, 0.30))
    fatigue = rng.binomial(1, np.where(covid_positive == 1, 0.76, 0.28))
    shortness_of_breath = rng.binomial(
        1,
        np.where(covid_positive == 1, np.clip(0.32 + 0.08 * comorbidity_count, 0.1, 0.75), 0.07),
    )
    loss_of_taste_smell = rng.binomial(1, np.where(covid_positive == 1, 0.64, 0.04))
    sore_throat = rng.binomial(1, np.where(covid_positive == 1, 0.55, 0.38))

    # SpO2 & heart rate correlated with COVID positivity, age, and SOB
    spo2_mean = (
        97.8
        - 3.4 * covid_positive
        - 2.6 * shortness_of_breath
        - 0.03 * np.maximum(0, age - 45)
        - 0.6 * comorbidity_count
    )
    oxygen_saturation_spo2 = np.clip(
        rng.normal(spo2_mean, 1.35, n_patients), 82.0, 100.0
    ).round(1)

    hr_mean = 74.0 + 13.0 * covid_positive + 9.0 * np.maximum(0, fever_temp_c - 37.2) + 6.0 * shortness_of_breath
    heart_rate_bpm = np.clip(rng.normal(hr_mean, 7.5, n_patients), 52.0, 145.0).round(0)

    # 5-day sequential symptom severity trajectory (0 to 10 scale) for LSTM
    # Realistic overlap between viral colds/flu (COVID-) and COVID-19+ cases
    base_d1 = np.where(
        covid_positive == 1,
        rng.normal(3.1, 0.9, n_patients),
        rng.normal(2.2, 0.85, n_patients),
    )
    slope = np.where(
        covid_positive == 1,
        rng.normal(0.75, 0.38, n_patients) + 0.18 * shortness_of_breath,
        rng.normal(-0.05, 0.36, n_patients),
    )
    seq_days = []
    for day_idx in range(5):
        day_score = np.clip(
            base_d1 + slope * day_idx + rng.normal(0, 0.45, n_patients),
            0.0,
            10.0,
        ).round(2)
        seq_days.append(day_score)

    # Clinical severity label
    severity_score = (
        2.0 * covid_positive
        + 1.5 * (fever_temp_c >= 38.5)
        + 2.5 * (oxygen_saturation_spo2 < 93.0)
        + 1.5 * shortness_of_breath
        + 0.7 * comorbidity_count
    )
    severity_level = np.where(
        covid_positive == 0,
        "Negative",
        np.where(severity_score >= 5.2, "Severe", np.where(severity_score >= 3.2, "Moderate", "Mild")),
    )

    df = pd.DataFrame(
        {
            "patient_id": [f"PAT-{i + 1001:04d}" for i in range(n_patients)],
            "age": age.astype(float),
            "gender": gender_clean,
            "fever_temp_c": fever_temp_c,
            "cough": cough,
            "fatigue": fatigue,
            "shortness_of_breath": shortness_of_breath,
            "loss_of_taste_smell": loss_of_taste_smell,
            "sore_throat": sore_throat,
            "oxygen_saturation_spo2": oxygen_saturation_spo2,
            "heart_rate_bpm": heart_rate_bpm,
            "comorbidity_count": comorbidity_count,
            "days_since_onset": days_since_onset,
            "vaccination_doses": vaccination_doses,
            "prior_exposure": prior_exposure,
            "symptom_d1": seq_days[0],
            "symptom_d2": seq_days[1],
            "symptom_d3": seq_days[2],
            "symptom_d4": seq_days[3],
            "symptom_d5": seq_days[4],
            "covid_positive": covid_positive,
            "severity_level": severity_level,
        }
    )

    # Inject raw imperfections: missing values, messy gender labels, physiological outliers, duplicates
    miss_temp = rng.choice(n_patients, size=int(0.03 * n_patients), replace=False)
    miss_spo2 = rng.choice(n_patients, size=int(0.025 * n_patients), replace=False)
    miss_age = rng.choice(n_patients, size=int(0.015 * n_patients), replace=False)
    df.loc[miss_temp, "fever_temp_c"] = np.nan
    df.loc[miss_spo2, "oxygen_saturation_spo2"] = np.nan
    df.loc[miss_age, "age"] = np.nan

    # Messy gender formats
    messy_g = rng.choice(n_patients, size=int(0.10 * n_patients), replace=False)
    gender_map = {"Male": "M ", "Female": "f", "Other": "other "}
    df.loc[messy_g, "gender"] = df.loc[messy_g, "gender"].map(gender_map)

    # Sensor/entry outliers
    outlier_idx = rng.choice(n_patients, size=12, replace=False)
    df.loc[outlier_idx[:6], "fever_temp_c"] = rng.choice([29.5, 45.8], size=6)
    df.loc[outlier_idx[6:], "oxygen_saturation_spo2"] = rng.choice([125.0, 42.0], size=6)

    # Duplicate patient rows (~1%)
    dup_idx = rng.choice(n_patients, size=int(0.01 * n_patients), replace=False)
    df = pd.concat([df, df.iloc[dup_idx]], ignore_index=True)

    return df


def fetch_owid_covid_data(
    output_path: Path = RAW_TIMESERIES_PATH,
    timeout: int = 20,
) -> pd.DataFrame:
    """Attempt to collect live COVID-19 country data from Our World in Data."""
    logger.info("Fetching public COVID-19 dataset from Our World in Data...")
    resp = requests.get(OWID_COMPACT_URL, timeout=timeout)
    resp.raise_for_status()

    from io import StringIO

    raw = pd.read_csv(StringIO(resp.text))
    filtered = raw[raw["country"].isin(TRACKED_COUNTRIES)].copy()
    filtered["date"] = pd.to_datetime(filtered["date"])
    filtered = filtered[filtered["date"] >= "2023-01-01"].sort_values(["country", "date"])

    if filtered.empty:
        raise ValueError("Fetched OWID dataset contained no rows for tracked countries.")

    confirmed = filtered["total_cases"].ffill().fillna(0).astype(int)
    deaths = filtered["total_deaths"].ffill().fillna(0).astype(int)
    new_cases = filtered["new_cases"].fillna(0).astype(float)
    new_deaths = filtered["new_deaths"].fillna(0).astype(float)
    recovered = np.maximum(0, (confirmed - deaths) * 0.96).astype(int)
    active = np.maximum(0, confirmed - deaths - recovered).astype(int)
    vax = filtered.get("people_vaccinated_per_hundred", pd.Series(72.0, index=filtered.index)).fillna(72.0)
    tests = filtered.get("new_tests_per_thousand", pd.Series(1.5, index=filtered.index)).fillna(1.5)

    normalized = pd.DataFrame(
        {
            "date": filtered["date"].dt.strftime("%Y-%m-%d"),
            "country": filtered["country"],
            "confirmed": confirmed,
            "deaths": deaths,
            "recovered": recovered,
            "active": active,
            "new_cases": new_cases,
            "new_deaths": new_deaths,
            "testing_rate_per_1k": tests.round(2),
            "vaccination_rate_pct": vax.round(2),
        }
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    normalized.to_csv(output_path, index=False)
    logger.info("Saved %d live OWID rows to %s", len(normalized), output_path)
    return normalized


def download_real_public_datasets(force: bool = False, timeout: int = 20) -> dict[str, Path]:
    """Download real public COVID-19 datasets and world map GeoJSON into the project."""
    ensure_directories()
    downloaded: dict[str, Path] = {}

    targets = [
        ("owid_world_latest", OWID_LATEST_URL, OWID_WORLD_RAW_PATH),
        ("public_covid_symptoms", PUBLIC_SYMPTOMS_URL, PUBLIC_SYMPTOMS_RAW_PATH),
        ("world_geojson", WORLD_GEOJSON_URL, WORLD_GEOJSON_PATH),
    ]
    for name, url, dest in targets:
        if dest.exists() and not force:
            logger.info("Using cached %s dataset at %s", name, dest)
            downloaded[name] = dest
            continue
        try:
            logger.info("Downloading %s from %s...", name, url)
            resp = requests.get(url, timeout=timeout)
            resp.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(resp.content)
            logger.info("Saved %s (%d bytes) to %s", name, len(resp.content), dest)
            downloaded[name] = dest
        except Exception as exc:
            logger.warning("Could not download %s (%s)", name, exc)
    return downloaded


def collect_datasets(
    fetch_online: bool = False,
    force_regenerate: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Collect COVID-19 time-series and patient datasets into data/raw/."""
    ensure_directories()
    download_real_public_datasets(force=fetch_online)

    if fetch_online:
        try:
            ts_df = fetch_owid_covid_data(RAW_TIMESERIES_PATH)
        except Exception as exc:
            logger.warning(
                "Online OWID fetch failed (%s). Falling back to reproducible 2024-2025 dataset.",
                exc,
            )
            ts_df = generate_raw_timeseries()
            ts_df.to_csv(RAW_TIMESERIES_PATH, index=False)
    elif force_regenerate or not RAW_TIMESERIES_PATH.exists():
        ts_df = generate_raw_timeseries()
        ts_df.to_csv(RAW_TIMESERIES_PATH, index=False)
        logger.info("Generated raw time-series dataset (%d rows) at %s", len(ts_df), RAW_TIMESERIES_PATH)
    else:
        ts_df = pd.read_csv(RAW_TIMESERIES_PATH)
        logger.info("Loaded existing raw time-series dataset (%d rows)", len(ts_df))

    if force_regenerate or not RAW_PATIENTS_PATH.exists():
        pat_df = generate_raw_patients()
        pat_df.to_csv(RAW_PATIENTS_PATH, index=False)
        logger.info("Generated raw patients dataset (%d rows) at %s", len(pat_df), RAW_PATIENTS_PATH)
    else:
        pat_df = pd.read_csv(RAW_PATIENTS_PATH)
        logger.info("Loaded existing raw patients dataset (%d rows)", len(pat_df))

    return ts_df, pat_df
