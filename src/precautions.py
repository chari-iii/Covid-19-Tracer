"""Patient risk stratification and personalized COVID-19 precaution advisor."""

from __future__ import annotations

from typing import Any, Dict, List


def assess_risk_and_precautions(prediction: Dict[str, Any]) -> Dict[str, Any]:
    """Classify patient risk tier and return tailored clinical & preventive precautions."""
    prob = float(prediction["ensemble_probability"])
    clinical = prediction["clinical_summary"]

    spo2 = float(clinical["oxygen_saturation_spo2"])
    temp = float(clinical["fever_temp_c"])
    sob = bool(clinical["shortness_of_breath"])
    age = float(clinical["age"])
    comorbidities = int(clinical["comorbidity_count"])
    loss_taste = bool(clinical["loss_of_taste_smell"])

    # Determine clinical risk tier combining ML probability with red-flag vitals
    if spo2 < 92.0 or (prob >= 0.70 and sob and spo2 < 94.0):
        risk_tier = "CRITICAL"
    elif prob >= 0.70 or (prob >= 0.50 and (age >= 65 or comorbidities >= 2 or temp >= 38.8)):
        risk_tier = "HIGH"
    elif prob >= 0.45:
        risk_tier = "MODERATE"
    else:
        risk_tier = "LOW"

    precautions: List[str] = []

    if risk_tier == "CRITICAL":
        precautions.extend(
            [
                "URGENT: Seek immediate emergency medical evaluation due to low oxygen saturation or respiratory distress.",
                "Monitor SpO2 continuously with a pulse oximeter; avoid physical exertion.",
                "Wear a well-fitted N95/KN95 respirator during transport and inform medical staff prior to arrival.",
            ]
        )
    elif risk_tier == "HIGH":
        precautions.extend(
            [
                "Isolate immediately in a well-ventilated separate room for at least 5-7 days and until fever-free for 24 hours.",
                "Confirm diagnosis promptly via RT-PCR or rapid antigen test and consult a physician within 24 hours (evaluate antiviral eligibility).",
                "Check SpO2 and temperature every 4-6 hours; seek emergency care if SpO2 drops below 94% or breathing worsens.",
                "Maintain strict hydration, rest, and wear an N95 mask around household members.",
            ]
        )
    elif risk_tier == "MODERATE":
        precautions.extend(
            [
                "Self-isolate and take a confirmatory COVID-19 rapid antigen or RT-PCR test.",
                "Wear a high-filtration mask (N95/KN95) in shared indoor spaces and increase room ventilation.",
                "Track temperature, cough, and SpO2 twice daily for 5 days for any worsening trend.",
                "Rest, stay hydrated, and use physician-approved antipyretics if fever exceeds 38.0 C.",
            ]
        )
    else:
        precautions.extend(
            [
                "Low predicted COVID-19 probability; continue routine monitoring for 48 hours.",
                "Practice standard hand hygiene, respiratory etiquette, and wear a mask in crowded indoor settings if symptomatic.",
                "Stay up to date with recommended COVID-19 booster vaccinations.",
            ]
        )

    if loss_taste and risk_tier != "CRITICAL":
        precautions.append(
            "Anosmia/ageusia detected (strong COVID-19 indicator): treat as presumptive positive until PCR/antigen testing confirms."
        )
    if age >= 60 or comorbidities >= 1:
        precautions.append(
            "Elevated vulnerability due to age or comorbidities: coordinate early telehealth check-in with a primary care clinician."
        )

    return {
        **prediction,
        "risk_tier": risk_tier,
        "recommended_precautions": precautions,
    }
