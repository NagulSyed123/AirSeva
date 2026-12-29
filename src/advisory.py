"""
Personalized Health Intelligence & 4-Level Outdoor Decision Engine for Air Seva.
Personalization occurs strictly here—never altering upstream environmental forecasting models.
Grounded in Indian CPCB NAQI health impact guidelines and WHO Air Quality Guidelines.
"""

from typing import Any, Dict, Optional

from src.preprocessing import get_cpcb_category

HEALTH_PROFILES: Dict[str, Dict[str, Any]] = {
    "healthy_adult": {
        "label": "Healthy Adult",
        "risk_sensitivity": 0,
        "vulnerability_note": "Standard adult tolerance; prolonged or strenuous exertion above AQI 200 still increases respiratory irritation.",
    },
    "asthma": {
        "label": "Asthma",
        "risk_sensitivity": 2,
        "vulnerability_note": "Fine particulate matter (PM2.5) and gaseous irritants (NO2, O3, SO2) can trigger airway inflammation, coughing, and wheezing even at Moderate AQI (101–200).",
    },
    "respiratory": {
        "label": "Respiratory Conditions (COPD / Chronic Bronchitis)",
        "risk_sensitivity": 2,
        "vulnerability_note": "Pre-existing respiratory sensitivity increases mucus production, shortness of breath, and flare-up risk under elevated particulates.",
    },
    "cardiovascular": {
        "label": "Cardiovascular Conditions",
        "risk_sensitivity": 2,
        "vulnerability_note": "Inhaled PM2.5 crosses into systemic circulation, increasing vascular stress and cardiac strain during moderate-to-heavy pollution episodes.",
    },
    "children": {
        "label": "Children & Adolescents",
        "risk_sensitivity": 1,
        "vulnerability_note": "Developing lungs breathe more air per kilogram of body weight and absorb higher doses during active outdoor play.",
    },
    "elderly": {
        "label": "Elderly Individuals (65+)",
        "risk_sensitivity": 1,
        "vulnerability_note": "Age-related reductions in cardiopulmonary reserve increase susceptibility to elevated ambient particulates.",
    },
    "pregnant": {
        "label": "Pregnant Individuals",
        "risk_sensitivity": 2,
        "vulnerability_note": (
            "Authoritative public health reviews (WHO 2021; US EPA) recommend minimizing elevated PM2.5 and CO exposure during pregnancy, "
            "as sustained particulate exposure is associated with maternal cardiopulmonary stress and adverse birth outcomes."
        ),
    },
    "pollution_sensitive": {
        "label": "Pollution-Sensitive Individuals",
        "risk_sensitivity": 1,
        "vulnerability_note": "Heightened mucosal sensitivity causes throat, eye, and airway discomfort at moderate pollution levels.",
    },
}

OUTDOOR_ACTIVITIES: Dict[str, Dict[str, Any]] = {
    "general_outdoor": {"label": "General Outdoor Activities", "base_intensity": "moderate", "ventilation_load": 1},
    "walking": {"label": "Walking", "base_intensity": "low", "ventilation_load": 0},
    "jogging": {"label": "Jogging / Running", "base_intensity": "vigorous", "ventilation_load": 2},
    "cycling": {"label": "Cycling", "base_intensity": "vigorous", "ventilation_load": 2},
    "outdoor_exercise": {"label": "Outdoor Exercise / Sports", "base_intensity": "vigorous", "ventilation_load": 2},
    "travelling": {"label": "Travelling / Daily Commute", "base_intensity": "low", "ventilation_load": 0},
    "outdoor_work": {"label": "Outdoor Work / Field Duty", "base_intensity": "vigorous", "ventilation_load": 2},
    "school_activities": {"label": "School-Related Activities / Play", "base_intensity": "moderate", "ventilation_load": 1},
}

_POLLUTANT_HEALTH_EVIDENCE: Dict[str, Dict[str, Any]] = {
    "PM2.5": {
        "name": "Fine Particulate Matter (PM2.5)",
        "unit": "ug/m3",
        "effects": [
            "Deep lower-airway and alveolar irritation",
            "Increased coughing, wheezing, and bronchial reactivity",
            "Heightened cardiovascular strain in vulnerable groups",
        ],
    },
    "PM10": {
        "name": "Coarse Particulate Matter (PM10)",
        "unit": "ug/m3",
        "effects": [
            "Upper respiratory tract, nasal, and throat irritation",
            "Aggravation of bronchitis or allergic rhinitis symptoms",
            "Eye discomfort during windy dust resuspension",
        ],
    },
    "NO2": {
        "name": "Nitrogen Dioxide (NO2)",
        "unit": "ug/m3",
        "effects": [
            "Bronchial lining irritation near congested traffic corridors",
            "Heightened airway responsiveness in individuals with asthma",
        ],
    },
    "O3": {
        "name": "Ground-Level Ozone (O3)",
        "unit": "ug/m3",
        "effects": [
            "Reduced lung function efficiency during deep outdoor breathing",
            "Chest tightness, dry cough, and throat discomfort in afternoon sun",
        ],
    },
    "SO2": {
        "name": "Sulfur Dioxide (SO2)",
        "unit": "ug/m3",
        "effects": [
            "Rapid upper-airway constriction discomfort in sensitive airways",
            "Increased asthma symptom triggers near industrial zones",
        ],
    },
    "CO": {
        "name": "Carbon Monoxide (CO)",
        "unit": "mg/m3",
        "effects": [
            "Reduced oxygen transport capacity under strenuous outdoor exertion",
            "Fatigue or headache risk in poorly ventilated traffic areas",
        ],
    },
}

RECOMMENDATION_LEVELS = {
    "GO OUTDOORS": {
        "level": 1,
        "color_key": "green",
        "label": "GO OUTDOORS",
        "action_label": "Proceed with appropriate precautions",
    },
    "GO WITH CAUTION": {
        "level": 2,
        "color_key": "yellow",
        "label": "GO WITH CAUTION",
        "action_label": "Proceed with appropriate precautions",
    },
    "LIMIT OUTDOOR ACTIVITIES": {
        "level": 3,
        "color_key": "orange",
        "label": "LIMIT OUTDOOR ACTIVITIES",
        "action_label": "Reduce exposure or modify activity",
    },
    "STAY INDOORS IF POSSIBLE": {
        "level": 4,
        "color_key": "red",
        "label": "STAY INDOORS IF POSSIBLE",
        "action_label": "Prefer indoor activity",
    },
    "DATA UNAVAILABLE / UNCERTAIN": {
        "level": 0,
        "color_key": "grey",
        "label": "DATA UNAVAILABLE / UNCERTAIN",
        "action_label": "Insufficient reliable information",
    },
}


def _classify_source_reliability(reliability_status: str) -> str:
    """Keep source telemetry reliability strictly separate from AQI pollution severity."""
    rs = (reliability_status or "").lower()
    if rs.startswith("unavailable") or rs == "unsupported_location":
        return "unavailable"
    if rs in ("uncertain_degraded", "stale"):
        return "degraded_partial"
    if "cams" in rs or "modeled" in rs:
        return "modeled_proxy"
    if "replay" in rs or "ground" in rs or "reliable" in rs or "cpcb" in rs:
        return "reliable_ground"
    return "degraded_partial"


def reconcile_decision_level(
    predicted_aqi: Optional[float],
    predicted_risk_tier: Optional[int],
    high_risk_prob: Optional[float],
    upper_interval_aqi: Optional[float],
    health_profile: str = "healthy_adult",
    activity: str = "general_outdoor",
    duration_minutes: int = 30,
    intensity: Optional[str] = None,
    reliability_status: str = "reliable",
    lower_interval_aqi: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Documented regression-classification reconciliation & personalized 4-level decision policy.
    Returns exact recommendation string, Phase 9 action_label, uncertainty threshold crossing flags,
    and separate source reliability classification.
    """
    src_rel = _classify_source_reliability(reliability_status)
    if src_rel == "unavailable" or predicted_aqi is None:
        return {
            "recommendation": "DATA UNAVAILABLE / UNCERTAIN",
            "action_label": RECOMMENDATION_LEVELS["DATA UNAVAILABLE / UNCERTAIN"]["action_label"],
            "color_key": "grey",
            "source_reliability": "unavailable",
            "aqi_severity_band": "Data Unavailable",
            "uncertainty_crosses_threshold": False,
            "crossed_thresholds": [],
            "reconciliation_note": "Insufficient, stale, or unsupported environmental telemetry prevents issuing a reliable forecast.",
        }

    prof = HEALTH_PROFILES.get(health_profile, HEALTH_PROFILES["healthy_adult"])
    act = OUTDOOR_ACTIVITIES.get(activity, OUTDOOR_ACTIVITIES["general_outdoor"])

    eff_intensity = (intensity or act["base_intensity"]).lower()
    intensity_load = 2 if eff_intensity == "vigorous" else (1 if eff_intensity == "moderate" else 0)
    duration_load = 1 if int(duration_minutes) >= 60 else 0

    # Personal exposure strain score combines health sensitivity + inhaled ventilation dose
    personal_strain = prof["risk_sensitivity"] + (1 if (intensity_load + duration_load) >= 2 else 0)

    reconciled_note = "Regression AQI and risk classification align cleanly."
    aqi = float(predicted_aqi)
    hi = float(upper_interval_aqi) if upper_interval_aqi is not None else aqi
    lo = float(lower_interval_aqi) if lower_interval_aqi is not None else aqi
    tier = int(predicted_risk_tier) if predicted_risk_tier is not None else (0 if aqi <= 100 else (1 if aqi <= 300 else 2))

    # Detect prediction intervals straddling important CPCB health thresholds (100, 200, 300)
    crossed_thresholds = [t for t in (100, 200, 300) if lo <= t < hi]

    # Protective reconciliation when regression and classifier diverge
    if aqi > 300.0 or tier == 2:
        if aqi <= 300.0 and tier == 2:
            reconciled_note = (
                f"Classifier flagged High-Risk probability ({round((high_risk_prob or 0)*100, 1)}%) even though "
                f"point AQI ({aqi:.0f}) sat below 300; applying protective escalation."
            )
        elif aqi > 300.0 and tier < 2:
            reconciled_note = (
                f"Numerical AQI ({aqi:.0f}) falls in Very Poor/Severe CPCB band above 300; overriding moderate class."
            )
        base_level = 4
    elif aqi > 200.0:
        base_level = 3 if prof["risk_sensitivity"] == 0 and intensity_load < 2 and duration_load == 0 else 4
        if hi > 300.0 and prof["risk_sensitivity"] >= 1:
            base_level = 4
            reconciled_note = "Upper forecast uncertainty reaches Very Poor/Severe (>300 AQI); protecting sensitive profile."
    elif aqi > 100.0:
        if personal_strain >= 2 or (hi > 200.0 and prof["risk_sensitivity"] >= 1):
            base_level = 3
            if personal_strain < 2 and hi > 200.0:
                reconciled_note = "Forecast upper interval crosses AQI 200 (Poor); escalated for sensitive profile."
        else:
            base_level = 2
    elif aqi > 50.0:
        if prof["risk_sensitivity"] >= 2 and intensity_load >= 1:
            base_level = 2
        elif hi > 100.0 and prof["risk_sensitivity"] >= 1:
            base_level = 2
            reconciled_note = "Forecast upper interval crosses AQI 100 (Moderate); caution advised for sensitive profile."
        else:
            base_level = 1
    else:
        base_level = 1

    # Uncertain/degraded telemetry safeguard: prevent false "GO OUTDOORS" reassurance when uncertain
    if src_rel == "degraded_partial" and base_level == 1:
        base_level = 2
        reconciled_note = "Elevated uncertainty due to partial missing inputs or limited city calibration history."

    level_to_name = {
        1: "GO OUTDOORS",
        2: "GO WITH CAUTION",
        3: "LIMIT OUTDOOR ACTIVITIES",
        4: "STAY INDOORS IF POSSIBLE",
    }
    rec_name = level_to_name[base_level]
    return {
        "recommendation": rec_name,
        "action_label": RECOMMENDATION_LEVELS[rec_name]["action_label"],
        "color_key": RECOMMENDATION_LEVELS[rec_name]["color_key"],
        "source_reliability": src_rel,
        "aqi_severity_band": get_cpcb_category(aqi)["category"],
        "uncertainty_crosses_threshold": bool(crossed_thresholds),
        "crossed_thresholds": crossed_thresholds,
        "reconciliation_note": reconciled_note,
    }


def _build_activity_alternatives(
    rec: str,
    activity: str,
    duration_minutes: int,
    eff_intensity: str,
    alternative_day_info: Optional[Dict[str, Any]],
) -> list:
    alts = []
    if rec in ("LIMIT OUTDOOR ACTIVITIES", "STAY INDOORS IF POSSIBLE"):
        if duration_minutes > 20:
            alts.append(f"Shorten outdoor session from {duration_minutes} min to 15–20 min if travel is essential.")
        if eff_intensity in ("vigorous", "moderate"):
            alts.append("Lower exertion intensity (e.g., light walking instead of running/cycling) to reduce inhaled dose.")
        alts.append("Move activity indoors (gym, indoor walking track, or home mobility routine with filtered air).")
    elif rec == "GO WITH CAUTION" and eff_intensity == "vigorous":
        alts.append("Shift from vigorous exertion to moderate/light intensity or shorten duration.")
    if alternative_day_info and alternative_day_info.get("found"):
        alts.append(
            f"Consider moving activity to {alternative_day_info.get('weekday', '')} ({alternative_day_info.get('best_date')}, "
            f"estimated ~{alternative_day_info.get('predicted_aqi')} AQI — recheck forecast closer to the date)."
        )
    return alts


def build_personalized_advisory(
    location_label: str,
    predicted_aqi: Optional[float],
    predicted_risk_tier: Optional[int],
    high_risk_prob: Optional[float],
    prediction_interval: Optional[Dict[str, Any]],
    pollutant_info: Dict[str, Any],
    health_profile: str = "healthy_adult",
    activity: str = "general_outdoor",
    duration_minutes: int = 30,
    intensity: Optional[str] = None,
    reliability_status: str = "reliable",
    alternative_day_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build structured, scientifically grounded health advisory separating source reliability from AQI severity.
    Never fabricates a dominant pollutant (PM2.5) when pollutant evidence is missing.
    """
    prof = HEALTH_PROFILES.get(health_profile, HEALTH_PROFILES["healthy_adult"])
    act = OUTDOOR_ACTIVITIES.get(activity, OUTDOOR_ACTIVITIES["general_outdoor"])
    eff_intensity = (intensity or act["base_intensity"]).lower()
    refs = [
        "CPCB National Air Quality Index (NAQI) Health Statements (India)",
        "WHO Global Air Quality Guidelines (2021): PM2.5, PM10, O3, NO2, SO2, CO",
        "US EPA AQI Guidance for Sensitive Groups (incl. Pregnancy & Asthma)",
        "MoHFW / NPCCHH India Public Health Advisories on Air Pollution",
    ]

    _iv = prediction_interval if isinstance(prediction_interval, dict) else {}
    decision = reconcile_decision_level(
        predicted_aqi=predicted_aqi,
        predicted_risk_tier=predicted_risk_tier,
        high_risk_prob=high_risk_prob,
        upper_interval_aqi=_iv.get("high"),
        lower_interval_aqi=_iv.get("low"),
        health_profile=health_profile,
        activity=activity,
        duration_minutes=duration_minutes,
        intensity=eff_intensity,
        reliability_status=reliability_status,
    )
    rec = decision["recommendation"]

    if rec == "DATA UNAVAILABLE / UNCERTAIN":
        return {
            "location": location_label,
            "health_profile": prof["label"],
            "activity": act["label"],
            "duration_minutes": int(duration_minutes),
            "intensity": eff_intensity,
            "recommendation": rec,
            "action_label": decision["action_label"],
            "color_key": "grey",
            "cpcb_category": "Data Unavailable",
            "aqi_severity_band": "Data Unavailable",
            "source_reliability": decision["source_reliability"],
            "uncertainty_crosses_threshold": False,
            "crossed_thresholds": [],
            "dominant_pollutant_known": False,
            "reason": "Reliable current or historical model inputs are unavailable for this location right now.",
            "pollutant_explanation": "Insufficient pollutant observations to identify a dominant pollutant or verify exposure.",
            "potential_health_effects": [],
            "personalized_vulnerability": prof["vulnerability_note"],
            "precautions": [
                "Check official CPCB / local monitoring bulletins directly before prolonged outdoor exertion.",
                "Retry when fresh telemetry is available.",
            ],
            "activity_alternatives": ["Postpone strenuous outdoor planning until fresh monitoring data is available."],
            "alternative_dates": alternative_day_info,
            "reconciliation_note": decision["reconciliation_note"],
            "references": refs,
            "medical_disclaimer": (
                "Environmental exposure decision-support indicator aligned with CPCB, WHO, and EPA standards—not a "
                "medical diagnosis, disease-prediction tool, or guarantee of safety."
            ),
        }

    cpcb_cat = get_cpcb_category(predicted_aqi)
    dom_code = pollutant_info.get("dominant_pollutant")
    dom_known = bool(dom_code and dom_code in _POLLUTANT_HEALTH_EVIDENCE)
    pol_evidence = _POLLUTANT_HEALTH_EVIDENCE.get(dom_code) if dom_known else None
    pol_basis = pollutant_info.get("basis", "recent environmental observations")
    pol_val = pollutant_info.get("concentrations", {}).get(dom_code) if dom_known else None
    val_str = f" (~{pol_val} {pol_evidence['unit']})" if (pol_evidence and pol_val is not None) else ""
    dom_phrase = f"{pol_evidence['name']}{val_str}" if pol_evidence else "unconfirmed pollutant mix (insufficient pollutant breakdown)"

    if rec == "GO OUTDOORS":
        reason = (
            f"Predicted air quality sits in the {cpcb_cat['category']} band ({predicted_aqi:.0f} AQI), indicating comparatively lower ambient pollution risk for {act['label'].lower()}."
        )
        precautions = [
            f"Scheduled {act['label'].lower()} ({duration_minutes} min, {eff_intensity} intensity) is generally suitable, though roadside micro-environments may still carry localized exhaust.",
            "Stay hydrated and stop exertion if unusual coughing, wheezing, or throat irritation occurs.",
            "Check live morning AQI updates before departure.",
        ]
    elif rec == "GO WITH CAUTION":
        reason = (
            f"Predicted {cpcb_cat['category']} air quality ({predicted_aqi:.0f} AQI) driven by {dom_phrase} poses moderate risk during {duration_minutes}-minute {eff_intensity} exertion."
        )
        precautions = [
            f"Consider shortening {act['label'].lower()} or pacing at lighter intensity, especially for sensitive profiles ({prof['label']}).",
            "Prefer low-traffic parks/paths away from busy roadways and rush-hour congestion.",
            "Carry prescribed reliever medication if you manage asthma or chronic respiratory conditions.",
            "Verify updated morning air quality readings before stepping out.",
        ]
    elif rec == "LIMIT OUTDOOR ACTIVITIES":
        reason = (
            f"Elevated pollution ({cpcb_cat['category']}, predicted {predicted_aqi:.0f} AQI) with {dom_phrase} substantially increases respiratory exposure during {act['label'].lower()}."
        )
        act_phrase = act["label"].lower()
        precautions = [
            f"Reduce duration or avoid strenuous {act_phrase}" + ("" if "outdoor" in act_phrase else " outdoors") + "; shift exercise indoors.",
            "Limit unnecessary prolonged exposure during peak morning haze or traffic hours.",
            "Follow existing clinical management plans from your physician for asthma or cardiovascular care.",
            "Consider a well-fitted N95/FFP2 particulate respirator when commuting outdoors.",
            "Check updated air quality before leaving.",
        ]
    else:  # STAY INDOORS IF POSSIBLE
        reason = (
            f"High respiratory risk ({cpcb_cat['category']}, predicted {predicted_aqi:.0f} AQI) with {dom_phrase} creates unhealthy ambient exposure."
        )
        act_phrase = act["label"].lower()
        act_target = act_phrase if "outdoor" in act_phrase else f"outdoor {act_phrase}"
        precautions = [
            f"Cancel {act_target} and stay indoors as much as possible.",
            "Keep exterior doors and windows sealed during peak pollution hours; run HEPA filtration if available.",
            "Wear a tightly fitted N95/FFP2 respirator if essential travel cannot be postponed.",
            "Monitor symptoms closely and adhere to personal medical action plans.",
        ]

    unc_note = None
    if decision["uncertainty_crosses_threshold"] and prediction_interval:
        c_list = ", ".join(str(t) for t in decision["crossed_thresholds"])
        unc_note = (
            f"Forecast interval ({prediction_interval.get('low'):.0f}–{prediction_interval.get('high'):.0f} AQI) "
            f"crosses CPCB threshold(s) {c_list}; treat the band as borderline and recheck updates. "
            "Empirical interval coverage is lower in severe pollution episodes (>300 AQI)."
        )

    return {
        "location": location_label,
        "health_profile": prof["label"],
        "activity": act["label"],
        "duration_minutes": int(duration_minutes),
        "intensity": eff_intensity,
        "recommendation": rec,
        "action_label": decision["action_label"],
        "color_key": decision["color_key"],
        "cpcb_category": cpcb_cat["category"],
        "aqi_severity_band": decision["aqi_severity_band"],
        "source_reliability": decision["source_reliability"],
        "predicted_aqi": round(float(predicted_aqi), 1),
        "high_risk_probability_pct": round(float(high_risk_prob or 0.0) * 100.0, 1),
        "prediction_interval": prediction_interval,
        "uncertainty_crosses_threshold": decision["uncertainty_crosses_threshold"],
        "crossed_thresholds": decision["crossed_thresholds"],
        "uncertainty_note": unc_note,
        "dominant_pollutant_known": dom_known,
        "reason": reason,
        "pollutant_explanation": (
            f"Primary driver: {pol_evidence['name']}{val_str} — identified via {pol_basis}."
            if pol_evidence
            else f"Dominant pollutant not confirmed (insufficient pollutant breakdown via {pol_basis})."
        ),
        "potential_health_effects": pol_evidence["effects"] if pol_evidence else ["Elevated mixed-pollutant ambient exposure may irritate airways."],
        "personalized_vulnerability": prof["vulnerability_note"],
        "precautions": precautions,
        "activity_alternatives": _build_activity_alternatives(rec, activity, int(duration_minutes), eff_intensity, alternative_day_info),
        "alternative_dates": alternative_day_info,
        "reconciliation_note": decision["reconciliation_note"],
        "references": refs,
        "medical_disclaimer": (
            "Environmental exposure decision-support tool aligned with CPCB, WHO, EPA, and MoHFW/NPCCHH public health guidance—"
            "this system does not diagnose diseases, predict medical outcomes, or guarantee safety indoors or outdoors."
        ),
    }
