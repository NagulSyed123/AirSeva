"""
Data quality, observation freshness, timestamp validation, and prediction readiness checker for Air Seva.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from config import DEFAULT_MAX_OBSERVATION_AGE_HOURS

_CRITICAL_FEATURES = ["AQI", "AQI_lag_1", "wind_speed_10m_mean", "temperature_2m_mean"]


def assess_data_quality(
    latest_timestamp_str: Optional[str],
    missing_features: List[str],
    city_coverage_status: str,
    observation_type: str = "modeled_estimate",
    max_age_hours: float = DEFAULT_MAX_OBSERVATION_AGE_HOURS,
    is_partial_day: bool = False,
    reference_now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """
    Evaluate timestamp freshness, missing features, and city training coverage
    before allowing an outdoor recommendation.
    """
    freshness_status = "unknown"
    age_hours: Optional[float] = None
    timestamp_valid = False

    if latest_timestamp_str:
        try:
            clean_ts = str(latest_timestamp_str).replace("Z", "+00:00")
            parsed = datetime.fromisoformat(clean_ts)
            if parsed.tzinfo is None:
                from zoneinfo import ZoneInfo
                parsed = parsed.replace(tzinfo=ZoneInfo("Asia/Kolkata"))
            ref_utc = reference_now.astimezone(timezone.utc) if reference_now is not None else datetime.now(timezone.utc)
            age_hours = round((ref_utc - parsed.astimezone(timezone.utc)).total_seconds() / 3600.0, 1)
            timestamp_valid = True
            if age_hours < -0.25:
                freshness_status = "invalid_future_timestamp"
                timestamp_valid = False
            elif age_hours <= max_age_hours:
                freshness_status = "fresh_partial_day" if is_partial_day else "fresh"
            else:
                freshness_status = "stale"
        except Exception:
            freshness_status = "invalid_timestamp"

    missing_critical = [f for f in missing_features if f in _CRITICAL_FEATURES]

    if city_coverage_status == "unsupported":
        reliability_status = "unsupported_location"
        can_predict = False
        reason = "Location is not present in the evaluated training/benchmark partition yet."
    elif not timestamp_valid or freshness_status == "stale":
        reliability_status = "unavailable_stale_or_missing"
        can_predict = False
        reason = f"Environmental observation is {freshness_status} (age: {age_hours}h > {max_age_hours}h threshold)."
    elif missing_critical:
        reliability_status = "unavailable_missing_critical_features"
        can_predict = False
        reason = f"Missing critical required model inputs: {', '.join(missing_critical)}."
    elif len(missing_features) > 8 or city_coverage_status == "test_only_limited":
        reliability_status = "uncertain_degraded"
        can_predict = True
        reason = "Prediction issued with explicit uncertainty caveat due to partial missing inputs or out-of-train generalization."
    else:
        reliability_status = "reliable"
        can_predict = True
        reason = "Telemetry meets freshness and completeness checks."

    return {
        "can_predict": can_predict,
        "reliability_status": reliability_status,
        "freshness_status": freshness_status,
        "age_hours": age_hours,
        "observation_type": observation_type,
        "is_partial_day": is_partial_day,
        "missing_features_count": len(missing_features),
        "missing_features": missing_features,
        "city_coverage_status": city_coverage_status,
        "status_note": reason,
    }
