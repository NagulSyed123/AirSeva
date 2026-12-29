"""
AirSeva — Independent Prospective Live Champion vs Challenger Evaluation Engine
(`V3.8.1_2300_Clean` vs `E1_GrandHybrid_Fixed_Causal`, plus separate `V3.9_RT_Snapshot_Hybrid`).

Design Guarantees:
- Append-only immutability enforced by SQLite BEFORE UPDATE / BEFORE DELETE triggers on
  both issued forecasts and verified ground-truth outcome rows.
- Strict pre-observation gate: rejects any issuance at or after target_date_ist 00:00:00 IST.
- Zero silent fallback: if required features are missing (<90% parity), records an explicit
  immutable `BLOCKED_FEATURE_GAP` row rather than substituting fallback or reconstructed inputs.
- Strict canonical ground-truth gate: >=16 distinct IST observed hours, >=3 pollutants incl.
  PM2.5 or PM10, and strictly excludes replay, simulated, or modeled atmospheric estimates.
- Head-to-head comparison runs exclusively on IDENTICAL verified (city, target_date_ist) pairs
  where both candidates have status='ISSUED' and full verified feature parity.
- Deployed operational tier (`V3.9_RT_Snapshot_Hybrid`) is evaluated separately.
- Suppresses live performance percentages whenever verified_pairs < 25.
"""

from __future__ import annotations

import json
import math
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
IST_TZ = ZoneInfo("Asia/Kolkata")

_COL_PROSP_DB = Path.home() / "Library" / "Application Support" / "AirSevaCollector" / "AirSeva" / "data" / "prospective_e1_v381.db"
LOCAL_PROSP_DB = PROJECT_ROOT / "data" / "prospective_e1_v381.db"
DEFAULT_PROSPECTIVE_DB = _COL_PROSP_DB if _COL_PROSP_DB.exists() else LOCAL_PROSP_DB
MANIFEST_PATH = PROJECT_ROOT / "reports" / "prospective_e1_v381" / "prospective_protocol_and_manifest.json"

CHAMPION_ID = "V3.8.1_2300_Clean"
CHALLENGER_ID = "E1_GrandHybrid_Fixed_Causal"
DEPLOYED_OPS_ID = "V3.9_RT_Snapshot_Hybrid"
FALLBACK_OPS_ID = "V3.8.1_Ops_Clean"

VALID_CANONICAL_SOURCES = {
    "cpcb_ogd_realtime_hourly",
    "data_gov_in_cpcb_realtime",
    "xkdr_cpcb_verified_hourly",
}
INVALID_SOURCE_TOKENS = ("replay", "modeled", "cams", "silam", "simulated", "synthetic", "fallback")

MILESTONES = (25, 50, 100, 200)
SUPPRESS_PCT_MIN_PAIRS = 25

CITY_REGION_MAP: Dict[str, str] = {
    "Delhi": "NCR_Core", "Gurugram": "NCR_Core", "Faridabad": "NCR_Core", "Noida": "NCR_Core",
    "Patna": "IGP_Alluvial", "Lucknow": "IGP_Alluvial", "Kanpur": "IGP_Alluvial", "Agra": "IGP_Alluvial",
    "Amritsar": "IGP_Alluvial", "Chandigarh": "IGP_Alluvial", "Muzaffarpur": "IGP_Alluvial",
    "Kolkata": "East_Industrial", "Talcher": "East_Industrial", "Brajrajnagar": "East_Industrial",
    "Durgapur": "East_Industrial", "Guwahati": "East_Industrial", "Shillong": "East_Industrial",
    "Aizawl": "East_Industrial",
    "Mumbai": "West_Arid_Central", "Ahmedabad": "West_Arid_Central", "Jaipur": "West_Arid_Central",
    "Bhopal": "West_Arid_Central", "Indore": "West_Arid_Central", "Nagpur": "West_Arid_Central",
    "Pune": "West_Arid_Central",
    "Bengaluru": "South_Coastal_NE", "Chennai": "South_Coastal_NE", "Hyderabad": "South_Coastal_NE",
    "Visakhapatnam": "South_Coastal_NE", "Vijayawada": "South_Coastal_NE",
    "Amaravati": "South_Coastal_NE", "Thiruvananthapuram": "South_Coastal_NE",
    "Kochi": "South_Coastal_NE", "Ernakulam": "South_Coastal_NE",
}


def load_protocol_manifest(manifest_path: Path = MANIFEST_PATH) -> Dict[str, Any]:
    if not manifest_path.exists():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def map_3class_tier(aqi: float) -> int:
    if aqi <= 100.0:
        return 0
    if aqi <= 300.0:
        return 1
    return 2


def _season_from_date(date_str: str) -> str:
    m = int(str(date_str)[5:7])
    if m in (12, 1, 2):
        return "Winter"
    if m in (3, 4, 5):
        return "Summer"
    if m in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def init_prospective_db(db_path: str | Path = DEFAULT_PROSPECTIVE_DB) -> None:
    """Initialize dedicated append-only SQLite DB with immutability triggers."""
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(p), timeout=15) as con:
        con.execute("PRAGMA journal_mode=WAL;")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS prospective_eval_forecasts (
                forecast_id TEXT PRIMARY KEY,
                model_version TEXT NOT NULL,
                model_checksum_sha256 TEXT NOT NULL,
                city TEXT NOT NULL,
                region TEXT NOT NULL,
                cutoff_tag TEXT NOT NULL,
                issued_at_ist TEXT NOT NULL,
                issued_at_utc TEXT NOT NULL,
                target_date_ist TEXT NOT NULL,
                obs_availability_ts TEXT,
                input_sources_json TEXT NOT NULL,
                features_present INTEGER NOT NULL,
                features_total INTEGER NOT NULL,
                feature_parity_status TEXT NOT NULL,
                predicted_aqi REAL,
                predicted_category TEXT,
                ci_low_80 REAL,
                ci_high_80 REAL,
                ci_low_90 REAL,
                ci_high_90 REAL,
                probs_json TEXT,
                advisory_decision TEXT,
                inference_latency_ms REAL,
                memory_mb REAL,
                data_quality_status TEXT NOT NULL,
                status TEXT NOT NULL,
                is_live_prospective INTEGER NOT NULL DEFAULT 1 CHECK(is_live_prospective = 1),
                notes TEXT,
                UNIQUE(model_version, city, target_date_ist, cutoff_tag)
            );
            """
        )
        con.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_prosp_fc_no_update
            BEFORE UPDATE ON prospective_eval_forecasts
            BEGIN
                SELECT RAISE(ABORT, 'Immutable prospective forecast record: updates forbidden');
            END;
            """
        )
        con.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_prosp_fc_no_delete
            BEFORE DELETE ON prospective_eval_forecasts
            BEGIN
                SELECT RAISE(ABORT, 'Immutable prospective forecast record: deletes forbidden');
            END;
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS prospective_eval_outcomes (
                outcome_id TEXT PRIMARY KEY,
                city TEXT NOT NULL,
                target_date_ist TEXT NOT NULL,
                canonical_source TEXT NOT NULL,
                distinct_hours_obs INTEGER NOT NULL,
                pollutants_valid_count INTEGER NOT NULL,
                has_pm25_or_pm10 INTEGER NOT NULL,
                actual_aqi REAL,
                actual_category TEXT,
                actual_tier_3class INTEGER,
                validation_status TEXT NOT NULL,
                recorded_at_utc TEXT NOT NULL,
                rejection_reason TEXT,
                UNIQUE(city, target_date_ist)
            );
            """
        )
        con.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_prosp_out_no_update
            BEFORE UPDATE ON prospective_eval_outcomes
            BEGIN
                SELECT RAISE(ABORT, 'Immutable prospective outcome record: updates forbidden');
            END;
            """
        )
        con.execute(
            """
            CREATE TRIGGER IF NOT EXISTS trg_prosp_out_no_delete
            BEFORE DELETE ON prospective_eval_outcomes
            BEGIN
                SELECT RAISE(ABORT, 'Immutable prospective outcome record: deletes forbidden');
            END;
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS prospective_eval_audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_at_utc TEXT NOT NULL,
                event_type TEXT NOT NULL,
                model_version TEXT,
                city TEXT,
                target_date_ist TEXT,
                detail TEXT
            );
            """
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_prosp_fc_pair ON prospective_eval_forecasts(target_date_ist, city, model_version);"
        )
        con.commit()


def _log_audit(
    con: sqlite3.Connection,
    event_type: str,
    model_version: Optional[str],
    city: Optional[str],
    target_date_ist: Optional[str],
    detail: str,
) -> None:
    con.execute(
        """
        INSERT INTO prospective_eval_audit_log (event_at_utc, event_type, model_version, city, target_date_ist, detail)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (datetime.now(timezone.utc).isoformat(), event_type, model_version, city, target_date_ist, detail),
    )


def record_prospective_forecast(
    db_path: str | Path,
    *,
    model_version: str,
    model_checksum_sha256: str,
    city: str,
    cutoff_tag: str,
    issued_at_ist: datetime,
    target_date_ist: str,
    input_sources: Sequence[str],
    features_present: int,
    features_total: int,
    predicted_aqi: Optional[float] = None,
    predicted_category: Optional[str] = None,
    ci_low_80: Optional[float] = None,
    ci_high_80: Optional[float] = None,
    ci_low_90: Optional[float] = None,
    ci_high_90: Optional[float] = None,
    probs: Optional[Dict[str, float]] = None,
    advisory_decision: Optional[str] = None,
    obs_availability_ts: Optional[str] = None,
    inference_latency_ms: Optional[float] = None,
    memory_mb: Optional[float] = None,
    data_quality_status: str = "verified",
    status: str = "ISSUED",
    notes: str = "",
    min_parity_frac: float = 0.90,
    missing_mandatory_features: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Append one immutable pre-observation forecast record.
    Rejects any forecast issued on or after target_date_ist 00:00:00 IST,
    AND for `2300_IST_strict`, rejects any observation timestamp > issue_date_ist 23:00:00 IST
    (even if issued before midnight!). Never assumes 90% parity suffices if mandatory features miss.
    """
    init_prospective_db(db_path)
    if issued_at_ist.tzinfo is None:
        issued_ist = issued_at_ist.replace(tzinfo=IST_TZ)
    else:
        issued_ist = issued_at_ist.astimezone(IST_TZ)

    target_midnight = datetime.strptime(target_date_ist, "%Y-%m-%d").replace(tzinfo=IST_TZ)
    if issued_ist >= target_midnight:
        with sqlite3.connect(str(db_path), timeout=15) as con:
            _log_audit(con, "REJECTED_POST_OBSERVATION", model_version, city, target_date_ist,
                       f"issued_at_ist={issued_ist.isoformat()} >= target_midnight={target_midnight.isoformat()}")
            con.commit()
        raise ValueError("Pre-observation violation: forecast cannot be issued on or after target date 00:00 IST.")

    # Phase 5 strict 23:00 IST cutoff validation: reject post-cutoff observations even before midnight!
    if cutoff_tag == "2300_IST_strict":
        issue_date_dt = datetime.strptime(target_date_ist, "%Y-%m-%d").replace(tzinfo=IST_TZ)
        declared_cutoff = issue_date_dt - pd.Timedelta(hours=1)
        if obs_availability_ts:
            try:
                obs_dt = pd.to_datetime(obs_availability_ts, utc=True)
                if obs_dt > pd.Timestamp(declared_cutoff.astimezone(timezone.utc)):
                    with sqlite3.connect(str(db_path), timeout=15) as con:
                        _log_audit(con, "REJECTED_POST_CUTOFF_OBS", model_version, city, target_date_ist,
                                   f"obs_availability_ts={obs_availability_ts} > declared_cutoff={declared_cutoff.isoformat()}")
                        con.commit()
                    raise ValueError(
                        f"Strict 23:00 IST violation: observation timestamp {obs_availability_ts} exceeds declared cutoff {declared_cutoff.isoformat()}."
                    )
            except ValueError:
                raise
            except Exception:
                pass

    parity_frac = (features_present / max(1, features_total))
    miss_mand = list(missing_mandatory_features or [])
    if status == "ISSUED" and (len(miss_mand) > 0 or parity_frac < min_parity_frac):
        eff_status = "BLOCKED_FEATURE_GAP"
        parity_status = "BLOCKED_MISSING_MANDATORY" if miss_mand else "BLOCKED_MISSING_FEATURES"
        if miss_mand:
            notes = (notes + f" | missing_mandatory={','.join(miss_mand[:8])}").strip(" |")
    elif status == "ISSUED":
        eff_status = "ISSUED"
        parity_status = "FULL_PARITY"
    else:
        eff_status = status
        parity_status = "UNAVAILABLE" if status == "FAILED_API" else "BLOCKED_MISSING_FEATURES"

    fid = str(uuid.uuid4())
    region = CITY_REGION_MAP.get(city, "Other")
    with sqlite3.connect(str(db_path), timeout=15) as con:
        existing = con.execute(
            """
            SELECT forecast_id FROM prospective_eval_forecasts
            WHERE model_version=? AND city=? AND target_date_ist=? AND cutoff_tag=?
            """,
            (model_version, city, target_date_ist, cutoff_tag),
        ).fetchone()
        if existing is not None:
            _log_audit(con, "REJECTED_OVERWRITE_ATTEMPT", model_version, city, target_date_ist,
                       f"Attempted duplicate/revision for existing immutable forecast_id={existing[0]}")
            con.commit()
            return {"inserted": False, "reason": "immutable_exists", "existing_forecast_id": existing[0]}

        con.execute(
            """
            INSERT INTO prospective_eval_forecasts (
                forecast_id, model_version, model_checksum_sha256, city, region, cutoff_tag,
                issued_at_ist, issued_at_utc, target_date_ist, obs_availability_ts,
                input_sources_json, features_present, features_total, feature_parity_status,
                predicted_aqi, predicted_category, ci_low_80, ci_high_80, ci_low_90, ci_high_90,
                probs_json, advisory_decision, inference_latency_ms, memory_mb,
                data_quality_status, status, is_live_prospective, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (
                fid, model_version, model_checksum_sha256, city, region, cutoff_tag,
                issued_ist.isoformat(timespec="seconds"),
                issued_ist.astimezone(timezone.utc).isoformat(timespec="seconds"),
                target_date_ist, obs_availability_ts,
                json.dumps(list(input_sources)), int(features_present), int(features_total), parity_status,
                None if predicted_aqi is None else round(float(predicted_aqi), 2),
                predicted_category,
                None if ci_low_80 is None else round(float(ci_low_80), 2),
                None if ci_high_80 is None else round(float(ci_high_80), 2),
                None if ci_low_90 is None else round(float(ci_low_90), 2),
                None if ci_high_90 is None else round(float(ci_high_90), 2),
                json.dumps(probs) if probs is not None else None,
                advisory_decision,
                None if inference_latency_ms is None else round(float(inference_latency_ms), 2),
                None if memory_mb is None else round(float(memory_mb), 2),
                data_quality_status, eff_status, notes,
            ),
        )
        _log_audit(con, "FORECAST_RECORDED", model_version, city, target_date_ist,
                   f"forecast_id={fid} status={eff_status} parity={features_present}/{features_total}")
        con.commit()
    return {"inserted": True, "forecast_id": fid, "status": eff_status, "feature_parity_status": parity_status}


def record_canonical_outcome(
    db_path: str | Path,
    *,
    city: str,
    target_date_ist: str,
    canonical_source: str,
    distinct_hours_obs: int,
    pollutants_valid_count: int,
    has_pm25_or_pm10: bool,
    actual_aqi: Optional[float],
    actual_category: Optional[str] = None,
    min_hours: int = 16,
    min_pollutants: int = 3,
) -> Dict[str, Any]:
    """
    Reconcile one canonical ground-truth day into the immutable outcomes ledger.
    Strictly rejects replay/modeled/simulated sources and incomplete days (<16h or <3 pollutants).
    """
    init_prospective_db(db_path)
    src_l = str(canonical_source).strip().lower()
    rejection_reason: Optional[str] = None
    val_status = "VERIFIED"

    if any(tok in src_l for tok in INVALID_SOURCE_TOKENS) or src_l not in VALID_CANONICAL_SOURCES:
        val_status = "INVALID_NON_CANONICAL_SOURCE"
        rejection_reason = f"Rejected non-canonical source: {canonical_source}"
    elif distinct_hours_obs < min_hours:
        val_status = "INVALID_INCOMPLETE_HOURS"
        rejection_reason = f"Only {distinct_hours_obs} distinct IST hours (<{min_hours} required)"
    elif pollutants_valid_count < min_pollutants or not has_pm25_or_pm10:
        val_status = "INVALID_INCOMPLETE_POLLUTANTS"
        rejection_reason = f"pollutants={pollutants_valid_count} (<{min_pollutants}) or missing PM2.5/PM10"
    elif actual_aqi is None or not math.isfinite(float(actual_aqi)) or not (0.0 <= float(actual_aqi) <= 500.0):
        val_status = "INVALID_AQI_VALUE"
        rejection_reason = f"Invalid actual_aqi={actual_aqi}"

    oid = str(uuid.uuid4())
    stored_aqi = round(float(actual_aqi), 2) if (val_status == "VERIFIED" and actual_aqi is not None) else None
    stored_tier = map_3class_tier(stored_aqi) if stored_aqi is not None else None
    with sqlite3.connect(str(db_path), timeout=15) as con:
        existing = con.execute(
            "SELECT outcome_id, validation_status FROM prospective_eval_outcomes WHERE city=? AND target_date_ist=?",
            (city, target_date_ist),
        ).fetchone()
        if existing is not None:
            return {"inserted": False, "reason": "immutable_exists", "existing_outcome_id": existing[0], "validation_status": existing[1]}
        con.execute(
            """
            INSERT INTO prospective_eval_outcomes (
                outcome_id, city, target_date_ist, canonical_source, distinct_hours_obs,
                pollutants_valid_count, has_pm25_or_pm10, actual_aqi, actual_category,
                actual_tier_3class, validation_status, recorded_at_utc, rejection_reason
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                oid, city, target_date_ist, canonical_source, int(distinct_hours_obs),
                int(pollutants_valid_count), int(bool(has_pm25_or_pm10)),
                stored_aqi, actual_category if val_status == "VERIFIED" else None,
                stored_tier, val_status, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                rejection_reason,
            ),
        )
        _log_audit(con, f"OUTCOME_{val_status}", None, city, target_date_ist, rejection_reason or f"actual_aqi={stored_aqi}")
        con.commit()
    return {"inserted": True, "outcome_id": oid, "validation_status": val_status, "rejection_reason": rejection_reason}


def _ece_binary(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> Optional[float]:
    if len(y) == 0:
        return None
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    return round(float(sum((idx == b).mean() * abs(y[idx == b].mean() - p[idx == b].mean()) for b in range(n_bins) if (idx == b).any())), 5)


def _compute_single_metrics(df: pd.DataFrame, include_recall: bool = False) -> Dict[str, Any]:
    y_aqi = df["actual_aqi"].to_numpy(dtype=np.float64)
    p_aqi = df["predicted_aqi"].to_numpy(dtype=np.float64)
    yt = np.array([map_3class_tier(v) for v in y_aqi], dtype=int)
    pt = np.array([map_3class_tier(v) for v in p_aqi], dtype=int)
    y_hr = (yt == 2).astype(int)
    p_hr = (pt == 2).astype(int)

    p_probs = []
    p_hr_prob = []
    p_sen_flag = []
    for raw in df["probs_json"]:
        d = json.loads(raw) if isinstance(raw, str) and raw else {}
        p_hr_v = d.get("high")
        p_sen_v = d.get("sensitive_prob", p_hr_v)
        p_hr_prob.append(float(p_hr_v) if p_hr_v is not None else np.nan)
        p_sen_flag.append(1 if (p_sen_v is not None and float(p_sen_v) >= 0.025) else 0)
        if all(k in d for k in ("low", "mod", "high")):
            p_probs.append([float(d["low"]), float(d["mod"]), float(d["high"])])
    p_hr_arr = np.asarray(p_hr_prob, dtype=np.float64)
    has_p_hr = np.all(np.isfinite(p_hr_arr)) and len(np.unique(y_hr)) == 2

    out: Dict[str, Any] = {
        "n": int(len(df)),
        "accuracy_3class_pct": round(100.0 * float(accuracy_score(yt, pt)), 2),
        "macro_f1_pct": round(100.0 * float(f1_score(yt, pt, average="macro", zero_division=0)), 2),
        "balanced_accuracy_pct": round(100.0 * float(balanced_accuracy_score(yt, pt)), 2),
        "hr_precision_pct": round(100.0 * float(precision_score(y_hr, p_hr, zero_division=0)), 2) if int(p_hr.sum()) > 0 else None,
        "r2": round(float(r2_score(y_aqi, p_aqi)), 4) if float(np.var(y_aqi)) > 1e-9 else None,
        "rmse": round(float(np.sqrt(mean_squared_error(y_aqi, p_aqi))), 2),
        "mae": round(float(mean_absolute_error(y_aqi, p_aqi)), 2),
        "roc_auc_hr": round(float(roc_auc_score(y_hr, p_hr_arr)), 4) if has_p_hr else None,
        "pr_auc_hr": round(float(average_precision_score(y_hr, p_hr_arr)), 4) if has_p_hr else None,
        "brier_hr": round(float(brier_score_loss(y_hr, p_hr_arr)), 5) if np.all(np.isfinite(p_hr_arr)) else None,
        "ece_hr": _ece_binary(y_hr, p_hr_arr) if np.all(np.isfinite(p_hr_arr)) else None,
        "latency_p95_ms": round(float(np.nanpercentile(df["inference_latency_ms"].astype(float), 95)), 1) if df["inference_latency_ms"].notna().any() else None,
        "confusion_matrix_raw_counts": confusion_matrix(yt, pt, labels=[0, 1, 2]).tolist(),
    }
    if df["ci_low_80"].notna().all() and df["ci_high_80"].notna().all():
        lo80 = df["ci_low_80"].to_numpy(dtype=np.float64)
        hi80 = df["ci_high_80"].to_numpy(dtype=np.float64)
        out["coverage_80_pct"] = round(100.0 * float(np.mean((y_aqi >= lo80) & (y_aqi <= hi80))), 2)
    if df["ci_low_90"].notna().all() and df["ci_high_90"].notna().all():
        lo90 = df["ci_low_90"].to_numpy(dtype=np.float64)
        hi90 = df["ci_high_90"].to_numpy(dtype=np.float64)
        out["coverage_90_pct"] = round(100.0 * float(np.mean((y_aqi >= lo90) & (y_aqi <= hi90))), 2)
    if "memory_mb" in df.columns and df["memory_mb"].notna().any():
        out["memory_p95_mb"] = round(float(np.nanpercentile(df["memory_mb"].astype(float), 95)), 1)
    if "region" in df.columns:
        by_reg: Dict[str, Dict[str, Any]] = {}
        for rg, grp in df.groupby("region"):
            if len(grp) >= 3:
                gy = grp["actual_aqi"].to_numpy(dtype=np.float64)
                gp = grp["predicted_aqi"].to_numpy(dtype=np.float64)
                by_reg[str(rg)] = {
                    "n": int(len(grp)),
                    "accuracy_3class_pct": round(100.0 * float(accuracy_score([map_3class_tier(v) for v in gy], [map_3class_tier(v) for v in gp])), 2),
                    "mae": round(float(mean_absolute_error(gy, gp)), 2),
                    "rmse": round(float(np.sqrt(mean_squared_error(gy, gp))), 2),
                }
        out["by_region"] = by_reg
    if "target_date_ist" in df.columns:
        by_sea: Dict[str, Dict[str, Any]] = {}
        seas = df["target_date_ist"].map(_season_from_date)
        for se, grp in df.groupby(seas):
            if len(grp) >= 3:
                gy = grp["actual_aqi"].to_numpy(dtype=np.float64)
                gp = grp["predicted_aqi"].to_numpy(dtype=np.float64)
                by_sea[str(se)] = {
                    "n": int(len(grp)),
                    "accuracy_3class_pct": round(100.0 * float(accuracy_score([map_3class_tier(v) for v in gy], [map_3class_tier(v) for v in gp])), 2),
                    "mae": round(float(mean_absolute_error(gy, gp)), 2),
                    "rmse": round(float(np.sqrt(mean_squared_error(gy, gp))), 2),
                }
        out["by_season"] = by_sea
    if include_recall:
        out["hr_recall_pct"] = round(100.0 * float(recall_score(y_hr, p_hr, zero_division=0)), 2) if int(y_hr.sum()) > 0 else None
        out["sens_recall_pct"] = round(100.0 * float(recall_score(y_hr, np.asarray(p_sen_flag), zero_division=0)), 2) if int(y_hr.sum()) > 0 else None
        out["far_hr_pct"] = round(100.0 * float(((p_hr == 1) & (y_hr == 0)).sum() / max(1, (y_hr == 0).sum())), 3)
    return out


def _paired_block_bootstrap(
    dates: Sequence[str],
    y_aqi: np.ndarray,
    champ_pred: np.ndarray,
    chal_pred: np.ndarray,
    B: int = 500,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    dt = pd.to_datetime(list(dates))
    blk = ((dt - dt.min()).days // 7).to_numpy()
    u = np.unique(blk)
    if len(u) < 2:
        return None
    rng = np.random.default_rng(seed)
    bidx = [np.where(blk == b)[0] for b in u]
    nb = len(u)
    yt = np.array([map_3class_tier(v) for v in y_aqi], dtype=int)
    c_t = np.array([map_3class_tier(v) for v in champ_pred], dtype=int)
    e_t = np.array([map_3class_tier(v) for v in chal_pred], dtype=int)
    d_acc, d_rmse, d_mae = [], [], []
    for _ in range(B):
        idx = np.concatenate([bidx[c] for c in rng.integers(0, nb, size=nb)])
        d_acc.append(100.0 * (accuracy_score(yt[idx], e_t[idx]) - accuracy_score(yt[idx], c_t[idx])))
        d_rmse.append(np.sqrt(mean_squared_error(y_aqi[idx], chal_pred[idx])) - np.sqrt(mean_squared_error(y_aqi[idx], champ_pred[idx])))
        d_mae.append(mean_absolute_error(y_aqi[idx], chal_pred[idx]) - mean_absolute_error(y_aqi[idx], champ_pred[idx]))
    def _s(vals):
        arr = np.asarray(vals)
        return {"mean": round(float(arr.mean()), 3), "ci95": [round(float(np.quantile(arr, 0.025)), 3), round(float(np.quantile(arr, 0.975)), 3)]}
    return {"n_7day_blocks": int(nb), "delta_acc_pp": _s(d_acc), "delta_rmse": _s(d_rmse), "delta_mae": _s(d_mae)}


def build_prospective_comparison_report(
    db_path: str | Path = DEFAULT_PROSPECTIVE_DB,
    include_recall: bool = False,
    bootstrap_B: int = 500,
) -> Dict[str, Any]:
    """
    Build the complete read-only prospective evaluation report strictly comparing
    `V3.8.1_2300_Clean` vs `E1_GrandHybrid_Fixed_Causal` on IDENTICAL verified pairs,
    plus separate `V3.9_RT_Snapshot_Hybrid` operational status.
    Never shows live performance percentages when verified_pairs < 25.
    """
    manifest = load_protocol_manifest()
    p = Path(db_path)
    criteria = manifest.get("pre_registered_winner_criteria", {
        "min_verified_paired_city_dates": 1000,
        "min_distinct_calendar_days": 60,
        "min_distinct_cities": 15,
        "min_indian_regions": 4,
        "min_verified_high_risk_gt300_events": 30,
        "min_distinct_seasons": 2,
    })

    if not p.exists():
        return {
            "ledger_initialized": False,
            "data_separation_note": "Prospective live evaluation ONLY (is_live_prospective=1). Strictly separate from frozen 2025-2026 historical benchmarks.",
            "champion_id": CHAMPION_ID,
            "challenger_id": CHALLENGER_ID,
            "deployed_ops_id": DEPLOYED_OPS_ID,
            "champion_status": manifest.get("candidates", {}).get(CHAMPION_ID, {}).get("live_feature_readiness", "PARTIAL_BLOCKED_FEATURE_PIPELINE"),
            "challenger_status": manifest.get("candidates", {}).get(CHALLENGER_ID, {}).get("live_feature_readiness", "BLOCKED_NOT_LIVE_READY"),
            "deployed_ops_status": manifest.get("candidates", {}).get(DEPLOYED_OPS_ID, {}).get("live_feature_readiness", "LIVE_OPERATIONAL_READY"),
            "champion_blockers": manifest.get("candidates", {}).get(CHAMPION_ID, {}).get("operational_blockers", []),
            "challenger_blockers": manifest.get("candidates", {}).get(CHALLENGER_ID, {}).get("operational_blockers", []),
            "counts": {"total_issued": 0, "verified_pairs": 0, "pending_verification": 0, "blocked_feature_gap": 0, "failed_api": 0, "invalid_outcomes": 0},
            "live_evaluation_period": {"start": None, "end": None, "distinct_days": 0, "distinct_cities": 0, "distinct_regions": 0, "hr_events": 0, "distinct_seasons": 0},
            "percentages_suppressed": True,
            "comparison_status": "insufficient_verified_data",
            "decision": "INCONCLUSIVE_CONTINUE_COLLECTION",
            "metrics": None,
            "paired_bootstrap_ci": None,
            "actual_vs_predicted_points": [],
            "milestones": [{"target": m, "reached": False, "monitoring_only": True} for m in MILESTONES],
            "validation_requirements": criteria,
            "deployed_ops_separate": {"model_version": DEPLOYED_OPS_ID, "issued": 0, "verified": 0, "pending": 0, "percentages_suppressed": True, "metrics": None},
            "fallback_ops_separate": {"model_version": FALLBACK_OPS_ID, "issued": 0, "verified": 0, "pending": 0, "percentages_suppressed": True, "metrics": None},
        }

    with sqlite3.connect(str(p), timeout=15) as con:
        df_fc = pd.read_sql_query("SELECT * FROM prospective_eval_forecasts", con)
        df_out = pd.read_sql_query("SELECT * FROM prospective_eval_outcomes", con)

    inv_outcomes = int((df_out["validation_status"] != "VERIFIED").sum()) if not df_out.empty else 0
    df_ver_out = df_out[df_out["validation_status"] == "VERIFIED"].copy() if not df_out.empty else pd.DataFrame()

    # Counts across Champion + Challenger (excluding deployed ops separate tier)
    df_cc = df_fc[df_fc["model_version"].isin([CHAMPION_ID, CHALLENGER_ID])].copy() if not df_fc.empty else pd.DataFrame()
    total_issued = int((df_cc["status"] == "ISSUED").sum()) if not df_cc.empty else 0
    blocked_cnt = int((df_cc["status"] == "BLOCKED_FEATURE_GAP").sum()) if not df_cc.empty else 0
    failed_cnt = int((df_cc["status"] == "FAILED_API").sum()) if not df_cc.empty else 0

    # Strict identical (city, target_date_ist) pairing for ISSUED FULL_PARITY rows only
    df_ch = df_cc[(df_cc["model_version"] == CHAMPION_ID) & (df_cc["status"] == "ISSUED") & (df_cc["feature_parity_status"] == "FULL_PARITY")] if not df_cc.empty else pd.DataFrame()
    df_e1 = df_cc[(df_cc["model_version"] == CHALLENGER_ID) & (df_cc["status"] == "ISSUED") & (df_cc["feature_parity_status"] == "FULL_PARITY")] if not df_cc.empty else pd.DataFrame()

    paired_issued = pd.DataFrame()
    if not df_ch.empty and not df_e1.empty:
        paired_issued = df_ch.merge(df_e1, on=["city", "target_date_ist"], suffixes=("_ch", "_e1"))

    paired_ver = pd.DataFrame()
    if not paired_issued.empty and not df_ver_out.empty:
        paired_ver = paired_issued.merge(df_ver_out[["city", "target_date_ist", "actual_aqi", "canonical_source"]], on=["city", "target_date_ist"])

    n_pairs = int(len(paired_ver))
    n_pending = max(0, int(len(paired_issued)) - n_pairs)

    if n_pairs > 0:
        dates = sorted(paired_ver["target_date_ist"].unique().tolist())
        distinct_days = len(dates)
        distinct_cities = int(paired_ver["city"].nunique())
        distinct_regions = int(paired_ver["region_ch"].nunique())
        hr_events = int((paired_ver["actual_aqi"] > 300.0).sum())
        distinct_seasons = len({_season_from_date(d) for d in dates})
        period = {"start": dates[0], "end": dates[-1], "distinct_days": distinct_days, "distinct_cities": distinct_cities,
                  "distinct_regions": distinct_regions, "hr_events": hr_events, "distinct_seasons": distinct_seasons}
        avp_pts = [
            {"city": str(r["city"]), "date": str(r["target_date_ist"]),
             "actual": round(float(r["actual_aqi"]), 1),
             "v381": round(float(r["predicted_aqi_ch"]), 1),
             "e1": round(float(r["predicted_aqi_e1"]), 1)}
            for _, r in paired_ver.tail(120).iterrows()
        ]
    else:
        period = {"start": None, "end": None, "distinct_days": 0, "distinct_cities": 0, "distinct_regions": 0, "hr_events": 0, "distinct_seasons": 0}
        avp_pts = []

    suppress = n_pairs < SUPPRESS_PCT_MIN_PAIRS
    metrics_out = None
    boot_out = None
    if not suppress:
        df_c_sub = paired_ver[[c for c in paired_ver.columns if c.endswith("_ch")] + ["city", "target_date_ist", "actual_aqi"]].rename(
            columns=lambda c: c[:-3] if c.endswith("_ch") else c
        )
        df_e_sub = paired_ver[[c for c in paired_ver.columns if c.endswith("_e1")] + ["city", "target_date_ist", "actual_aqi"]].rename(
            columns=lambda c: c[:-3] if c.endswith("_e1") else c
        )
        metrics_out = {
            CHAMPION_ID: _compute_single_metrics(df_c_sub, include_recall=include_recall),
            CHALLENGER_ID: _compute_single_metrics(df_e_sub, include_recall=include_recall),
        }
        boot_out = _paired_block_bootstrap(
            paired_ver["target_date_ist"].tolist(),
            paired_ver["actual_aqi"].to_numpy(dtype=np.float64),
            paired_ver["predicted_aqi_ch"].to_numpy(dtype=np.float64),
            paired_ver["predicted_aqi_e1"].to_numpy(dtype=np.float64),
            B=bootstrap_B,
        )

    # Pre-registered winner gate check (never auto-promotes!)
    meets_all = (
        n_pairs >= criteria["min_verified_paired_city_dates"]
        and period["distinct_days"] >= criteria["min_distinct_calendar_days"]
        and period["distinct_cities"] >= criteria["min_distinct_cities"]
        and period["distinct_regions"] >= criteria["min_indian_regions"]
        and period["hr_events"] >= criteria["min_verified_high_risk_gt300_events"]
        and period["distinct_seasons"] >= criteria["min_distinct_seasons"]
    )
    decision = "READY_FOR_HUMAN_REVIEW" if meets_all else "INCONCLUSIVE_CONTINUE_COLLECTION"

    # Separate evaluation of actually deployed operational tier (`V3.9_RT_Snapshot_Hybrid`) & fallback (`V3.8.1_Ops_Clean`)
    df_ops = df_fc[(df_fc["model_version"] == DEPLOYED_OPS_ID) & (df_fc["status"] == "ISSUED")] if not df_fc.empty else pd.DataFrame()
    ops_ver = df_ops.merge(df_ver_out[["city", "target_date_ist", "actual_aqi"]], on=["city", "target_date_ist"]) if (not df_ops.empty and not df_ver_out.empty) else pd.DataFrame()
    ops_n = int(len(ops_ver))
    ops_suppress = ops_n < SUPPRESS_PCT_MIN_PAIRS
    ops_metrics = _compute_single_metrics(ops_ver, include_recall=include_recall) if not ops_suppress else None

    df_fb = df_fc[(df_fc["model_version"] == FALLBACK_OPS_ID) & (df_fc["status"] == "ISSUED")] if not df_fc.empty else pd.DataFrame()
    fb_ver = df_fb.merge(df_ver_out[["city", "target_date_ist", "actual_aqi"]], on=["city", "target_date_ist"]) if (not df_fb.empty and not df_ver_out.empty) else pd.DataFrame()
    fb_n = int(len(fb_ver))
    fb_suppress = fb_n < SUPPRESS_PCT_MIN_PAIRS
    fb_metrics = _compute_single_metrics(fb_ver, include_recall=include_recall) if not fb_suppress else None

    total_attempts = total_issued + blocked_cnt + failed_cnt
    ops_reliability = {
        "total_attempts": total_attempts,
        "forecast_availability_pct": round(100.0 * total_issued / total_attempts, 2) if total_attempts > 0 else None,
        "api_reliability_pct": round(100.0 * (total_issued + blocked_cnt) / total_attempts, 2) if total_attempts > 0 else None,
        "by_model": {},
    }
    if not df_cc.empty:
        for mv in (CHAMPION_ID, CHALLENGER_ID):
            sub_m = df_cc[df_cc["model_version"] == mv]
            tot_m = int(len(sub_m))
            iss_m = int((sub_m["status"] == "ISSUED").sum())
            fai_m = int((sub_m["status"] == "FAILED_API").sum())
            ops_reliability["by_model"][mv] = {
                "attempts": tot_m,
                "issued": iss_m,
                "blocked_feature_gap": int((sub_m["status"] == "BLOCKED_FEATURE_GAP").sum()),
                "failed_api": fai_m,
                "availability_pct": round(100.0 * iss_m / tot_m, 2) if tot_m > 0 else None,
                "api_reliability_pct": round(100.0 * (tot_m - fai_m) / tot_m, 2) if tot_m > 0 else None,
            }

    return {
        "ledger_initialized": True,
        "data_separation_note": "Prospective live evaluation ONLY (is_live_prospective=1). Strictly separate from frozen 2025-2026 historical benchmarks.",
        "champion_id": CHAMPION_ID,
        "challenger_id": CHALLENGER_ID,
        "deployed_ops_id": DEPLOYED_OPS_ID,
        "champion_status": manifest.get("candidates", {}).get(CHAMPION_ID, {}).get("live_feature_readiness", "PARTIAL_BLOCKED_FEATURE_PIPELINE"),
        "challenger_status": manifest.get("candidates", {}).get(CHALLENGER_ID, {}).get("live_feature_readiness", "BLOCKED_NOT_LIVE_READY"),
        "deployed_ops_status": manifest.get("candidates", {}).get(DEPLOYED_OPS_ID, {}).get("live_feature_readiness", "LIVE_OPERATIONAL_READY"),
        "champion_blockers": manifest.get("candidates", {}).get(CHAMPION_ID, {}).get("operational_blockers", []),
        "challenger_blockers": manifest.get("candidates", {}).get(CHALLENGER_ID, {}).get("operational_blockers", []),
        "counts": {
            "total_issued": total_issued,
            "verified_pairs": n_pairs,
            "pending_verification": n_pending,
            "blocked_feature_gap": blocked_cnt,
            "failed_api": failed_cnt,
            "invalid_outcomes": inv_outcomes,
        },
        "operational_reliability": ops_reliability,
        "live_evaluation_period": period,
        "percentages_suppressed": suppress,
        "comparison_status": "insufficient_verified_data" if suppress else ("ready_for_human_review" if meets_all else "interim_monitoring_only"),
        "decision": decision,
        "metrics": metrics_out,
        "paired_bootstrap_ci": boot_out,
        "actual_vs_predicted_points": avp_pts,
        "milestones": [{"target": m, "reached": n_pairs >= m, "monitoring_only": True} for m in MILESTONES],
        "validation_requirements": criteria,
        "deployed_ops_separate": {
            "model_version": DEPLOYED_OPS_ID,
            "issued": int(len(df_ops)),
            "verified": ops_n,
            "pending": max(0, int(len(df_ops)) - ops_n),
            "percentages_suppressed": ops_suppress,
            "metrics": ops_metrics,
        },
        "fallback_ops_separate": {
            "model_version": FALLBACK_OPS_ID,
            "issued": int(len(df_fb)),
            "verified": fb_n,
            "pending": max(0, int(len(df_fb)) - fb_n),
            "percentages_suppressed": fb_suppress,
            "metrics": fb_metrics,
        },
    }


def render_milestone_markdown_report(report: Dict[str, Any]) -> str:
    """Render a read-only markdown progress report at monitoring milestones (25/50/100/200)."""
    cnt = report.get("counts", {})
    per = report.get("live_evaluation_period", {})
    lines = [
        "# AirSeva — Prospective Live Validation Progress Report",
        "",
        f"- **Decision Status:** `{report.get('decision')}` *(no automatic promotion)*",
        f"- **Verified Identical Pairs:** `{cnt.get('verified_pairs', 0)}` | **Pending:** `{cnt.get('pending_verification', 0)}` | **Blocked/Failed:** `{cnt.get('blocked_feature_gap', 0)}/{cnt.get('failed_api', 0)}` | **Invalid Outcomes:** `{cnt.get('invalid_outcomes', 0)}`",
        f"- **Live Period:** `{per.get('start')}` to `{per.get('end')}` (`{per.get('distinct_days', 0)}` days, `{per.get('distinct_cities', 0)}` cities, `{per.get('distinct_regions', 0)}` regions, `{per.get('hr_events', 0)}` HR events)",
        "",
    ]
    if report.get("percentages_suppressed") or not report.get("metrics"):
        lines.append("> **Performance percentages suppressed:** fewer than 25 verified paired city-dates accumulated.")
    else:
        lines.append("| Model | N | Acc % | Macro F1 % | Bal Acc % | HR Prec % | R² | RMSE | MAE | Latency p95 ms |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for mid in (CHAMPION_ID, CHALLENGER_ID):
            m = report["metrics"][mid]
            lines.append(
                f"| `{mid}` | {m['n']} | {m['accuracy_3class_pct']} | {m['macro_f1_pct']} | "
                f"{m['balanced_accuracy_pct']} | {m['hr_precision_pct']} | {m['r2']} | {m['rmse']} | {m['mae']} | {m['latency_p95_ms']} |"
            )
    return "\n".join(lines) + "\n"
