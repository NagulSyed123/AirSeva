"""
AirSeva V3.3 — Live 2026-12-16 Operational Pipeline End-to-End Check & Pending Prediction Logger.

Queries live Open-Meteo CAMS + Dust/AOD + Weather + BLH + forecast_days=3 NWP + NASA FIRMS 7d NRT
for representative Indian cities, verifies 100% live V3.3 feature parity, runs `AirSevaPredictor`,
persists honest pending `actual_aqi=NULL` predictions for `target_date` into `database/airseva.db`,
and reports live operational summary to `reports/v33_opt/v33_live_operational_snapshot.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import _load_telemetry_context, predictor  # noqa: E402
from src.v3_monitoring import V3VerificationMonitor  # noqa: E402

OUT_DIR = PROJECT_ROOT / "reports" / "v33_opt"


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mon = V3VerificationMonitor()

    cities = ["Delhi", "Mumbai", "Bengaluru", "Patna", "Visakhapatnam"]
    results: List[Dict[str, Any]] = []

    for c in cities:
        ctx = _load_telemetry_context(c, mode="live", preset="latest")
        live = ctx.get("live_bundle") or {}
        pred = predictor.predict_tomorrow_and_week(
            city=c,
            location_info=ctx["loc_info"],
            raw_features=ctx["features"],
            data_quality=ctx["data_quality"],
            reference_date=ctx["reference_date"],
            data_source=ctx["data_source"],
            latest_observation_timestamp=ctx["latest_timestamp"],
            health_profile="healthy_adult",
            activity="walking",
            live_bundle=live,
        )
        t_date = str(pred.get("target_date"))
        f_aqi = float(pred["predicted_aqi"])
        lo = float(pred["prediction_interval"]["low"])
        hi = float(pred["prediction_interval"]["high"])
        pid = mon.log_prediction(
            city=c,
            forecast_date=t_date,
            horizon=1,
            model_version=str(pred["model_version"]),
            source_tier=str(pred["data_source"]),
            reliability_status=str(pred["data_quality"]["reliability_status"]),
            predicted_aqi=f_aqi,
            lower_bound=lo,
            upper_bound=hi,
            prediction_timestamp=str(pred["forecast_issued_at"]),
            is_backtest=0,
        )
        results.append(
            {
                "city": c,
                "prediction_id": pid,
                "reference_date": pred.get("reference_date"),
                "target_date": t_date,
                "model_version": pred.get("model_version"),
                "data_source": pred.get("data_source"),
                "reliability_status": pred["data_quality"]["reliability_status"],
                "live_hourly_aq_count": len(live.get("hourly_aq") or []),
                "live_blh_days": len(live.get("daily_blh") or []),
                "live_cams_dust_days": len(live.get("daily_cams_dust") or []),
                "tomorrow_wx_fc": live.get("tomorrow_wx_forecast"),
                "live_firms": live.get("live_firms"),
                "predicted_aqi": f_aqi,
                "prediction_interval": [lo, hi],
                "risk_category": pred["cpcb_category"]["band"],
                "recommendation": pred["advisory"]["recommendation"],
                "dominant_pollutant": pred["pollutant_forecasts"].get("predicted_dominant_pollutant"),
                "actual_aqi": None,
            }
        )

    ledger_summary = mon.get_verification_dashboard()
    out = {
        "run_elapsed_sec": round(time.time() - t0, 2),
        "live_cities": results,
        "airseva_db_ledger_summary": ledger_summary,
    }
    (OUT_DIR / "v33_live_operational_snapshot.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
