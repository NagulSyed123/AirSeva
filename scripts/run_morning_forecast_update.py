"""
AirSeva V3.4 CLI — Automatic 06:00 IST Same-Day Morning Forecast Updater.

Usage:
    python scripts/run_morning_forecast_update.py            # respects >= 06:00 IST gate & skips already-issued cities
    python scripts/run_morning_forecast_update.py --force    # forces refresh across all supported cities
    python scripts/run_morning_forecast_update.py --cities Delhi Patna
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.location_service import LocationService  # noqa: E402
from src.predictor import AirSevaPredictor  # noqa: E402
from src.v3_monitoring import V3VerificationMonitor  # noqa: E402
from src.v34_morning_updater import get_morning_update_status, run_morning_forecast_update  # noqa: E402
from src.weather_fetcher import fetch_recent_city_observations  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="AirSeva V3.4 Morning 06:00 IST Forecast Updater")
    parser.add_argument("--force", action="store_true", help="Force update even before 06:00 IST or if already issued today.")
    parser.add_argument("--cities", nargs="*", default=None, help="Optional subset of city names to update.")
    parser.add_argument("--status-only", action="store_true", help="Show today's issuance status without calling APIs.")
    args = parser.parse_args()

    monitor = V3VerificationMonitor()
    if args.status_only:
        print(json.dumps(get_morning_update_status(db_path=monitor.db_path), indent=2))
        return

    predictor = AirSevaPredictor()
    loc_svc = LocationService()
    res = run_morning_forecast_update(
        predictor=predictor,
        location_svc=loc_svc,
        monitor=monitor,
        fetcher_fn=fetch_recent_city_observations,
        cities=args.cities,
        force=args.force,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
