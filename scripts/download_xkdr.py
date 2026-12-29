"""
CLI runner for Phase 2: XKDR 2015-2026 incremental bulk Parquet download and validation.
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.xkdr_ingestion import sync_xkdr_dataset, validate_xkdr_cache


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and validate XKDR 2015-2026 CPCB dataset.")
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()

    if not args.validate_only:
        print(f"Syncing XKDR bulk Parquet dataset ({args.start_year}-{args.end_year}, workers={args.workers})...")
        sync_stats = sync_xkdr_dataset(
            start_year=args.start_year,
            end_year=args.end_year,
            max_workers=args.workers,
            force=args.force,
        )
        print("Sync complete:", json.dumps(sync_stats, indent=2))

    print("Running full schema, unit, duplicate, bounds, and 27-city coverage validation...")
    report = validate_xkdr_cache()
    cs = report["cache_summary"]
    print(
        f"Validation report written. Rows={cs['total_rows']:,}, Stations={cs['distinct_stations']}, "
        f"Cities={cs['distinct_cities']}, Range={cs['min_ts_ist']} .. {cs['max_ts_ist']}, "
        f"Cross-month dupes={cs['cross_month_duplicate_keys']}"
    )
    print("\nCity Coverage (2015-2023 Train / 2024 Val / 2025-2026 Test):")
    for row in report["city_coverage_summary"]:
        print(
            f"  {row['city_name']:19s} | stn={row['cpcb_stations']:2d} | "
            f"{row['first_date']}..{row['last_date']} | "
            f"train={row['days_2015_2023']:4d}d | val24={row['days_2024']:3d}d | test25_26={row['days_2025_2026']:3d}d"
        )


if __name__ == "__main__":
    main()
