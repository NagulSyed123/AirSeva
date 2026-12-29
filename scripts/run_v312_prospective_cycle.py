#!/usr/bin/env python3
"""
CLI for AirSeva V3.12 Paired Prospective Shadow Evaluation (V3.8.1 Champion vs V3.12 Residual Challenger).

Usage:
  Log paired t+1 forecasts (strict 23:00 IST tag if hour==23, else pre23_shadow_snapshot):
      python scripts/run_v312_prospective_cycle.py --log

  Reconcile pending pairs strictly against complete >=16h observed ground days:
      python scripts/run_v312_prospective_cycle.py --reconcile

  Print & export strictly separated live vs dev-benchmark comparison report:
      python scripts/run_v312_prospective_cycle.py --status --export
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.v312_prospective_eval import (  # noqa: E402
    get_prospective_comparison_report,
    log_paired_shadow_forecasts,
    reconcile_shadow_log,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="AirSeva V3.12 paired Champion vs Challenger prospective evaluator")
    parser.add_argument("--log", action="store_true", help="Log paired forecasts at the current cutoff")
    parser.add_argument("--reconcile", action="store_true", help="Reconcile pending pairs against >=16h complete days")
    parser.add_argument("--status", action="store_true", help="Print separated live prospective status")
    parser.add_argument("--export", action="store_true", help="Write JSON report & Parquet mirror")
    args = parser.parse_args()

    out = {}
    if args.log:
        out["log_result"] = log_paired_shadow_forecasts()
    if args.reconcile:
        out["reconcile_result"] = reconcile_shadow_log()
    if args.status or args.export or not (args.log or args.reconcile):
        out["report"] = get_prospective_comparison_report(export_json=args.export, export_parquet=args.export)
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
