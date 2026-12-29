"""
Automated Air Seva V3.0 MLOps Cycle:
1. Optional incremental XKDR/Open-Meteo recent observation acquisition
2. Reconcile previously logged immutable predictions with arriving CPCB actuals
3. Evaluate Data Drift (KS vs 2015-2023 baseline) and Rolling 7D/30D Performance Drift
4. Optional conditional Challenger retrain & Champion-vs-Challenger deployment gate
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.v3_monitoring import V3VerificationMonitor  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Air Seva V3 Continuous Monitoring & MLOps Cycle")
    parser.add_argument("--retrain", action="store_true", help="Run conditional challenger retraining if drift detected or explicitly requested")
    parser.add_argument("--trials", type=int, default=6)
    args = parser.parse_args()

    mon = V3VerificationMonitor()
    rec = mon.reconcile_with_actuals()
    dash = mon.get_verification_dashboard()

    print("=== Air Seva V3 Verification & Drift Status ===")
    print("Champion Active:", dash["active_registry"].get("active_champion"))
    print("Verification Counts:", dash["counts"])
    print("Rolling 7D:", dash["rolling_7d"])
    print("Rolling 30D:", dash["rolling_30d"])
    print("Performance Drift Alert:", dash["performance_drift_alert"])
    print("Data Drift Detected:", dash["data_drift"].get("overall_drift_detected"))

    if args.retrain or dash["performance_drift_alert"]:
        from src.v3_train_pipeline import run_v3_training_and_benchmark
        from src.v3_finalize_models import finalize_and_promote_v3

        print("Triggering V3 Challenger training & Champion-vs-Challenger gate...")
        run_v3_training_and_benchmark(n_optuna_trials=args.trials)
        reg = finalize_and_promote_v3()
        print("Gate Result:", json.dumps(reg["champion_vs_challenger_gate"], indent=2))
    else:
        print("No retrain needed; active Champion remains within verified operational bounds.")


if __name__ == "__main__":
    main()
