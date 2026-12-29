"""
AirSeva V3.4 — Final Verification, Live Morning Scheduler Run & Diagnostic Figures.

1. Updates threshold metadata in `v34_0600_bundle.joblib` (`t_general=0.46` Val Prec>=84.5%,
   preserving `t_general_val_prec850=0.49` and `t_general_val_f1_opt=0.38`) without altering weights.
2. Executes a live `06:00 IST` morning update across sample hubs (`Delhi, Patna, Mumbai, Bengaluru, Visakhapatnam`)
   into SQLite `v3_predictions`, confirming separated `by_service_window` prospective ledger (`23:00` vs `06:00`).
3. Generates crisp diagnostic plots in `reports/figures/` directly from genuine saved CSV/JSON results.
4. Writes `reports/v34_opt/v34_verification_summary.json`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.location_service import LocationService  # noqa: E402
from src.predictor import AirSevaPredictor  # noqa: E402
from src.v3_monitoring import V3VerificationMonitor  # noqa: E402
from src.v34_cpcb_realtime import probe_external_sources_metadata  # noqa: E402
from src.v34_morning_updater import get_morning_update_status, run_morning_forecast_update  # noqa: E402
from src.weather_fetcher import fetch_recent_city_observations  # noqa: E402

OUT_DIR = PROJECT_ROOT / "reports" / "v34_opt"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def generate_figures(morn_cmp: dict, ctm_eval: dict, thresh_df: pd.DataFrame) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. V3.4 Morning 06:00 IST vs V3.3 + Threshold Trade-off
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))

    axes[0].plot(thresh_df["threshold"], thresh_df["val_precision"], "-", lw=2.2, color="#0284c7", label="2024 Val Precision (%)")
    axes[0].plot(thresh_df["threshold"], thresh_df["val_recall"], "-", lw=2.2, color="#ea580c", label="2024 Val Recall (%)")
    axes[0].plot(thresh_df["threshold"], thresh_df["val_f1"], "--", lw=1.8, color="#16a34a", label="2024 Val F1 (%)")
    axes[0].axhline(85.0, color="#64748b", ls=":", lw=1.2, label="85% Precision Target")
    axes[0].axvline(0.46, color="#0f172a", ls="-.", lw=1.3, label="t=0.46 (Val Prec>=84.5%)")
    axes[0].axvline(0.49, color="#7c3aed", ls=":", lw=1.3, label="t=0.49 (Val Prec>=85.0%)")
    axes[0].set_title("V3.4 06:00 IST Morning: 2024 Validation Threshold Sweep")
    axes[0].set_xlabel("High-Risk (AQI > 300) Probability Threshold")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_ylim(50, 96)
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    t25_26 = morn_cmp["splits"]["test_all_2025_2026"]
    v33 = t25_26["V3.3_0600_preserved"]
    v34_46 = t25_26["V3.4_0600_val_prec845"]
    v34_49 = t25_26["V3.4_0600_val_prec850"]
    v34_38 = t25_26["V3.4_0600_val_f1_opt"]

    cats = ["HR Prec (%)", "HR Rec (%)", "Sens Rec (%)", "Acc (%)", "PR-AUC*100", "R2*100"]
    y_v33 = [v33["general"]["hr_precision"], v33["general"]["hr_recall"], v33["sensitive"]["hr_recall"], v33["general"]["accuracy"], v33["general"]["pr_auc"] * 100.0, v33["r2"] * 100.0]
    y_v34_46 = [v34_46["general"]["hr_precision"], v34_46["general"]["hr_recall"], v34_46["sensitive"]["hr_recall"], v34_46["general"]["accuracy"], v34_46["general"]["pr_auc"] * 100.0, v34_46["r2"] * 100.0]
    y_v34_49 = [v34_49["general"]["hr_precision"], v34_49["general"]["hr_recall"], v34_49["sensitive"]["hr_recall"], v34_49["general"]["accuracy"], v34_49["general"]["pr_auc"] * 100.0, v34_49["r2"] * 100.0]

    x = np.arange(len(cats))
    w = 0.25
    b1 = axes[1].bar(x - w, y_v33, width=w, color="#64748b", label="V3.3 06:00 (t=0.38)")
    b2 = axes[1].bar(x, y_v34_46, width=w, color="#0ea5e9", label="V3.4 06:00 (t=0.46)")
    b3 = axes[1].bar(x + w, y_v34_49, width=w, color="#10b981", label="V3.4 06:00 (t=0.49)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(cats, fontsize=8, rotation=15)
    axes[1].set_ylim(65, 98)
    axes[1].set_title("Unseen Test 2025-2026: V3.3 vs V3.4 Morning Service")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v34_morning_precision_recall_frontier.png", dpi=160)
    plt.close(fig)

    # 2. Untouched Prospective Oct 15 - Nov 8 CTM + Ground Benchmark
    rows = ctm_eval["untouched_oct15_nov08_benchmark"]
    labels = [
        "Persistence\n(Ground t)",
        "SILAM Raw\n(00Z t+1)",
        "SILAM Cal\n(00Z t+1)",
        "V3.3 CAMS\nSpecialist",
        "V3.4 CAMS+\nSILAM Blend",
        "V3.3 Night\n23:00 (CPCB)",
        "V3.4 Morn\n06:00+SILAM",
    ]
    sel = [rows[0], rows[1], rows[2], rows[3], rows[4], rows[5], rows[7]]
    r2s = [max(-0.5, float(r["r2"])) for r in sel]
    rmses = [float(r["rmse"]) for r in sel]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    colors = ["#94a3b8", "#ef4444", "#f97316", "#3b82f6", "#06b6d4", "#8b5cf6", "#10b981"]
    bars1 = axes[0].bar(labels, r2s, color=colors)
    axes[0].axhline(0.0, color="#0f172a", lw=0.8)
    axes[0].set_title("Untouched Oct 15 - Nov 8, 2026: Prospective R2 (N=575)")
    axes[0].set_ylabel("R2 (Raw SILAM clipped at -0.50 on axis)")
    axes[0].set_ylim(-0.55, 1.02)
    axes[0].tick_params(axis="x", labelsize=8)
    axes[0].grid(axis="y", alpha=0.3)
    for bar, r in zip(bars1, sel):
        axes[0].text(bar.get_x() + bar.get_width() / 2, max(0.02, bar.get_height()) + 0.02, f"{r['r2']:.2f}", ha="center", va="bottom", fontsize=7.5)

    bars2 = axes[1].bar(labels, rmses, color=colors)
    axes[1].set_title("Untouched Oct 15 - Nov 8, 2026: Prospective RMSE (AQI)")
    axes[1].set_ylabel("RMSE (Lower Better)")
    axes[1].tick_params(axis="x", labelsize=8)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].bar_label(bars2, fmt="%.1f", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v34_silam_ctm_operational_benchmark.png", dpi=160)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Record exact validation operating points in v34_0600_bundle.joblib cleanly
    b_path = OUT_DIR / "v34_0600_bundle.joblib"
    bundle = joblib.load(b_path)
    bundle["t_general"] = 0.46
    bundle["t_general_val_prec845"] = 0.46
    bundle["t_general_val_prec850"] = 0.49
    bundle["t_general_val_prec865_lock"] = 0.53
    bundle["t_general_val_f1_opt"] = 0.38
    joblib.dump(bundle, b_path)

    # 2. Execute live 06:00 IST morning update idempotently (forces only if < 5 cities issued today)
    monitor = V3VerificationMonitor()
    loc_svc = LocationService()
    predictor = AirSevaPredictor()
    cur_st = get_morning_update_status(db_path=monitor.db_path)
    live_morning_run = run_morning_forecast_update(
        predictor=predictor,
        location_svc=loc_svc,
        monitor=monitor,
        fetcher_fn=fetch_recent_city_observations,
        cities=["Delhi", "Patna", "Mumbai", "Bengaluru", "Visakhapatnam"],
        force=(cur_st["issued_cities_count"] < 5),
    )
    dash = monitor.get_verification_dashboard()

    # 3. Generate figures
    morn_cmp = json.loads((OUT_DIR / "v34_morning_comparison.json").read_text(encoding="utf-8"))
    ctm_eval = json.loads((OUT_DIR / "v34_ctm_evaluation.json").read_text(encoding="utf-8"))
    thresh_df = pd.read_csv(OUT_DIR / "v34_0600_val_threshold_sweep.csv")
    generate_figures(morn_cmp, ctm_eval, thresh_df)

    summary = {
        "external_sources": probe_external_sources_metadata(),
        "live_morning_update_run": live_morning_run,
        "morning_0600_status_after_run": get_morning_update_status(db_path=monitor.db_path),
        "sqlite_by_service_window": dash.get("by_service_window", {}),
        "sqlite_counts": dash.get("counts", {}),
        "figures": [
            "reports/figures/v34_morning_precision_recall_frontier.png",
            "reports/figures/v34_silam_ctm_operational_benchmark.png",
        ],
    }
    (OUT_DIR / "v34_verification_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
