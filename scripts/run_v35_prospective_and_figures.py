"""
AirSeva V3.5 — Task 1 Feature Parity, Task 4 Pre-Observation 27-City Prospective Logging & Figures.

1. Logs live pre-observation forecasts for `2026-12-17` across all supported AirSeva hubs
   using `run_morning_forecast_update` (`06:00_IST_same_day`), `run_intraday_forecast_update`
   (`12:00_IST_intraday`), and live `operational_cams_silam_hybrid` routing BEFORE tomorrow arrives.
2. Audits train-serve feature parity (`v3_cams_specialist_bundle`) on real live fetched telemetry.
3. Plots genuine V3.5 multi-horizon progression & operational source comparison charts cleanly.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import CITY_COORDS  # noqa: E402
from src.location_service import LocationService  # noqa: E402
from src.predictor import AirSevaPredictor  # noqa: E402
from src.v3_monitoring import V3VerificationMonitor  # noqa: E402
from src.v34_cpcb_realtime import probe_external_sources_metadata  # noqa: E402
from src.v34_morning_updater import (  # noqa: E402
    IST_TZ,
    get_intraday_update_status,
    get_morning_update_status,
    run_intraday_forecast_update,
    run_morning_forecast_update,
)
from src.v35_operational_router import validate_feature_parity  # noqa: E402
from src.weather_fetcher import fetch_recent_city_observations  # noqa: E402

OUT_DIR = PROJECT_ROOT / "reports" / "v35_opt"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def generate_v35_figures(haz_rep: dict, op_rep: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Figure 1: Causal Progression Across Issuance Times (Test All 2025-2026, N=15,429)
    sp = haz_rep["splits"]["test_all_2025_2026"]
    r23 = sp["V3.3_2300_NextDay_preserved"]
    r34 = sp["V3.4_0600_Morning_t046_preserved"]
    r35_s = sp["V3.5_0600_Morning_UncReg_p845"]
    r12 = sp["V3.5_1200_Intraday_Optional"]

    labels = [
        "Night 23:00 IST\n(V3.3 Next-Day)",
        "Morning 06:00 IST\n(V3.4 Gen + V3.5 Sens)",
        "Intraday 12:00 IST\n(V3.5 Optional Midday)",
    ]
    r2_vals = [r23["r2"] * 100.0, r34["r2"] * 100.0, r12["r2"] * 100.0]
    acc_vals = [r23["general"]["accuracy"], r34["general"]["accuracy"], r12["general"]["accuracy"]]
    prec_vals = [r23["general"]["hr_precision"], r34["general"]["hr_precision"], r12["general"]["hr_precision"]]
    rec_vals = [r23["general"]["hr_recall"], r34["general"]["hr_recall"], r12["general"]["hr_recall"]]
    sens_vals = [r23["sensitive"]["hr_recall"], r35_s["sensitive"]["hr_recall"], r12["sensitive"]["hr_recall"]]
    rmses = [r23["rmse"], r34["rmse"], r12["rmse"]]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))
    x = np.arange(len(labels))
    w = 0.16
    axes[0].bar(x - 2 * w, r2_vals, width=w, color="#0ea5e9", label="R2 * 100")
    axes[0].bar(x - w, acc_vals, width=w, color="#10b981", label="Accuracy (%)")
    axes[0].bar(x, prec_vals, width=w, color="#6366f1", label="Gen HR Prec (%)")
    axes[0].bar(x + w, rec_vals, width=w, color="#f59e0b", label="Gen HR Rec (%)")
    axes[0].bar(x + 2 * w, sens_vals, width=w, color="#ec4899", label="Sens HR Rec (%)")
    axes[0].axhline(85.0, color="#64748b", ls=":", lw=1.0)
    axes[0].axhline(95.0, color="#be185d", ls="--", lw=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(60, 100)
    axes[0].set_title("Causal Progression Across Issuance Services (Test 2025-2026, N=15,429)")
    axes[0].set_ylabel("Percentage / Score (%)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=7.8, loc="lower right")

    bars = axes[1].bar(labels, rmses, color=["#64748b", "#0ea5e9", "#10b981"], width=0.45)
    axes[1].set_title("RMSE Drop From Night 23:00 -> Morning 06:00 -> Intraday 12:00")
    axes[1].set_ylabel("RMSE (AQI points, lower better)")
    axes[1].tick_params(axis="x", labelsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].bar_label(bars, fmt="%.2f", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v35_horizon_progression_2300_0600_1200.png", dpi=160)
    plt.close(fig)

    # Figure 2: Operational Source Comparison on Untouched Oct 15 - Nov 8, 2026 (N=575)
    comp = op_rep["comparison"]
    sel_models = [
        ("CAMS_Raw_Operational_(No_Calibration)", "CAMS Raw\nPersistence"),
        ("FMI_SILAM_Raw_CTM_00Z_t+1", "SILAM Raw\n00Z t+1"),
        ("FMI_SILAM_Calibrated_CTM_t+1", "SILAM Cal\nCTM Only"),
        ("V3.3_CAMS_Operational_Specialist", "V3.3 CAMS\nOnly"),
        ("V3.5_CAMS+SILAM_CTM_Hybrid", "V3.5 CAMS+\nSILAM Hybrid"),
        ("V3.5_Realtime_CPCB_Anchor+CAMS+SILAM", "V3.5 RT CPCB\n+CAMS+SILAM"),
        ("V3.4_Morning_0600_CPCB_Archive", "CPCB Archive\nMorning 06:00"),
        ("V3.5_Intraday_1200_CPCB_Archive", "CPCB Archive\nIntraday 12:00"),
    ]
    by_name = {r["model"]: r for r in comp}
    names, r2s, r_rmses = [], [], []
    for key, lbl in sel_models:
        if key in by_name:
            names.append(lbl)
            r2s.append(max(-0.5, float(by_name[key]["r2"])))
            r_rmses.append(float(by_name[key]["rmse"]))

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    cols = ["#94a3b8", "#ef4444", "#f97316", "#3b82f6", "#06b6d4", "#14b8a6", "#6366f1", "#10b981"]
    b1 = axes[0].bar(names, r2s, color=cols)
    axes[0].axhline(0.0, color="#0f172a", lw=0.8)
    axes[0].set_ylim(-0.55, 1.05)
    axes[0].set_title("Operational Source Comparison (Oct 15 - Nov 8, 2026): R2")
    axes[0].set_ylabel("R2 (Raw clipped at -0.50)")
    axes[0].tick_params(axis="x", labelsize=8.0, rotation=28)
    for lbl in axes[0].get_xticklabels():
        lbl.set_horizontalalignment("right")
    axes[0].grid(axis="y", alpha=0.3)
    for bar, (key, _) in zip(b1, sel_models):
        raw_r2 = by_name[key]["r2"]
        axes[0].text(bar.get_x() + bar.get_width() / 2, max(0.02, bar.get_height()) + 0.02, f"{raw_r2:.2f}", ha="center", va="bottom", fontsize=7.5)

    b2 = axes[1].bar(names, r_rmses, color=cols)
    axes[1].set_title("Operational Source Comparison (Oct 15 - Nov 8, 2026): RMSE")
    axes[1].set_ylabel("RMSE (AQI points)")
    axes[1].tick_params(axis="x", labelsize=8.0, rotation=28)
    for lbl in axes[1].get_xticklabels():
        lbl.set_horizontalalignment("right")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].bar_label(b2, fmt="%.1f", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v35_operational_source_tier_benchmark.png", dpi=160)
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    monitor = V3VerificationMonitor()
    loc_svc = LocationService()
    predictor = AirSevaPredictor()

    # 1. Validate live operational V3.3 CAMS Specialist feature parity cleanly on Delhi sample
    live_delhi = fetch_recent_city_observations("Delhi", past_days=14)
    parity = {"available": False}
    if live_delhi.get("available"):
        if predictor.v3_cams_bundle.get("version") == "v3.3":
            from src.v33_cams_specialist import build_v33_cams_live_row

            row_df = build_v33_cams_live_row(predictor.v3_cams_bundle, live_delhi, "Delhi", live_delhi["reference_date"])
        else:
            row_df = predictor._build_cams_specialist_row("Delhi", live_delhi, live_delhi["reference_date"])
        parity = {
            "available": True,
            "bundle_version": predictor.v3_cams_bundle.get("version", "v3.0"),
            "city": "Delhi",
            "reference_date": live_delhi["reference_date"],
            **validate_feature_parity(list(predictor.v3_cams_bundle["features"]), row_df.iloc[0].to_dict()),
        }

    # 2. Check genuine prospective logging across ALL supported AirSeva hubs (pre-observation for 2026-12-17)
    now_ist = datetime.now(IST_TZ)
    supported_cities = sorted([c for c in CITY_COORDS if (loc_svc.get_location(c) or {}).get("supported_for_prediction")])
    morning_res = run_morning_forecast_update(
        predictor=predictor,
        location_svc=loc_svc,
        monitor=monitor,
        fetcher_fn=fetch_recent_city_observations,
        cities=supported_cities,
        force=False,
        now_ist=now_ist,
        fetch_realtime_cpcb=True,
        fetch_silam=True,
    )
    intraday_res = run_intraday_forecast_update(
        predictor=predictor,
        location_svc=loc_svc,
        monitor=monitor,
        fetcher_fn=fetch_recent_city_observations,
        cities=supported_cities,
        force=False,
        now_ist=now_ist,
        fetch_realtime_cpcb=True,
        fetch_silam=True,
    )

    dash = monitor.get_verification_dashboard()
    haz_rep = json.loads((OUT_DIR / "v35_hazard_and_intraday_report.json").read_text(encoding="utf-8"))
    op_rep = json.loads((OUT_DIR / "v35_operational_source_comparison.json").read_text(encoding="utf-8"))
    generate_v35_figures(haz_rep, op_rep)

    out = {
        "prospective_logged_at_ist": now_ist.isoformat(timespec="seconds"),
        "supported_cities_count": len(supported_cities),
        "live_feature_parity": parity,
        "external_sources": probe_external_sources_metadata(),
        "morning_0600_run": {k: v for k, v in morning_res.items() if k != "issued"},
        "intraday_1200_run": {k: v for k, v in intraday_res.items() if k != "issued"},
        "morning_status": get_morning_update_status(now_ist=now_ist, db_path=monitor.db_path),
        "intraday_status": get_intraday_update_status(now_ist=now_ist, db_path=monitor.db_path),
        "sqlite_counts": dash.get("counts"),
        "sqlite_by_service_window": dash.get("by_service_window"),
    }
    (OUT_DIR / "v35_prospective_and_parity_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
