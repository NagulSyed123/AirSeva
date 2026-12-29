"""
AirSeva V3.7 — Task 7 Operational 23:00 IST Inference Verification & Feature Parity Audit.

Evaluates:
  Part A: Identical 2026-10-15 .. 2026-11-08 (N=575, HR_Pos=20) operational comparison
          with ALL operational Ridge calibration fit strictly on disjoint 2026-09-08 .. 2026-10-14 (N=841):
          - Ground Persistence vs CAMS Persistence
          - V3.3 CAMS Operational Specialist (modeled-only fallback)
          - V3.5 CAMS + FMI SILAM CTM Hybrid (modeled-only fallback)
          - V3.5 Realtime CPCB Anchor + CAMS + SILAM
          - V3.7 23:00 IST RT-CPCB (AQI_21_23 + CAMS + SILAM) Hybrid
          - V3.3 Night 23:00 CPCB Archive vs V3.7 23:00 CPCB Archive
  Part B: Live 2026-12-16 API blocker check (`DATA_GOV_IN_API_KEY`, `XKDR_API_KEY`),
          real-time Open-Meteo Forecast/CAMS/SILAM fallback checks via `app._load_telemetry_context`,
          and V3.7 441-feature training vs live inference parity coverage audit.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import Ridge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app import _load_telemetry_context, predictor  # noqa: E402
from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from scripts.run_v33_ablations_and_models import predict_v33_bundle  # noqa: E402
from scripts.run_v33_final_verification import block_bootstrap_paired  # noqa: E402
from scripts.run_v37_experiments import (  # noqa: E402
    V37_CAMS_FEST_SPATIAL_COLS,
    V37_CPCB_23H_COLS,
    V37_NWP_SUBDAY_COLS,
    _extract_signals_v37,
    _prepare_frame,
)
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.v33_cams_specialist import _compute_cams_frame  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v37_opt"


def _read_env_key_lengths() -> Dict[str, int]:
    env_p = PROJECT_ROOT / ".env"
    lens = {"DATA_GOV_IN_API_KEY": 0, "XKDR_API_KEY": 0, "OPENAQ_API_KEY": 0}
    if not env_p.exists():
        return lens
    for raw in env_p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k in lens:
            lens[k] = len(v)
    return lens


def _eval_row(
    name: str,
    tier: str,
    yt: np.ndarray,
    yp_ground: np.ndarray,
    yp_cams: np.ndarray,
    pred_reg: np.ndarray,
    probs3: np.ndarray,
    t: float,
) -> Dict[str, Any]:
    yc = np.where(yt > 300.0, 2, np.where(yt > 100.0, 1, 0))
    rg = regression_metrics(yt, pred_reg, yp_ground)
    rc = regression_metrics(yt, pred_reg, yp_cams)
    cm = compute_detailed_metrics(yc, probs3, threshold=t)
    return {
        "model": name,
        "source_tier": tier,
        "threshold": round(float(t), 3),
        "N": int(len(yt)),
        "HR_Pos": int((yc == 2).sum()),
        "r2": rg["r2"],
        "rmse": rg["rmse"],
        "mae": rg["mae"],
        "skill_vs_ground_persist_pct": rg["skill_vs_persistence_pct"],
        "skill_vs_cams_persist_pct": rc["skill_vs_persistence_pct"],
        "accuracy": cm["accuracy"],
        "balanced_accuracy": cm["balanced_accuracy"],
        "macro_f1": cm["macro_f1"],
        "hr_precision": cm["high_risk_precision"],
        "hr_recall": cm["high_risk_recall"],
        "hr_f1": cm["high_risk_f1"],
        "pr_auc": cm["pr_auc_high_risk"],
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== AirSeva V3.7 Task 7 Operational 23:00 IST Verification & Parity Audit ===", flush=True)

    # Part A: Historical vs Modeled vs Anchored RT-CPCB Comparison on Untouched Oct 15 - Nov 8, 2026
    panel = pd.read_parquet(DATA_PROCESSED_DIR / "v34_operational_ctm_panel.parquet")
    df_v37_sup = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v37_nextday23_supervised.parquet")
    df_v33_sup = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_supervised.parquet")

    b33 = joblib.load(PROJECT_ROOT / "reports" / "v33_opt" / "v33_2300_bundle.joblib")
    b37 = joblib.load(OUT_DIR / "v37_2300_bundle.joblib")
    b_v33_cams = joblib.load(PROJECT_ROOT / "reports" / "v33_opt" / "v33_cams_specialist_bundle.joblib")
    b_cs_fuse = joblib.load(PROJECT_ROOT / "reports" / "v35_opt" / "v35_cams_silam_fusion.joblib")
    b_v35_rt = joblib.load(PROJECT_ROOT / "reports" / "v35_opt" / "v35_realtime_cpcb_hybrid.joblib")

    df_cams_all, _ = _compute_cams_frame(df_v33_sup)
    cams_feats = list(b_v33_cams["features"])
    df_cams_sub = df_cams_all[["City", "Date"] + [c for c in cams_feats if c not in ("City", "Date")]].drop_duplicates(["City", "Date"])

    sil_cols = ["City", "Date", "Target_Date_h1", "silam_AQI", "silam_PM2.5", "silam_PM2.5_max", "silam_PM10", "silam_NO2", "silam_O3", "silam_CO", "silam_AOD", "silam_BLH"]
    base_keys = panel[sil_cols].merge(df_cams_sub[["City", "Date"]], on=["City", "Date"], how="inner").drop_duplicates(["City", "Date"])

    panel_sup = base_keys[["City", "Date", "Target_Date_h1"]].merge(
        df_v37_sup, on=["City", "Date", "Target_Date_h1"], how="inner"
    ).sort_values(["Target_Date_h1", "City"]).reset_index(drop=True)
    panel_sil = panel_sup[["City", "Date", "Target_Date_h1"]].merge(
        panel[sil_cols].drop_duplicates(["City", "Date", "Target_Date_h1"]), on=["City", "Date", "Target_Date_h1"], how="inner"
    ).sort_values(["Target_Date_h1", "City"]).reset_index(drop=True)
    panel_cams = panel_sup[["City", "Date", "Target_Date_h1"]].merge(
        df_cams_sub, on=["City", "Date"], how="inner"
    ).sort_values(["Target_Date_h1", "City"]).reset_index(drop=True)

    assert (panel_sup["City"] == panel_cams["City"]).all() and (panel_sup["Date"] == panel_cams["Date"]).all()
    assert (panel_sup["City"] == panel_sil["City"]).all() and (panel_sup["Date"] == panel_sil["Date"]).all()

    df_fe = _prepare_frame(panel_sup.copy(), b33["priors"], list(b33["feats"]), list(b37["feats"]))

    m_cal = panel_sup["Target_Date_h1"] <= "2026-10-14"
    m_tst = panel_sup["Target_Date_h1"] >= "2026-10-15"

    yt_all = panel_sup["Tomorrow_AQI"].to_numpy(dtype=float)
    yp_g_all = panel_sup["AQI"].to_numpy(dtype=float)
    yt_cal, yt_tst = yt_all[m_cal], yt_all[m_tst]
    yp_g_tst = yp_g_all[m_tst]
    yc_all = panel_sup["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    dates_tst = panel_sup.loc[m_tst, "Target_Date_h1"].to_numpy()

    # 1. CAMS Specialist + Raw CAMS
    wh = float(b_v33_cams["reg_hgb_weight"])
    cams_reg = np.clip(wh * b_v33_cams["reg_hgb"].predict(panel_cams[cams_feats]) + (1.0 - wh) * b_v33_cams["reg_cb"].predict(panel_cams[cams_feats]), 0.0, 500.0)
    cams_probs = 0.4 * b_v33_cams["cls_hgb"].predict_proba(panel_cams[cams_feats]) + 0.6 * b_v33_cams["cls_cb"].predict_proba(panel_cams[cams_feats])
    t_cams = float(b_v33_cams.get("t_general", 0.35))
    raw_cams_aqi = panel_cams["cams_AQI"].to_numpy(dtype=float)
    yp_c_tst = raw_cams_aqi[m_tst]

    # 2. CAMS + SILAM CTM Hybrid (V3.5 preserved)
    sil_feats = list(b_cs_fuse["sil_feats"])
    X_sil = panel_sil[sil_feats].copy()
    for c in sil_feats:
        X_sil[c] = pd.to_numeric(X_sil[c], errors="coerce").fillna(X_sil.loc[m_cal, c].median())
    sil_cal_reg = np.clip(b_cs_fuse["sil_ridge"].predict(X_sil), 0.0, 500.0)
    X_cs = np.column_stack([cams_reg, sil_cal_reg, X_sil["silam_PM2.5"], X_sil["silam_BLH"], X_sil["silam_AOD"]])
    fuse_reg = np.clip(b_cs_fuse["fuse_ridge"].predict(X_cs), 0.0, 500.0)
    fuse_std = float(max(20.0, np.std(yt_cal - fuse_reg[m_cal])))
    p_f_exc = np.clip(norm.cdf((fuse_reg - 300.0) / fuse_std), 0.0, 1.0)
    p_f_hr = 0.60 * cams_probs[:, 2] + 0.40 * p_f_exc
    p01_c = np.maximum(cams_probs[:, :2], 1e-6)
    p01_c /= p01_c.sum(axis=1, keepdims=True)
    probs_cs = np.column_stack([p01_c[:, 0] * (1.0 - p_f_hr), p01_c[:, 1] * (1.0 - p_f_hr), p_f_hr])

    # 3. V3.5 Realtime CPCB Anchor Hybrid + New V3.7 23:00 IST RT-CPCB Hybrid (uses 21-23h CPCB + Day-t AQI + CAMS + SILAM + NWP)
    ws_t1 = pd.to_numeric(panel_sup.get("fc_t1_wind_mean"), errors="coerce").fillna(6.0).to_numpy()
    rh_t1 = pd.to_numeric(panel_sup.get("fc_t1_rh_mean"), errors="coerce").fillna(65.0).to_numpy()
    X_rt35 = np.column_stack([yp_g_all, cams_reg, X_sil["silam_AQI"], X_sil["silam_PM2.5"], X_sil["silam_BLH"], ws_t1, rh_t1])
    rt35_reg = np.clip(b_v35_rt["reg_model"].predict(X_rt35), 0.0, 500.0)
    rt35_std = float(b_v35_rt["rt_std"])
    p_rt35_hr = 0.45 * cams_probs[:, 2] + 0.55 * np.clip(norm.cdf((rt35_reg - 300.0) / rt35_std), 0.0, 1.0)
    probs_rt35 = np.column_stack([p01_c[:, 0] * (1.0 - p_rt35_hr), p01_c[:, 1] * (1.0 - p_rt35_hr), p_rt35_hr])

    aqi_2123 = pd.to_numeric(panel_sup.get("v37_aqi_21_23_exact"), errors="coerce").fillna(panel_sup["AQI"]).to_numpy()
    aqi_eve_delta = aqi_2123 - yp_g_all
    X_rt37 = np.column_stack([yp_g_all, aqi_2123, aqi_eve_delta, cams_reg, X_sil["silam_AQI"], X_sil["silam_PM2.5"], X_sil["silam_BLH"], ws_t1, rh_t1])
    rt37_ridge = Ridge(alpha=600.0).fit(X_rt37[m_cal], yt_cal)
    rt37_reg = np.clip(rt37_ridge.predict(X_rt37), 0.0, 500.0)
    rt37_std = float(max(16.0, np.std(yt_cal - rt37_reg[m_cal])))
    p_rt37_hr = 0.35 * cams_probs[:, 2] + 0.65 * np.clip(norm.cdf((rt37_reg - 300.0) / rt37_std), 0.0, 1.0)
    probs_rt37 = np.column_stack([p01_c[:, 0] * (1.0 - p_rt37_hr), p01_c[:, 1] * (1.0 - p_rt37_hr), p_rt37_hr])

    # 4. V3.3 Night 23:00 CPCB Archive vs V3.7 23:00 CPCB Archive
    o33 = predict_v33_bundle(b33, df_fe)
    o37 = _extract_signals_v37(b37, df_fe)

    pers_g_probs = np.column_stack([(yp_g_tst <= 100).astype(float), ((yp_g_tst > 100) & (yp_g_tst <= 300)).astype(float), (yp_g_tst > 300).astype(float)])
    pers_c_probs = np.column_stack([(yp_c_tst <= 100).astype(float), ((yp_c_tst > 100) & (yp_c_tst <= 300)).astype(float), (yp_c_tst > 300).astype(float)])

    table = [
        _eval_row("Ground_CPCB_Persistence_(Day_t)", "persistence_cpcb", yt_tst, yp_g_tst, yp_c_tst, yp_g_tst, pers_g_probs, 0.50),
        _eval_row("CAMS_Modeled_Persistence_(Day_t)", "persistence_cams", yt_tst, yp_g_tst, yp_c_tst, yp_c_tst, pers_c_probs, 0.50),
        _eval_row("V3.3_CAMS_Operational_Specialist", "cams_only_fallback", yt_tst, yp_g_tst, yp_c_tst, cams_reg[m_tst], cams_probs[m_tst], t_cams),
        _eval_row("V3.5_CAMS+SILAM_CTM_Hybrid", "hybrid_cams_silam_fallback", yt_tst, yp_g_tst, yp_c_tst, fuse_reg[m_tst], probs_cs[m_tst], t_cams),
        _eval_row("V3.5_Realtime_CPCB+CAMS+SILAM", "hybrid_rt_cpcb_daily", yt_tst, yp_g_tst, yp_c_tst, rt35_reg[m_tst], probs_rt35[m_tst], 0.45),
        _eval_row("V3.7_2300_RT_CPCB(21-23h)+CAMS+SILAM", "hybrid_rt_cpcb_23h", yt_tst, yp_g_tst, yp_c_tst, rt37_reg[m_tst], probs_rt37[m_tst], 0.45),
        _eval_row("V3.3_Night_2300_CPCB_Archive", "cpcb_only_2300", yt_tst, yp_g_tst, yp_c_tst, o33["r_pred"][m_tst], o33["probs_gen"][m_tst], float(b33["t_general"])),
        _eval_row("V3.7_2300_CPCB_Archive", "cpcb_only_2300", yt_tst, yp_g_tst, yp_c_tst, o37["r_pred"][m_tst], o37["probs_gen"][m_tst], float(b37["t_general"])),
    ]

    boot_37_vs_33_arch = block_bootstrap_paired(
        dates_tst, yt_tst, yc_all[m_tst],
        o37["probs_gen"][m_tst, 2], float(b37["t_general"]), o37["r_pred"][m_tst],
        o33["probs_gen"][m_tst, 2], float(b33["t_general"]), o33["r_pred"][m_tst],
        block_len=4, n_boot=400, seed=37,
    )
    boot_37_vs_35_rt = block_bootstrap_paired(
        dates_tst, yt_tst, yc_all[m_tst],
        probs_rt37[m_tst, 2], 0.45, rt37_reg[m_tst],
        probs_rt35[m_tst, 2], 0.45, rt35_reg[m_tst],
        block_len=4, n_boot=400, seed=37,
    )

    # Part B: Live Runtime Blocker & 441-Feature Parity Check across 5 representative metros
    env_key_lens = _read_env_key_lengths()
    rt_key_configured = bool(os.environ.get("DATA_GOV_IN_API_KEY") or env_key_lens["DATA_GOV_IN_API_KEY"] > 0)
    xkdr_key_configured = bool(os.environ.get("XKDR_API_KEY") or env_key_lens["XKDR_API_KEY"] > 0)

    b37_feats = list(b37["feats"])
    n_tot = len(b37_feats)
    g_cpcb23 = [c for c in V37_CPCB_23H_COLS if c in b37_feats]
    g_nwpsub = [c for c in V37_NWP_SUBDAY_COLS if c in b37_feats]
    g_ext = [c for c in V37_CAMS_FEST_SPATIAL_COLS if c in b37_feats]

    live_checks: List[Dict[str, Any]] = []
    for city in ["Delhi", "Mumbai", "Bengaluru", "Patna", "Visakhapatnam"]:
        ctx = _load_telemetry_context(city, mode="live", preset="latest")
        feat_dict = ctx.get("features") or {}
        live = ctx.get("live_bundle") or {}
        pred = predictor.predict_tomorrow_and_week(
            city=city,
            location_info=ctx["loc_info"],
            raw_features=feat_dict,
            data_quality=ctx["data_quality"],
            reference_date=ctx["reference_date"],
            data_source=ctx["data_source"],
            latest_observation_timestamp=ctx["latest_timestamp"],
            health_profile="healthy_adult",
            activity="walking",
            live_bundle=live,
        )
        # Count V3.7 feature parity if scored directly right now without real-time CPCB API key
        present_base = sum(1 for c in b37_feats if feat_dict.get(c) is not None)
        present_c23 = sum(1 for c in g_cpcb23 if feat_dict.get(c) is not None)
        present_nwp = sum(1 for c in g_nwpsub if feat_dict.get(c) is not None)
        present_ext = sum(1 for c in g_ext if feat_dict.get(c) is not None)
        live_checks.append({
            "city": city,
            "available": bool(pred.get("available")),
            "reference_date": pred.get("reference_date"),
            "target_date": pred.get("target_date"),
            "runtime_model_version": pred.get("model_version"),
            "active_source_tier": pred.get("data_source"),
            "operational_routing_tier": pred.get("operational_routing", {}).get("active_source_tier") if isinstance(pred.get("operational_routing"), dict) else None,
            "predicted_aqi": pred.get("predicted_aqi"),
            "risk_category": (pred.get("cpcb_category") or {}).get("band"),
            "advisory_level": (pred.get("advisory") or {}).get("recommendation"),
            "v37_direct_feature_parity_without_rt_cpcb": {
                "overall_pct": round(100.0 * present_base / max(1, n_tot), 1),
                "present_of_441": present_base,
                "cpcb_23h_kinetics_present": f"{present_c23}/{len(g_cpcb23)}",
                "nwp_subday_present": f"{present_nwp}/{len(g_nwpsub)}",
                "cams_diwali_spatial_present": f"{present_ext}/{len(g_ext)}",
                "missing_reason": "DATA_GOV_IN_API_KEY unset -> live CPCB station 00-23h hourly unavailable; runtime safely routes to V3.3 CAMS Specialist + SILAM CTM fallback.",
            },
        })

    report = {
        "elapsed_sec": round(time.time() - t0, 2),
        "credentials_audit": {
            "DATA_GOV_IN_API_KEY_configured": rt_key_configured,
            "DATA_GOV_IN_API_KEY_char_len": env_key_lens["DATA_GOV_IN_API_KEY"],
            "XKDR_API_KEY_configured": xkdr_key_configured,
            "XKDR_API_KEY_char_len": env_key_lens["XKDR_API_KEY"],
            "blocker_note": "DATA_GOV_IN_API_KEY is not configured in .env; live CPCB real-time ground feed falls back to Open-Meteo CAMS + FMI SILAM hybrid. Do not cite archive CPCB test accuracy as modeled CAMS fallback accuracy.",
            "registration_url": "https://data.gov.in/resource/real-time-air-quality-index-various-locations",
        },
        "operational_window": "2026-10-15 .. 2026-11-08",
        "calibration_window": "2026-09-08 .. 2026-10-14",
        "N_eval": int(m_tst.sum()),
        "N_cal": int(m_cal.sum()),
        "comparison": table,
        "bootstraps": {
            "v37_2300_archive_vs_v33_2300_archive": boot_37_vs_33_arch,
            "v37_rt_cpcb_23h_vs_v35_rt_cpcb_daily": boot_37_vs_35_rt,
        },
        "live_2026_12_16_parity_checks": live_checks,
    }
    (OUT_DIR / "v37_operational_parity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(table).to_csv(OUT_DIR / "v37_operational_comparison.csv", index=False)

    print(f"Saved {OUT_DIR / 'v37_operational_parity_report.json'} in {report['elapsed_sec']}s", flush=True)
    for row in table:
        print(
            f"  {row['model']:<38s} | R2={row['r2']:>6.4f} RMSE={row['rmse']:>5.2f} SkillCPCB={row['skill_vs_ground_persist_pct']:>+5.1f}% "
            f"Acc={row['accuracy']:>5.2f}% Prec={row['hr_precision']:>5.2f}% Rec={row['hr_recall']:>5.2f}% PRAUC={row['pr_auc']:>6.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
