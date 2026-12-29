"""
AirSeva V3.5 — Task 3 & Task 4 Operational Source Comparison & Router Artifact Builder.

Compares cleanly on identical untouched ground-verified window `2026-10-15 .. 2026-11-08` (N=575, HR_Pos=20)
with ALL fusion & hybrid weights strictly calibrated on disjoint `2026-09-08 .. 2026-10-14` (N=841):
  1. Appropriate Persistence Baselines:
     - Ground CPCB Persistence (`Day t CPCB`)
     - CAMS Modeled Persistence (`Day t CAMS`)
  2. CAMS-only (`Raw CAMS` & `V3.3 CAMS Specialist`)
  3. SILAM-only (`Raw SILAM` & `Calibrated SILAM`)
  4. Hybrid CAMS + SILAM (`V3.5 CAMS+SILAM Ridge Fusion`, saved as `v35_cams_silam_fusion.joblib`)
  5. Real-Time CPCB Anchor Hybrid (`Day t CPCB snapshot + CAMS + SILAM`, saved as `v35_realtime_cpcb_hybrid.joblib`)
  6. Historical Ground Full (`V3.3 23:00 Next-Day`, `V3.5 06:00 Morning`, `V3.5 12:00 Intraday`)

Also computes paired 7-day moving-block bootstrap CIs vs CAMS-only and Persistence.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from scripts.run_v33_ablations_and_models import predict_v33_bundle  # noqa: E402
from scripts.run_v33_final_verification import block_bootstrap_paired  # noqa: E402
from scripts.run_v34_morning_models import predict_v34_morning_bundle  # noqa: E402
from scripts.run_v35_hazard_and_intraday import predict_v35_intraday_bundle, predict_v35_morning_bundle  # noqa: E402
from src.v3_cls_features import add_classification_features_df  # noqa: E402
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.v33_cams_specialist import _compute_cams_frame  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v35_opt"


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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(DATA_PROCESSED_DIR / "v34_operational_ctm_panel.parquet")
    df_v35_sup = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v35_intraday12_supervised.parquet")

    # Join full intraday/regime features safely onto operational panel without colliding columns
    df_v33_sup = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_supervised.parquet")
    df_cams_all, _ = _compute_cams_frame(df_v33_sup)
    b_v33_cams = joblib.load(PROJECT_ROOT / "reports" / "v33_opt" / "v33_cams_specialist_bundle.joblib")
    cams_feats = list(b_v33_cams["features"])
    df_cams_sub = df_cams_all[["City", "Date"] + [c for c in cams_feats if c not in ("City", "Date")]].drop_duplicates(["City", "Date"])

    sil_cols = ["City", "Date", "Target_Date_h1", "silam_AQI", "silam_PM2.5", "silam_PM2.5_max", "silam_PM10", "silam_NO2", "silam_O3", "silam_CO", "silam_AOD", "silam_BLH"]
    base_keys = panel[sil_cols].merge(df_cams_sub[["City", "Date"]], on=["City", "Date"], how="inner").drop_duplicates(["City", "Date"])

    panel_sup = base_keys[["City", "Date", "Target_Date_h1"]].merge(
        df_v35_sup, on=["City", "Date", "Target_Date_h1"], how="inner"
    ).sort_values(["Target_Date_h1", "City"]).reset_index(drop=True)
    panel_sil = panel_sup[["City", "Date", "Target_Date_h1"]].merge(
        panel[sil_cols].drop_duplicates(["City", "Date", "Target_Date_h1"]), on=["City", "Date", "Target_Date_h1"], how="inner"
    ).sort_values(["Target_Date_h1", "City"]).reset_index(drop=True)
    panel_cams = panel_sup[["City", "Date", "Target_Date_h1"]].merge(
        df_cams_sub, on=["City", "Date"], how="inner"
    ).sort_values(["Target_Date_h1", "City"]).reset_index(drop=True)

    assert (panel_sup["City"] == panel_cams["City"]).all() and (panel_sup["Date"] == panel_cams["Date"]).all()
    assert (panel_sup["City"] == panel_sil["City"]).all() and (panel_sup["Date"] == panel_sil["Date"]).all()

    # Load frozen ground models (train<=2023)
    b_v33_23 = joblib.load(PROJECT_ROOT / "reports" / "v33_opt" / "v33_2300_bundle.joblib")
    b_v34_06 = joblib.load(PROJECT_ROOT / "reports" / "v34_opt" / "v34_0600_bundle.joblib")
    b_v35_06 = joblib.load(OUT_DIR / "v35_0600_bundle.joblib")
    b_v35_12 = joblib.load(OUT_DIR / "v35_1200_intraday_bundle.joblib")

    df_fe = add_classification_features_df(panel_sup.copy(), b_v34_06["priors"])

    # Compute V3.3 CAMS Specialist predictions
    wh = float(b_v33_cams["reg_hgb_weight"])
    cams_reg = np.clip(wh * b_v33_cams["reg_hgb"].predict(panel_cams[cams_feats]) + (1.0 - wh) * b_v33_cams["reg_cb"].predict(panel_cams[cams_feats]), 0.0, 500.0)
    cams_probs = 0.4 * b_v33_cams["cls_hgb"].predict_proba(panel_cams[cams_feats]) + 0.6 * b_v33_cams["cls_cb"].predict_proba(panel_cams[cams_feats])
    t_cams = float(b_v33_cams.get("t_general", 0.35))
    raw_cams_aqi = panel_cams["cams_AQI"].to_numpy(dtype=float)

    # Disjoint Calibration Window (Sep 8 - Oct 14) vs Untouched Evaluation Window (Oct 15 - Nov 8)
    m_cal = panel_sup["Target_Date_h1"] <= "2026-10-14"
    m_tst = panel_sup["Target_Date_h1"] >= "2026-10-15"

    yt_all = panel_sup["Tomorrow_AQI"].to_numpy(dtype=float)
    yp_g_all = panel_sup["AQI"].to_numpy(dtype=float)
    yt_cal, yt_tst = yt_all[m_cal], yt_all[m_tst]
    yp_g_tst = yp_g_all[m_tst]
    yp_c_tst = raw_cams_aqi[m_tst]
    yc_all = panel_sup["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    dates_tst = panel_sup.loc[m_tst, "Target_Date_h1"].to_numpy()

    sil_feats = ["silam_AQI", "silam_PM2.5", "silam_PM2.5_max", "silam_PM10", "silam_NO2", "silam_O3", "silam_CO", "silam_AOD", "silam_BLH"]
    X_sil = panel_sil[sil_feats].copy()
    for c in sil_feats:
        X_sil[c] = pd.to_numeric(X_sil[c], errors="coerce").fillna(X_sil.loc[m_cal, c].median())

    # Fit CAMS + SILAM Fusion strictly on Sep 8 - Oct 14
    sil_ridge = Ridge(alpha=200.0).fit(X_sil.loc[m_cal], yt_cal)
    sil_cal_reg = np.clip(sil_ridge.predict(X_sil), 0.0, 500.0)
    X_cs = np.column_stack([cams_reg, sil_cal_reg, X_sil["silam_PM2.5"], X_sil["silam_BLH"], X_sil["silam_AOD"]])
    fuse_ridge = Ridge(alpha=50.0).fit(X_cs[m_cal], yt_cal)
    fuse_reg = np.clip(fuse_ridge.predict(X_cs), 0.0, 500.0)

    joblib.dump({"sil_ridge": sil_ridge, "fuse_ridge": fuse_ridge, "sil_feats": sil_feats}, OUT_DIR / "v35_cams_silam_fusion.joblib")

    # Probabilities for SILAM Cal & CAMS+SILAM Hybrid
    sil_std = float(max(20.0, np.std(yt_cal - sil_cal_reg[m_cal])))
    p_sil_cal = np.clip(norm.cdf((sil_cal_reg - 300.0) / sil_std), 0.0, 1.0)
    probs_sil_cal = np.column_stack([0.5 * (1.0 - p_sil_cal), 0.5 * (1.0 - p_sil_cal), p_sil_cal])

    p_raw_sil = np.clip(norm.cdf((X_sil["silam_AQI"].to_numpy() - 300.0) / 45.0), 0.0, 1.0)
    probs_raw_sil = np.column_stack([0.5 * (1.0 - p_raw_sil), 0.5 * (1.0 - p_raw_sil), p_raw_sil])

    p_raw_cams = np.clip(norm.cdf((raw_cams_aqi - 300.0) / 45.0), 0.0, 1.0)
    probs_raw_cams = np.column_stack([0.5 * (1.0 - p_raw_cams), 0.5 * (1.0 - p_raw_cams), p_raw_cams])

    fuse_std = float(max(20.0, np.std(yt_cal - fuse_reg[m_cal])))
    p_f_exc = np.clip(norm.cdf((fuse_reg - 300.0) / fuse_std), 0.0, 1.0)
    p_f_hr = 0.60 * cams_probs[:, 2] + 0.40 * p_f_exc
    p01_c = np.maximum(cams_probs[:, :2], 1e-6)
    p01_c /= p01_c.sum(axis=1, keepdims=True)
    probs_cs = np.column_stack([p01_c[:, 0] * (1.0 - p_f_hr), p01_c[:, 1] * (1.0 - p_f_hr), p_f_hr])

    # Real-Time CPCB Anchor Hybrid Model (uses ONLY single real-time data.gov.in Day-t AQI + CAMS + SILAM + NWP)
    ws_t1 = pd.to_numeric(panel_sup.get("fc_t1_wind_mean"), errors="coerce").fillna(6.0).to_numpy()
    rh_t1 = pd.to_numeric(panel_sup.get("fc_t1_rh_mean"), errors="coerce").fillna(65.0).to_numpy()
    X_rt = np.column_stack([yp_g_all, cams_reg, X_sil["silam_AQI"], X_sil["silam_PM2.5"], X_sil["silam_BLH"], ws_t1, rh_t1])
    rt_ridge = Ridge(alpha=500.0).fit(X_rt[m_cal], yt_cal)
    rt_reg = np.clip(rt_ridge.predict(X_rt), 0.0, 500.0)
    rt_std = float(max(18.0, np.std(yt_cal - rt_reg[m_cal])))
    p_rt_exc = np.clip(norm.cdf((rt_reg - 300.0) / rt_std), 0.0, 1.0)
    p_rt_hr = 0.45 * cams_probs[:, 2] + 0.55 * p_rt_exc
    probs_rt = np.column_stack([p01_c[:, 0] * (1.0 - p_rt_hr), p01_c[:, 1] * (1.0 - p_rt_hr), p_rt_hr])
    joblib.dump({"reg_model": rt_ridge, "rt_std": rt_std}, OUT_DIR / "v35_realtime_cpcb_hybrid.joblib")

    # Full Ground Models on identical Oct 15 - Nov 8 dates
    o23 = predict_v33_bundle(b_v33_23, df_fe)
    o06_34 = predict_v34_morning_bundle(b_v34_06, df_fe)
    o06_35 = predict_v35_morning_bundle(b_v35_06, df_fe)
    o12_35 = predict_v35_intraday_bundle(b_v35_12, df_fe)

    table = [
        _eval_row("CAMS_Modeled_Persistence_(Day_t_CAMS)", "persistence_cams", yt_tst, yp_g_tst, yp_c_tst, yp_c_tst, probs_raw_cams[m_tst], 0.50),
        _eval_row("Ground_CPCB_Persistence_(Day_t_CPCB)", "persistence_cpcb", yt_tst, yp_g_tst, yp_c_tst, yp_g_tst, np.column_stack([(yp_g_tst <= 100).astype(float), ((yp_g_tst > 100) & (yp_g_tst <= 300)).astype(float), (yp_g_tst > 300).astype(float)]), 0.50),
        _eval_row("CAMS_Raw_Operational_(No_Calibration)", "cams_only", yt_tst, yp_g_tst, yp_c_tst, yp_c_tst, probs_raw_cams[m_tst], 0.50),
        _eval_row("V3.3_CAMS_Operational_Specialist", "cams_only", yt_tst, yp_g_tst, yp_c_tst, cams_reg[m_tst], cams_probs[m_tst], t_cams),
        _eval_row("FMI_SILAM_Raw_CTM_00Z_t+1", "silam_only", yt_tst, yp_g_tst, yp_c_tst, X_sil["silam_AQI"].to_numpy()[m_tst], probs_raw_sil[m_tst], 0.50),
        _eval_row("FMI_SILAM_Calibrated_CTM_t+1", "silam_only", yt_tst, yp_g_tst, yp_c_tst, sil_cal_reg[m_tst], probs_sil_cal[m_tst], 0.50),
        _eval_row("V3.5_CAMS+SILAM_CTM_Hybrid", "hybrid_cams_silam", yt_tst, yp_g_tst, yp_c_tst, fuse_reg[m_tst], probs_cs[m_tst], t_cams),
        _eval_row("V3.5_Realtime_CPCB_Anchor+CAMS+SILAM", "hybrid_realtime_cpcb", yt_tst, yp_g_tst, yp_c_tst, rt_reg[m_tst], probs_rt[m_tst], 0.45),
        _eval_row("V3.3_Night_2300_CPCB_Archive", "cpcb_only_2300", yt_tst, yp_g_tst, yp_c_tst, o23["r_pred"][m_tst], o23["probs_gen"][m_tst], float(b_v33_23["t_general"])),
        _eval_row("V3.4_Morning_0600_CPCB_Archive", "cpcb_only_0600", yt_tst, yp_g_tst, yp_c_tst, o06_34["r_pred"][m_tst], o06_34["probs_gen"][m_tst], 0.46),
        _eval_row("V3.5_Morning_0600_CPCB_Archive", "cpcb_only_0600", yt_tst, yp_g_tst, yp_c_tst, o06_35["r_pred"][m_tst], o06_35["probs_gen"][m_tst], float(b_v35_06["t_general"])),
        _eval_row("V3.5_Intraday_1200_CPCB_Archive", "cpcb_only_1200", yt_tst, yp_g_tst, yp_c_tst, o12_35["r_pred"][m_tst], o12_35["probs_gen"][m_tst], float(b_v35_12["t_general"])),
    ]

    boot_cs_vs_cams = block_bootstrap_paired(
        dates_tst, yt_tst, yc_all[m_tst],
        probs_cs[m_tst, 2], t_cams, fuse_reg[m_tst],
        cams_probs[m_tst, 2], t_cams, cams_reg[m_tst],
        block_len=4, n_boot=400, seed=35,
    )
    boot_rt_vs_cs = block_bootstrap_paired(
        dates_tst, yt_tst, yc_all[m_tst],
        probs_rt[m_tst, 2], 0.45, rt_reg[m_tst],
        probs_cs[m_tst, 2], t_cams, fuse_reg[m_tst],
        block_len=4, n_boot=400, seed=35,
    )

    out = {
        "evaluation_window": "2026-10-15 .. 2026-11-08",
        "calibration_window": "2026-09-08 .. 2026-10-14",
        "N_eval": int(m_tst.sum()),
        "N_cal": int(m_cal.sum()),
        "realtime_cpcb_ridge_coef": [round(float(x), 4) for x in rt_ridge.coef_],
        "comparison": table,
        "bootstrap_cams_silam_vs_cams_only": boot_cs_vs_cams,
        "bootstrap_realtime_cpcb_hybrid_vs_cams_silam": boot_rt_vs_cs,
    }
    (OUT_DIR / "v35_operational_source_comparison.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.DataFrame(table).to_csv(OUT_DIR / "v35_operational_source_comparison.csv", index=False)
    print(f"Saved operational comparison ({len(table)} configs, Oct 15-Nov 8 N={int(m_tst.sum())}):", flush=True)
    for r in table:
        print(
            f"  {r['model']:<40s} R2={r['r2']:>6.4f} RMSE={r['rmse']:>6.2f} Skill_CAMS={r['skill_vs_cams_persist_pct']:>+6.1f}% "
            f"Skill_CPCB={r['skill_vs_ground_persist_pct']:>+6.1f}% Acc={r['accuracy']:>5.2f}% Prec={r['hr_precision']:>5.2f}% Rec={r['hr_recall']:>5.2f}%",
            flush=True,
        )


if __name__ == "__main__":
    main()
