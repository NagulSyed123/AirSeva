"""
AirSeva V3.4 — Causal Future Pollutant Composition & CTM (`FMI SILAM` + `CAMS`) Evaluation.

Uses ONLY zero-leakage archived `RUN_{d-1}T00:00:00Z` `t+1` FMI SILAM forecasts
(`2026-09-08 .. 2026-11-08`) aligned against true XKDR CPCB ground-monitoring observations
via `build_v34_operational_ctm_panel()`.

Strict temporal separation within the 62-day window:
  - Calibration / CTM-Bias-Fit Partition: `2026-09-08 .. 2026-10-14` (late monsoon / early transition)
  - Untouched Prospective Peak-Smog Test:  `2026-10-15 .. 2026-11-08` (post-monsoon / Diwali haze buildup)

Evaluates:
  1. Pollutant-level SILAM CTM forecast accuracy (`PM2.5`, `PM10`, `NO2`, `CO`, `O3`) & NAQI dominant-pollutant match.
  2. Raw `SILAM NAQI` vs `Calibrated SILAM` vs `V3.3 CAMS Operational Specialist` vs `V3.4 CAMS + SILAM Fusion`.
  3. Whether causal SILAM future `t+1` pollutant forecasts add skill to `Night 23:00` or `Morning 06:00` CPCB models on `Oct 15 – Nov 8, 2026`.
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
from sklearn.metrics import average_precision_score, f1_score, mean_absolute_error, precision_score, r2_score, recall_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_v3_classification_baseline import compute_detailed_metrics  # noqa: E402
from scripts.run_v33_ablations_and_models import predict_v33_bundle  # noqa: E402
from scripts.run_v34_morning_models import predict_v34_morning_bundle  # noqa: E402
from src.v3_cls_features import add_classification_features_df  # noqa: E402
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.v33_cams_specialist import _compute_cams_frame  # noqa: E402
from src.v34_morning_features import build_v34_operational_ctm_panel  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v34_opt"


def _eval_reg_cls(name: str, yt: np.ndarray, yp_persist: np.ndarray, pred_reg: np.ndarray, probs3: np.ndarray, t: float) -> Dict[str, Any]:
    yc = np.where(yt > 300.0, 2, np.where(yt > 100.0, 1, 0))
    rm = regression_metrics(yt, pred_reg, yp_persist)
    cm = compute_detailed_metrics(yc, probs3, threshold=t)
    return {
        "model": name,
        "N": int(len(yt)),
        "HR_Pos": int((yc == 2).sum()),
        "r2": rm["r2"],
        "rmse": rm["rmse"],
        "mae": rm["mae"],
        "skill_vs_persist_pct": rm["skill_vs_persistence_pct"],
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
    panel = build_v34_operational_ctm_panel()

    # Evaluate Pollutant-Level FMI SILAM CTM Skill across full 62-day causal window
    pollutant_eval: Dict[str, Any] = {}
    for pol_true, pol_fc in [
        ("Target_CPCB_AQI", "silam_AQI"),
        ("Target_PM2.5", "silam_PM2.5"),
        ("Target_PM10", "silam_PM10"),
        ("Target_NO2", "silam_NO2"),
        ("Target_O3", "silam_O3"),
        ("Target_CO", "silam_CO"),
    ]:
        m = panel[pol_true].notna() & panel[pol_fc].notna()
        yt = pd.to_numeric(panel.loc[m, pol_true], errors="coerce").to_numpy()
        yp = pd.to_numeric(panel.loc[m, pol_fc], errors="coerce").to_numpy()
        corr = float(np.corrcoef(yt, yp)[0, 1]) if len(yt) > 10 else 0.0
        bias = float(np.mean(yp - yt))
        mae = float(mean_absolute_error(yt, yp))
        rmse = float(root_mean_squared_error(yt, yp))
        pollutant_eval[pol_true.replace("Target_", "")] = {
            "N": int(m.sum()),
            "pearson_r": round(corr, 4),
            "mean_true": round(float(np.mean(yt)), 2),
            "mean_silam": round(float(np.mean(yp)), 2),
            "bias_silam_minus_true": round(bias, 2),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
        }

    # Dominant pollutant agreement on days where Target_Dominant_Pollutant is available
    m_dom = panel["Target_Dominant_Pollutant"].notna() & panel["silam_dominant"].notna()
    dom_exact = float((panel.loc[m_dom, "Target_Dominant_Pollutant"] == panel.loc[m_dom, "silam_dominant"]).mean() * 100.0) if m_dom.any() else 0.0

    # Prepare strict operational prediction benchmark (`V3.3 CAMS Specialist` vs `SILAM CTM`)
    b_v33_cams = joblib.load(PROJECT_ROOT / "reports" / "v33_opt" / "v33_cams_specialist_bundle.joblib")
    b_v33_23 = joblib.load(PROJECT_ROOT / "reports" / "v33_opt" / "v33_2300_bundle.joblib")
    b_v34_06_path = OUT_DIR / "v34_0600_bundle.joblib"
    b_v34_06 = joblib.load(b_v34_06_path) if b_v34_06_path.exists() else joblib.load(PROJECT_ROOT / "reports" / "v33_opt" / "v33_0600_bundle.joblib")

    # Compute exact V3.3 CAMS Specialist feature frame & align strictly on (City, Date) without suffix collisions
    df_v33_sup = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_supervised.parquet")
    df_cams_all, _ = _compute_cams_frame(df_v33_sup)
    cams_feats = list(b_v33_cams["features"])
    df_cams_sub = df_cams_all[["City", "Date"] + [c for c in cams_feats if c not in ("City", "Date")]].drop_duplicates(["City", "Date"])
    merged_keys = panel[["City", "Date"]].merge(df_cams_sub[["City", "Date"]], on=["City", "Date"], how="inner").drop_duplicates()
    panel = panel.merge(merged_keys, on=["City", "Date"], how="inner").sort_values(["Target_Date_h1", "City"]).reset_index(drop=True)
    panel_cams = panel[["City", "Date", "Target_Date_h1"]].merge(df_cams_sub, on=["City", "Date"], how="inner").sort_values(["Target_Date_h1", "City"]).reset_index(drop=True)
    assert (panel["City"] == panel_cams["City"]).all() and (panel["Date"] == panel_cams["Date"]).all()

    df_fe = add_classification_features_df(panel.copy(), b_v33_23["priors"])

    # Score preserved V3.3 CAMS Specialist across aligned CTM panel
    w_h = float(b_v33_cams["reg_hgb_weight"])
    cams_reg = np.clip(
        w_h * b_v33_cams["reg_hgb"].predict(panel_cams[cams_feats])
        + (1.0 - w_h) * b_v33_cams["reg_cb"].predict(panel_cams[cams_feats]),
        0.0, 500.0,
    )
    cams_probs = 0.4 * b_v33_cams["cls_hgb"].predict_proba(panel_cams[cams_feats]) + 0.6 * b_v33_cams["cls_cb"].predict_proba(panel_cams[cams_feats])
    t_cams = float(b_v33_cams.get("t_general", 0.35))

    # Strict Out-of-Sample Temporal Split within CTM panel:
    # Calibration window: 2026-09-08 .. 2026-10-14
    # Untouched Severe-Smog Evaluation Window: 2026-10-15 .. 2026-11-08
    m_cal = panel["Target_Date_h1"] <= "2026-10-14"
    m_tst = panel["Target_Date_h1"] >= "2026-10-15"

    yt_all = panel["Tomorrow_AQI"].to_numpy(dtype=float)
    yp_all = panel["AQI"].to_numpy(dtype=float)
    yt_cal, yt_tst = yt_all[m_cal], yt_all[m_tst]
    yp_tst = yp_all[m_tst]

    silam_features = [
        "silam_AQI", "silam_PM2.5", "silam_PM2.5_max", "silam_PM10",
        "silam_NO2", "silam_O3", "silam_CO", "silam_AOD", "silam_BLH",
    ]
    X_sil = panel[silam_features].copy()
    for c in silam_features:
        X_sil[c] = pd.to_numeric(X_sil[c], errors="coerce").fillna(X_sil[c].median())

    # Fit Calibrated SILAM Ridge + CAMS+SILAM Fusion strictly on Sep 8 .. Oct 14!
    sil_ridge = Ridge(alpha=200.0).fit(X_sil.loc[m_cal], yt_cal)
    sil_cal_reg = np.clip(sil_ridge.predict(X_sil), 0.0, 500.0)

    X_fuse = np.column_stack([cams_reg, sil_cal_reg, X_sil["silam_PM2.5"], X_sil["silam_BLH"], X_sil["silam_AOD"]])
    fuse_ridge = Ridge(alpha=50.0, positive=False).fit(X_fuse[m_cal], yt_cal)
    fuse_reg = np.clip(fuse_ridge.predict(X_fuse), 0.0, 500.0)

    # Raw SILAM & CAMS+SILAM probabilities via Gaussian exceedance on residuals fitted on calibration slice
    sil_res_std = float(max(20.0, np.std(yt_cal - sil_cal_reg[m_cal])))
    p_sil_hr = np.clip(norm.cdf((sil_cal_reg - 300.0) / sil_res_std), 0.0, 1.0)
    probs_sil = np.column_stack([0.5 * (1.0 - p_sil_hr), 0.5 * (1.0 - p_sil_hr), p_sil_hr])

    fuse_res_std = float(max(20.0, np.std(yt_cal - fuse_reg[m_cal])))
    p_fuse_exc = np.clip(norm.cdf((fuse_reg - 300.0) / fuse_res_std), 0.0, 1.0)
    p_fuse_hr = 0.65 * cams_probs[:, 2] + 0.35 * p_fuse_exc
    p01_c = np.maximum(cams_probs[:, :2], 1e-6)
    p01_c /= p01_c.sum(axis=1, keepdims=True)
    probs_fuse = np.column_stack([p01_c[:, 0] * (1.0 - p_fuse_hr), p01_c[:, 1] * (1.0 - p_fuse_hr), p_fuse_hr])

    # Evaluate Night 23:00 (CPCB) & Morning 06:00 (CPCB) + whether adding SILAM improves Morning 06:00 on Oct 15 - Nov 8
    p23 = predict_v33_bundle(b_v33_23, df_fe)
    p06 = predict_v34_morning_bundle(b_v34_06, df_fe) if "meta_cls_lr" in b_v34_06 else predict_v33_bundle(b_v34_06, df_fe)

    # Test residual fusion of Morning 06:00 + SILAM strictly fit on Sep 8 - Oct 14:
    X_06_fuse = np.column_stack([p06["r_pred"], sil_cal_reg])
    r_06_plus_sil_ridge = Ridge(alpha=100.0).fit(X_06_fuse[m_cal], yt_cal)
    r_06_plus_sil = np.clip(r_06_plus_sil_ridge.predict(X_06_fuse), 0.0, 500.0)

    # Also Raw SILAM NAQI classification probs
    p_raw_sil = np.clip(norm.cdf((X_sil["silam_AQI"].to_numpy() - 300.0) / 45.0), 0.0, 1.0)
    probs_raw_sil = np.column_stack([0.5 * (1.0 - p_raw_sil), 0.5 * (1.0 - p_raw_sil), p_raw_sil])

    models_eval_tst = [
        _eval_reg_cls("Persistence_CPCB_(Target=Day_t)", yt_tst, yp_tst, yp_tst, np.column_stack([(yp_tst <= 100).astype(float), ((yp_tst > 100) & (yp_tst <= 300)).astype(float), (yp_tst > 300).astype(float)]), 0.50),
        _eval_reg_cls("FMI_SILAM_Raw_CTM_00Z_t+1", yt_tst, yp_tst, X_sil["silam_AQI"].to_numpy()[m_tst], probs_raw_sil[m_tst], 0.50),
        _eval_reg_cls("FMI_SILAM_Calibrated_CTM_t+1", yt_tst, yp_tst, sil_cal_reg[m_tst], probs_sil[m_tst], 0.50),
        _eval_reg_cls("V3.3_CAMS_Operational_Specialist", yt_tst, yp_tst, cams_reg[m_tst], cams_probs[m_tst], t_cams),
        _eval_reg_cls("V3.4_CAMS+SILAM_CTM_Operational_Blend", yt_tst, yp_tst, fuse_reg[m_tst], probs_fuse[m_tst], t_cams),
        _eval_reg_cls("V3.3_Night_2300_Ground_Champion", yt_tst, yp_tst, p23["r_pred"][m_tst], p23["probs_gen"][m_tst], float(b_v33_23["t_general"])),
        _eval_reg_cls("V3.4_Morning_0600_Ground_Service", yt_tst, yp_tst, p06["r_pred"][m_tst], p06["probs_gen"][m_tst], float(b_v34_06["t_general"])),
        _eval_reg_cls("V3.4_Morning_0600+SILAM_CTM_Blend", yt_tst, yp_tst, r_06_plus_sil[m_tst], p06["probs_gen"][m_tst], float(b_v34_06["t_general"])),
    ]

    report = {
        "panel_rows": int(len(panel)),
        "panel_date_range": [str(panel["Target_Date_h1"].min()), str(panel["Target_Date_h1"].max())],
        "calibration_rows_sep08_oct14": int(m_cal.sum()),
        "untouched_test_rows_oct15_nov08": int(m_tst.sum()),
        "pollutant_level_silam_eval_full_62d": pollutant_eval,
        "silam_dominant_pollutant_agreement_pct": round(dom_exact, 2),
        "fuse_ridge_coef_cams_silam": [round(float(x), 4) for x in fuse_ridge.coef_],
        "morning_plus_silam_coef": [round(float(x), 4) for x in r_06_plus_sil_ridge.coef_],
        "untouched_oct15_nov08_benchmark": models_eval_tst,
    }
    out_json = OUT_DIR / "v34_ctm_evaluation.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(models_eval_tst).to_csv(OUT_DIR / "v34_ctm_evaluation_oct15_nov08.csv", index=False)
    print(f"Saved {out_json}!", flush=True)
    for r in models_eval_tst:
        print(
            f"  {r['model']:<40s} R2={r['r2']:>6.4f} RMSE={r['rmse']:>5.2f} Acc={r['accuracy']:>5.2f}% "
            f"HR-P={r['hr_precision']:>5.2f}% HR-R={r['hr_recall']:>5.2f}% PR-AUC={r['pr_auc']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
