"""
Comprehensive Scientific Evaluation Audits for Air Seva V2:
- CPCB Ground Archive vs Operational Open-Meteo CAMS validation (Item 3)
- City-wise 3x3 confusion matrices, class support & high-risk precision/recall (Item 15)
- Combined 4-level Outdoor Decision Engine & Regression-Classifier disagreement audit (Item 16)
"""

import os
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import confusion_matrix, f1_score, mean_absolute_error, mean_squared_error, r2_score

from config import CORE_DAILY_POLLUTANTS
from src.advisory import reconcile_decision_level
from src.preprocessing import map_risk_tier


def _season_for_month(m: int) -> str:
    if m in (12, 1, 2):
        return "Winter"
    if m in (3, 4, 5):
        return "Summer"
    if m in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def evaluate_city_wise_comprehensive(
    test_eval_df: pd.DataFrame,
    sup_df: pd.DataFrame,
    train_mask: pd.Series,
    val_mask: pd.Series,
) -> tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Compute complete city-wise regression, class support, confusion matrices, and HR precision/recall."""
    city_metrics: Dict[str, Any] = {}
    city_rows: List[Dict[str, Any]] = []

    for c_name, grp in test_eval_df.groupby("City"):
        tr_cnt = int((sup_df["City"].eq(c_name) & train_mask).sum())
        va_cnt = int((sup_df["City"].eq(c_name) & val_mask).sum())
        te_cnt = int(len(grp))

        y_reg = grp["y_reg"].values
        pred_reg = grp["pred_reg"].values
        pers_reg = grp["persist_reg"].values

        c_mae = float(mean_absolute_error(y_reg, pred_reg))
        c_rmse = float(np.sqrt(mean_squared_error(y_reg, pred_reg)))
        c_prmse = float(np.sqrt(mean_squared_error(y_reg, pers_reg)))
        c_r2 = float(r2_score(y_reg, pred_reg)) if np.var(y_reg) > 1e-6 else None

        y_cls = grp["y_cls"].values
        p_gen = grp["pred_cls_gen"].values
        p_sen = grp["pred_cls_sen"].values

        c_acc_gen = float((y_cls == p_gen).mean() * 100.0)
        c_acc_sen = float((y_cls == p_sen).mean() * 100.0)
        c_mf1_gen = float(f1_score(y_cls, p_gen, average="macro", zero_division=0) * 100.0)

        support = [int((y_cls == k).sum()) for k in (0, 1, 2)]
        cm_gen_c = confusion_matrix(y_cls, p_gen, labels=[0, 1, 2]).tolist()
        cm_sen_c = confusion_matrix(y_cls, p_sen, labels=[0, 1, 2]).tolist()

        def _hr_pr(preds_arr):
            tp = int(np.sum((y_cls == 2) & (preds_arr == 2)))
            fp = int(np.sum((y_cls != 2) & (preds_arr == 2)))
            fn = int(np.sum((y_cls == 2) & (preds_arr != 2)))
            rec = round(tp / (tp + fn) * 100.0, 2) if (tp + fn) > 0 else None
            prec = round(tp / (tp + fp) * 100.0, 2) if (tp + fp) > 0 else None
            return prec, rec

        gen_hr_prec, gen_hr_rec = _hr_pr(p_gen)
        sen_hr_prec, sen_hr_rec = _hr_pr(p_sen)

        row = {
            "city": str(c_name),
            "train_samples": tr_cnt,
            "val_samples": va_cnt,
            "test_samples": te_cnt,
            "coverage_tier": "trained_city" if tr_cnt > 0 else ("generalization_validated" if va_cnt > 0 else "test_only_limited"),
            "class_support": {"low": support[0], "moderate": support[1], "high": support[2]},
            "high_risk_support": support[2],
            "mae": round(c_mae, 2),
            "rmse": round(c_rmse, 2),
            "persistence_rmse": round(c_prmse, 2),
            "r2": round(c_r2, 4) if c_r2 is not None else None,
            "skill_pct": round(((c_prmse - c_rmse) / c_prmse * 100.0) if c_prmse > 0 else 0.0, 1),
            "accuracy_general_pct": round(c_acc_gen, 2),
            "accuracy_sensitive_pct": round(c_acc_sen, 2),
            "macro_f1_general_pct": round(c_mf1_gen, 2),
            "high_risk_precision_general_pct": gen_hr_prec,
            "high_risk_recall_general_pct": gen_hr_rec,
            "high_risk_precision_sensitive_pct": sen_hr_prec,
            "high_risk_recall_sensitive_pct": sen_hr_rec,
            "confusion_matrix_general": cm_gen_c,
            "confusion_matrix_sensitive": cm_sen_c,
        }
        city_metrics[str(c_name)] = row
        city_rows.append(row)

    return city_metrics, city_rows


def evaluate_decision_engine_and_disagreements(
    y_reg_true: np.ndarray,
    y_cls_true: np.ndarray,
    pred_aqi: np.ndarray,
    pred_cls_gen: np.ndarray,
    pred_cls_sen: np.ndarray,
    hr_probs: np.ndarray,
    upper_conformal_80: np.ndarray,
) -> Dict[str, Any]:
    """
    Evaluate final combined 4-level outdoor decision engine & quantify disagreements between
    numerical AQI regression tier and classification risk tier across all test observations.
    """
    n = int(len(y_reg_true))
    reg_tiers = np.array([map_risk_tier(float(a)) for a in pred_aqi], dtype=int)

    # Disagreement audit (General vs Sensitive thresholds)
    disagree_gen_mask = reg_tiers != pred_cls_gen
    disagree_sen_mask = reg_tiers != pred_cls_sen

    def _audit_profile(profile_key: str, activity_key: str, pred_cls_arr: np.ndarray) -> Dict[str, Any]:
        lvl_counts = {"GO OUTDOORS": 0, "GO WITH CAUTION": 0, "LIMIT OUTDOOR ACTIVITIES": 0, "STAY INDOORS IF POSSIBLE": 0}
        by_actual_tier = {0: dict(lvl_counts), 1: dict(lvl_counts), 2: dict(lvl_counts)}
        cls_escalations = 0
        reg_overrides = 0
        conformal_escalations = 0

        for i in range(n):
            res = reconcile_decision_level(
                predicted_aqi=float(pred_aqi[i]),
                predicted_risk_tier=int(pred_cls_arr[i]),
                high_risk_prob=float(hr_probs[i]),
                upper_interval_aqi=float(upper_conformal_80[i]),
                health_profile=profile_key,
                activity=activity_key,
                duration_minutes=30,
                reliability_status="reliable",
            )
            rec = res["recommendation"]
            lvl_counts[rec] += 1
            by_actual_tier[int(y_cls_true[i])][rec] += 1
            note = res["reconciliation_note"]
            if "Classifier flagged High-Risk" in note:
                cls_escalations += 1
            elif "overriding moderate class" in note:
                reg_overrides += 1
            elif "Upper forecast uncertainty" in note:
                conformal_escalations += 1

        actual_hr = int(np.sum(y_cls_true == 2))
        actual_low = int(np.sum(y_cls_true == 0))
        hr_protected = by_actual_tier[2]["LIMIT OUTDOOR ACTIVITIES"] + by_actual_tier[2]["STAY INDOORS IF POSSIBLE"]
        hr_strict_indoors = by_actual_tier[2]["STAY INDOORS IF POSSIBLE"]
        hr_missed_safe = by_actual_tier[2]["GO OUTDOORS"]
        clean_avoid_alarm = by_actual_tier[0]["STAY INDOORS IF POSSIBLE"]

        return {
            "profile": profile_key,
            "activity": activity_key,
            "total_evaluated": n,
            "recommendation_distribution": lvl_counts,
            "by_actual_cpcb_tier": {
                "actual_low_0_100": by_actual_tier[0],
                "actual_moderate_poor_101_300": by_actual_tier[1],
                "actual_very_poor_severe_301_500": by_actual_tier[2],
            },
            "reconciliation_triggers": {
                "classifier_higher_than_regression_escalations": cls_escalations,
                "regression_higher_than_classifier_overrides": reg_overrides,
                "conformal_upper_bound_escalations": conformal_escalations,
            },
            "safety_metrics": {
                "severe_days_support": actual_hr,
                "severe_days_limit_or_stay_indoors_pct": round(hr_protected / actual_hr * 100.0, 2) if actual_hr else None,
                "severe_days_stay_indoors_pct": round(hr_strict_indoors / actual_hr * 100.0, 2) if actual_hr else None,
                "severe_days_erroneously_go_outdoors": hr_missed_safe,
                "clean_days_support": actual_low,
                "clean_days_stay_indoors_false_alarm_pct": round(clean_avoid_alarm / actual_low * 100.0, 2) if actual_low else None,
            },
        }

    return {
        "disagreement_rates": {
            "total_samples": n,
            "general_tier_disagreement_count": int(disagree_gen_mask.sum()),
            "general_tier_disagreement_pct": round(float(disagree_gen_mask.mean() * 100.0), 2),
            "sensitive_tier_disagreement_count": int(disagree_sen_mask.sum()),
            "sensitive_tier_disagreement_pct": round(float(disagree_sen_mask.mean() * 100.0), 2),
            "note": "Percentage of held-out Test days where map_risk_tier(predicted_aqi) disagrees with thresholded classifier risk tier.",
        },
        "healthy_adult_walking": _audit_profile("healthy_adult", "walking", pred_cls_gen),
        "asthma_jogging": _audit_profile("asthma", "jogging", pred_cls_sen),
    }


def validate_cpcb_vs_cams_domain_shift(
    raw_city_day: pd.DataFrame,
    fresh_holdout_path: str,
) -> Dict[str, Any]:
    """
    Validate structural & statistical differences between Historical CPCB ground monitoring records (2015-2020)
    and operational Open-Meteo CAMS atmospheric model outputs (2025-2026) across all common cities & seasons.
    """
    if not os.path.exists(fresh_holdout_path):
        return {"available": False, "note": "Fresh Open-Meteo CAMS holdout dataset not downloaded yet."}

    cpcb = raw_city_day.dropna(subset=["AQI"]).copy()
    cpcb = cpcb[cpcb["AQI"] >= 0].copy()
    cpcb["Date"] = pd.to_datetime(cpcb["Date"])
    cpcb["AQI"] = cpcb["AQI"].astype(float).clip(0.0, 500.0)
    cpcb["Season"] = cpcb["Date"].dt.month.apply(_season_for_month)

    cams = pd.read_csv(fresh_holdout_path)
    cams = cams.dropna(subset=["AQI"]).copy()
    cams["Date"] = pd.to_datetime(cams["Date"])
    cams["AQI"] = cams["AQI"].astype(float).clip(0.0, 500.0)
    cams["Season"] = cams["Date"].dt.month.apply(_season_for_month)

    pollutant_comparison = []
    for col in ["AQI"] + CORE_DAILY_POLLUTANTS:
        c1 = cpcb[col].dropna().astype(float).values
        c2 = cams[col].dropna().astype(float).values
        if len(c1) == 0 or len(c2) == 0:
            continue
        ks_stat, ks_p = ks_2samp(c1, c2)
        w1 = wasserstein_distance(c1, c2)
        pollutant_comparison.append({
            "metric": col,
            "unit": "index" if col == "AQI" else ("mg/m3" if col == "CO" else "ug/m3"),
            "cpcb_n": int(len(c1)),
            "cpcb_mean": round(float(np.mean(c1)), 2),
            "cpcb_median": round(float(np.median(c1)), 2),
            "cpcb_p90": round(float(np.percentile(c1, 90)), 2),
            "cams_n": int(len(c2)),
            "cams_mean": round(float(np.mean(c2)), 2),
            "cams_median": round(float(np.median(c2)), 2),
            "cams_p90": round(float(np.percentile(c2, 90)), 2),
            "mean_shift_cams_minus_cpcb": round(float(np.mean(c2) - np.mean(c1)), 2),
            "ks_statistic": round(float(ks_stat), 4),
            "wasserstein_distance": round(float(w1), 2),
        })

    seasonal_shift = []
    for season in ("Winter", "Summer", "Monsoon", "Post-Monsoon"):
        s1 = cpcb.loc[cpcb["Season"] == season, "AQI"].values
        s2 = cams.loc[cams["Season"] == season, "AQI"].values
        if len(s1) and len(s2):
            seasonal_shift.append({
                "season": season,
                "cpcb_mean_aqi": round(float(np.mean(s1)), 1),
                "cpcb_pct_above_200": round(float((s1 > 200).mean() * 100.0), 1),
                "cams_mean_aqi": round(float(np.mean(s2)), 1),
                "cams_pct_above_200": round(float((s2 > 200).mean() * 100.0), 1),
                "mean_bias_cams_minus_cpcb": round(float(np.mean(s2) - np.mean(s1)), 1),
            })

    city_deltas = []
    for city in sorted(set(cpcb["City"]).intersection(set(cams["City"]))):
        g1 = cpcb.loc[cpcb["City"] == city, "AQI"].values
        g2 = cams.loc[cams["City"] == city, "AQI"].values
        city_deltas.append({
            "city": city,
            "cpcb_mean_aqi": round(float(np.mean(g1)), 1),
            "cams_mean_aqi": round(float(np.mean(g2)), 1),
            "bias_cams_minus_cpcb": round(float(np.mean(g2) - np.mean(g1)), 1),
            "cpcb_pct_hr_above_300": round(float((g1 > 300).mean() * 100.0), 1),
            "cams_pct_hr_above_300": round(float((g2 > 300).mean() * 100.0), 1),
        })

    cpcb_low = float((cpcb["AQI"] <= 100).mean() * 100.0)
    cpcb_hr = float((cpcb["AQI"] > 300).mean() * 100.0)
    cams_low = float((cams["AQI"] <= 100).mean() * 100.0)
    cams_hr = float((cams["AQI"] > 300).mean() * 100.0)

    return {
        "available": True,
        "cpcb_date_range": [str(cpcb["Date"].min().date()), str(cpcb["Date"].max().date())],
        "cams_date_range": [str(cams["Date"].min().date()), str(cams["Date"].max().date())],
        "cpcb_rows": int(len(cpcb)),
        "cams_rows": int(len(cams)),
        "risk_tier_shift_pct": {
            "cpcb_low_0_100": round(cpcb_low, 2),
            "cams_low_0_100": round(cams_low, 2),
            "cpcb_high_risk_gt300": round(cpcb_hr, 2),
            "cams_high_risk_gt300": round(cams_hr, 2),
        },
        "pollutant_comparison": pollutant_comparison,
        "seasonal_comparison": seasonal_shift,
        "city_comparison": city_deltas,
        "scientific_interpretation": (
            "Open-Meteo Copernicus CAMS resolves 0.1–0.4 deg gridded regional background rather than localized urban kerbside CAAQM spikes. "
            "Consequently, CAMS displays systematically smoothed PM10/AQI upper tails relative to CPCB stations (lower severe >300 prevalence) "
            "while O3 surface estimates reflect regional photochemistry. Additionally, 2015-2020 ground records and 2025-2026 CAMS estimates "
            "do not overlap in time without configured OPENAQ_API_KEY/XKDR_API_KEY ground feeds."
        ),
    }
