"""
AirSeva V3 Classification Optimization — Task 1 & Task 2 Diagnostic Audit.

Strictly audits the saved V3.0 Baseline Classifier & Regressor:
1. Verifies exact confusion matrices, metric denominators, PR-AUC, ROC-AUC, and class priors.
2. Evaluates fine threshold sweep (0.05..0.95, step 0.01) strictly on 2024 Validation splits
   (plus baseline diagnostic curve check on Test without ANY threshold/parameter selection).
3. Performs Error Anatomy (FP / FN by city, season, Today AQI, Tomorrow AQI, Delta AQI, boundary misses).
4. Saves CSV/JSON artifacts and high-DPI PR/ROC & Error Anatomy plots.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.v3_train_pipeline import apply_risk_threshold, classification_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

BASELINE_CLF_PATH = PROJECT_ROOT / "artifacts" / "v3_baseline_backup" / "v3_classifier_bundle.joblib"
REG_PATH = PROJECT_ROOT / "artifacts" / "v3_champion" / "v3_regressor_bundle.joblib"
OUT_DIR = PROJECT_ROOT / "reports" / "classification_opt"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def _season_from_month(m: int) -> str:
    if m in (12, 1, 2):
        return "Winter"
    if m in (3, 4, 5):
        return "Summer"
    if m in (6, 7, 8, 9):
        return "Monsoon"
    return "Post-Monsoon"


def compute_detailed_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_t = np.asarray(y_true, dtype=int)
    y_p = apply_risk_threshold(probs, high_threshold=threshold)
    cm = confusion_matrix(y_t, y_p, labels=[0, 1, 2])

    tp = int(cm[2, 2])
    fp_safe = int(cm[0, 2])
    fp_mod = int(cm[1, 2])
    fp = fp_safe + fp_mod
    fn_to_low = int(cm[2, 0])
    fn_to_mod = int(cm[2, 1])
    fn = fn_to_low + fn_to_mod
    tn_safe_mod = int(cm[0, :2].sum() + cm[1, :2].sum())
    total_neg = int(cm[0, :].sum() + cm[1, :].sum())
    total_pos = int(cm[2, :].sum())

    prec_hr = float(100.0 * tp / max(1, tp + fp))
    rec_hr = float(100.0 * tp / max(1, total_pos))
    f1_hr = float(100.0 * 2 * tp / max(1, 2 * tp + fp + fn))
    fpr_hr = float(100.0 * fp / max(1, total_neg))
    fnr_hr = float(100.0 * fn / max(1, total_pos))
    safe_far = float(100.0 * fp_safe / max(1, int(cm[0, :].sum())))
    mod_far = float(100.0 * fp_mod / max(1, int(cm[1, :].sum())))

    pr_auc_hr = float(average_precision_score(y_t == 2, probs[:, 2])) if total_pos > 0 else None
    pr_auc_low = float(average_precision_score(y_t == 0, probs[:, 0]))
    pr_auc_mod = float(average_precision_score(y_t == 1, probs[:, 1]))
    roc_bin_hr = float(roc_auc_score(y_t == 2, probs[:, 2])) if total_pos > 0 else None
    roc_macro = float(roc_auc_score(y_t, probs, multi_class="ovr", average="macro"))
    onehot = np.eye(3)[y_t]
    brier_multi = float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))
    brier_hr = float(brier_score_loss((y_t == 2).astype(int), np.clip(probs[:, 2], 0.0, 1.0)))

    return {
        "threshold": round(float(threshold), 2),
        "accuracy": round(float(accuracy_score(y_t, y_p) * 100.0), 2),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_t, y_p) * 100.0), 2),
        "macro_f1": round(float(f1_score(y_t, y_p, average="macro", zero_division=0) * 100.0), 2),
        "weighted_f1": round(float(f1_score(y_t, y_p, average="weighted", zero_division=0) * 100.0), 2),
        "high_risk_precision": round(prec_hr, 2),
        "high_risk_recall": round(rec_hr, 2),
        "high_risk_f1": round(f1_hr, 2),
        "high_risk_fpr_safe_mod": round(fpr_hr, 2),
        "high_risk_fnr": round(fnr_hr, 2),
        "safe_only_to_high_far": round(safe_far, 2),
        "moderate_only_to_high_far": round(mod_far, 2),
        "pr_auc_high_risk": round(pr_auc_hr, 4) if pr_auc_hr is not None else None,
        "pr_auc_low": round(pr_auc_low, 4),
        "pr_auc_moderate": round(pr_auc_mod, 4),
        "roc_auc_binary_high_risk": round(roc_bin_hr, 4) if roc_bin_hr is not None else None,
        "roc_auc_macro_ovr": round(roc_macro, 4),
        "brier_multiclass": round(brier_multi, 4),
        "brier_binary_high_risk": round(brier_hr, 4),
        "denominators": {
            "N": int(len(y_t)),
            "TP": tp,
            "FP_total": fp,
            "FP_from_safe": fp_safe,
            "FP_from_moderate": fp_mod,
            "FN_total": fn,
            "FN_to_low": fn_to_low,
            "FN_to_moderate": fn_to_mod,
            "TN_safe_mod": tn_safe_mod,
            "total_positives_tier2": total_pos,
            "total_negatives_tier0_1": total_neg,
        },
        "confusion_matrix": cm.tolist(),
    }


def predict_baseline_probs(cb: Dict[str, Any], df_sub: pd.DataFrame) -> Dict[str, np.ndarray]:
    feats = cb["features"]
    X_raw = df_sub[feats]
    X_imp = X_raw.fillna(cb["train_medians"])
    p100 = cb["models"]["ord_gt100"].predict_proba(X_raw)[:, 1]
    p300 = np.minimum(p100, cb["models"]["ord_gt300"].predict_proba(X_raw)[:, 1])
    ord_p = np.column_stack([np.clip(1.0 - p100, 0, 1), np.clip(p100 - p300, 0, 1), np.clip(p300, 0, 1)])
    ord_p /= np.maximum(ord_p.sum(axis=1, keepdims=True), 1e-8)

    p_rf = cb["models"]["rf"].predict_proba(X_imp)
    p_hgb = cb["models"]["hgb"].predict_proba(X_raw)
    p_cb = cb["models"]["catboost"].predict_proba(X_raw)
    w = cb["weights"]
    p_ens = w["rf"] * p_rf + w["hgb"] * p_hgb + w["catboost"] * p_cb + w["ordinal"] * ord_p
    p_sens = cb["models"]["catboost_sensitive"].predict_proba(X_raw)
    return {
        "rf": p_rf,
        "hgb": p_hgb,
        "catboost": p_cb,
        "ordinal": ord_p,
        "ord_gt300_raw": np.column_stack([np.clip(1.0 - p300, 0, 1), np.zeros(len(p300)), np.clip(p300, 0, 1)]),
        "general_ensemble": p_ens,
        "catboost_sensitive": p_sens,
    }


def analyze_errors(df_sub: pd.DataFrame, probs_gen: np.ndarray, t_gen: float, probs_sen: np.ndarray, t_sen: float) -> Dict[str, Any]:
    y_true = df_sub["Tomorrow_Risk_Tier"].to_numpy(dtype=int)
    p_gen = apply_risk_threshold(probs_gen, t_gen)
    p_sen = apply_risk_threshold(probs_sen, t_sen)

    df_err = df_sub[["City", "Date", "AQI", "Tomorrow_AQI", "Delta_AQI_h1", "PM2.5", "PM10", "wind_speed_10m_mean", "AQI_evening_20_23"]].copy()
    df_err["Season"] = pd.to_datetime(df_err["Date"]).dt.month.map(_season_from_month)
    df_err["y_true"] = y_true
    df_err["pred_gen"] = p_gen
    df_err["pred_sen"] = p_sen
    df_err["prob_hr_gen"] = probs_gen[:, 2]
    df_err["prob_hr_sen"] = probs_sen[:, 2]

    def _summarize_mask(mask: pd.Series) -> Dict[str, Any]:
        sub = df_err[mask]
        if sub.empty:
            return {"count": 0}
        return {
            "count": int(len(sub)),
            "today_aqi_mean": round(float(sub["AQI"].mean()), 1),
            "today_aqi_median": round(float(sub["AQI"].median()), 1),
            "tomorrow_aqi_mean": round(float(sub["Tomorrow_AQI"].mean()), 1),
            "tomorrow_aqi_median": round(float(sub["Tomorrow_AQI"].median()), 1),
            "delta_aqi_mean": round(float(sub["Delta_AQI_h1"].mean()), 1),
            "delta_aqi_median": round(float(sub["Delta_AQI_h1"].median()), 1),
            "within_25_of_300_pct": round(float(((sub["Tomorrow_AQI"] >= 275) & (sub["Tomorrow_AQI"] <= 325)).mean() * 100.0), 1),
            "today_below_250_pct": round(float((sub["AQI"] < 250).mean() * 100.0), 1),
            "top_cities": sub["City"].value_counts().head(8).to_dict(),
            "by_season": sub["Season"].value_counts().to_dict(),
        }

    # City error table
    city_rows = []
    for city, cg in df_err.groupby("City", sort=True):
        yt = cg["y_true"].values
        pg = cg["pred_gen"].values
        ps = cg["pred_sen"].values
        pos = int((yt == 2).sum())
        fp_g = int(((yt != 2) & (pg == 2)).sum())
        fn_g = int(((yt == 2) & (pg != 2)).sum())
        tp_g = int(((yt == 2) & (pg == 2)).sum())
        fp_s = int(((yt != 2) & (ps == 2)).sum())
        fn_s = int(((yt == 2) & (ps != 2)).sum())
        tp_s = int(((yt == 2) & (ps == 2)).sum())
        if pos > 0 or fp_g > 0 or fp_s > 0:
            city_rows.append({
                "city": city,
                "n": int(len(cg)),
                "high_risk_support": pos,
                "gen_tp": tp_g, "gen_fp": fp_g, "gen_fn": fn_g,
                "gen_precision_pct": round(100.0 * tp_g / max(1, tp_g + fp_g), 1) if (tp_g + fp_g) > 0 else None,
                "gen_recall_pct": round(100.0 * tp_g / pos, 1) if pos > 0 else None,
                "sen_tp": tp_s, "sen_fp": fp_s, "sen_fn": fn_s,
                "sen_precision_pct": round(100.0 * tp_s / max(1, tp_s + fp_s), 1) if (tp_s + fp_s) > 0 else None,
                "sen_recall_pct": round(100.0 * tp_s / pos, 1) if pos > 0 else None,
            })
    city_rows = sorted(city_rows, key=lambda r: (r["high_risk_support"], r["sen_fp"]), reverse=True)

    # Season error table
    season_rows = []
    for sea, sg in df_err.groupby("Season", sort=True):
        yt = sg["y_true"].values
        pg = sg["pred_gen"].values
        ps = sg["pred_sen"].values
        pos = int((yt == 2).sum())
        fp_g = int(((yt != 2) & (pg == 2)).sum())
        fn_g = int(((yt == 2) & (pg != 2)).sum())
        tp_g = int(((yt == 2) & (pg == 2)).sum())
        fp_s = int(((yt != 2) & (ps == 2)).sum())
        fn_s = int(((yt == 2) & (ps != 2)).sum())
        tp_s = int(((yt == 2) & (ps == 2)).sum())
        season_rows.append({
            "season": sea,
            "n": int(len(sg)),
            "high_risk_support": pos,
            "gen_tp": tp_g, "gen_fp": fp_g, "gen_fn": fn_g,
            "gen_precision_pct": round(100.0 * tp_g / max(1, tp_g + fp_g), 1) if (tp_g + fp_g) > 0 else None,
            "gen_recall_pct": round(100.0 * tp_g / pos, 1) if pos > 0 else None,
            "sen_tp": tp_s, "sen_fp": fp_s, "sen_fn": fn_s,
            "sen_precision_pct": round(100.0 * tp_s / max(1, tp_s + fp_s), 1) if (tp_s + fp_s) > 0 else None,
            "sen_recall_pct": round(100.0 * tp_s / pos, 1) if pos > 0 else None,
        })

    # AQI Band errors
    band_rows = []
    for label, lo, hi in [("Good/Satisfactory (0-100)", -1, 100.0), ("Moderate (101-200)", 100.0, 200.0), ("Poor (201-300)", 200.0, 300.0), ("Very Poor (301-400)", 300.0, 400.0), ("Severe (401-500)", 400.0, 501.0)]:
        bg = df_err[(df_err["Tomorrow_AQI"] > lo) & (df_err["Tomorrow_AQI"] <= hi)]
        band_rows.append({
            "tomorrow_aqi_band": label,
            "n": int(len(bg)),
            "gen_flagged_high": int((bg["pred_gen"] == 2).sum()),
            "gen_flag_rate_pct": round(100.0 * (bg["pred_gen"] == 2).mean(), 2) if len(bg) else 0.0,
            "sen_flagged_high": int((bg["pred_sen"] == 2).sum()),
            "sen_flag_rate_pct": round(100.0 * (bg["pred_sen"] == 2).mean(), 2) if len(bg) else 0.0,
        })

    return {
        "general_fp": _summarize_mask((df_err["y_true"] != 2) & (df_err["pred_gen"] == 2)),
        "general_fn": _summarize_mask((df_err["y_true"] == 2) & (df_err["pred_gen"] != 2)),
        "general_tp": _summarize_mask((df_err["y_true"] == 2) & (df_err["pred_gen"] == 2)),
        "sensitive_fp": _summarize_mask((df_err["y_true"] != 2) & (df_err["pred_sen"] == 2)),
        "sensitive_fn": _summarize_mask((df_err["y_true"] == 2) & (df_err["pred_sen"] != 2)),
        "by_city": city_rows,
        "by_season": season_rows,
        "by_tomorrow_aqi_band": band_rows,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    cb = joblib.load(BASELINE_CLF_PATH)
    df = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    dt = pd.to_datetime(df["Date"])

    df_vo = df[(dt.dt.year == 2024) & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)].copy().reset_index(drop=True)
    df_vc = df[(dt.dt.year == 2024) & dt.dt.month.isin([2, 4, 6, 8, 10, 12]) & (dt.dt.day <= 21)].copy().reset_index(drop=True)
    df_va = df[dt.dt.year == 2024].copy().reset_index(drop=True)
    df_te = df[df["Date"] >= "2025-01-01"].copy().reset_index(drop=True)
    df_t25 = df[dt.dt.year == 2025].copy().reset_index(drop=True)
    df_t26 = df[dt.dt.year == 2026].copy().reset_index(drop=True)

    probs_by_split = {
        "val_opt": predict_baseline_probs(cb, df_vo),
        "val_cal": predict_baseline_probs(cb, df_vc),
        "val_2024_all": predict_baseline_probs(cb, df_va),
        "test_all": predict_baseline_probs(cb, df_te),
        "test_2025": predict_baseline_probs(cb, df_t25),
        "test_2026": predict_baseline_probs(cb, df_t26),
    }
    y_by_split = {
        "val_opt": df_vo["Tomorrow_Risk_Tier"].to_numpy(dtype=int),
        "val_cal": df_vc["Tomorrow_Risk_Tier"].to_numpy(dtype=int),
        "val_2024_all": df_va["Tomorrow_Risk_Tier"].to_numpy(dtype=int),
        "test_all": df_te["Tomorrow_Risk_Tier"].to_numpy(dtype=int),
        "test_2025": df_t25["Tomorrow_Risk_Tier"].to_numpy(dtype=int),
        "test_2026": df_t26["Tomorrow_Risk_Tier"].to_numpy(dtype=int),
    }

    # Task 1: Baseline detailed evaluation across all base & deployed models on Validation & Baseline Test
    baseline_models_eval = {}
    for split_name in ["val_opt", "val_cal", "val_2024_all", "test_all", "test_2025", "test_2026"]:
        y_s = y_by_split[split_name]
        p_dict = probs_by_split[split_name]
        baseline_models_eval[split_name] = {
            "general_ensemble_t035": compute_detailed_metrics(y_s, p_dict["general_ensemble"], 0.35),
            "catboost_sensitive_t015": compute_detailed_metrics(y_s, p_dict["catboost_sensitive"], 0.15),
            "catboost_base_t035": compute_detailed_metrics(y_s, p_dict["catboost"], 0.35),
            "hgb_base_t035": compute_detailed_metrics(y_s, p_dict["hgb"], 0.35),
            "rf_base_t035": compute_detailed_metrics(y_s, p_dict["rf"], 0.35),
            "ordinal_base_t035": compute_detailed_metrics(y_s, p_dict["ordinal"], 0.35),
        }

    # Task 2: Fine Threshold Sweep (0.05..0.95 step 0.01) strictly on Validation splits
    grid = [round(float(x), 2) for x in np.arange(0.05, 0.96, 0.01)]
    sweep_records = []
    for split_name in ["val_opt", "val_cal", "val_2024_all", "test_all"]:
        y_s = y_by_split[split_name]
        p_gen = probs_by_split[split_name]["general_ensemble"]
        p_sen = probs_by_split[split_name]["catboost_sensitive"]
        for model_tag, p_mat in [("general_ensemble", p_gen), ("catboost_sensitive", p_sen)]:
            for t in grid:
                m = compute_detailed_metrics(y_s, p_mat, t)
                sweep_records.append({
                    "split": split_name,
                    "model": model_tag,
                    "threshold": t,
                    "high_risk_precision": m["high_risk_precision"],
                    "high_risk_recall": m["high_risk_recall"],
                    "high_risk_f1": m["high_risk_f1"],
                    "accuracy": m["accuracy"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "macro_f1": m["macro_f1"],
                    "high_risk_fpr_safe_mod": m["high_risk_fpr_safe_mod"],
                    "high_risk_fnr": m["high_risk_fnr"],
                    "safe_only_to_high_far": m["safe_only_to_high_far"],
                    "moderate_only_to_high_far": m["moderate_only_to_high_far"],
                    "tp": m["denominators"]["TP"],
                    "fp": m["denominators"]["FP_total"],
                    "fn": m["denominators"]["FN_total"],
                    "feasible_p85_r85": bool(m["high_risk_precision"] >= 85.0 and m["high_risk_recall"] >= 85.0),
                })
    df_sweep = pd.DataFrame(sweep_records)
    df_sweep.to_csv(OUT_DIR / "baseline_threshold_sweep_005_095.csv", index=False)

    # Check feasibility & max P+R tradeoff
    feas_summary = {}
    for split_name in ["val_opt", "val_cal", "val_2024_all", "test_all"]:
        for model_tag in ["general_ensemble", "catboost_sensitive"]:
            sub = df_sweep[(df_sweep["split"] == split_name) & (df_sweep["model"] == model_tag)]
            feas = sub[sub["feasible_p85_r85"]]
            best_f1 = sub.sort_values(["high_risk_f1", "macro_f1"], ascending=False).iloc[0]
            max_prec_at_r85 = sub[sub["high_risk_recall"] >= 85.0].sort_values("high_risk_precision", ascending=False)
            max_rec_at_p85 = sub[sub["high_risk_precision"] >= 85.0].sort_values("high_risk_recall", ascending=False)
            feas_summary[f"{split_name}__{model_tag}"] = {
                "feasible_count_p85_r85": int(len(feas)),
                "best_hr_f1_row": best_f1[["threshold", "high_risk_precision", "high_risk_recall", "high_risk_f1", "accuracy", "macro_f1", "high_risk_fpr_safe_mod"]].to_dict(),
                "best_precision_given_recall_ge_85": (
                    max_prec_at_r85.iloc[0][["threshold", "high_risk_precision", "high_risk_recall", "high_risk_f1", "high_risk_fpr_safe_mod"]].to_dict()
                    if not max_prec_at_r85.empty else None
                ),
                "best_recall_given_precision_ge_85": (
                    max_rec_at_p85.iloc[0][["threshold", "high_risk_precision", "high_risk_recall", "high_risk_f1", "high_risk_fpr_safe_mod"]].to_dict()
                    if not max_rec_at_p85.empty else None
                ),
            }

    # Task 1 Error Anatomy on BOTH Val-2024 and Baseline Test
    error_anatomy = {
        "val_2024_all": analyze_errors(df_va, probs_by_split["val_2024_all"]["general_ensemble"], 0.35, probs_by_split["val_2024_all"]["catboost_sensitive"], 0.15),
        "test_all_2025_2026": analyze_errors(df_te, probs_by_split["test_all"]["general_ensemble"], 0.35, probs_by_split["test_all"]["catboost_sensitive"], 0.15),
    }

    report = {
        "baseline_metrics": baseline_models_eval,
        "threshold_feasibility": feas_summary,
        "error_anatomy": error_anatomy,
    }
    (OUT_DIR / "baseline_task1_task2_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Plot 1: Baseline Precision-Recall & ROC Curves (Validation 2024 vs Test 2025-2026)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), dpi=220)
    for split_key, label_prefix, ls in [("val_2024_all", "Val-2024 (N=8,365)", "--"), ("test_all", "Test 2025-26 (N=15,429)", "-")]:
        yt = (y_by_split[split_key] == 2).astype(int)
        for m_key, m_label, col in [
            ("general_ensemble", "V3 General Ensemble", "#0284c7"),
            ("catboost_sensitive", "V3 Cost-Weighted CatBoost", "#dc2626"),
            ("ord_gt300_raw", "V3 Ordinal P(>300)", "#16a34a"),
        ]:
            sc = probs_by_split[split_key][m_key][:, 2]
            p_c, r_c, _ = precision_recall_curve(yt, sc)
            ap = average_precision_score(yt, sc)
            axes[0].plot(r_c * 100, p_c * 100, linestyle=ls, color=col, lw=2.0, label=f"{m_label} [{label_prefix[:8]}] AP={ap:.3f}")
            fpr, tpr, _ = roc_curve(yt, sc)
            auc = roc_auc_score(yt, sc)
            axes[1].plot(fpr * 100, tpr * 100, linestyle=ls, color=col, lw=2.0, label=f"{m_label} [{label_prefix[:8]}] AUC={auc:.4f}")

    # Mark 85% Precision x 85% Recall target box
    axes[0].axvspan(85, 100, ymin=0.85, ymax=1.0, color="#16a34a", alpha=0.14, label="Target Zone (>=85% P & >=85% R)")
    axes[0].axhline(85, color="#475569", ls=":", lw=1.1)
    axes[0].axvline(85, color="#475569", ls=":", lw=1.1)
    axes[0].set_title("Baseline V3 High-Risk Precision-Recall Curve (Tier 2: AQI > 300)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("High-Risk Recall (%)")
    axes[0].set_ylabel("High-Risk Precision (%)")
    axes[0].set_xlim(0, 101)
    axes[0].set_ylim(0, 101)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="lower left")

    axes[1].plot([0, 100], [0, 100], "k:", lw=1.0)
    axes[1].set_title("Baseline V3 Binary High-Risk ROC Curve", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("False Positive Rate (%)")
    axes[1].set_ylabel("True Positive Rate / Recall (%)")
    axes[1].set_xlim(-1, 25)
    axes[1].set_ylim(40, 101)
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "cls_baseline_pr_roc_curves.png")
    plt.close(fig)

    # Print key executive summary cleanly
    print("=== TASK 1 BASELINE TEST AUDIT (N=15,429, Pos=449 / 2.91%) ===")
    for mk in ["general_ensemble_t035", "catboost_sensitive_t015"]:
        mm = baseline_models_eval["test_all"][mk]
        print(f"{mk}: Acc={mm['accuracy']}% | BalAcc={mm['balanced_accuracy']}% | MF1={mm['macro_f1']}% | P={mm['high_risk_precision']}% | R={mm['high_risk_recall']}% | HR_F1={mm['high_risk_f1']}% | PR-AUC={mm['pr_auc_high_risk']} | ROC-Bin={mm['roc_auc_binary_high_risk']} | FAR(Safe+Mod)={mm['high_risk_fpr_safe_mod']}% (Safe={mm['safe_only_to_high_far']}%, Mod={mm['moderate_only_to_high_far']}%)")
        print(f"   Denominators: {mm['denominators']}")
    print("\n=== TASK 2 FEASIBILITY SUMMARY (>=85% P & >=85% R) ===")
    for k, v in feas_summary.items():
        print(k, "-> feasible:", v["feasible_count_p85_r85"], "| best_HR_F1:", v["best_hr_f1_row"], "| max_P@R>=85:", v["best_precision_given_recall_ge_85"], "| max_R@P>=85:", v["best_recall_given_precision_ge_85"])


if __name__ == "__main__":
    main()
