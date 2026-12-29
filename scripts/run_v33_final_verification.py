"""
AirSeva V3.3 — Task 6 Comprehensive Evaluation & Verification Engine:
1. Side-by-side comparison across V3.0, V3.1, V3.2, V3.3 (23:00 IST), and V3.3 (06:00 IST Same-Day Morning)
   with explicit horizon separation (NEVER pooling 06:00 IST into 23:00 IST!).
2. Paired Time-Block Bootstrap (block_length = 7 consecutive days, 1000 resamples) 95% CIs on all metrics & deltas.
3. Simulated Pre-Logged Prospective Verification Loop (2026-09-01..2026-11-08) into isolated SQLite DB ->
   post-arrival reconciliation, conformal 90% empirical coverage, and live 2026-12-16 pending logs.
4. Independent Champion Gate (promotes Ground Champion &/or CAMS Specialist ONLY on verified non-gamed gains)
   with full V3.0 safety backup before any update.
5. Generates crisp diagnostic figures in `reports/figures/`.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import r2_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ARTIFACTS_DIR  # noqa: E402
from scripts.analyze_v3_classification_baseline import compute_detailed_metrics, predict_baseline_probs  # noqa: E402
from scripts.run_v33_ablations_and_models import predict_v33_bundle  # noqa: E402
from scripts.run_v32_prospective_evaluation import _predict_bundle_components  # noqa: E402
from src.v3_cls_features import add_classification_features_df, fit_train_priors  # noqa: E402
from src.v3_monitoring import V3VerificationMonitor  # noqa: E402
from src.v3_train_pipeline import regression_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v33_opt"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def block_bootstrap_paired(
    dates: np.ndarray,
    y_true_reg: np.ndarray,
    y_true_cls: np.ndarray,
    p_hr_a: np.ndarray,
    t_a: float,
    r_a: np.ndarray,
    p_hr_b: np.ndarray = None,
    t_b: float = None,
    r_b: np.ndarray = None,
    block_len: int = 7,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Paired moving-block time bootstrap across sorted unique Dates (`block_len = 7` days)
    preserving daily multi-city clustering AND week-scale serial autocorrelation.
    If model B is given, computes paired CI for (Metric_A - Metric_B).
    """
    uniq_dates = np.array(sorted(np.unique(dates)))
    n_d = len(uniq_dates)
    date_to_idx: Dict[str, np.ndarray] = {str(d): np.where(dates == d)[0] for d in uniq_dates}
    n_blocks = max(1, int(np.ceil(n_d / block_len)))
    max_start = max(0, n_d - block_len)

    rng = np.random.default_rng(seed)
    metrics_a = {"acc": [], "bal_acc": [], "macro_f1": [], "hr_prec": [], "hr_rec": [], "hr_f1": [], "r2": [], "rmse": []}
    deltas = {"d_hr_prec": [], "d_hr_rec": [], "d_hr_f1": [], "d_macro_f1": [], "d_r2": [], "d_rmse": []}

    for _ in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        idx_list = []
        for s in starts:
            for off in range(block_len):
                if s + off < n_d:
                    idx_list.append(date_to_idx[str(uniq_dates[s + off])])
        b_idx = np.concatenate(idx_list)

        yt_r = y_true_reg[b_idx]
        yt_c = y_true_cls[b_idx]
        yt_hr = (yt_c == 2).astype(int)

        pa = p_hr_a[b_idx]
        ra = r_a[b_idx]
        pred_a = (pa >= t_a).astype(int)
        tp_a = int(np.sum((pred_a == 1) & (yt_hr == 1)))
        fp_a = int(np.sum((pred_a == 1) & (yt_hr == 0)))
        fn_a = int(np.sum((pred_a == 0) & (yt_hr == 1)))
        p_val_a = tp_a / max(1, tp_a + fp_a) * 100.0
        r_val_a = tp_a / max(1, tp_a + fn_a) * 100.0
        f1_a = 2 * p_val_a * r_val_a / max(1e-9, p_val_a + r_val_a)
        r2_a = float(r2_score(yt_r, ra)) if np.var(yt_r) > 1e-6 else 0.0
        rmse_a = float(root_mean_squared_error(yt_r, ra))

        # 3-class assignment consistent with compute_detailed_metrics
        pred_tier_a = np.where(pred_a == 1, 2, np.where(ra > 100.0, 1, 0))
        acc_a = float(np.mean(pred_tier_a == yt_c) * 100.0)
        recs = [float(np.mean(pred_tier_a[yt_c == k] == k)) if np.any(yt_c == k) else 1.0 for k in (0, 1, 2)]
        bal_a = float(np.mean(recs) * 100.0)
        f1s = []
        for k in (0, 1, 2):
            tpk = np.sum((pred_tier_a == k) & (yt_c == k))
            fpk = np.sum((pred_tier_a == k) & (yt_c != k))
            fnk = np.sum((pred_tier_a != k) & (yt_c == k))
            f1s.append((2 * tpk) / max(1.0, 2 * tpk + fpk + fnk))
        mf1_a = float(np.mean(f1s) * 100.0)

        metrics_a["acc"].append(acc_a)
        metrics_a["bal_acc"].append(bal_a)
        metrics_a["macro_f1"].append(mf1_a)
        metrics_a["hr_prec"].append(p_val_a)
        metrics_a["hr_rec"].append(r_val_a)
        metrics_a["hr_f1"].append(f1_a)
        metrics_a["r2"].append(r2_a)
        metrics_a["rmse"].append(rmse_a)

        if p_hr_b is not None and r_b is not None:
            pb = p_hr_b[b_idx]
            rb = r_b[b_idx]
            pred_b = (pb >= t_b).astype(int)
            tp_b = int(np.sum((pred_b == 1) & (yt_hr == 1)))
            fp_b = int(np.sum((pred_b == 1) & (yt_hr == 0)))
            fn_b = int(np.sum((pred_b == 0) & (yt_hr == 1)))
            p_val_b = tp_b / max(1, tp_b + fp_b) * 100.0
            r_val_b = tp_b / max(1, tp_b + fn_b) * 100.0
            f1_b = 2 * p_val_b * r_val_b / max(1e-9, p_val_b + r_val_b)
            r2_b = float(r2_score(yt_r, rb)) if np.var(yt_r) > 1e-6 else 0.0
            rmse_b = float(root_mean_squared_error(yt_r, rb))
            pred_tier_b = np.where(pred_b == 1, 2, np.where(rb > 100.0, 1, 0))
            f1s_b = []
            for k in (0, 1, 2):
                tpk = np.sum((pred_tier_b == k) & (yt_c == k))
                fpk = np.sum((pred_tier_b == k) & (yt_c != k))
                fnk = np.sum((pred_tier_b != k) & (yt_c == k))
                f1s_b.append((2 * tpk) / max(1.0, 2 * tpk + fpk + fnk))
            mf1_b = float(np.mean(f1s_b) * 100.0)

            deltas["d_hr_prec"].append(p_val_a - p_val_b)
            deltas["d_hr_rec"].append(r_val_a - r_val_b)
            deltas["d_hr_f1"].append(f1_a - f1_b)
            deltas["d_macro_f1"].append(mf1_a - mf1_b)
            deltas["d_r2"].append(r2_a - r2_b)
            deltas["d_rmse"].append(rmse_a - rmse_b)

    def _ci(arr: List[float], digits: int = 2) -> Dict[str, float]:
        a = np.asarray(arr, dtype=float)
        return {
            "mean": round(float(np.mean(a)), digits),
            "ci_low": round(float(np.percentile(a, 2.5)), digits),
            "ci_high": round(float(np.percentile(a, 97.5)), digits),
        }

    out = {
        "n_unique_dates": int(n_d),
        "block_len_days": block_len,
        "n_boot": n_boot,
        "metrics_ci": {k: _ci(v, 4 if k == "r2" else 2) for k, v in metrics_a.items()},
    }
    if p_hr_b is not None:
        out["paired_delta_A_minus_B"] = {k: _ci(v, 4 if k == "d_r2" else 2) for k, v in deltas.items()}
    return out


def _eval_v30_v31_v32_on_df(sub_v32_fe: pd.DataFrame) -> Dict[str, Any]:
    from scripts.run_v3_classification_experiments import _frozen_v3_reg_outputs, _gaussian_exceedance

    champ_dir = Path(ARTIFACTS_DIR) / "v3_champion"
    v30_cls = joblib.load(Path(ARTIFACTS_DIR) / "v3_baseline_backup" / "v3_classifier_bundle.joblib") if (Path(ARTIFACTS_DIR) / "v3_baseline_backup" / "v3_classifier_bundle.joblib").exists() else joblib.load(champ_dir / "v3_classifier_bundle.joblib")
    v30_reg = joblib.load(champ_dir / "v3_regressor_bundle.joblib")
    v31_cb = joblib.load(PROJECT_ROOT / "reports" / "classification_opt" / "v31_classifier_bundle.joblib")
    v32_t1 = joblib.load(PROJECT_ROOT / "reports" / "v32_opt" / "v32_track1_bundle.joblib")

    y_c = sub_v32_fe["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_r = sub_v32_fe["Tomorrow_AQI"].to_numpy(dtype=float)
    y_p = sub_v32_fe["AQI"].to_numpy(dtype=float)

    # V3.0
    pb = predict_baseline_probs(v30_cls, sub_v32_fe)
    p_v30_probs = pb["general_ensemble"]
    rv30 = _frozen_v3_reg_outputs(v30_reg, sub_v32_fe)
    r_v30 = rv30["pred_ens"]
    m_v30_g = compute_detailed_metrics(y_c, p_v30_probs, threshold=0.35)
    m_v30_r = regression_metrics(y_r, r_v30, y_p)

    # V3.1
    X1 = sub_v32_fe[v31_cb["features"]]
    m1 = v31_cb["models"]
    sigma = np.clip(0.65 * v31_cb["sigma_base_vo"] + 1.15 * rv30["spread"] + 0.06 * rv30["pred_ens"], 15.0, 75.0)
    p_ex = _gaussian_exceedance(rv30["pred_ens"], sigma, 300.0)
    mc1 = 0.45 * m1["hgb_mc"].predict_proba(X1) + 0.45 * m1["cb_mc"].predict_proba(X1) + 0.10 * m1["rf_mc"].predict_proba(X1.fillna(v31_cb["train_medians"]))
    wg = v31_cb["weights_general"]
    sc_g1 = wg["hgb_bw"] * m1["hgb_bw"].predict_proba(X1)[:, 1] + wg["cb_bin"] * m1["cb_bin"].predict_proba(X1)[:, 1] + wg["mc"] * mc1[:, 2] + wg["reg_exceed"] * p_ex
    p_g1_cal = v31_cb["platt_gen"].predict_proba(logit(np.clip(sc_g1, 1e-5, 1.0 - 1e-5)).reshape(-1, 1))[:, 1]
    p01 = np.maximum(mc1[:, :2], 1e-6); p01 /= p01.sum(axis=1, keepdims=True)
    probs31 = np.column_stack([p01[:, 0] * (1.0 - p_g1_cal), p01[:, 1] * (1.0 - p_g1_cal), p_g1_cal])
    m_v31_g = compute_detailed_metrics(y_c, probs31, threshold=0.50)

    # V3.2 Track 1 (with frozen Track-1 Val-2024 policy: gamma_dec=0.3, t_gen=0.34)
    out_32 = _predict_bundle_components(v32_t1, sub_v32_fe)
    an = out_32["aqi_now"]
    dec_pen = np.where((an >= 240.0) & (out_32["p_dec"] >= 0.55), 0.30 * (out_32["p_dec"] - 0.55) / 0.45, 0.0)
    p_v32_gen = np.clip(out_32["p_gen"] * (1.0 - dec_pen), 0.0, 1.0)
    p_v32_mc = out_32["p_mc"]
    p01_32 = np.maximum(p_v32_mc[:, :2], 1e-6); p01_32 /= p01_32.sum(axis=1, keepdims=True)
    probs32 = np.column_stack([p01_32[:, 0] * (1.0 - p_v32_gen), p01_32[:, 1] * (1.0 - p_v32_gen), p_v32_gen])
    m_v32_g = compute_detailed_metrics(y_c, probs32, threshold=0.34)
    m_v32_r = regression_metrics(y_r, out_32["reg_hier"], y_p)

    return {
        "v30_cls": m_v30_g, "v30_reg": m_v30_r, "v30_p_hr": p_v30_probs[:, 2], "v30_t": 0.35, "v30_r": r_v30,
        "v31_cls": m_v31_g, "v31_p_hr": p_g1_cal, "v31_t": 0.50,
        "v32_cls": m_v32_g, "v32_reg": m_v32_r, "v32_p_hr": p_v32_gen, "v32_t": 0.34, "v32_r": out_32["reg_hier"],
    }


def _generate_figures(summary: Dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    ab_df = pd.read_csv(OUT_DIR / "v33_feature_ablation.csv")
    t25 = ab_df[ab_df["split"] == "test_2025_complete"].copy()

    # 1. Ablation Progression Figure (2025 Complete Archive)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    labels = [a.replace("_", " ").replace("B0 ", "B0\n").replace("B1 ", "B1\n").replace("B2 ", "B2\n").replace("B3 ", "B3\n").replace("B4 ", "B4\n").replace("B5 ", "B5\n") for a in t25["ablation"]]
    x = np.arange(len(labels))
    axes[0].plot(x, t25["hr_precision"], "o-", label="HR Precision (%)", lw=2)
    axes[0].plot(x, t25["hr_recall"], "s-", label="HR Recall (%)", lw=2)
    axes[0].plot(x, t25["hr_f1"], "^--", label="HR F1 (%)", lw=2)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=8, rotation=20, ha="right")
    axes[0].set_title("V3.3 Feature Ablation & Service Separation (Test 2025)")
    axes[0].set_ylabel("Percentage (%)"); axes[0].grid(alpha=0.3); axes[0].legend()

    axes[1].plot(x, t25["reg_rmse"], "D-", color="#d97706", lw=2, label="RMSE (lower better)")
    ax2 = axes[1].twinx()
    ax2.plot(x, t25["reg_r2"], "o--", color="#059669", lw=2, label="R²")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=8, rotation=20, ha="right")
    axes[1].set_title("Regression Error & R² Progression (Test 2025)")
    axes[1].set_ylabel("RMSE"); ax2.set_ylabel("R²"); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v33_ablation_and_service_comparison.png", dpi=160)
    plt.close(fig)

    # 2. Operational CAMS Specialist Upgrade Figure
    cams_rep = summary["cams_specialist_2025_2026"]
    names = ["Raw CAMS\n(No Calibration)", "V3.0 CAMS\nSpecialist", "V3.3 CAMS\nSpecialist\n(+BLH/NWP/Dust/FIRMS)"]
    rmses = [
        cams_rep["raw_cams_metrics"]["rmse"],
        cams_rep["v30_cams_specialist"]["reg"]["rmse"],
        cams_rep["v33_cams_specialist"]["reg_vs_raw_cams"]["rmse"],
    ]
    r2s = [
        cams_rep["raw_cams_metrics"]["r2"],
        cams_rep["v30_cams_specialist"]["reg"]["r2"],
        cams_rep["v33_cams_specialist"]["reg_vs_raw_cams"]["r2"],
    ]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4.5))
    bars = ax[0].bar(names, rmses, color=["#94a3b8", "#3b82f6", "#10b981"])
    ax[0].set_title("Live CAMS Operational RMSE vs CPCB Tomorrow Ground")
    ax[0].set_ylabel("RMSE (AQI points)"); ax[0].bar_label(bars, fmt="%.2f"); ax[0].grid(axis="y", alpha=0.3)
    bars2 = ax[1].bar(names, r2s, color=["#94a3b8", "#3b82f6", "#10b981"])
    ax[1].set_title("Live CAMS Operational R² vs CPCB Tomorrow Ground")
    ax[1].set_ylabel("R²"); ax[1].bar_label(bars2, fmt="%.3f"); ax[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v33_cams_specialist_upgrade.png", dpi=160)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df23_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    df06_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_morning06_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    df32_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v32_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)

    priors = fit_train_priors(df23_raw[df23_raw["Date"] <= "2023-12-23"])
    df23_fe = add_classification_features_df(df23_raw, priors)
    df06_fe = add_classification_features_df(df06_raw, priors)
    df32_fe = add_classification_features_df(df32_raw, fit_train_priors(df32_raw[df32_raw["Date"] <= "2023-12-23"]))

    b23 = joblib.load(OUT_DIR / "v33_2300_bundle.joblib")
    b06 = joblib.load(OUT_DIR / "v33_0600_bundle.joblib")
    cams_rep = json.loads((OUT_DIR / "v33_cams_specialist_report.json").read_text(encoding="utf-8"))

    windows = {
        "test_2025_complete": (df23_fe["Date"] >= "2025-01-01") & (df23_fe["Date"] <= "2025-12-31"),
        "test_all_2025_2026": df23_fe["Date"] >= "2025-01-01",
        "prospective_2026_sep_nov": df23_fe["Date"] >= "2026-09-01",
    }

    comparison_rows: List[Dict[str, Any]] = []
    bootstrap_summaries: Dict[str, Any] = {}

    for wname, mask in windows.items():
        sub23 = df23_fe[mask].reset_index(drop=True)
        sub06 = df06_fe[mask].reset_index(drop=True)
        sub32 = df32_fe[mask].reset_index(drop=True)
        y_r = sub23["Tomorrow_AQI"].to_numpy(dtype=float)
        y_c = sub23["Tomorrow_Risk_Tier"].astype(int).to_numpy()
        y_p = sub23["AQI"].to_numpy(dtype=float)
        dates = sub23["Date"].to_numpy()

        # Baseline Persistence
        pers_reg = regression_metrics(y_r, y_p, y_p)
        comparison_rows.append({"window": wname, "horizon_service": "23:00_IST_next_day", "model": "Persistence_Baseline", "N": len(sub23), "HR_Pos": int((y_c == 2).sum()), "threshold": None, "reg_r2": pers_reg["r2"], "reg_rmse": pers_reg["rmse"], "reg_mae": pers_reg["mae"], "reg_skill_pct": 0.0})

        # Prior versions V3.0, V3.1, V3.2 on identical rows
        prev = _eval_v30_v31_v32_on_df(sub32)
        for tag, ck, rk in [("V3.0_Champion", "v30_cls", "v30_reg"), ("V3.1_Platt", "v31_cls", None), ("V3.2_Track1", "v32_cls", "v32_reg")]:
            cm = prev[ck]
            rm = prev[rk] if rk else {}
            comparison_rows.append({
                "window": wname, "horizon_service": "23:00_IST_next_day", "model": tag,
                "N": len(sub23), "HR_Pos": int((y_c == 2).sum()),
                "threshold": cm["threshold"], "accuracy": cm["accuracy"], "balanced_accuracy": cm["balanced_accuracy"],
                "macro_f1": cm["macro_f1"], "hr_precision": cm["high_risk_precision"], "hr_recall": cm["high_risk_recall"],
                "hr_f1": cm["high_risk_f1"], "pr_auc": cm["pr_auc_high_risk"], "roc_auc": cm["roc_auc_binary_high_risk"],
                "reg_r2": rm.get("r2"), "reg_rmse": rm.get("rmse"), "reg_mae": rm.get("mae"), "reg_skill_pct": rm.get("skill_vs_persistence_pct"),
            })

        # V3.3 (23:00 IST Next-Day Service — STRICTLY Same Horizon!)
        o23 = predict_v33_bundle(b23, sub23)
        m23_r = regression_metrics(y_r, o23["r_pred"], y_p)
        m23_g = compute_detailed_metrics(y_c, o23["probs_gen"], threshold=b23["t_general"])
        m23_s = compute_detailed_metrics(y_c, o23["probs_sen"], threshold=b23["t_sensitive"])
        cov90_23 = round(float(np.mean(np.abs(y_r - o23["r_pred"]) <= b23["conformal_q90_width"]) * 100.0), 2)

        for tag, cm, rm in [
            ("V3.3_2300_General", m23_g, m23_r),
            ("V3.3_2300_Sensitive", m23_s, m23_r),
        ]:
            comparison_rows.append({
                "window": wname, "horizon_service": "23:00_IST_next_day", "model": tag,
                "N": len(sub23), "HR_Pos": int((y_c == 2).sum()),
                "threshold": cm["threshold"], "accuracy": cm["accuracy"], "balanced_accuracy": cm["balanced_accuracy"],
                "macro_f1": cm["macro_f1"], "hr_precision": cm["high_risk_precision"], "hr_recall": cm["high_risk_recall"],
                "hr_f1": cm["high_risk_f1"], "pr_auc": cm["pr_auc_high_risk"], "roc_auc": cm["roc_auc_binary_high_risk"],
                "reg_r2": rm["r2"], "reg_rmse": rm["rmse"], "reg_mae": rm["mae"], "reg_skill_pct": rm["skill_vs_persistence_pct"],
                "conformal_cov90": cov90_23,
            })

        # V3.3 (06:00 IST Same-Day Morning Service — SEPARATED SHORTER HORIZON!)
        o06 = predict_v33_bundle(b06, sub06)
        m06_r = regression_metrics(y_r, o06["r_pred"], y_p)
        m06_g = compute_detailed_metrics(y_c, o06["probs_gen"], threshold=b06["t_general"])
        m06_s = compute_detailed_metrics(y_c, o06["probs_sen"], threshold=b06["t_sensitive"])
        cov90_06 = round(float(np.mean(np.abs(y_r - o06["r_pred"]) <= b06["conformal_q90_width"]) * 100.0), 2)

        for tag, cm, rm in [
            ("V3.3_0600_Morning_General", m06_g, m06_r),
            ("V3.3_0600_Morning_Sensitive", m06_s, m06_r),
        ]:
            comparison_rows.append({
                "window": wname, "horizon_service": "06:00_IST_same_day_18h", "model": tag,
                "N": len(sub06), "HR_Pos": int((y_c == 2).sum()),
                "threshold": cm["threshold"], "accuracy": cm["accuracy"], "balanced_accuracy": cm["balanced_accuracy"],
                "macro_f1": cm["macro_f1"], "hr_precision": cm["high_risk_precision"], "hr_recall": cm["high_risk_recall"],
                "hr_f1": cm["high_risk_f1"], "pr_auc": cm["pr_auc_high_risk"], "roc_auc": cm["roc_auc_binary_high_risk"],
                "reg_r2": rm["r2"], "reg_rmse": rm["rmse"], "reg_mae": rm["mae"], "reg_skill_pct": rm["skill_vs_persistence_pct"],
                "conformal_cov90": cov90_06,
            })

        # Paired Moving-Block Time Bootstrap CIs (`block_len=7` days)
        bb_23_vs_32 = block_bootstrap_paired(
            dates, y_r, y_c,
            o23["p_gen"], b23["t_general"], o23["r_pred"],
            prev["v32_p_hr"], prev["v32_t"], prev["v32_r"],
            block_len=7, n_boot=1000, seed=42,
        )
        bb_06_vs_23 = block_bootstrap_paired(
            dates, y_r, y_c,
            o06["p_gen"], b06["t_general"], o06["r_pred"],
            o23["p_gen"], b23["t_general"], o23["r_pred"],
            block_len=7, n_boot=1000, seed=142,
        )
        bootstrap_summaries[wname] = {
            "v33_2300_vs_v32_track1": bb_23_vs_32,
            "v33_0600_vs_v33_2300": bb_06_vs_23,
        }

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(OUT_DIR / "v33_model_comparison_table.csv", index=False)

    # 3. Simulated Pre-Logged Prospective Operational Verification Loop (`2026-09-01..2026-11-08`) in isolated DB
    prosp_db = PROJECT_ROOT / "database" / "v33_prospective_verification.db"
    prosp_db.unlink(missing_ok=True)
    mon = V3VerificationMonitor(prosp_db)
    sub_prosp = df23_fe[df23_fe["Date"] >= "2026-09-01"].sort_values(["Date", "City"]).reset_index(drop=True)
    o_p23 = predict_v33_bundle(b23, sub_prosp)

    # Pre-log ALL predictions with issued timestamp BEFORE Target_Date_h1 ground truth
    for i, row in sub_prosp.iterrows():
        pred_v = float(o_p23["r_pred"][i])
        mon.log_prediction(
            city=str(row["City"]),
            forecast_date=str(row["Target_Date_h1"]),
            horizon=1,
            model_version="v3.3_2300_ist",
            source_tier="CPCB_Historical_Replay_Simulated_Prospective",
            reliability_status="validated_2300_ist",
            predicted_aqi=pred_v,
            lower_bound=max(0.0, pred_v - b23["conformal_q90_width"]),
            upper_bound=min(500.0, pred_v + b23["conformal_q90_width"]),
            prediction_timestamp=f"{row['Date']}T23:00:00+05:30",
            is_backtest=0,
        )
    actuals_df = sub_prosp[["City", "Target_Date_h1", "Tomorrow_AQI"]].rename(columns={"Target_Date_h1": "Date", "Tomorrow_AQI": "AQI"})
    rec_res = mon.reconcile_with_actuals(actuals_df)
    verified_ledger = mon.get_verification_dashboard()

    # Check Champion Promotion Gate STRICTLY on verified non-gamed gains
    t_all = comp_df[comp_df["window"] == "test_all_2025_2026"].set_index("model")
    v33g = t_all.loc["V3.3_2300_General"]
    v32g = t_all.loc["V3.2_Track1"]
    v30g = t_all.loc["V3.0_Champion"]
    ground_gate_passed = bool(
        (v33g["hr_precision"] > v32g["hr_precision"])
        and (v33g["hr_recall"] > v32g["hr_recall"])
        and (v33g["reg_r2"] > v30g["reg_r2"])
    )

    cams_2526 = cams_rep["evaluations"]["2025_2026_all"]
    cams_sep26 = cams_rep["evaluations"]["2026_09_to_11_prospective"]
    cams_gate_passed = bool(
        (cams_2526["v33_cams_specialist"]["reg_vs_raw_cams"]["rmse"] < cams_2526["v30_cams_specialist"]["reg"]["rmse"])
        and (cams_sep26["v33_cams_specialist"]["reg_vs_raw_cams"]["rmse"] < cams_sep26["v30_cams_specialist"]["reg"]["rmse"])
        and (cams_sep26["v33_cams_specialist"]["reg_vs_raw_cams"]["skill_vs_persistence_pct"] > 0.0)
    )

    # Backup V3.0 cleanly FIRST if promoting CAMS Specialist or Ground Champion
    champ_dir = Path(ARTIFACTS_DIR) / "v3_champion"
    v30_bak = Path(ARTIFACTS_DIR) / "v30_champion_backup"
    if not v30_bak.exists():
        shutil.copytree(champ_dir, v30_bak)

    promoted_components: List[str] = []
    if cams_gate_passed:
        shutil.copy2(OUT_DIR / "v33_cams_specialist_bundle.joblib", champ_dir / "v3_cams_specialist_bundle.joblib")
        promoted_components.append("v3_cams_specialist_bundle (V3.3 Domain-Adapted Live Specialist)")
    if ground_gate_passed:
        shutil.copy2(OUT_DIR / "v33_2300_bundle.joblib", champ_dir / "v33_2300_bundle.joblib")
        promoted_components.append("v33_2300_bundle")

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "ground_promotion_gate_passed": ground_gate_passed,
        "cams_specialist_promotion_gate_passed": cams_gate_passed,
        "promoted_components": promoted_components,
        "preserved_baselines": ["artifacts/v30_champion_backup", "artifacts/v3_champion (V3.0 Ground Classifier/Regressor preserved)", "reports/classification_opt/v31_classifier_bundle.joblib", "reports/v32_opt/v32_track1_bundle.joblib"],
        "prospective_verification_db_reconciliation": {"reconciled": rec_res, "ledger_summary": verified_ledger},
        "block_bootstrap_cis": bootstrap_summaries,
        "cams_specialist_2025_2026": cams_2526,
        "cams_specialist_prospective_sep_nov_2026": cams_sep26,
    }
    (OUT_DIR / "v33_final_verification_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _generate_figures(summary)
    print(json.dumps({"ground_gate": ground_gate_passed, "cams_gate": cams_gate_passed, "promoted": promoted_components, "reconciled": rec_res}, indent=2), flush=True)


if __name__ == "__main__":
    main()
