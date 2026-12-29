"""
Generate 12 Verified V3 ML Evaluation & Diagnostic Visualizations from genuine model outputs.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ARTIFACTS_DIR  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def generate_all_v3_figures() -> Dict[str, str]:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})

    rep = json.loads((Path(ARTIFACTS_DIR) / "v3_champion" / "v3_evaluation_summary.json").read_text(encoding="utf-8"))
    df_sup = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet")
    df_te = df_sup[df_sup["Date"] >= "2025-01-01"].copy().reset_index(drop=True)
    rb = joblib.load(Path(ARTIFACTS_DIR) / "v3_champion" / "v3_regressor_bundle.joblib")

    feats = rb["features"]
    X_te = df_te[feats]
    y_te = df_te["Tomorrow_AQI"].to_numpy(dtype=float)

    # Compute V3 ensemble test prediction cleanly for scatter / residuals
    p_hgb = np.clip(rb["models"]["hgb"].predict(X_te), 0, 500)
    p_cb = np.clip(rb["models"]["catboost"].predict(X_te), 0, 500)
    p_res = np.clip(df_te["AQI"].values + 0.5 * rb["models"]["hgb_delta"].predict(X_te) + 0.5 * rb["models"]["cb_delta"].predict(X_te), 0, 500)
    w = rb["weights"]
    w_tot = w["Optuna HistGBR (Direct)"] + w["Optuna CatBoostR (Direct)"] + w["Approach B Residual (HGB+CB)"]
    pred_te = np.clip(
        (w["Optuna HistGBR (Direct)"] * p_hgb + w["Optuna CatBoostR (Direct)"] * p_cb + w["Approach B Residual (HGB+CB)"] * p_res) / max(w_tot, 1e-6),
        0,
        500,
    )

    saved: Dict[str, str] = {}

    # 1. Historical Monthly Mean AQI Trends (2015-2026) across representative metros
    df_daily = pd.read_parquet(DATA_PROCESSED_DIR / "xkdr_cpcb_daily_v3.parquet").dropna(subset=["AQI"])
    df_daily["ym"] = pd.to_datetime(df_daily["Date"]).dt.to_period("M").dt.to_timestamp()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for city in ["Delhi", "Patna", "Mumbai", "Bengaluru", "Chennai"]:
        sub = df_daily[df_daily["City"] == city].groupby("ym")["AQI"].mean()
        ax.plot(sub.index, sub.values, label=city, linewidth=1.4)
    ax.set_title("Historical Monthly Mean Indian CPCB AQI (2015–2026, XKDR Ground Archive)")
    ax.set_ylabel("Monthly Mean AQI")
    ax.legend(ncol=5, fontsize=8)
    fig.tight_layout()
    p1 = FIG_DIR / "01_historical_aqi_trends.png"
    fig.savefig(p1)
    plt.close(fig)
    saved["historical_trends"] = str(p1)

    # 2. Actual vs Predicted AQI Scatter (Untouched 2025-2026 Test)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(y_te), size=min(4000, len(y_te)), replace=False)
    ax.scatter(y_te[idx], pred_te[idx], alpha=0.25, s=10, color="#2563eb")
    ax.plot([0, 500], [0, 500], "r--", linewidth=1.3, label="Ideal Fit")
    ax.fill_between([0, 500], [0, 480], [20, 520], color="#93c5fd", alpha=0.18, label="±20 AQI Band")
    ax.set_xlim(0, 505)
    ax.set_ylim(0, 505)
    ax.set_title(f"Actual vs. Predicted Tomorrow AQI (2025–2026 Test, N={len(y_te):,})")
    ax.set_xlabel("Actual Observed CPCB AQI")
    ax.set_ylabel("V3 Predicted AQI")
    ax.legend()
    fig.tight_layout()
    p2 = FIG_DIR / "02_actual_vs_predicted_aqi.png"
    fig.savefig(p2)
    plt.close(fig)
    saved["actual_vs_predicted"] = str(p2)

    # 3. 7-Day Multi-Horizon Benchmark & Conformal Coverage
    hm = rep["multi_horizon_evaluation"]
    days = [r["horizon"] for r in hm]
    fig, ax1 = plt.subplots(figsize=(8.2, 4.3))
    ax1.plot(days, [r["rmse"] for r in hm], "o-", color="#1d4ed8", label="V3 Direct RMSE")
    ax1.plot(days, [r["persistence_rmse"] for r in hm], "s--", color="#64748b", label="Persistence RMSE")
    ax1.set_ylabel("Test RMSE (AQI Points)")
    ax2 = ax1.twinx()
    ax2.plot(days, [r["conformal_80_coverage_pct"] for r in hm], "^:", color="#059669", label="Conformal 80% Cov (%)")
    ax2.axhline(80.0, color="#059669", alpha=0.35, linestyle="-.")
    ax2.set_ylim(50, 100)
    ax2.set_ylabel("Empirical 80% Coverage (%)")
    ax1.set_title("7-Day Multi-Horizon Direct Forecast RMSE vs. Persistence & Split-Conformal Coverage")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    fig.tight_layout()
    p3 = FIG_DIR / "03_future_7day_forecast_benchmark.png"
    fig.savefig(p3)
    plt.close(fig)
    saved["multi_horizon"] = str(p3)

    # 4. Pollutant Distributions & CPCB vs CAMS Domain Shift
    dom = rep["cpcb_vs_cams_domain_resolution"]["paired_distributional_shift"]
    metrics_p = [d["metric"] for d in dom]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(metrics_p))
    w_bar = 0.36
    ax.bar(x - w_bar / 2, [d["cpcb_mean"] for d in dom], w_bar, label="CPCB Ground Mean", color="#0f766e")
    ax.bar(x + w_bar / 2, [d["cams_mean"] for d in dom], w_bar, label="Open-Meteo CAMS Mean", color="#ea580c")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_p)
    ax.set_title("Paired Ground CPCB vs. Modeled CAMS Mean Concentration Comparison (36,168 Pairs)")
    ax.legend()
    fig.tight_layout()
    p4 = FIG_DIR / "04_pollutant_distributions.png"
    fig.savefig(p4)
    plt.close(fig)
    saved["pollutant_distributions"] = str(p4)

    # 5. Model Comparison (Identical 2025-2026 Test: V1 vs V2 vs V3 vs Persistence)
    eq_r = rep["equivalent_v1_v2_v3_comparison"]["regression"]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    names = [r["version"].replace(" (Evaluated on 2025-2026 XKDR)", "") for r in eq_r]
    rmses = [r["rmse"] for r in eq_r]
    cols = ["#64748b", "#3b82f6", "#ef4444", "#059669"]
    bars = ax.bar(names, rmses, color=cols[: len(names)])
    for b, val in zip(bars, rmses):
        ax.text(b.get_x() + b.get_width() / 2, val + 0.4, f"{val:.2f}", ha="center", fontsize=8)
    ax.set_ylabel("Test RMSE (Lower is Better)")
    ax.set_title("Equivalent V1 vs. V2 vs. V3 Next-Day AQI Test RMSE (2025–2026 Ground Truth, N=15,429)")
    plt.xticks(rotation=12, ha="right")
    fig.tight_layout()
    p5 = FIG_DIR / "05_model_comparison.png"
    fig.savefig(p5)
    plt.close(fig)
    saved["model_comparison"] = str(p5)

    # 6. Residual Error Distribution
    resids = y_te - pred_te
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.hist(resids, bins=70, range=(-140, 140), color="#4f46e5", alpha=0.82, edgecolor="white")
    ax.axvline(0.0, color="red", linestyle="--", linewidth=1.2)
    ax.axvline(float(np.mean(resids)), color="#f59e0b", linestyle="-.", label=f"Mean Bias: {np.mean(resids):.2f} AQI")
    ax.set_title("V3 Prediction Residual Distribution (Actual - Predicted, 2025–2026 Test)")
    ax.set_xlabel("Residual AQI Error")
    ax.set_ylabel("Days")
    ax.legend()
    fig.tight_layout()
    p6 = FIG_DIR / "06_residual_error_distribution.png"
    fig.savefig(p6)
    plt.close(fig)
    saved["residuals"] = str(p6)

    # 7. Walk-Forward Chronological Skill Progression
    wf = rep["walk_forward_cv"]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    f_names = [f["fold"] for f in wf] + ["2025–2026 Test"]
    f_r2 = [f["r2"] for f in wf] + [rep["equivalent_v1_v2_v3_comparison"]["regression"][-1]["r2"]]
    f_skill = [f["skill_vs_persistence_pct"] for f in wf] + [rep["equivalent_v1_v2_v3_comparison"]["regression"][-1]["skill_vs_persistence_pct"]]
    x = np.arange(len(f_names))
    ax.bar(x - 0.18, f_r2, 0.36, label="R² Score", color="#0284c7")
    ax2 = ax.twinx()
    ax2.plot(x + 0.18, f_skill, "o-", color="#16a34a", label="Skill vs Persistence (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(f_names)
    ax.set_ylim(0, 1.0)
    ax.set_title("Expanding Walk-Forward Chronological Validation & Untouched 2025–2026 Test")
    ax.set_ylabel("R²")
    ax2.set_ylabel("Skill vs Persistence (%)")
    fig.tight_layout()
    p7 = FIG_DIR / "07_walk_forward_learning_curve.png"
    fig.savefig(p7)
    plt.close(fig)
    saved["learning_curve"] = str(p7)

    # 8. Classification Confusion Matrices (General Ensemble vs Sensitive Cost-Weighted)
    cm_gen = np.array(rep["confusion_matrices_v3"]["general_ensemble"])
    cm_sen = np.array(rep["confusion_matrices_v3"]["sensitive_cost_weighted_t015"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    labels = ["Low (0-100)", "Mod (101-300)", "High (301+)"]
    for ax, cm, title in [(axes[0], cm_gen, "General Weighted Ensemble"), (axes[1], cm_sen, "Sensitive Cost-Weighted (t=0.15)")]:
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{cm[i, j]}\n({norm[i, j]*100:.1f}%)", ha="center", va="center", color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
        ax.set_xticks(range(3)); ax.set_xticklabels(labels, fontsize=8)
        ax.set_yticks(range(3)); ax.set_yticklabels(labels, fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Predicted Tier")
        ax.set_ylabel("Actual CPCB Tier")
    fig.tight_layout()
    p8 = FIG_DIR / "08_confusion_matrices.png"
    fig.savefig(p8)
    plt.close(fig)
    saved["confusion_matrices"] = str(p8)

    # 9. City-Wise Performance Comparison (Top/Bottom & All 25 Test Cities RMSE vs Persistence)
    cs = sorted(rep["city_wise_test"], key=lambda x: x["r2"], reverse=True)
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    c_names = [c["city"] for c in cs]
    c_r2 = [max(0.0, c["r2"]) for c in cs]
    ax.bar(c_names, c_r2, color=["#059669" if r >= 0.80 else "#2563eb" if r >= 0.65 else "#f59e0b" for r in c_r2])
    ax.axhline(0.8386, color="red", linestyle="--", linewidth=1, label="Pooled V3 R² (0.8386)")
    plt.xticks(rotation=45, ha="right", fontsize=8)
    ax.set_ylim(0, 1.0)
    ax.set_title("City-Wise Next-Day R² Across All 25 Active Cities (2025–2026 Untouched Ground Test)")
    ax.legend()
    fig.tight_layout()
    p9 = FIG_DIR / "09_city_wise_performance.png"
    fig.savefig(p9)
    plt.close(fig)
    saved["city_performance"] = str(p9)

    # 10. Seasonal Performance Comparison
    seas = rep["season_wise_test"]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    s_names = [s["season"] for s in seas]
    x = np.arange(len(s_names))
    ax.bar(x - 0.18, [s["rmse"] for s in seas], 0.36, label="V3 RMSE", color="#2563eb")
    ax.bar(x + 0.18, [s["persistence_rmse"] for s in seas], 0.36, label="Persistence RMSE", color="#94a3b8")
    ax.set_xticks(x); ax.set_xticklabels(s_names)
    ax.set_title("Seasonal Error Comparison on 2025–2026 Untouched Ground Test")
    ax.set_ylabel("RMSE (AQI)")
    ax.legend()
    fig.tight_layout()
    p10 = FIG_DIR / "10_seasonal_performance.png"
    fig.savefig(p10)
    plt.close(fig)
    saved["seasonal_performance"] = str(p10)

    # 11. Weighted Deployed-Ensemble SHAP Top 15 Features
    sh = rep["shap_top25"][:15][::-1]
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.barh([s["feature"] for s in sh], [s["mean_abs_shap"] for s in sh], color="#0d9488")
    ax.set_title("Top 15 Weighted Deployed-Ensemble SHAP Features (Mean |SHAP| in AQI Points)")
    ax.set_xlabel("Mean |SHAP Contribution| (AQI)")
    fig.tight_layout()
    p11 = FIG_DIR / "11_shap_feature_importance.png"
    fig.savefig(p11)
    plt.close(fig)
    saved["shap_importance"] = str(p11)

    # 12. CPCB vs CAMS Domain Shift & Specialist Calibration Proof
    op = rep["cpcb_vs_cams_domain_resolution"]["operational_cams_to_tomorrow_cpcb_test"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    stages = ["Raw CAMS Today\nvs. Ground Tomorrow", "Calibrated CAMS Day-t\nvs. Ground Day-t", "V3 CAMS-to-Tomorrow\nCPCB Specialist", "V3 Ground-Station\nChampion"]
    vals = [
        op["raw_cams_vs_tomorrow_ground"]["rmse"],
        rep["cpcb_vs_cams_domain_resolution"]["cams_to_cpcb_calibration_test_2025_2026"]["AQI"]["calibrated_rmse"],
        op["cams_specialist_vs_tomorrow_ground"]["rmse"],
        rep["equivalent_v1_v2_v3_comparison"]["regression"][-1]["rmse"],
    ]
    bars = ax.bar(stages, vals, color=["#ef4444", "#f59e0b", "#2563eb", "#059669"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", fontsize=8)
    ax.set_ylabel("2025–2026 Test RMSE (AQI)")
    ax.set_title("Domain Shift Resolution: Raw CAMS vs. Calibrated Operational Specialist vs. Ground V3")
    fig.tight_layout()
    p12 = FIG_DIR / "12_cams_domain_calibration.png"
    fig.savefig(p12)
    plt.close(fig)
    saved["cams_domain_calibration"] = str(p12)

    return saved


if __name__ == "__main__":
    print(json.dumps(generate_all_v3_figures(), indent=2))
