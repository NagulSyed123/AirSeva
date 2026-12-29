"""
AirSeva V3.3 — City-Wise, Seasonal, Decision-Reconciliation, and Genuine SHAP Attribution Diagnostics.
Outputs JSON/CSV diagnostic artifacts and `reports/figures/v33_shap_drivers.png`.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import r2_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v33_ablations_and_models import predict_v33_bundle  # noqa: E402
from src.v3_cls_features import add_classification_features_df, fit_train_priors, season_from_month  # noqa: E402
from src.v3_train_pipeline import apply_risk_threshold, regression_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

OUT_DIR = PROJECT_ROOT / "reports" / "v33_opt"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def _subgroup_eval(sub: pd.DataFrame, probs: np.ndarray, r_pred: np.ndarray, threshold: float, key_col: str) -> List[Dict[str, Any]]:
    from sklearn.metrics import accuracy_score, f1_score

    rows: List[Dict[str, Any]] = []
    for k, g_idx in sub.groupby(key_col).groups.items():
        idx = np.asarray(list(g_idx), dtype=int)
        yt_r = sub.loc[idx, "Tomorrow_AQI"].to_numpy(dtype=float)
        yt_c = sub.loc[idx, "Tomorrow_Risk_Tier"].astype(int).to_numpy()
        yt_p = sub.loc[idx, "AQI"].to_numpy(dtype=float)
        pr_k = probs[idx]
        rp_k = r_pred[idx]
        rm = regression_metrics(yt_r, rp_k, yt_p)
        yp_c = apply_risk_threshold(pr_k, high_threshold=threshold)
        tp = int(np.sum((yp_c == 2) & (yt_c == 2)))
        fp = int(np.sum((yp_c == 2) & (yt_c != 2)))
        fn = int(np.sum((yp_c != 2) & (yt_c == 2)))
        hr_p = round(100.0 * tp / max(1, tp + fp), 2) if (tp + fp) > 0 else (100.0 if (yt_c == 2).sum() == 0 else 0.0)
        hr_r = round(100.0 * tp / max(1, tp + fn), 2) if (tp + fn) > 0 else 100.0
        hr_f1 = round(2 * hr_p * hr_r / max(1e-9, hr_p + hr_r), 2) if (tp + fp + fn) > 0 else 100.0
        rows.append({
            key_col: str(k),
            "N": int(len(idx)),
            "HR_Pos": int((yt_c == 2).sum()),
            "accuracy": round(float(accuracy_score(yt_c, yp_c) * 100.0), 2),
            "macro_f1": round(float(f1_score(yt_c, yp_c, average="macro", zero_division=0) * 100.0), 2),
            "hr_precision": hr_p,
            "hr_recall": hr_r,
            "hr_f1": hr_f1,
            "r2": rm["r2"],
            "rmse": rm["rmse"],
            "mae": rm["mae"],
            "skill_pct": rm["skill_vs_persistence_pct"],
            "TP": tp,
            "FP": fp,
            "FN": fn,
        })
    return sorted(rows, key=lambda x: (-x["HR_Pos"], x[key_col]))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df23_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v33_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    priors = fit_train_priors(df23_raw[df23_raw["Date"] <= "2023-12-23"])
    df23_fe = add_classification_features_df(df23_raw, priors)
    df23_fe["Season"] = pd.to_datetime(df23_fe["Date"]).dt.month.map(season_from_month)

    b23 = joblib.load(OUT_DIR / "v33_2300_bundle.joblib")
    te = df23_fe[df23_fe["Date"] >= "2025-01-01"].reset_index(drop=True)
    out = predict_v33_bundle(b23, te)

    # 1. City-wise & Season-wise breakdowns
    city_rows = _subgroup_eval(te, out["probs_gen"], out["r_pred"], b23["t_general"], "City")
    season_rows = _subgroup_eval(te, out["probs_gen"], out["r_pred"], b23["t_general"], "Season")
    pd.DataFrame(city_rows).to_csv(OUT_DIR / "v33_city_wise_2025_2026.csv", index=False)
    pd.DataFrame(season_rows).to_csv(OUT_DIR / "v33_season_wise_2025_2026.csv", index=False)

    # 2. Regression-vs-Classification Outdoor Decision Engine Reconciliation Audit
    yc_hr = (te["Tomorrow_Risk_Tier"].astype(int).to_numpy() == 2)
    cls_gen_hr = out["p_gen"] >= b23["t_general"]
    reg_hr = out["r_pred"] > 300.0
    disagree = cls_gen_hr != reg_hr

    # Conservative OR reconciliation vs Classifier-led vs Regression-led
    or_hr = cls_gen_hr | reg_hr
    and_hr = cls_gen_hr & reg_hr

    def _pr_hr(pred_b: np.ndarray) -> Dict[str, Any]:
        tp = int(np.sum(pred_b & yc_hr))
        fp = int(np.sum(pred_b & (~yc_hr)))
        fn = int(np.sum((~pred_b) & yc_hr))
        p = round(tp / max(1, tp + fp) * 100.0, 2)
        r = round(tp / max(1, tp + fn) * 100.0, 2)
        f1 = round(2 * p * r / max(1e-9, p + r), 2)
        return {"TP": tp, "FP": fp, "FN": fn, "precision": p, "recall": r, "f1": f1}

    disagreement_audit = {
        "N": int(len(te)),
        "disagree_count": int(disagree.sum()),
        "disagree_pct": round(float(disagree.mean() * 100.0), 2),
        "disagree_actual_hr_rate_pct": round(float(yc_hr[disagree].mean() * 100.0), 2) if disagree.any() else 0.0,
        "strategies": {
            "classifier_general_only": _pr_hr(cls_gen_hr),
            "regression_gt300_only": _pr_hr(reg_hr),
            "conservative_union_OR": _pr_hr(or_hr),
            "strict_consensus_AND": _pr_hr(and_hr),
        },
    }

    # 3. Genuine TreeSHAP global feature attribution on deployed V3.3 models (2025-2026 stratified sample)
    feats = b23["feats"]
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(te), size=min(1200, len(te)), replace=False)
    X_shap = te.iloc[sample_idx][feats]

    expl_reg = shap.TreeExplainer(b23["reg_cb"])
    sv_reg = np.abs(expl_reg.shap_values(X_shap)).mean(axis=0)
    top_reg_df = (
        pd.DataFrame({"feature": feats, "mean_abs_shap_reg": sv_reg})
        .sort_values("mean_abs_shap_reg", ascending=False)
        .reset_index(drop=True)
    )

    expl_cls = shap.TreeExplainer(b23["m_cb_hr"])
    sv_cls = expl_cls.shap_values(X_shap)
    if isinstance(sv_cls, list):
        sv_cls_arr = np.abs(sv_cls[-1]).mean(axis=0)
    else:
        sv_cls_arr = np.abs(sv_cls).mean(axis=0)
    top_cls_df = (
        pd.DataFrame({"feature": feats, "mean_abs_shap_cls_hr": sv_cls_arr})
        .sort_values("mean_abs_shap_cls_hr", ascending=False)
        .reset_index(drop=True)
    )

    # Also evaluate genuine TreeSHAP on V3.3 CAMS Specialist if promoted/available
    cams_shap_top: List[Dict[str, Any]] = []
    cams_b_path = OUT_DIR / "v33_cams_specialist_bundle.joblib"
    if cams_b_path.exists():
        cb_bun = joblib.load(cams_b_path)
        from src.v33_cams_specialist import _compute_cams_frame
        df_c_raw, _ = _compute_cams_frame(df23_raw)
        df_c_te = df_c_raw[df_c_raw["Date"] >= "2025-01-01"].reset_index(drop=True)
        c_idx = rng.choice(len(df_c_te), size=min(1000, len(df_c_te)), replace=False)
        Xc = df_c_te.iloc[c_idx][cb_bun["features"]]
        sv_c = np.abs(shap.TreeExplainer(cb_bun["reg_cb"]).shap_values(Xc)).mean(axis=0)
        cams_shap_top = (
            pd.DataFrame({"feature": cb_bun["features"], "mean_abs_shap": sv_c})
            .sort_values("mean_abs_shap", ascending=False)
            .head(20)
            .to_dict(orient="records")
        )

    # Plot top 15 SHAP drivers (V3.3 Reg + V3.3 High-Risk Cls)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    t15_r = top_reg_df.head(15).iloc[::-1]
    axes[0].barh(t15_r["feature"], t15_r["mean_abs_shap_reg"], color="#0284c7")
    axes[0].set_title("V3.3 Deployed CatBoost Regressor — Top 15 SHAP Drivers")
    axes[0].set_xlabel("Mean |SHAP| (AQI Points)")

    t15_c = top_cls_df.head(15).iloc[::-1]
    axes[1].barh(t15_c["feature"], t15_c["mean_abs_shap_cls_hr"], color="#dc2626")
    axes[1].set_title("V3.3 Deployed High-Risk Classifier — Top 15 SHAP Drivers")
    axes[1].set_xlabel("Mean |SHAP| (Log-Odds)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "v33_shap_drivers.png", dpi=160)
    plt.close(fig)

    # Highlight specifically how high the new V3.3 features rank in SHAP!
    new_v33_prefixes = ("blh_", "ventilation_eve", "pm25_x_inv_blh", "aqi_x_inv", "fc_t1_", "cams_dust", "cams_aod", "fire_")
    top_new_reg = top_reg_df[top_reg_df["feature"].str.startswith(new_v33_prefixes)].head(15).to_dict(orient="records")
    top_new_cls = top_cls_df[top_cls_df["feature"].str.startswith(new_v33_prefixes)].head(15).to_dict(orient="records")

    diag_out = {
        "disagreement_reconciliation_audit": disagreement_audit,
        "season_wise_2025_2026": season_rows,
        "top_15_shap_reg": top_reg_df.head(15).to_dict(orient="records"),
        "top_15_shap_cls": top_cls_df.head(15).to_dict(orient="records"),
        "top_15_new_v33_shap_reg": top_new_reg,
        "top_15_new_v33_shap_cls": top_new_cls,
        "top_20_cams_specialist_shap": cams_shap_top,
    }
    (OUT_DIR / "v33_diagnostics_summary.json").write_text(json.dumps(diag_out, indent=2), encoding="utf-8")
    print(json.dumps({"disagree_pct": disagreement_audit["disagree_pct"], "top5_reg": top_reg_df.head(5)["feature"].tolist(), "top5_new_reg": [x["feature"] for x in top_new_reg[:5]]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
