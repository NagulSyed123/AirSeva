"""
AirSeva V3.6 — Step 1: Strictly Validation-Only (2024 Val-Cal-Ext) False-Negative & PR-Curve Anatomy.
NEVER touches 2025-2026 test observations. Analyzes V3.5 12:00 IST Intraday missed High-Risk events,
regression residuals near AQI=300, city/month/regime concentration, and PR curve feasibility.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v35_hazard_and_intraday import (  # noqa: E402
    AIR_BASIN_V35,
    _add_v35_regime_features,
    predict_v35_intraday_bundle,
)
from src.v3_cls_features import add_classification_features_df  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

OUT_DIR = PROJECT_ROOT / "reports" / "v36_opt"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    b12 = joblib.load(PROJECT_ROOT / "reports" / "v35_opt" / "v35_1200_intraday_bundle.joblib")
    b34 = joblib.load(PROJECT_ROOT / "reports" / "v34_opt" / "v34_0600_bundle.joblib")

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v35_intraday12_supervised.parquet").sort_values(["Date", "City"]).reset_index(drop=True)
    dt = pd.to_datetime(df_raw["Date"])
    in_24 = dt.dt.year == 2024
    m_tr = df_raw["Date"] <= "2023-12-23"
    m_vo = in_24 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)
    m_vc = in_24 & (~m_vo) & (df_raw["Date"] <= "2024-12-30")

    df_fe = add_classification_features_df(df_raw, b34["priors"])
    city_hr_priors = df_fe.loc[m_tr].groupby("City")["Tomorrow_Risk_Tier"].apply(lambda s: float((s == 2).mean())).to_dict()
    df_fe = _add_v35_regime_features(df_fe, city_hr_priors)

    df_vo = df_fe[m_vo].reset_index(drop=True)
    df_vc = df_fe[m_vc].reset_index(drop=True)
    y_vc = df_vc["Tomorrow_AQI"].to_numpy(dtype=float)
    y_vc_cls = df_vc["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    y_vc_hr = (y_vc_cls == 2).astype(int)

    p12 = predict_v35_intraday_bundle(b12, df_vc)
    p_gen = p12["p_gen"]
    t_op = float(b12["t_general"])  # 0.48

    print(f"Val-Cal-Ext (2024): N={len(df_vc)}, HR_Pos={y_vc_hr.sum()}, Operating t={t_op:.2f}")
    print(f"PR-AUC: p_gen={average_precision_score(y_vc_hr, p_gen):.4f}, p_hr={average_precision_score(y_vc_hr, p12['p_hr']):.4f}, p_mc2={average_precision_score(y_vc_hr, p12['p_mc'][:,2]):.4f}, p_q_exc={average_precision_score(y_vc_hr, p12['p_q_exc']):.4f}, r_pred={average_precision_score(y_vc_hr, p12['r_pred']):.4f}")

    # Sweep thresholds cleanly across Val-Cal-Ext ONLY
    pr_rows = []
    for t in np.round(np.arange(0.05, 0.70, 0.02), 2):
        pred_bin = (p_gen >= t).astype(int)
        # Reconstruct 3-class prediction identically
        p01 = np.maximum(p12["p_mc"][:, :2], 1e-6)
        pred_3 = np.where(pred_bin == 1, 2, np.argmax(p01, axis=1))
        pr_rows.append({
            "t": float(t),
            "hr_prec": round(precision_score(y_vc_hr, pred_bin, zero_division=0) * 100, 2),
            "hr_rec": round(recall_score(y_vc_hr, pred_bin, zero_division=0) * 100, 2),
            "hr_f1": round(f1_score(y_vc_hr, pred_bin, zero_division=0) * 100, 2),
            "bal_acc": round(balanced_accuracy_score(y_vc_cls, pred_3) * 100, 2),
            "macro_f1": round(f1_score(y_vc_cls, pred_3, average="macro") * 100, 2),
            "fp": int(((pred_bin == 1) & (y_vc_hr == 0)).sum()),
            "fn": int(((pred_bin == 0) & (y_vc_hr == 1)).sum()),
        })
    pr_df = pd.DataFrame(pr_rows)
    print("\n--- V3.5 p_gen PR Curve on Val-Cal-Ext (2024) ---")
    print(pr_df[(pr_df["hr_rec"] >= 70.0) & (pr_df["hr_prec"] >= 65.0)].to_string(index=False))

    # Detailed False-Negative & False-Positive breakdown at operating threshold
    pred_op = (p_gen >= t_op).astype(int)
    fn_mask = (y_vc_hr == 1) & (pred_op == 0)
    tp_mask = (y_vc_hr == 1) & (pred_op == 1)
    fp_mask = (y_vc_hr == 0) & (pred_op == 1)

    ana = df_vc[["Date", "Target_Date_h1", "City", "AQI", "morn_AQI_04_05", "mid_AQI_06_11", "mid_AQI_10_11", "mid_AQI_11h", "Tomorrow_AQI"]].copy()
    ana["r_pred"] = np.round(p12["r_pred"], 1)
    ana["q15"] = np.round(p12["q15"], 1)
    ana["q85"] = np.round(p12["q85"], 1)
    ana["q_width"] = np.round(p12["q85"] - p12["q15"], 1)
    ana["p_gen"] = np.round(p_gen, 4)
    ana["p_hr"] = np.round(p12["p_hr"], 4)
    ana["p_q_exc"] = np.round(p12["p_q_exc"], 4)
    ana["jump_from_mid"] = np.round(ana["Tomorrow_AQI"] - ana["mid_AQI_10_11"].fillna(ana["AQI"]), 1)
    ana["reg_err"] = np.round(ana["r_pred"] - ana["Tomorrow_AQI"], 1)
    ana["basin"] = ana["City"].map(lambda c: AIR_BASIN_V35.get(c, 5))
    ana["month"] = pd.to_datetime(ana["Target_Date_h1"]).dt.month
    ana["status"] = np.where(tp_mask, "TP", np.where(fn_mask, "FN", np.where(fp_mask, "FP", "TN")))

    fn_df = ana[ana["status"] == "FN"].copy()
    tp_df = ana[ana["status"] == "TP"].copy()
    fp_df = ana[ana["status"] == "FP"].copy()

    print(f"\nCounts at t={t_op}: TP={len(tp_df)}, FN={len(fn_df)}, FP={len(fp_df)}")
    print("\nSummary stats TP vs FN vs FP (medians):")
    cols_s = ["AQI", "mid_AQI_10_11", "mid_AQI_11h", "Tomorrow_AQI", "r_pred", "q15", "q85", "q_width", "jump_from_mid", "reg_err", "p_gen", "p_q_exc"]
    print(ana[ana["status"].isin(["TP", "FN", "FP"])].groupby("status")[cols_s].median().round(2).to_string())

    print("\nFN & TP by City (sorted by FN desc):")
    c_tab = ana[ana["status"].isin(["TP", "FN", "FP"])].groupby(["City", "status"]).size().unstack(fill_value=0)
    for col in ("TP", "FN", "FP"):
        if col not in c_tab:
            c_tab[col] = 0
    c_tab["HR_Pos"] = c_tab["TP"] + c_tab["FN"]
    c_tab["Rec%"] = np.round(100.0 * c_tab["TP"] / np.maximum(c_tab["HR_Pos"], 1), 1)
    print(c_tab.sort_values(["FN", "HR_Pos"], ascending=False).to_string())

    print("\nFN by Target_AQI bucket:")
    bins = pd.cut(fn_df["Tomorrow_AQI"], bins=[300, 315, 330, 360, 400, 501])
    print(bins.value_counts().sort_index().to_string())

    print("\nFN vs TP by Month:")
    m_tab = ana[ana["status"].isin(["TP", "FN", "FP"])].groupby(["month", "status"]).size().unstack(fill_value=0)
    print(m_tab.to_string())

    # Check how many Val FNs even had q85 > 300 vs mid_AQI_10_11
    print(f"\nVal FN with q85 >= 300: {(fn_df['q85'] >= 300).sum()}/{len(fn_df)} ({100*(fn_df['q85'] >= 300).mean():.1f}%)")
    print(f"Val FN with r_pred >= 270: {(fn_df['r_pred'] >= 270).sum()}/{len(fn_df)} ({100*(fn_df['r_pred'] >= 270).mean():.1f}%)")
    print(f"Val FN with Tomorrow_AQI <= 325: {(fn_df['Tomorrow_AQI'] <= 325).sum()}/{len(fn_df)} ({100*(fn_df['Tomorrow_AQI'] <= 325).mean():.1f}%)")

    summary = {
        "val_n": int(len(df_vc)),
        "val_hr_pos": int(y_vc_hr.sum()),
        "tp": int(len(tp_df)),
        "fn": int(len(fn_df)),
        "fp": int(len(fp_df)),
        "pr_curve_val": pr_rows,
        "city_breakdown": c_tab.reset_index().to_dict(orient="records"),
    }
    (OUT_DIR / "v36_val_fn_anatomy.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    ana[ana["status"].isin(["FN", "FP"])].to_csv(OUT_DIR / "v36_val_fn_fp_cases.csv", index=False)


if __name__ == "__main__":
    main()
