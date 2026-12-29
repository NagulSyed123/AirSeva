"""
Finalize V3 Challenger artifacts (adding Cost-Weighted Sensitive CatBoost & CAMS-to-Tomorrow-CPCB
Operational Specialist), execute Champion-vs-Challenger verification gate, back up V2 safely for
instant rollback, and register V3 as active Champion.
"""

from __future__ import annotations

import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import ARTIFACTS_DIR  # noqa: E402
from src.v3_train_pipeline import classification_metrics, regression_metrics  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

V3_CHAL_DIR = Path(ARTIFACTS_DIR) / "v3_challenger"
V3_CHAMP_DIR = Path(ARTIFACTS_DIR) / "v3_champion"
V2_BACKUP_DIR = Path(ARTIFACTS_DIR) / "v2_champion_backup"


def finalize_and_promote_v3() -> Dict[str, Any]:
    V3_CHAL_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = V3_CHAL_DIR / "v3_evaluation_summary.json"
    rep = json.loads(summary_path.read_text(encoding="utf-8"))

    sup_pq = DATA_PROCESSED_DIR / "airseva_v3_supervised.parquet"
    df = pd.read_parquet(sup_pq).sort_values(["Date", "City"]).reset_index(drop=True)
    dt_col = pd.to_datetime(df["Date"])
    in_2024 = dt_col.dt.year == 2024
    df_train = df[df["Date"] <= "2023-12-23"].copy().reset_index(drop=True)
    df_vo = df[in_2024 & dt_col.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt_col.dt.day <= 23)].copy().reset_index(drop=True)
    df_te = df[df["Date"] >= "2025-01-01"].copy().reset_index(drop=True)

    # 1. Fit & attach Cost-Weighted CatBoost Sensitive Classifier (class_weights=[1.0, 1.3, 6.0], t=0.15)
    clf_bundle = joblib.load(V3_CHAL_DIR / "v3_classifier_bundle.joblib")
    feats = clf_bundle["features"]
    cb_sens = CatBoostClassifier(
        iterations=700,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=5.0,
        class_weights=[1.0, 1.3, 6.0],
        random_seed=42,
        verbose=0,
        thread_count=4,
    )
    cb_sens.fit(
        df_train[feats],
        df_train["Tomorrow_Risk_Tier"].astype(int),
        eval_set=(df_vo[feats], df_vo["Tomorrow_Risk_Tier"].astype(int)),
        early_stopping_rounds=50,
    )
    # Threshold t=0.15 validated strictly on Val-Opt (HR_R=98.05%)
    p_te_sens = cb_sens.predict_proba(df_te[feats])
    m_sens = classification_metrics(df_te["Tomorrow_Risk_Tier"].astype(int).values, p_te_sens, high_threshold=0.15)

    clf_bundle["models"]["catboost_sensitive"] = cb_sens
    clf_bundle["t_sensitive_cost"] = 0.15
    joblib.dump(clf_bundle, V3_CHAL_DIR / "v3_classifier_bundle.joblib")

    # Add Cost-Weighted Sensitive result cleanly into summary & equivalent table
    sens_row_cls = {"model": "V3 Cost-Weighted CatBoost — Sensitive (t=0.15)", **{k: v for k, v in m_sens.items() if k != "confusion_matrix"}}
    rep["classification_comparison"] = [c for c in rep["classification_comparison"] if "Cost-Weighted" not in c["model"]] + [sens_row_cls]
    rep["equivalent_v1_v2_v3_comparison"]["classification"] = [
        c for c in rep["equivalent_v1_v2_v3_comparison"]["classification"] if "Cost-Weighted" not in c.get("version", "")
    ] + [{"version": "V3 Cost-Weighted Sensitive (t=0.15)", **{k: v for k, v in m_sens.items() if k != "confusion_matrix"}}]
    rep["confusion_matrices_v3"] = {
        "sensitive_cost_weighted_t015": m_sens["confusion_matrix"],
    }

    # Add General Weighted Ensemble confusion matrix cleanly
    w = clf_bundle["weights"]
    X_te_raw = df_te[feats]
    X_te_imp = X_te_raw.fillna(clf_bundle["train_medians"])
    p100 = clf_bundle["models"]["ord_gt100"].predict_proba(X_te_raw)[:, 1]
    p300 = np.minimum(p100, clf_bundle["models"]["ord_gt300"].predict_proba(X_te_raw)[:, 1])
    ord_p = np.column_stack([np.clip(1.0 - p100, 0, 1), np.clip(p100 - p300, 0, 1), np.clip(p300, 0, 1)])
    ord_p /= np.maximum(ord_p.sum(axis=1, keepdims=True), 1e-8)
    probs_ens_te = (
        w["rf"] * clf_bundle["models"]["rf"].predict_proba(X_te_imp)
        + w["hgb"] * clf_bundle["models"]["hgb"].predict_proba(X_te_raw)
        + w["catboost"] * clf_bundle["models"]["catboost"].predict_proba(X_te_raw)
        + w["ordinal"] * ord_p
    )
    m_gen = classification_metrics(df_te["Tomorrow_Risk_Tier"].astype(int).values, probs_ens_te, high_threshold=clf_bundle["t_general"])
    rep["confusion_matrices_v3"]["general_ensemble"] = m_gen["confusion_matrix"]

    # 2. Train & save CAMS-to-Tomorrow-CPCB Operational Specialist (zero ground lag fallback)
    cams = pd.read_parquet(DATA_PROCESSED_DIR / "open_meteo_cams_2022_2026.parquet")
    cams["Date_dt"] = pd.to_datetime(cams["Date"])
    cams_feats_list = []
    for city, g in cams.groupby("City", sort=True):
        g = g.drop_duplicates("Date_dt").set_index("Date_dt").sort_index().reindex(pd.date_range(g["Date_dt"].min(), g["Date_dt"].max(), freq="D"))
        g["City"] = city
        g["Date"] = g.index.strftime("%Y-%m-%d")
        caqi = pd.to_numeric(g["cams_AQI"], errors="coerce")
        for lag in [1, 2, 3, 7]:
            g[f"cams_AQI_lag{lag}"] = caqi.shift(lag)
        g["cams_AQI_roll3"] = caqi.rolling(3, min_periods=1).mean()
        g["cams_AQI_roll7"] = caqi.rolling(7, min_periods=2).mean()
        g["cams_AQI_roll14"] = caqi.rolling(14, min_periods=3).mean()
        g["cams_AQI_ema3"] = caqi.ewm(span=3, adjust=False, ignore_na=True).mean()
        g["cams_AQI_diff1"] = caqi - g["cams_AQI_lag1"]
        g["cams_PM25_roll3"] = pd.to_numeric(g["cams_PM2.5"], errors="coerce").rolling(3, min_periods=1).mean()
        cams_feats_list.append(g.reset_index(drop=True))
    df_cams_fe = pd.concat(cams_feats_list, ignore_index=True)

    wx_cols = [
        c for c in [
            "temperature_2m_mean", "relative_humidity_2m_mean", "wind_speed_10m_mean",
            "wind_u", "wind_v", "rain_sum", "rain_3d_sum", "surface_pressure_mean",
            "elevation_m", "latitude", "longitude", "doy_sin", "doy_cos",
            "month_sin", "month_cos", "city_id",
        ]
        if c in df.columns
    ]
    m_cams = (
        df_cams_fe.merge(df[["City", "Date", "Tomorrow_AQI", "Tomorrow_Risk_Tier", "AQI"] + wx_cols], on=["City", "Date"], how="inner")
        .dropna(subset=["cams_AQI", "Tomorrow_AQI"])
        .sort_values(["Date", "City"])
        .reset_index(drop=True)
    )
    cams_model_cols = [c for c in m_cams.columns if (c.startswith("cams_") or c.endswith("_cams") or c in wx_cols) and pd.api.types.is_numeric_dtype(m_cams[c])]
    tr_m = m_cams[m_cams["Date"] <= "2024-12-23"]
    te_m = m_cams[m_cams["Date"] >= "2025-01-01"]

    mod_cams_reg = HistGradientBoostingRegressor(max_iter=450, learning_rate=0.04, max_leaf_nodes=63, min_samples_leaf=25, l2_regularization=3.0, random_state=42).fit(tr_m[cams_model_cols], tr_m["Tomorrow_AQI"])
    mod_cams_cls = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.04, max_leaf_nodes=45, min_samples_leaf=25, l2_regularization=3.0, random_state=42).fit(tr_m[cams_model_cols], tr_m["Tomorrow_Risk_Tier"].astype(int))
    p_cams_tom = np.clip(mod_cams_reg.predict(te_m[cams_model_cols]), 0.0, 500.0)
    pr_cams_cls = mod_cams_cls.predict_proba(te_m[cams_model_cols])

    cams_reg_eval = regression_metrics(te_m["Tomorrow_AQI"].values, p_cams_tom, te_m["cams_AQI"].values)
    raw_cams_eval = regression_metrics(te_m["Tomorrow_AQI"].values, te_m["cams_AQI"].values, te_m["AQI"].values)
    cams_cls_gen = classification_metrics(te_m["Tomorrow_Risk_Tier"].astype(int).values, pr_cams_cls, high_threshold=0.35)
    cams_cls_sen = classification_metrics(te_m["Tomorrow_Risk_Tier"].astype(int).values, pr_cams_cls, high_threshold=0.10)

    joblib.dump(
        {
            "reg_model": mod_cams_reg,
            "cls_model": mod_cams_cls,
            "features": cams_model_cols,
            "city_to_id": dict(zip(df["City"], df["city_id"])),
            "elevations": df.groupby("City")["elevation_m"].first().to_dict(),
        },
        V3_CHAL_DIR / "v3_cams_specialist_bundle.joblib",
    )

    domain_rep = json.loads((DATA_PROCESSED_DIR / "v3_cpcb_cams_domain_report.json").read_text(encoding="utf-8"))
    domain_rep["operational_cams_to_tomorrow_cpcb_test"] = {
        "train_samples_2022_2024": int(len(tr_m)),
        "test_samples_2025_2026": int(len(te_m)),
        "raw_cams_vs_tomorrow_ground": raw_cams_eval,
        "cams_specialist_vs_tomorrow_ground": cams_reg_eval,
        "cams_specialist_cls_general": {k: v for k, v in cams_cls_gen.items() if k != "confusion_matrix"},
        "cams_specialist_cls_sensitive": {k: v for k, v in cams_cls_sen.items() if k != "confusion_matrix"},
    }
    rep["cpcb_vs_cams_domain_resolution"] = domain_rep
    summary_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    # 3. Champion vs Challenger Gate (on exact same untouched 2025-2026 CPCB Test)
    eq_reg = {r["version"]: r for r in rep["equivalent_v1_v2_v3_comparison"]["regression"]}
    eq_cls = {c["version"]: c for c in rep["equivalent_v1_v2_v3_comparison"]["classification"]}
    v2_r = next(v for k, v in eq_reg.items() if k.startswith("V2"))
    v3_r = next(v for k, v in eq_reg.items() if k.startswith("V3"))
    v2_cg = next(v for k, v in eq_cls.items() if k.startswith("V2") and "General" in k)
    v3_cg = next(v for k, v in eq_cls.items() if k.startswith("V3") and "General" in k)

    gate_passed = (
        v3_r["r2"] > v2_r["r2"]
        and v3_r["rmse"] < v2_r["rmse"]
        and v3_cg["accuracy"] > v2_cg["accuracy"]
        and v3_cg["macro_f1"] > v2_cg["macro_f1"]
        and m_sens["high_risk_recall"] > 85.0
    )

    # Backup V2 Champion cleanly before registering V3 as active Champion
    if not V2_BACKUP_DIR.exists():
        V2_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        for sub in ["classification", "regression", "pollutants", "evaluation", "metadata"]:
            src_sub = Path(ARTIFACTS_DIR) / sub
            if src_sub.exists():
                shutil.copytree(src_sub, V2_BACKUP_DIR / sub, dirs_exist_ok=True)

    if gate_passed:
        if V3_CHAMP_DIR.exists():
            shutil.rmtree(V3_CHAMP_DIR)
        shutil.copytree(V3_CHAL_DIR, V3_CHAMP_DIR)
        # Preserve/rebuild city replay snapshots into V3_CHAMP_DIR cleanly
        reg_bundle_saved = joblib.load(V3_CHAMP_DIR / "v3_regressor_bundle.joblib")
        snap_feats = reg_bundle_saved["features"]
        snapshots_out = {}
        for c_name, cg in df.groupby("City", sort=True):
            cg = cg.sort_values("Date").reset_index(drop=True)
            lat_idx = int(len(cg) - 1)
            smog_idx = int(cg["AQI"].idxmax()) if cg["AQI"].notna().any() else lat_idx
            c_snaps = {}
            for tag_name, s_idx in [("latest", lat_idx), ("smog", smog_idx)]:
                s_row = cg.iloc[s_idx]
                f_map = {
                    col: (None if pd.isna(s_row[col]) else round(float(s_row[col]), 4))
                    for col in snap_feats
                    if col in cg.columns
                }
                win_df = cg.iloc[max(0, s_idx - 13) : s_idx + 1]
                hist_list = []
                for _, wr in win_df.iterrows():
                    hist_list.append(
                        {
                            "date": str(wr["Date"])[:10],
                            "AQI": round(float(wr["AQI"]), 1) if pd.notna(wr.get("AQI")) else None,
                            "PM2.5": round(float(wr["PM2.5"]), 1) if pd.notna(wr.get("PM2.5")) else None,
                            "PM10": round(float(wr["PM10"]), 1) if pd.notna(wr.get("PM10")) else None,
                            "NO2": round(float(wr["NO2"]), 1) if pd.notna(wr.get("NO2")) else None,
                            "SO2": round(float(wr["SO2"]), 1) if pd.notna(wr.get("SO2")) else None,
                            "CO": round(float(wr["CO"]), 2) if pd.notna(wr.get("CO")) else None,
                            "O3": round(float(wr["O3"]), 1) if pd.notna(wr.get("O3")) else None,
                        }
                    )
                c_snaps[tag_name] = {
                    "date": str(s_row["Date"])[:10],
                    "features": f_map,
                    "history": hist_list,
                }
            snapshots_out[c_name] = c_snaps
        (V3_CHAMP_DIR / "v3_city_history_snapshots.json").write_text(
            json.dumps(snapshots_out, indent=2), encoding="utf-8"
        )

    registry = {
        "active_champion": "v3" if gate_passed else "v2",
        "promoted_at_utc": datetime.now(timezone.utc).isoformat(),
        "rollback_backup_dir": str(V2_BACKUP_DIR),
        "v3_champion_dir": str(V3_CHAMP_DIR),
        "champion_vs_challenger_gate": {
            "passed": gate_passed,
            "identical_test_n": rep["equivalent_v1_v2_v3_comparison"]["test_samples"],
            "v2_r2": v2_r["r2"],
            "v3_r2": v3_r["r2"],
            "v2_rmse": v2_r["rmse"],
            "v3_rmse": v3_r["rmse"],
            "v2_general_acc": v2_cg["accuracy"],
            "v3_general_acc": v3_cg["accuracy"],
            "v2_general_macro_f1": v2_cg["macro_f1"],
            "v3_general_macro_f1": v3_cg["macro_f1"],
            "v3_sensitive_hr_recall": m_sens["high_risk_recall"],
            "v3_cams_specialist_rmse": cams_reg_eval["rmse"],
        },
    }
    (Path(ARTIFACTS_DIR) / "champion_registry.json").write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return registry


if __name__ == "__main__":
    print(json.dumps(finalize_and_promote_v3(), indent=2))
