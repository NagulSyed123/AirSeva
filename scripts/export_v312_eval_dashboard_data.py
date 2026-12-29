"""
Export genuine evaluation curves, matrices, city/seasonal metrics, conformal band coverage,
and actual-vs-predicted points from the ALREADY-FROZEN `V3.8.1_2300_Clean` Champion and
`V3.12_Residual_Challenger` bundles.

ZERO retraining, ZERO downloading, ZERO tuning, ZERO fabricated values.
2025-2026 & Unseen-12B are strictly labeled as frozen HISTORICAL DEVELOPMENT BENCHMARKS.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import norm
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v38_experiments import _extract_signals_v38, _prepare_v38_strict22_frame  # noqa: E402
from src.v310_nocturnal_features import (  # noqa: E402
    V310_NOCTURNAL_CACHE,
    V310_U12B_NOCTURNAL_CACHE,
    enrich_with_v310_features,
)
from src.v312_cams_ads_features import CAMS_ADS_DAILY_CACHE, attach_cams_ads_features  # noqa: E402
from src.v39_strict22_features import (  # noqa: E402
    V39_24H22_CACHE,
    V39_U12B_24H22_CACHE,
    enrich_with_v39_strict22_features,
)
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

warnings.filterwarnings("ignore")

CHAMP_PATH = PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib"
CHAL_PATH = PROJECT_ROOT / "reports" / "v312_cams_ads" / "residual_exp" / "v312_res_challenger_bundle.joblib"
OUT_PATH = PROJECT_ROOT / "reports" / "v312_prospective" / "v312_dashboard_curves.json"


def _season_of(dt_s: pd.Series) -> pd.Series:
    m = pd.to_datetime(dt_s).dt.month
    return np.select(
        [m.isin([12, 1, 2]), m.isin([3, 4, 5]), m.isin([6, 7, 8, 9])],
        ["Winter", "Summer", "Monsoon"],
        default="Post-Monsoon",
    )


def _downsample_xy(x: np.ndarray, y: np.ndarray, t: np.ndarray, max_pts: int = 120) -> List[Dict[str, Any]]:
    n = len(x)
    if n <= max_pts:
        idx = np.arange(n)
    else:
        idx = np.unique(np.linspace(0, n - 1, max_pts, dtype=int))
    pts: List[Dict[str, Any]] = []
    for i in idx:
        tv = float(t[i]) if i < len(t) and np.isfinite(t[i]) else None
        pts.append({"x": round(float(x[i]), 4), "y": round(float(y[i]), 4), "t": round(tv, 4) if tv is not None else None})
    return pts


def _eval_split(
    split_name: str,
    df: pd.DataFrame,
    b38: Dict[str, Any],
    b312: Dict[str, Any],
    include_city_season: bool = False,
) -> Dict[str, Any]:
    s38 = _extract_signals_v38(b38, df)
    r38 = np.clip(np.asarray(s38["r_pred"], dtype=float), 0.0, 500.0)
    p38_g = np.clip(np.asarray(s38["p_gen"], dtype=float), 1e-6, 1.0 - 1e-6)
    p38_s = np.clip(np.asarray(s38["p_sen"], dtype=float), 1e-6, 1.0 - 1e-6)
    mc01 = np.asarray(s38["p_mc"], dtype=float)[:, :2]
    cls01 = np.argmax(np.maximum(mc01, 1e-6), axis=1)

    X_ch = df[list(b312["cols"])].apply(pd.to_numeric, errors="coerce")
    dt_hat = float(b312["w_cb"]) * b312["cb"].predict(X_ch) + float(b312["w_hg"]) * b312["hg"].predict(X_ch)
    t0_arr = pd.to_numeric(df["v38_aqi_00_22"], errors="coerce").to_numpy(float)
    r_res = np.where(np.isfinite(t0_arr), np.clip(t0_arr + dt_hat, 0.0, 500.0), r38)
    wb = float(b312["w_blend_v381"])
    r12 = np.clip(wb * r38 + (1.0 - wb) * r_res, 0.0, 500.0)

    pe = np.clip(norm.cdf((r12 - 300.0) / float(b312["sig_v"])), 1e-4, 1.0 - 1e-4)
    pc = b312["platt_lr"].predict_proba(logit(pe).reshape(-1, 1))[:, 1]
    we = float(b312["w_exc"])
    p12_g = np.clip((1.0 - we) * p38_g + we * pc, 1e-6, 1.0 - 1e-6)
    p12_s = np.maximum(p38_s, p12_g)

    yr = df["Tomorrow_AQI"].to_numpy(float)
    yc = df["Tomorrow_Risk_Tier"].astype(int).to_numpy()
    yh = (yc == 2).astype(int)

    t38_g, t38_s = float(b38["t_general"]), float(b38["t_sensitive"])
    t12_g, t12_s = float(b312["t_general"]), float(b312["t_sensitive"])

    def _cm_block(p_g: np.ndarray, p_s: np.ndarray, tg: float, ts: float) -> Dict[str, Any]:
        bg = (p_g >= tg).astype(int)
        bs = (p_s >= ts).astype(int)
        p3_g = np.where(bg == 1, 2, cls01)
        p3_s = np.where(bs == 1, 2, cls01)
        return {
            "t_gen": round(tg, 4),
            "t_sens": round(ts, 4),
            "bin_gen_tn_fp_fn_tp": confusion_matrix(yh, bg, labels=[0, 1]).tolist(),
            "bin_sens_tn_fp_fn_tp": confusion_matrix(yh, bs, labels=[0, 1]).tolist(),
            "cm3_gen": confusion_matrix(yc, p3_g, labels=[0, 1, 2]).tolist(),
            "cm3_sens": confusion_matrix(yc, p3_s, labels=[0, 1, 2]).tolist(),
        }

    # ROC & PR curves (genuine sklearn outputs, downsampled evenly for fast SVG rendering)
    fpr38, tpr38, rth38 = roc_curve(yh, p38_g)
    fpr12, tpr12, rth12 = roc_curve(yh, p12_g)
    pr_p38, pr_r38, pth38 = precision_recall_curve(yh, p38_g)
    pr_p12, pr_r12, pth12 = precision_recall_curve(yh, p12_g)
    # Pad thresholds length to match precision/recall arrays safely
    pth38_p = np.append(pth38, 1.0)
    pth12_p = np.append(pth12, 1.0)

    # Operating points at frozen Val thresholds
    def _op_pt(p_g: np.ndarray, tg: float) -> Dict[str, float]:
        bg = (p_g >= tg).astype(int)
        tn, fp, fn, tp = confusion_matrix(yh, bg, labels=[0, 1]).ravel()
        return {
            "t": round(tg, 4),
            "fpr": round(float(fp / max(1, fp + tn)), 4),
            "tpr": round(float(tp / max(1, tp + fn)), 4),
            "prec": round(float(precision_score(yh, bg, zero_division=0)), 4),
            "rec": round(float(recall_score(yh, bg, zero_division=0)), 4),
        }

    # Stratified Actual-vs-Predicted scatter sample (reproducible fixed seed, zero fabrication)
    rng = np.random.default_rng(312)
    bins = pd.cut(yr, bins=[-1, 100, 200, 300, 501], labels=[0, 1, 2, 3])
    sel_idx: List[int] = []
    for b_id, cap in [(0, 110), (1, 110), (2, 110), (3, 120)]:
        cand = np.where(bins == b_id)[0]
        if len(cand) <= cap:
            sel_idx.extend(cand.tolist())
        else:
            sel_idx.extend(rng.choice(cand, size=cap, replace=False).tolist())
    sel_idx.sort()
    scatter = [
        {
            "date": str(df.iloc[i]["Target_Date_h1"]),
            "city": str(df.iloc[i]["City"]),
            "actual": round(float(yr[i]), 1),
            "v381": round(float(r38[i]), 1),
            "v312": round(float(r12[i]), 1),
        }
        for i in sel_idx
    ]

    # Genuine daily winter episode series (2025-10-15..2026-01-15) for key cities
    series_by_city: Dict[str, List[Dict[str, Any]]] = {}
    q80_12 = float(b312["conformal_q80_hw"])
    q80_38 = float(b38["conformal_q80_width"])
    target_cities = ["Delhi", "Gurugram", "Mumbai", "Patna"] if split_name == "dev_bench_2025_2026" else sorted(df["City"].unique().tolist())[:3]
    td_col = df["Target_Date_h1"].astype(str)
    for c_nm in target_cities:
        idx_c = np.where((df["City"].to_numpy() == c_nm) & (td_col.to_numpy() >= "2025-10-15") & (td_col.to_numpy() <= "2026-01-15"))[0]
        if len(idx_c) == 0:
            continue
        series_by_city[c_nm] = [
            {
                "date": str(df.iloc[i]["Target_Date_h1"]),
                "actual": round(float(yr[i]), 1),
                "v381": round(float(r38[i]), 1),
                "v312": round(float(r12[i]), 1),
                "lo80_12": round(float(max(0.0, r12[i] - q80_12)), 1),
                "hi80_12": round(float(min(500.0, r12[i] + q80_12)), 1),
            }
            for i in idx_c
        ]

    # Split-conformal coverage by AQI band
    band_defs = [("0–100 (Low)", 0.0, 100.0), ("101–200 (Mod)", 100.01, 200.0), ("201–300 (Poor)", 200.01, 300.0), ("301–500 (High)", 300.01, 500.0)]
    q90_38, q90_12 = float(b38["conformal_q90_width"]), float(b312["conformal_q90_hw"])
    conf_bands = []
    for lbl, lo_a, hi_a in band_defs:
        m = (yr >= lo_a) & (yr <= hi_a)
        if not m.any():
            continue
        conf_bands.append({
            "band": lbl,
            "n": int(m.sum()),
            "v381_cov80": round(float(np.mean(np.abs(yr[m] - r38[m]) <= q80_38) * 100.0), 2),
            "v381_cov90": round(float(np.mean(np.abs(yr[m] - r38[m]) <= q90_38) * 100.0), 2),
            "v312_cov80": round(float(np.mean(np.abs(yr[m] - r12[m]) <= q80_12) * 100.0), 2),
            "v312_cov90": round(float(np.mean(np.abs(yr[m] - r12[m]) <= q90_12) * 100.0), 2),
        })

    # Residual histogram (pred - actual) across [-105, +105] in 15-AQI bins
    edges = np.arange(-105, 120, 15)
    h38, _ = np.histogram(np.clip(r38 - yr, -104.9, 104.9), bins=edges)
    h12, _ = np.histogram(np.clip(r12 - yr, -104.9, 104.9), bins=edges)
    resid_hist = [
        {"bin": f"{int(edges[k])} to {int(edges[k+1])}", "mid": float((edges[k] + edges[k+1]) / 2.0), "v381": int(h38[k]), "v312": int(h12[k])}
        for k in range(len(edges) - 1)
    ]

    out: Dict[str, Any] = {
        "N": int(len(df)),
        "HR_Pos": int(yh.sum()),
        "confusion_matrices": {
            "v381_champion": _cm_block(p38_g, p38_s, t38_g, t38_s),
            "v312_challenger": _cm_block(p12_g, p12_s, t12_g, t12_s),
        },
        "roc": {
            "v381_auc": round(float(roc_auc_score(yh, p38_g)), 4),
            "v312_auc": round(float(roc_auc_score(yh, p12_g)), 4),
            "v381_pts": _downsample_xy(fpr38, tpr38, rth38, 120),
            "v312_pts": _downsample_xy(fpr12, tpr12, rth12, 120),
            "v381_op": _op_pt(p38_g, t38_g),
            "v312_op": _op_pt(p12_g, t12_g),
        },
        "pr": {
            "v381_auc": round(float(average_precision_score(yh, p38_g)), 4),
            "v312_auc": round(float(average_precision_score(yh, p12_g)), 4),
            "v381_pts": _downsample_xy(pr_r38, pr_p38, pth38_p, 120),
            "v312_pts": _downsample_xy(pr_r12, pr_p12, pth12_p, 120),
            "v381_op": _op_pt(p38_g, t38_g),
            "v312_op": _op_pt(p12_g, t12_g),
        },
        "scatter_sample": scatter,
        "daily_series": series_by_city,
        "conformal_overall": {
            "v381_hw80": round(q80_38, 2), "v381_hw90": round(q90_38, 2),
            "v381_cov80": round(float(np.mean(np.abs(yr - r38) <= q80_38) * 100.0), 2),
            "v381_cov90": round(float(np.mean(np.abs(yr - r38) <= q90_38) * 100.0), 2),
            "v312_hw80": round(q80_12, 2), "v312_hw90": round(q90_12, 2),
            "v312_cov80": round(float(np.mean(np.abs(yr - r12) <= q80_12) * 100.0), 2),
            "v312_cov90": round(float(np.mean(np.abs(yr - r12) <= q90_12) * 100.0), 2),
        },
        "conformal_bands": conf_bands,
        "residual_hist": resid_hist,
    }

    if include_city_season:
        city_rows = []
        cities_arr = df["City"].to_numpy()
        for c_nm in sorted(np.unique(cities_arr)):
            m = cities_arr == c_nm
            if m.sum() == 0:
                continue
            hr_n = int(yh[m].sum())
            bg38 = (p38_g[m] >= t38_g).astype(int)
            bg12 = (p12_g[m] >= t12_g).astype(int)
            bs38 = (p38_s[m] >= t38_s).astype(int)
            bs12 = (p12_s[m] >= t12_s).astype(int)
            city_rows.append({
                "city": str(c_nm),
                "n": int(m.sum()),
                "hr_pos": hr_n,
                "r2_v381": round(float(r2_score(yr[m], r38[m])), 4),
                "r2_v312": round(float(r2_score(yr[m], r12[m])), 4),
                "rmse_v381": round(float(np.sqrt(mean_squared_error(yr[m], r38[m]))), 2),
                "rmse_v312": round(float(np.sqrt(mean_squared_error(yr[m], r12[m]))), 2),
                "mae_v381": round(float(mean_absolute_error(yr[m], r38[m])), 2),
                "mae_v312": round(float(mean_absolute_error(yr[m], r12[m])), 2),
                "prec_v381": round(float(precision_score(yh[m], bg38, zero_division=0) * 100.0), 1) if bg38.sum() else None,
                "rec_v381": round(float(recall_score(yh[m], bg38, zero_division=0) * 100.0), 1) if hr_n else None,
                "prec_v312": round(float(precision_score(yh[m], bg12, zero_division=0) * 100.0), 1) if bg12.sum() else None,
                "rec_v312": round(float(recall_score(yh[m], bg12, zero_division=0) * 100.0), 1) if hr_n else None,
                "sens_rec_v381": round(float(recall_score(yh[m], bs38, zero_division=0) * 100.0), 1) if hr_n else None,
                "sens_rec_v312": round(float(recall_score(yh[m], bs12, zero_division=0) * 100.0), 1) if hr_n else None,
            })
        out["city_wise"] = city_rows

        seas_arr = _season_of(df["Date"])
        seas_rows = []
        for s_nm in ("Winter", "Summer", "Monsoon", "Post-Monsoon"):
            m = seas_arr == s_nm
            if not m.any():
                continue
            hr_n = int(yh[m].sum())
            bg38 = (p38_g[m] >= t38_g).astype(int)
            bg12 = (p12_g[m] >= t12_g).astype(int)
            bs38 = (p38_s[m] >= t38_s).astype(int)
            bs12 = (p12_s[m] >= t12_s).astype(int)
            seas_rows.append({
                "season": s_nm,
                "n": int(m.sum()),
                "hr_pos": hr_n,
                "r2_v381": round(float(r2_score(yr[m], r38[m])), 4),
                "r2_v312": round(float(r2_score(yr[m], r12[m])), 4),
                "rmse_v381": round(float(np.sqrt(mean_squared_error(yr[m], r38[m]))), 2),
                "rmse_v312": round(float(np.sqrt(mean_squared_error(yr[m], r12[m]))), 2),
                "prec_v381": round(float(precision_score(yh[m], bg38, zero_division=0) * 100.0), 1) if bg38.sum() else None,
                "rec_v381": round(float(recall_score(yh[m], bg38, zero_division=0) * 100.0), 1) if hr_n else None,
                "prec_v312": round(float(precision_score(yh[m], bg12, zero_division=0) * 100.0), 1) if bg12.sum() else None,
                "rec_v312": round(float(recall_score(yh[m], bg12, zero_division=0) * 100.0), 1) if hr_n else None,
                "sens_rec_v381": round(float(recall_score(yh[m], bs38, zero_division=0) * 100.0), 1) if hr_n else None,
                "sens_rec_v312": round(float(recall_score(yh[m], bs12, zero_division=0) * 100.0), 1) if hr_n else None,
            })
        out["seasonal"] = seas_rows

    return out


def main() -> None:
    t0 = time.time()
    print("=== Exporting Genuine V3.8.1 vs V3.12 Dashboard Curves (Read-Only Frozen Bundles) ===", flush=True)
    b38 = joblib.load(CHAMP_PATH)
    b312 = joblib.load(CHAL_PATH)
    priors, b38_feats = b38["priors"], list(b38["feats"])
    cams_daily = pd.read_parquet(CAMS_ADS_DAILY_CACHE)

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(df_raw, pd.read_parquet(V39_24H22_CACHE)),
        pd.read_parquet(V310_NOCTURNAL_CACHE),
    )
    df_enr, _ = attach_cams_ads_features(df_enr, cams_daily, include_causal_bias=True)
    df_fe = _prepare_v38_strict22_frame(df_enr, priors, b38_feats).sort_values(["Date", "City"]).reset_index(drop=True)
    for fc in b312["cols"]:
        if fc not in df_fe.columns:
            df_fe[fc] = np.nan
    df_dev = df_fe[df_fe["Date"] >= "2025-01-01"].reset_index(drop=True)

    u_raw = pd.read_parquet(DATA_PROCESSED_DIR / "v38_unseen12b_nextday22_holdout.parquet")
    u_enr = enrich_with_v310_features(
        enrich_with_v39_strict22_features(u_raw, pd.read_parquet(V39_U12B_24H22_CACHE)),
        pd.read_parquet(V310_U12B_NOCTURNAL_CACHE),
    )
    u_enr, _ = attach_cams_ads_features(u_enr, cams_daily, include_causal_bias=True)
    df_u = _prepare_v38_strict22_frame(u_enr, priors, b38_feats).sort_values(["Date", "City"]).reset_index(drop=True)
    for fc in b312["cols"]:
        if fc not in df_u.columns:
            df_u[fc] = np.nan

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": "FROZEN_HISTORICAL_DEVELOPMENT_BENCHMARK_NOT_LIVE",
        "source_bundles": {
            "champion": "reports/v38_opt/v38_2300_bundle.joblib",
            "challenger": "reports/v312_cams_ads/residual_exp/v312_res_challenger_bundle.joblib",
        },
        "splits": {
            "dev_bench_2025_2026": _eval_split("dev_bench_2025_2026", df_dev, b38, b312, include_city_season=True),
            "dev_unseen12b_2025_2026": _eval_split("dev_unseen12b_2025_2026", df_u, b38, b312, include_city_season=False),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(f"Saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.1f} KB) in {time.time() - t0:.1f}s")
    d = payload["splits"]["dev_bench_2025_2026"]
    print("Dev 2025-2026 ROC AUC:", d["roc"]["v381_auc"], "vs", d["roc"]["v312_auc"])
    print("Dev 2025-2026 PR  AUC:", d["pr"]["v381_auc"], "vs", d["pr"]["v312_auc"])
    print("Cities:", len(d["city_wise"]), "Seasons:", len(d["seasonal"]), "Scatter:", len(d["scatter_sample"]))


if __name__ == "__main__":
    main()
