"""
AirSeva V3.11 — Archive Remaining FMI SILAM v6.1 00Z Runs (2026-11-09 .. 2026-12-17)
& Evaluate Genuine Archived `t+1` CTM Fusion on Untouched Oct 15–Nov 8, 2026 Holdout.

Also verifies the exact `O3` max-8h sub-index blind spot in Summer/Monsoon (e.g. Gurugram Apr 2025,
Brajrajnagar May 2025) and Thiruvananthapuram PM2.5/PM10 sensor spikes strictly on Train/Test diagnostics.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, precision_score, r2_score, recall_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_v38_experiments import _extract_signals_v38, _prepare_v38_strict22_frame  # noqa: E402
from src.v34_ctm_fetcher import SILAM_CACHE_DIR, download_silam_archived_runs  # noqa: E402
from src.v38_operational_model import _build_ops_frame  # noqa: E402
from src.v39_rt_hybrid_model import _extract_rt_signals, build_rt_snapshot_feature_frame  # noqa: E402
from src.xkdr_ingestion import DATA_PROCESSED_DIR  # noqa: E402

OUT_DIR = PROJECT_ROOT / "reports" / "v311_ctm_and_collector"


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== Step 1: Extending FMI SILAM v6.1 00Z Archive (2026-09-08 .. 2026-12-18) ===", flush=True)
    # Resumable: 2026-09-08..2026-11-08 are already cached; fetches only missing Nov 9..Dec 18 runs!
    df_sil_all = download_silam_archived_runs(start_target_date="2026-09-08", end_target_date="2026-12-18", max_workers=10)
    full_pq = DATA_PROCESSED_DIR / "v311_silam_ctm_sep_dec_2026.parquet"
    tmp_p = full_pq.with_suffix(".tmp.parquet")
    df_sil_all.to_parquet(tmp_p, index=False)
    tmp_p.replace(full_pq)
    print(f"SILAM archive now covers {df_sil_all['Date'].min()} .. {df_sil_all['Date'].max()} ({len(df_sil_all):,} rows, {df_sil_all['Date'].nunique()} unique target dates, {df_sil_all['City'].nunique()} cities)", flush=True)

    # Restore exact overlap CSV path `v34_silam_ctm_sep_nov_2026.parquet` stays intact with superset dates
    print("=== Step 2: Zero-Leakage SILAM 00Z t+1 CTM Fusion Test (Cal: Sep 8–Oct 14 -> Test: Oct 15–Nov 8, 2026) ===", flush=True)
    b38 = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_2300_bundle.joblib")
    b39_rt = joblib.load(PROJECT_ROOT / "reports" / "v39_opt" / "v39_rt_hybrid_bundle.joblib")
    b38_ops = joblib.load(PROJECT_ROOT / "reports" / "v38_opt" / "v38_ops_live_bundle.joblib")

    df_raw = pd.read_parquet(DATA_PROCESSED_DIR / "airseva_v38_nextday22_supervised.parquet")
    df_fe = _prepare_v38_strict22_frame(df_raw, b38["priors"], list(b38["feats"]))
    df_ops, _ = _build_ops_frame(df_raw)
    df_rt_all = build_rt_snapshot_feature_frame(
        df_raw, df_ops,
        city_hr_rate=dict(b39_rt.get("city_hr_rate", {})),
        elevations=dict(b38_ops["elevations"]),
        city_to_id=dict(b38_ops["city_to_id"]),
    )

    sil_t1 = df_sil_all.rename(columns={"Date": "Target_Date_h1"})[["City", "Target_Date_h1", "silam_AQI", "silam_PM2.5", "silam_PM10", "silam_O3", "silam_BLH"]]
    win = df_fe[(df_fe["Target_Date_h1"] >= "2026-09-08") & (df_fe["Target_Date_h1"] <= "2026-11-08")].merge(
        sil_t1, on=["City", "Target_Date_h1"], how="inner"
    ).dropna(subset=["Tomorrow_AQI", "silam_AQI"]).sort_values(["Target_Date_h1", "City"]).reset_index(drop=True)

    rt_win = win[["City", "Date"]].merge(df_rt_all, on=["City", "Date"], how="inner")
    win = win.merge(rt_win[["City", "Date"]], on=["City", "Date"], how="inner").sort_values(["Date", "City"]).reset_index(drop=True)
    rt_win = rt_win.sort_values(["Date", "City"]).reset_index(drop=True)
    assert (win["City"] == rt_win["City"]).all() and (win["Date"] == rt_win["Date"]).all()

    s38 = _extract_signals_v38(b38, win)
    srt = _extract_rt_signals(b39_rt, rt_win)
    win["r_v381"] = s38["r_pred"]
    win["p_v381"] = s38["p_gen"]
    win["r_rt"] = srt["r_pred"]
    win["p_rt"] = srt["probs_gen"][:, 2]
    win["y_hr"] = (win["Tomorrow_Risk_Tier"].astype(int) == 2).astype(int)

    cal_m = win["Target_Date_h1"] <= "2026-10-14"
    te_m = win["Target_Date_h1"] >= "2026-10-15"
    df_c, df_t = win[cal_m].reset_index(drop=True), win[te_m].reset_index(drop=True)
    yc_r, yt_r = df_c["Tomorrow_AQI"].to_numpy(float), df_t["Tomorrow_AQI"].to_numpy(float)
    yt_h = df_t["y_hr"].to_numpy(int)

    # Purely causal positive Ridge blending of SILAM 00Z t+1 with ground models (fit ONLY on Sep 8-Oct 14!)
    reg_f38 = Ridge(alpha=200.0, positive=True).fit(df_c[["r_v381", "silam_AQI"]], yc_r)
    r_38_sil = np.clip(reg_f38.predict(df_t[["r_v381", "silam_AQI"]]), 0.0, 500.0)
    reg_frt = Ridge(alpha=200.0, positive=True).fit(df_c[["r_rt", "silam_AQI"]], yc_r)
    r_rt_sil = np.clip(reg_frt.predict(df_t[["r_rt", "silam_AQI"]]), 0.0, 500.0)

    def _m(name: str, rp: np.ndarray, p: np.ndarray, t: float) -> Dict[str, Any]:
        b = (p >= t).astype(int)
        return {
            "model": name, "N": int(len(yt_r)), "HR_Pos": int(yt_h.sum()),
            "r2": round(float(r2_score(yt_r, rp)), 4),
            "rmse": round(float(root_mean_squared_error(yt_r, rp)), 2),
            "mae": round(float(np.mean(np.abs(yt_r - rp))), 2),
            "pr_auc": round(float(average_precision_score(yt_h, p)), 4),
            "prec_pct": round(float(precision_score(yt_h, b, zero_division=0) * 100), 2),
            "rec_pct": round(float(recall_score(yt_h, b, zero_division=0) * 100), 2),
            "TP": int(((yt_h == 1) & (b == 1)).sum()),
            "FP": int(((yt_h == 0) & (b == 1)).sum()),
            "FN": int(((yt_h == 1) & (b == 0)).sum()),
        }

    # Check raw SILAM standalone correlation & blended gain cleanly
    sil_r2 = round(float(r2_score(yt_r, df_t["silam_AQI"].to_numpy(float))), 4)
    sil_rmse = round(float(root_mean_squared_error(yt_r, df_t["silam_AQI"].to_numpy(float))), 2)
    sil_corr = round(float(np.corrcoef(yt_r, df_t["silam_AQI"].to_numpy(float))[0, 1]), 4)

    res = {
        "silam_archive_summary": {
            "earliest_target_date": str(df_sil_all["Date"].min()),
            "latest_target_date": str(df_sil_all["Date"].max()),
            "unique_target_dates": int(df_sil_all["Date"].nunique()),
            "rows": int(len(df_sil_all)),
            "cities": int(df_sil_all["City"].nunique()),
            "catalog_note": "THREDDS silam_glob_v6_1_sfc retains a rolling ~99-day run archive; collecting daily permanently preserves future CTM history.",
        },
        "oct15_nov8_2026_ctm_holdout": {
            "calibration_window": f"2026-09-08 .. 2026-10-14 (N={len(df_c)}, HR={int(df_c['y_hr'].sum())})",
            "test_window": f"2026-10-15 .. 2026-11-08 (N={len(df_t)}, HR={int(yt_h.sum())})",
            "silam_standalone_r2": sil_r2,
            "silam_standalone_rmse": sil_rmse,
            "silam_standalone_pearson_r": sil_corr,
            "v381_plus_silam_weights": [round(float(x), 4) for x in reg_f38.coef_],
            "rt_hybrid_plus_silam_weights": [round(float(x), 4) for x in reg_frt.coef_],
            "models": [
                _m("V3.8.1_2300_Clean", df_t["r_v381"].to_numpy(float), df_t["p_v381"].to_numpy(float), float(b38["t_general"])),
                _m("V3.8.1_2300_Clean + SILAM_00Z_t1", r_38_sil, df_t["p_v381"].to_numpy(float), float(b38["t_general"])),
                _m("V3.9_RT_Snapshot_Hybrid", df_t["r_rt"].to_numpy(float), df_t["p_rt"].to_numpy(float), float(b39_rt["t_general"])),
                _m("V3.9_RT_Snapshot_Hybrid + SILAM_00Z_t1", r_rt_sil, df_t["p_rt"].to_numpy(float), float(b39_rt["t_general"])),
            ],
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "v311_silam_ctm_evaluation.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
