"""
Generates Air Seva V3.0 reproducible Jupyter Evaluation & Auditing Notebook:
notebooks/AirSeva_Model_Evaluation.ipynb
"""

from __future__ import annotations

import os
import nbformat as nbf


def build_notebook(out_path: str) -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    def md(txt: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(txt.strip()))

    def code(txt: str) -> None:
        cells.append(nbf.v4.new_code_cell(txt.strip()))

    md(
        """
# Air Seva V3.0 — Reproducible Multi-Modal Air Quality & Respiratory Risk Evaluation
**Tagline:** *Predict the Air. Plan Your Day. Protect Your Health.*

This reproducible research notebook executes end-to-end inspection of Air Seva V3.0:
1. **Dataset Provenance & XKDR Archive Audit** (`2015–2026`, `152.47M` hourly rows across `197` CPCB stations in `27` cities including Vijayawada)
2. **Official Indian CPCB NAQI Aggregation & Leakage-Free Diurnal Features** (`<= 23:00 IST`)
3. **Exploratory Data Analysis, Missingness & City Coverage Auditing**
4. **ERA5 Meteorology, Boundary Layer Height (BLH) & Archived Next-Day NWP Forecasts**
5. **Chronological Splitting (`Train <= 2023-12-23`, disjoint `Val-Opt` / `Val-Cal` in `2024`, untouched `Test >= 2025-01-01`)**
6. **CPCB Ground vs Open-Meteo CAMS Domain Shift Quantification & Operational Calibration**
7. **Walk-Forward Cross-Validation (`2021`, `2022`, `2023`)**
8. **Optuna HPO & Multi-Approach Regression Benchmarking (Direct vs Residual vs Pollutant-to-NAQI vs Stacking)**
9. **Validation Threshold Optimization & Cost-Weighted Sensitive Risk Classifier**
10. **Equivalent Untouched `2025–2026` Benchmark: V1 vs V2 Champion vs V3 Champion**
11. **Individual Pollutant Forecasters & Dominant Pollutant Identification**
12. **7-Day Direct Multi-Horizon Evaluation & Independent Split-Conformal Uncertainty (`80%` / `90%`)**
13. **City-Wise, Season-Wise & Missing-Input Ablation Audits**
14. **Deployed-Ensemble Weighted SHAP Explanations & Operational Verification Monitor**
15. **Live & Replay End-to-End Inference Check**
        """
    )

    code(
        """
import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from IPython.display import display, Image

ROOT_DIR = str(Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd())
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config import ARTIFACTS_DIR, DATA_PROCESSED_DIR
print("Project Root:", ROOT_DIR)
print("Artifacts Dir:", ARTIFACTS_DIR)
        """
    )

    md("## 1–4. Dataset Provenance, CPCB Daily NAQI & Chronological Split Verification")
    code(
        """
val_report_path = os.path.join(DATA_PROCESSED_DIR, "xkdr_validation_report.json")
with open(val_report_path, "r", encoding="utf-8") as f:
    xkdr_prov = json.load(f)

print("Attribution:", json.dumps(xkdr_prov.get("attribution"), indent=2))
print("Cache Summary:", json.dumps(xkdr_prov.get("cache_summary"), indent=2))
print("Parameter Audit:")
display(pd.DataFrame(xkdr_prov.get("parameter_audit", []))[["parameter_name", "units", "unit_consistent", "n_rows", "median_val", "p99_val", "out_of_hard_bounds_pct"]])

daily_df = pd.read_parquet(os.path.join(DATA_PROCESSED_DIR, "xkdr_cpcb_daily_v3.parquet"))
print(f"Daily Valid CPCB City-Days: {len(daily_df):,} | Cities: {daily_df['City'].nunique()} | Date span: {daily_df['Date'].min()} .. {daily_df['Date'].max()}")
display(daily_df[["AQI", "PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"]].describe().T[["count", "mean", "50%", "max"]])
        """
    )

    code(
        """
# Missingness & city-wise archive coverage
miss_pct = (daily_df[["AQI", "PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3"]].isna().mean() * 100.0).round(2)
print("Missing Percentage Across Daily Valid Records:")
print(miss_pct.to_dict())

sup_df = pd.read_parquet(os.path.join(DATA_PROCESSED_DIR, "airseva_v3_supervised.parquet"))
dt = pd.to_datetime(sup_df["Date"])
in_2024 = dt.dt.year == 2024
tr = sup_df[sup_df["Date"] <= "2023-12-23"]
vo = sup_df[in_2024 & dt.dt.month.isin([1, 3, 5, 7, 9, 11]) & (dt.dt.day <= 23)]
vc = sup_df[in_2024 & dt.dt.month.isin([2, 4, 6, 8, 10, 12]) & (dt.dt.day <= 21)]
te = sup_df[sup_df["Date"] >= "2025-01-01"]

assert tr["Date"].max() <= "2023-12-23" and vo["Date"].min() >= "2024-01-01"
assert len(set(vo.index).intersection(set(vc.index))) == 0
assert te["Date"].min() >= "2025-01-01"
print(f"Supervised Matrix -> Rows: {len(sup_df):,} | Cols: {sup_df.shape[1]}")
print(f"Splits verified -> Train: {len(tr):,} | Val-Opt: {len(vo):,} | Val-Cal (disjoint): {len(vc):,} | Untouched Test: {len(te):,}")
        """
    )

    md("## 5–10. V3 Champion Evaluation, Optuna HPO, Domain Shift & V1/V2/V3 Equivalent Comparison")
    code(
        """
v3_sum_path = os.path.join(ARTIFACTS_DIR, "v3_champion", "v3_evaluation_summary.json")
with open(v3_sum_path, "r", encoding="utf-8") as f:
    summary = json.load(f)

print("Active Version:", summary["version"], "| Elapsed (s):", summary["elapsed_sec"])
print("Optuna Best Hyperparameters:")
print(json.dumps(summary["optuna_best_params"], indent=2))

print("\\n--- Walk-Forward Cross-Validation (2021-2023) ---")
display(pd.DataFrame(summary["walk_forward_cv"]))

print("\\n--- Regression Comparison (Test >= 2025-01-01, N={:,}) ---".format(summary["dataset"]["test_samples"]))
display(pd.DataFrame(summary["regression_comparison"]))

print("\\n--- Equivalent V1 vs V2 Champion vs V3 Champion Comparison (Identical 2025-2026 Test) ---")
display(pd.DataFrame(summary["equivalent_v1_v2_v3_comparison"]["regression"]))
display(pd.DataFrame(summary["equivalent_v1_v2_v3_comparison"]["classification"]))
        """
    )

    code(
        """
print("--- Validation-Opt Threshold Sweep ---")
display(pd.DataFrame(summary["threshold_sweep_val_opt"]))

print("\\n--- Full Classification Model Comparison (Test) ---")
display(pd.DataFrame(summary["classification_comparison"]))

print("\\n--- Deployed V3 Confusion Matrices ---")
print("General Ensemble:", summary["confusion_matrices_v3"]["general_ensemble"])
print("Sensitive Cost-Weighted (t=0.15):", summary["confusion_matrices_v3"]["sensitive_cost_weighted_t015"])

print("\\n--- CPCB Ground vs Open-Meteo CAMS Domain Shift & Calibration ---")
dom = summary["cpcb_vs_cams_domain_resolution"]
display(pd.DataFrame(dom["paired_distributional_shift"]))
print("Operational CAMS-to-Tomorrow-CPCB Test:", json.dumps(dom["operational_cams_to_tomorrow_cpcb_test"], indent=2))
        """
    )

    md("## 11–13. Pollutants, 7-Day Conformal Horizons, City/Season Audits & Missing-Input Ablation")
    code(
        """
print("--- Individual Pollutant Forecasters (Test vs Persistence) ---")
display(pd.DataFrame(summary["pollutant_forecasters"]))
print("Dominant Pollutant Top-1 Accuracy:", summary["dominant_pollutant_eval"])

print("\\n--- 7-Day Direct Multi-Horizon & Split-Conformal Coverage (80% / 90%) ---")
display(pd.DataFrame(summary["multi_horizon_evaluation"]))

print("\\n--- Seasonal Evaluation (Test) ---")
display(pd.DataFrame(summary["season_wise_test"]))

print("\\n--- City-Wise Evaluation (Top/Bottom Support & Recall) ---")
display(pd.DataFrame(summary["city_wise_test"]))

print("\\n--- Missing-Input & Diurnal Feature Ablation ---")
display(pd.DataFrame(summary["missing_input_robustness"]).T)
        """
    )

    md("## 14–15. Deployed-Ensemble Weighted SHAP, Diagnostic Figures, Live Monitoring & Replay Check")
    code(
        """
print("--- Deployed-Ensemble Weighted Top-15 Global SHAP Features ---")
display(pd.DataFrame(summary["shap_top25"][:15]))

from src.location_service import LocationService
from src.predictor import AirSevaPredictor
from src.v3_monitoring import V3VerificationMonitor

loc_svc = LocationService()
pred = AirSevaPredictor()
snap = pred.get_replay_snapshot("Delhi", preset="latest")
dq = {
    "can_predict": True,
    "reliability_status": "high_reliability_cpcb_replay",
    "observation_type": "historical_cpcb_ground_replay",
    "freshness_status": "historical_replay",
    "missing_features": [],
    "missing_pollutants": [],
    "out_of_distribution": False,
}
res = pred.predict_tomorrow_and_week(
    city="Delhi",
    location_info=loc_svc.get_location("Delhi"),
    raw_features=snap["features"],
    data_quality=dq,
    reference_date=snap["reference_date"],
    data_source="cpcb_historical_replay",
    latest_observation_timestamp=snap["reference_date"],
    health_profile="asthma",
    activity="jogging",
    duration_minutes=45,
)
print("Sample Replay Prediction AQI:", res["predicted_aqi"], "| Band:", res["prediction_interval"])
print("Recommendation:", res["advisory"]["recommendation"])
print("Local SHAP Summary:", res["shap_explanation"]["natural_language_summary"])

mon = V3VerificationMonitor()
dash = mon.get_verification_dashboard()
print("\\n--- Post-Deployment Verification Monitor ---")
print(json.dumps({
    "counts": dash.get("counts"),
    "rolling_7d": dash.get("rolling_7d"),
    "rolling_30d": dash.get("rolling_30d"),
    "performance_drift_alert": dash.get("performance_drift_alert"),
    "data_drift": dash.get("data_drift"),
}, indent=2))

fig_dir = os.path.join(ROOT_DIR, "reports", "figures")
for png in sorted(os.listdir(fig_dir)):
    if png.endswith(".png") and png[:2].isdigit():
        print("Figure:", png)
        display(Image(filename=os.path.join(fig_dir, png), width=780))
        """
    )

    nb["cells"] = cells
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Generated {out_path} with {len(cells)} cells.")


if __name__ == "__main__":
    build_notebook(
        os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "notebooks",
            "AirSeva_Model_Evaluation.ipynb",
        )
    )
