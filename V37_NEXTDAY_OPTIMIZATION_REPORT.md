# AirSeva V3.7 — Next-Day (23:00 IST) AQI Forecasting Optimization Report

**Executive Decision (`Task 10` Promotion Gate):** **`promote_v37 = False` — V3.3 (`23:00 IST`) remains the active production fallback alongside untouched V3.4 (`06:00 IST`) and V3.6 (`12:00 IST`) champions.**  
V3.7 genuinely and consistently improves continuous **23:00 IST next-day AQI regression (`R²`, `RMSE`, `MAE`, `Within-10/20 AQI`, Persistence Skill)**, **High-Risk ranking (`PR-AUC`, `ROC-AUC`)**, **Brier calibration**, and **Sensitive High-Risk Recall (`94.88%–97.94%`)** across every chronological validation, 2025–2026 test, late-2026, and brand-new 12-city geographical holdout (`Unseen-12B`). However, under strict zero-leakage validation-frozen thresholding (`Val Prec ≥ 85.2%` -> `t_general = 0.555`), physical 24-hour emission and dispersion stochasticity prevents simultaneous attainment of `>85%` General Precision and `>85%` General Recall (`Test All Prec = 83.33%, Rec = 63.47%` vs `V3.3 (t=0.40) Prec = 79.31%, Rec = 66.59%`). Per strict non-fabrication and promotion integrity rules, `V3.7` is preserved in `reports/v37_opt/` for full transparency while `V3.3` remains active.

---

## 1. Strict Data Authenticity Audit (`V3.0` – `V3.7`)

An automated AST/regex scan over **69** repository scripts (`src/*.py`, `scripts/*.py`) confirmed **0 uses of synthetic oversampling** (`SMOTE`, `ADASYN`, `CTGAN`, `GaussianCopula`, `make_classification`, `RandomOverSampler`) across the entire V3.0–V3.7 lineage (`7` text hits in `reports/v37_opt/v37_task1_val_diagnostics.json` correspond solely to the `forbidden_tokens` blocklist inside `scripts/analyze_v37_2300_diagnostics.py`).

| Version | Data Sources & Treatment | Missingness & Imputation Policy | Weighting Used (Real Rows Only) |
|---|---|---|---|
| **V3.0** | XKDR CPCB ground-truth `xkdr_cpcb_daily_v3.parquet` + Open-Meteo ERA5 | Native `NaN` in GBDTs; train-only median where linear | Temporal recency weights |
| **V3.1** | Same + Platt/Isotonic calibration & Gaussian CDF exceedance (`norm.cdf`) | No synthetic target or feature rows | Temporal recency |
| **V3.2** | + Causal cross-city spatial IDW/upwind & station IQR dispersion | Native `NaN` preserved | Spatial-regime sample weights |
| **V3.3** | + Past-day ERA5 BLH, pre-issued NWP (`fc_*`), Day-t CAMS Dust/AOD, NASA FIRMS VIIRS | Missing ERA5/NWP left `NaN` | Cost-sensitive `class_weights` & regime weights |
| **V3.4** | + `06:00 IST` overnight CPCB + FMI SILAM 00Z CTM + OGD client spec | Missing live ground falls back to CAMS/SILAM | Recency + regime weights |
| **V3.5** | + Fixed OGD sub-index inversion (`invert_cpcb_subindex`), `12:00 IST` midday CPCB | Strict source labeling (`Ground` vs `CTM`) | Recency + near-threshold weights |
| **V3.6** | + `00–11h` exact CPCB mean, afternoon NWP (`fc_aft`/`eve`), Diwali calendar | Missing NWP on Unseen-12 preserved as `NaN` (`HTTP 429`) | Near-300 Gaussian + focal cost weighting |
| **V3.7** | + Strictly causal `00–23h` CPCB kinetics, diurnal-free `24h` deltas, pre-issued sub-day NWP collapse, Day-t CAMS divergence, Diwali, `23h` upwind carry | Missing ERA5/NWP on `Unseen-12B` preserved as `NaN`; ExtraTrees uses `Train <= 2023` medians only | Real-row recency, near-300 Gaussian, asymmetric FP/FN cost, Train-OOF focal weighting |

---

## 2. Task 1 — Diagnostic Audit of Preserved V3.3 (`23:00 IST`) on `Val-Cal-Ext 2024` (`N = 5,194`, `HR+ = 180`)

- **Baseline `V3.3 (t=0.40)` on `Val-Cal-Ext 2024`:** `R² = 0.8715`, `RMSE = 24.89`, `PR-AUC = 0.8154`, `ROC-AUC = 0.9828`, `Acc = 90.01%`, `BalAcc = 84.38%`, `MacroF1 = 85.53%`, `Prec = 81.99%`, `Rec = 73.33%` (`TP=132, FN=48, FP=29`), `SensRec = 95.00%`. At `Val Prec ≥ 85.2%` (`t=0.525`), `V3.3` drops to `Rec = 63.33%` (`Prec = 85.71%`).
- **Root Causes of the 48 Missed High-Risk Days (`FN` Anatomy):**
  - **Sudden Overnight/Next-Day Surges (`33 / 48 = 68.8%`):** `Delta(Tomorrow - Today) >= +50` AQI (median true jump `+80.4` vs `+5.8` on `TPs`; `31/48` started with `Today AQI < 250`, median `234.0` vs `TP = 321.55`, causing `V3.3` regression to underpredict by `-92.15` AQI: median `r_pred = 216.26 -> Tomorrow = 306.65`).
  - **Borderline Clustering:** `40 / 48` (`83.3%`) fell in `AQI 300–325`, `45 / 48` in `300–350`, and only `3` exceeded `350`.
  - **Missed Sub-Daily Late-Night & Pre-Issued NWP Cues:** By `20–23h`, `FN` locations had already escalated (`PM2.5_last2h_22_23 = 118.89 vs day mean 99.32`; `AQI_evening_20_23 = 281.6`), while pre-issued next-day NWP forecasts showed steeper wind collapse (`fc_ws_eve_collapse = -1.41 km/h vs -0.07 on TPs`) and sharper evening cooling (`fc_temp_eve_drop = 6.35 vs 5.77 °C`).
  - **Seasonal & City Sparsity:** Winter (`102/123 TP, 82.9%`) and Post-Monsoon (`29/39, 74.4%`) were relatively well captured except Diwali (`4/48` FNs), whereas Summer dust/industrial spikes (`1/13, 7.7%`, `12` misses) and Monsoon (`0/5, 0.0%`) accounted for `35.4%` of all FNs despite small sample size. Dominant pollutants among FNs were `PM2.5` (`43/48`), `PM10` (`4/48`), and `O3` (`1/48`).

---

## 3. Causal `23:00 IST` Feature Engineering & Chronological Ablation (`Val-Cal-Ext 2024`, `Train <= 2023`)

All V3.7 features (`src/v37_nextday_features.py`, verified leak-free via programmatic prefix assertions) strictly exclude `00:00–11:59` next-day ground observations (`morn_*`, `mid_*`, `v36_mean*`) and use only Day-t `00–23h` CPCB kinetics, pre-issued NWP forecasts, Day-t CAMS+AOD, deterministic Diwali calendar flags relative to `Target_Date_h1`, and AirSeva-27 `21–23h` upwind transport.

### Monotonic Task 2 Feature Ablation (`Val-Cal-Ext 2024`, `N = 5,194`)

| Step | Feature Set | # Feats | Val R² | Val RMSE | Val PR-AUC | Rec @ Val Prec ≥ 85.2% | Val Prec (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `A0` | Preserved `V3.3` Base Features | 359 | 0.8678 | 25.24 | 0.8172 | 68.33% | 86.01% |
| `A1` | `+ 00–23h` CPCB Kinetics & Diurnal-Free 24h Deltas | 411 | 0.8713 | 24.91 | 0.8186 | 65.00% | 86.03% |
| `A2` | `+ Pre-Issued` Sub-Day NWP (`12–17h`/`18–23h` collapse/inversion) | 425 | 0.8717 | 24.87 | 0.8193 | 63.89% | 85.82% |
| `A3` | **`+ CAMS_t0_Div, Diwali & 23h Spatial` (Full V3.7)** | **441** | **0.8740** | **24.65** | **0.8255** | **66.11%** | **85.61%** |

### Pre-2024 Expanding Walk-Forward CV (Strictly inside `Train <= 2023`)

| Walk-Forward Fold | `N` | `HR+` | R² | RMSE | PR-AUC | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `oof_2021` (Train `<=2020`) | 8,177 | 473 | 0.8956 | 25.91 | 0.9058 | 0.9898 |
| `oof_2022` (Train `<=2021`) | 8,380 | 393 | 0.8701 | 28.20 | 0.8200 | 0.9809 |
| `oof_2023` (Train `<=2022`) | 8,039 | 396 | 0.8825 | 25.78 | 0.8897 | 0.9896 |

### Task 5 Regression Architecture Comparison (`Val-Cal-Ext 2024`, `N = 5,194`)

| Architecture | R² | RMSE | MAE | MedAE | Skill vs Persist (%) | ≤10 AQI (%) | ≤20 AQI (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| V3.7 Global Reg (`HGB + CatBoost`) | 0.8754 | 24.50 | 15.10 | 8.66 | +24.28% | 54.68% | 76.74% |
| V3.7 Regional Stratified Direct (Basin) | 0.8676 | 25.26 | 15.44 | 8.81 | +21.94% | 54.14% | 76.47% |
| V3.7 Physical `PM2.5/PM10` CPCB Reconstruction | 0.8465 | 27.20 | 16.57 | 9.47 | +15.93% | 51.87% | 74.34% |
| **V3.7 Selected Reg Ensemble (Ridge Stack + Basin ResCorr)** | **0.8766** | **24.39** | **14.77** | **8.34** | **+24.63%** | **55.93%** | **77.38%** |

---

## 4. Independent & Untouched Holdout Evaluation (`Frozen Single-Pass`)

All hyperparameters, Val-Opt (`N=3,149`) Platt signal calibrators and Dirichlet simplex weights (`[0.2271 HGB_clean, 0.0819 HGB_mild, 0.1594 CB_cost, 0.0871 CB_clean, 0.0308 CB_focal, 0.0045 ET_mild, 0.0390 MC_HR, 0.0336 Ord_280, 0.2106 AQI_exc, 0.1185 PM25_exc, 0.0075 V33]`, `use_basin_calibration=True`), conformal half-widths (`q80 = ±21.87`, `q90 = ±35.20`), and thresholds (`t_general_P85 = 0.555`, `t_general_P90 = 0.670`, `t_sensitive = 0.030`) were frozen strictly on 2024 Validation splits (`Val-Opt` + `Val-Cal-Ext`) prior to evaluating on:
- **`Unseen-12B` (`N = 7,993`, `HR+ = 194`, `2025-01-01 .. 2026-11-08`):** 12 brand-new Indian cities with **0 overlap** against AirSeva-27 AND V3.6 Unseen-12 (`Bhiwadi, Muzaffarnagar, Gwalior, Kota, Bhagalpur, Durgapur, Indore, Jodhpur, Varanasi, Gaya, Navi Mumbai, Prayagraj`).
- **`Test All 2025–2026` (`N = 15,429`, `HR+ = 449`, `2025-01-01 .. 2026-11-08`)**, **`Test 2025 Complete` (`N = 8,379`, `HR+ = 329`)**, and **`Sep–Nov 2026` (`N = 1,550`, `HR+ = 21`)**.

| Split | Model | R² | RMSE | MAE | Skill (%) | Acc (%) | BalAcc (%) | MacroF1 (%) | Prec (%) | Rec (%) | PR-AUC | Sens Rec (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Unseen-12B** (`N=7,993`) | Persistence | 0.7519 | 30.07 | 18.54 | +0.00% | 86.04% | — | — | 60.64% | 58.76% | — | — |
| | `V3.3 Preserved (t=0.40)` | 0.8379 | 24.31 | 15.55 | +19.17% | 88.62% | 80.26% | 81.35% | 71.18% | **62.37%** | 0.7584 | 96.91% |
| | **`V3.7 Frozen-P85 (t=0.555)`** | **0.8465** | **23.66** | **15.23** | **+21.34%** | **88.93%** | 79.93% | **82.20%** | **79.05%** | 60.31% | **0.7755** | **97.94%** |
| | `V3.7 Frozen-P90 (t=0.670)` | **0.8465** | **23.66** | **15.23** | **+21.34%** | 88.89% | 76.83% | 80.68% | **86.73%** | 50.52% | **0.7755** | **97.94%** |
| **Val-Cal-Ext 2024** (`N=5,194`) | Persistence | 0.7828 | 32.36 | 18.70 | +0.00% | 87.04% | — | — | 65.52% | 63.33% | — | — |
| | `V3.3 @ Val>=85.2% (t=0.525)` | 0.8715 | 24.89 | 15.24 | +23.08% | 89.85% | 81.23% | 83.97% | 85.71% | 63.33% | 0.8154 | — |
| | `V3.3 Preserved (t=0.40)` | 0.8715 | 24.89 | 15.24 | +23.08% | 90.01% | **84.38%** | **85.53%** | 81.99% | **73.33%** | 0.8154 | 95.00% |
| | **`V3.7 Frozen-P85 (t=0.555)`** | **0.8766** | **24.39** | **14.77** | **+24.63%** | **90.10%** | 82.29% | 84.72% | **85.61%** | 66.11% | **0.8253** | **96.67%** |
| **Test 2025 Complete** (`N=8,379`) | Persistence | 0.7397 | 36.05 | 19.10 | +0.00% | 86.93% | — | — | 66.67% | 66.26% | — | — |
| | `V3.3 Preserved (t=0.40)` | 0.8363 | 28.59 | 15.89 | +20.70% | **89.44%** | **81.17%** | **82.99%** | 78.89% | **64.74%** | 0.7999 | 92.71% |
| | **`V3.7 Frozen-P85 (t=0.555)`** | **0.8438** | **27.92** | **15.33** | **+22.53%** | 89.33% | 80.29% | 82.82% | **82.59%** | 62.01% | **0.8050** | **94.22%** |
| **Test All 2025–2026** (`N=15,429`) | Persistence | 0.7509 | 31.99 | 17.20 | +0.00% | 87.28% | — | — | 66.97% | 66.37% | — | — |
| | `V3.3 Preserved (t=0.40)` | 0.8446 | 25.27 | 14.38 | +21.02% | 89.82% | **81.65%** | **83.42%** | 79.31% | **66.59%** | 0.8095 | 93.10% |
| | **`V3.7 Frozen-P85 (t=0.555)`** | **0.8520** | **24.66** | **13.92** | **+22.91%** | **89.84%** | 80.68% | 83.32% | **83.33%** | 63.47% | **0.8151** | **94.88%** |
| | `V3.7 Frozen-P90 (t=0.670)` | **0.8520** | **24.66** | **13.92** | **+22.91%** | 89.82% | 78.77% | 82.53% | **88.93%** | 57.24% | **0.8151** | **94.88%** |
| **Sep–Nov 2026** (`N=1,550`) | Persistence | 0.7409 | 25.36 | 14.35 | +0.00% | 88.06% | — | — | 92.86% | 61.90% | — | — |
| | `V3.3 Preserved (t=0.40)` | 0.8443 | 19.66 | 11.68 | +22.48% | **90.58%** | **77.18%** | **82.71%** | 100.00% | 57.14% | 0.8001 | 80.95% |
| | **`V3.7 Frozen-P85 (t=0.555)`** | **0.8663** | **18.22** | **11.09** | **+28.16%** | 90.39% | 76.77% | 82.47% | 100.00% | 57.14% | **0.8938** | **95.24%** |

### Confusion Matrices (`[Low, Mod, High]`), Tolerances, Conformal Intervals & Paired Weekly Block-Bootstrap CIs (`400` resamples, `b=7` days)

- **Test All 2025–2026 (`V3.7 P85`):**
  - General CM: `[[9287, 656, 0], [690, 4290, 57], [23, 141, 285]]` (`Safe/Mod FPR = 0.38%` vs `0.52%` V3.3).
  - Sensitive CM (`t=0.030`): `[[9262, 632, 49], [676, 3458, 903], [16, 7, 426]]` (`Sens Rec = 94.88%`, `Sens Prec = 30.91%`, `Safe/Mod FPR = 6.36%`).
  - Tolerances & Uncertainty: `Within ≤10 AQI = 58.07%` (V3.3: `56.54%`), `≤20 AQI = 79.89%` (`79.31%`), `Brier = 0.0110` (`0.0112`), `Const 90% Cov = 91.70% (width ±35.20, total 70.40 vs V3.3 73.44)`, `Locally-Weighted Conformal 80%/90% Cov = 80.99% / 90.95%` (high-pollution subgroup: `64.30% / 77.35%`).
  - **Paired Delta (`V3.7 P85 − V3.3`):** `ΔR² = +0.0065 [+0.0037, +0.0101]`, `ΔRMSE = -0.52 [-0.79, -0.30]`, `ΔHR_Prec = +3.94% [+1.92, +6.26]`, `ΔHR_Rec = -4.50% [-6.72, -2.85]` (statistically significant RMSE reduction and precision gain at Val-frozen operating points).
- **Brand-New `Unseen-12B` (`N=7,993`):**
  - General CM: `[[4048, 494, 0], [283, 2943, 31], [0, 77, 117]]` (`Safe/Mod FPR = 0.40%` vs `0.63%` V3.3).
  - Sensitive CM: `[[4044, 480, 18], [281, 2372, 604], [0, 4, 190]]` (`Sens Rec = 97.94%`).
  - Conformal & Tolerances: `Const 90% Cov = 90.35%`, `Locally-Weighted 80%/90% = 76.98% / 88.97%`, `Within ≤20 AQI = 76.19%`.
  - **Paired Delta (`V3.7 P85 − V3.3`):** `ΔR² = +0.0078 [+0.0044, +0.0123]`, `ΔRMSE = -0.59 [-0.92, -0.31]`, `ΔHR_Prec = +7.34% [+3.15, +12.02]`, `ΔHR_Rec = -2.62% [-5.56, +0.69]`.

![V3.7 PR & ROC Comparison](reports/figures/v37_pr_roc_comparison.png)

---

## 5. Deployed-Ensemble TreeSHAP & Residual Analysis

Exact TreeSHAP attribution computed over the deployed linear-tree component of `reg_stack` (`0.6369 * reg_hgb + 0.3631 * reg_cb` on `600` representative `Test All` samples) achieved **`max_additivity_error_aqi = 0.0`**, confirming exact consistency with deployed explanations.

- **Top-10 Deployed V3.7 Drivers (Mean |SHAP| in AQI points):**
  1. `v37_aqi_21_23_exact` (`10.4346`) — late-evening CPCB ground sub-index average (`21–23h`)
  2. `AQI` (`10.2015`) — complete Day-t CPCB AQI
  3. `v37_pm25_23h` (`5.6533`) — latest available `23:00 IST` hour `PM2.5`
  4. `AQI_evening_20_23` (`5.3825`)
  5. `AQI_ema_3d` (`4.5623`)
  6. `AQI_ema_14d` (`2.8587`)
  7. `AQI_ema_7d` (`2.3621`)
  8. `v37_sp_upwind_pm25_21_23` (`1.5292`) — upwind regional `21–23h` fine particulates
  9. `v37_aqi_2123_minus_300` (`1.2795`)
  10. `v37_pm10_23h` (`1.2159`)

![V3.7 Residuals & SHAP](reports/figures/v37_residuals_and_shap.png)

---

## 6. City-Wise & Seasonal Heterogeneity (`Test All` & `Unseen-12B`)

- **Why Delhi / NCR Leads Smaller or Coastal Cities:** Delhi (`N=670, HR+=142`) reaches **`R² = 0.9217`, `Prec = 91.4%`, `Rec = 90.1%`, `Skill = +35.07%`** and untouched **`Bhiwadi`** (`Unseen-12B, N=670, HR+=95`) reaches **`R² = 0.8506`, `Prec = 87.1%`, `Rec = 77.9%`, `Skill = +30.10%`** because large, persistent winter boundary-layer buildup across the Indo-Gangetic Plain supplies abundant high-risk training examples (`HR+` support) and dense upwind neighbor correlation. By contrast, single-point industrial/coastal cities with scarce extreme episodes (`Talcher HR+=47`: `Prec=64.9%, Rec=51.1%, R²=0.8242`; `Guwahati HR+=14`: `Prec=71.4%, Rec=35.7%, R²=0.8929`; `Thiruvananthapuram HR+=17`: `Rec=11.8%, R²=0.4457`; `Amritsar HR+=8`: `Rec=0.0%`; `Gwalior HR+=17`: `Prec=62.5%, Rec=29.4%, R²=0.8078`) experience localized isolated plume bursts without multi-day persistence.
- **Season-Wise (`Test All 2025–2026`):** Post-Monsoon (`N=2,265, HR+=109`): `R²=0.8840, RMSE=25.15, Prec=90.8%, Rec=72.5%`; Winter (`N=3,438, HR+=276`): `R²=0.8445, RMSE=31.09, Prec=81.4%, Rec=71.4%`; Summer (`N=4,269, HR+=47`): `R²=0.7540, RMSE=24.87, Prec=75.0%, Rec=19.1%`; Monsoon (`N=5,457, HR+=17`): `R²=0.7016, RMSE=19.09, Prec=0.0%, Rec=0.0%`.

---

## 7. Task 7 — Operational `23:00 IST` Source Verification & Runtime Parity Audit

Verified on the untouched operational panel (`2026-10-15 .. 2026-11-08`, `N = 575`, `HR_Pos = 20`) with all Ridge operational weights calibrated strictly on disjoint `2026-09-08 .. 2026-10-14` (`N = 841`):

| Model / Tier | R² | RMSE | MAE | Skill vs Ground Persist | Acc (%) | Prec (%) | Rec (%) | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Ground_CPCB_Persistence_(Day_t)` | 0.7779 | 30.85 | 17.39 | +0.0% | 89.04% | 100.00% | 65.00% | 0.6622 |
| `CAMS_Modeled_Persistence_(Day_t)` | -1.2041 | 97.19 | 80.44 | -215.0% | 48.00% | 16.67% | 40.00% | 0.0875 |
| `V3.3_CAMS_Operational_Specialist` (Fallback) | 0.5487 | 43.98 | 32.65 | -42.5% | 77.91% | 65.22% | 75.00% | 0.8059 |
| `V3.5_CAMS+SILAM_CTM_Hybrid` (Fallback) | 0.6985 | 35.95 | 25.31 | -16.5% | 78.96% | 100.00% | 65.00% | 0.8059 |
| `V3.5_Realtime_CPCB+CAMS+SILAM` (Daily) | 0.8112 | 28.45 | 18.23 | +7.8% | 78.96% | 100.00% | 65.00% | 0.8059 |
| **`V3.7_2300_RT_CPCB(21-23h)+CAMS+SILAM`** | **0.8356** | **26.54** | **16.92** | **+14.0%** | 78.78% | 100.00% | 60.00% | 0.8059 |
| `V3.3_Night_2300_CPCB_Archive` | 0.8649 | 24.06 | 13.99 | +22.0% | 89.57% | 100.00% | 60.00% | 0.8487 |
| **`V3.7_2300_CPCB_Archive`** | **0.8976** | **20.95** | **12.85** | **+32.1%** | **89.57%** | **100.00%** | **60.00%** | **0.9419** |

- **Live Runtime Inference Parity & Blocker (`2026-12-16` Check):** `.env` has `XKDR_API_KEY` (`47` chars, dataset latest `2026-11-08`) but **`DATA_GOV_IN_API_KEY` is unconfigured (`0` chars)**. Consequently, live `2026-12-16` predictions (`Delhi: 368.7`, `Mumbai: 133.7`, `Bengaluru: 90.6`, `Patna: 314.6`, `Visakhapatnam: 187.3`) have only **`27 / 441` (`6.1%`)** V3.7 direct features populated (`0/52` hourly `00–23h` CPCB kinetics) and automatically route to the validated **`V3.3 CAMS Operational Specialist + FMI SILAM`** fallback rather than fabricating ground features. Registration URL for live OGD ground telemetry: https://data.gov.in/resource/real-time-air-quality-index-various-locations.

---

## 8. Scientific Assessment & Remaining Limitations

1. **Physical Predictability Ceiling at `23:00 IST`:** Unlike `06:00 IST` (which observes overnight buildup) and `12:00 IST` (which observes morning traffic and boundary-layer lifting, reaching `R² = 0.9444, Acc = 93.67%`), predicting tomorrow's full-day average at `23:00 IST` faces irreducible next-day uncertainty in anthropogenic emission surges, agricultural burning ignition, and daytime turbulence — accounting for `68.8%` of missed high-risk events (`Delta >= +50` AQI).
2. **External Historical API Gaps:** Open-Meteo `archive-api`, `historical-forecast-api`, and `previous-runs-api` returned `HTTP 429 Too Many Requests`, leaving `~82%` of historical NWP/ERA5 BLH slots and `Unseen-12B` sub-day NWP columns as honest `NaN` rather than backfilled approximations. `lightgbm` and `xgboost` binaries lack system `libomp.dylib` on the macOS host; TreeSHAP/ensemble modeling remained on native `HistGradientBoosting` + `CatBoost` + `ExtraTrees` + `Ridge`.
3. **Unconfigured Live CPCB Feed:** Prospective real-world `V3.7` runtime operation requires a configured `DATA_GOV_IN_API_KEY` (or live `CPCB` feed) to supply `21–23h` sub-daily ground telemetry; without it, AirSeva truthfully logs and executes the `V3.3 CAMS + SILAM` modeled tier.
