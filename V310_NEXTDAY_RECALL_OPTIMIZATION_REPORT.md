# AirSeva V3.10 — Advanced Next-Day (`23:00 IST`) High-Risk Recall Optimization Report

**Executive Summary:** Reusing frozen **`V3.8.1_2300_Clean`**, **`V3.9_2300_Clean`**, **`V3.9_RT_Snapshot_Hybrid`**, **`V3.9_RT_CPCB_Only`**, and **`V3.8.1_Ops_Clean`** (zero scratch retraining of morning `06:00 IST` or intraday `12:00 IST` bundles, zero UI edits, zero `SMOTE`/`ADASYN`/synthetic data, zero `hour==23` or delayed `<5d` ERA5 features), V3.10 ran a complete false-negative diagnostic on unseen `Val 2024` (`N=8,183, HR=371`), audited live `data.gov.in` OGD CPCB on `2026-12-19`, extracted **`85,977` 27-city + `8,843` Unseen-12B strictly `<=22:59 IST` nocturnal chemistry (`NO`, `NOx`, `Benzene`, `Toluene`), OLS evening slope, calm-wind, and `22h` station-tail rows**, and evaluated **10 recall-focused specialist families + 9-knot non-Gaussian quantile exceedance + regional/air-basin calibration** strictly via `Val-Opt -> Val-Cal-Ext 2024` selection.

**Bottom Line (`promote_v310_2300_replay_champion = false`):**
- On untouched **`Test All 2025–2026` (`N=15,429, HR=449`)**, **`85–90%` pooled national general high-risk recall at `>=85%` precision is NOT achievable** with Day-`t` `<=22:59 IST` observations + daily/sub-day NWP forecasts alone (`V3.8.1_2300_Clean` achieves `62.58%` Recall @ `84.64%` Precision, `PR-AUC=0.7985`; `V3.10_Hierarchical+BasinCal` improves `PR-AUC` to **`0.7998`**, Precision to **`84.71%`**, and Sensitive Recall to **`94.65%`**; `V3.10_Logit_MetaLR` clears **`86.12%` Precision @ `60.80%` Recall**; pushing `V3.10` threshold down to `t=0.09` reaches `85.97%` Recall only at **`50.46%` Precision** with `379` false alarms vs `51`).
- In dense multi-station NCR **`Delhi` (`N=670, HR=142`)**, **`90.85%` Recall at `90.85%` Precision (`R²=0.9084`, Sensitive Recall `100.00%`) IS achieved**, showing the pooled bottleneck is dominated by abrupt borderline `301–315` AQI days, Summer/Monsoon dust surges, and single-station/industrial hubs (`Amritsar R²=0.3422`, `Thiruvananthapuram R²=0.4154`, `Brajrajnagar R²=0.4859`).
- **Frozen Active Models Preserved:** `V3.8.1_2300_Clean` remains the frozen `23:00 IST` offline replay champion; `V3.9_RT_Snapshot_Hybrid (+ SILAM)` remains the live ground-anchored operational model; `V3.9_0600_Clean` and `V3.9_1200_Clean` remain completely untouched; `V3.10` (`v310_2300_recall_bundle.joblib`) is preserved as a reproducible research challenger.

---

## 1. Task 1 — False-Negative Diagnostic Audit (`Val 2024`, 100% Unseen by Base Learners)

Evaluated strictly on `Val 2024` (`<= 2024-12-23`, `N=8,183, HR=371`: `TP=240, FN=131, FP=46, TN=7,766`, `R²=0.8883`, `RMSE=24.99`, `PR-AUC=0.8404`, `ROC-AUC=0.9881`, `Gen Prec=83.92%`, `Gen Rec=64.69%`, `Sens Rec=98.11%`). Post-hoc `t+1` realized ERA5 wind/BLH errors were inspected strictly for failure attribution and NEVER fed into any model (`reports/v310_recall_opt/v310_task1_fn_diagnostics.json`, `v310_val2024_fn_fp_cases.csv`, `v310_fn_by_city_val2024.csv`).

* **Primary FN Cause Taxonomy (`131` missed High-Risk events):**
  * `near_300_borderline_301_325`: **`48`** (`36.6%`)
  * `sudden_spike_local_or_overnight`: **`28`** (`21.4%`)
  * `sudden_spike_severe_inversion_blh`: **`16`** (`12.2%`)
  * `sudden_spike_fire_transport`: **`14`** (`10.7%`)
  * `sudden_spike_unexpected_wind_drop`: **`6`** (`4.6%`)
  * `festival_diwali_window`: **`6`** (`4.6%`)
  * `industrial_corridor_underpred`: **`5`** (`3.8%`)
  * `other_underprediction` / `missed_despite_eve22_gt300` / `unexpected_wind_reduction`: `4` / `3` / `1`
* **Exact AQI Magnitude of Missed Events:**
  * `301–315`: **`88` (`67.2%`)** | `315–330`: **`25` (`19.1%`)** | `330–350`: `12` (`9.2%`) | `350–400`: `4` (`3.1%`) | `>400`: `2` (`1.5%`).
  * **`113/131` (`86.3%`)** sit within `30` AQI points of the `300` cutoff (smaller than ~1.2× the 24h-ahead `RMSE`).
* **Diagnostic Indicators:** `124/131` (`94.7%`) caught by Sensitive mode; `84/131` (`64.1%`) already had `20–22h` evening AQI `>=300`; `70/131` (`53.4%`) jumped `>=+50` AQI from Day-`t` `00–22h`; `41/131` had post-hoc evening BLH `<=80m`; `28/131` had `fire_upwind_frp >= 300`; `15/131` had unexpected NWP wind drops `>=2 km/h`.
* **Seasonal & Basin Gaps on `Val 2024`:** `Winter` `72.90%` (`156/214`), `Post-Monsoon` `66.94%` (`83/124`), **`Summer` `3.57%` (`1/28`)**, **`Monsoon` `0.00%` (`0/5`)**. `NCR_NW_IGP` `71.84%` (`176/245`) vs `Central_East_IGP` `56.36%` (`31/55`), `East_Industrial_Odisha_JH` `54.55%` (`30/55`), `Central_Plateau_NE` `37.50%` (`3/8`), `West_Arid_Coastal` `0.00%` (`0/8`).
* **Key Regime Coverage Finding:** `4,416/4,464` (`98.92%`) of `Train <= 2023` HR days (`21,526/53,207 = 40.5%` of rows) fall inside `v38_aqi_00_22 >= 120 OR v38_aqi_20_22_exact >= 150 OR AQI_lag_1 >= 150`, justifying dedicated conditional regime classifiers.

---

## 2. Task 2 — Real-Time `data.gov.in` OGD CPCB Audit (`2026-12-19`) & Operational Status

* **Authenticated Live Cadence Discovery:** On `2026-12-18` (`16:00–19:00 IST`), OGD `3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69` returned `4,011` records covering **`25/27` hubs** (`100` hourly rows stored in SQLite `v39_cpcb_hourly_store`). On **`2026-12-19` morning (`05:00–06:30 IST`)**, the live OGD API reported `total_reported = 145` (`1` page, `42` valid target records, `3` hubs: `Amaravati`, `Vijayawada`, `Visakhapatnam`), confirming real-world early-morning OGD partial-publication lag (and `Ernakulam`/`Kochi` remain absent). Missing hubs cleanly route to `cams_plus_silam_hybrid` without fabrication.
* **Prospective Verification Ledger:** `verified_live_non_backtest = 0` (live forecasts logged on `2026-12-18` for `target_date = 2026-12-19` remain honestly unverified until full `2026-12-19` ground actuals publish).
* **Data-Gap Note (`XKDR` & `NASA FIRMS`):** Local `XKDR` archive covers through `2026-11-08` (latest API export `2026-11-24`); NASA FIRMS annual `viirs-snpp_2026_India.csv` returns HTTP `404` (`fire_frp_350km_roll7 = 0.0%` in 2026 offline replay; live runtime uses South Asia 7d NRT CSVs).

---

## 3. Task 3 — Strictly Causal `<=22:59 IST` Nocturnal Chemistry, Slopes & Dust Ablation

Extracted via DuckDB strictly with `EXTRACT(HOUR FROM collected_at_ist) BETWEEN 0 AND 22` (`src/v310_nocturnal_features.py`, `0` `hour==23`, `0` `cams_dust_eve`/`aod_eve`, `0` delayed ERA5): `NO`, `NOx`, `Benzene`, `Toluene`, `NO/NO2` nocturnal inversion ratio, OLS evening slopes (`17–22h`, `12–17h`, acceleration), calm-wind/high-RH fractions, late-evening `20–22h` & `22h` station tails, upwind `PM10`/`NO` transport, plus `cams_dust_mean/max` & `cams_aod_mean/max` (`100%` coverage in 2023–2026 & `Unseen-12B`; `cams_dust_max` hit `554–1,822` on missed Summer 2024 Jaipur/Gurugram/Delhi dust storms).

| Ablation Step (`Train <=2023 -> Val-Cal-Ext 2024`, HGBR/HGBC) | Features | Val R² | Val RMSE | Val PR-AUC | Val Rec@P85 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `A0_V3.8.1_Base` | 252 | 0.8643 | 25.32 | 0.7943 | **60.84%** |
| `A1_+V3.9_24h_to_22` | 279 | 0.8645 | 25.30 | 0.7982 | 58.43% |
| **`A2_+V3.10_Nocturnal_Chem_Slope_Stn22`** | **326** | **0.8649** | **25.26** | **0.8001** | 59.64% |
| `A3_+V3.10_Dust_AOD_Fire7_Interactions` | 341 | 0.8644 | 25.31 | 0.7950 | 60.24% |

---

## 4. Tasks 4, 5 & 6 — Recall Specialists, Regional Calibration & Multi-Objective Holdouts

All new specialists were trained strictly on `Train <= 2023-12-23` (with 4-fold OOF focal weights inside `Train <= 2023`, `gamma=1.5`, `alpha_pos=1.35`, **zero SMOTE**), calibrated strictly on `Val-Opt 2024`, selected on disjoint `Val-Cal-Ext 2024`, and evaluated **single-pass** on held-out benchmarks (`reports/v310_recall_opt/v310_model_comparison.csv`, `v310_specialist_signals.csv`, `v310_precision_matched_comparison.csv`).

### A. Untouched `Test All 2025–2026` (`N=15,429, HR=449`)
| Model | R² | RMSE | MAE | Acc | BalAcc | MacroF1 | HR Prec | HR Rec | HR F1 | PR-AUC | Spike Rec | Sens Rec | TP / FP / FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1_V3.8.1_2300_Clean (252f, Champ)`** | **0.8425** | **25.44** | 14.44 | **89.77%** | 80.24% | **83.20%** | 84.64% | 62.58% | **71.96%** | 0.7985 | 28.87% | 94.21% | 281 / 51 / 168 |
| `2_V3.9_2300_Clean (279f)` | 0.8441 | 25.31 | **14.23** | 89.70% | 79.55% | 82.51% | 83.13% | 60.36% | 69.94% | 0.7955 | 27.46% | 92.65% | 271 / 55 / 178 |
| `3_V3.10_spike_focal_basin_cal` *(Val-sel)* | 0.8418 | 25.50 | 14.44 | 89.67% | 80.41% | 82.78% | 80.28% | 63.47% | 70.90% | 0.7937 | 31.69% | **94.65%** | 285 / 70 / 164 |
| `4_V3.10_SpikeFocalRegime_Ens` | 0.8418 | 25.50 | 14.44 | 89.66% | **80.47%** | 82.77% | 79.89% | **63.70%** | 70.88% | 0.7930 | 31.69% | **94.65%** | 286 / 72 / 163 |
| **`6_V3.10_Hierarchical+BasinCal`** | 0.8418 | 25.50 | 14.44 | 89.75% | 79.95% | 83.00% | 84.71% | 61.69% | 71.39% | **0.7998** | 28.87% | **94.65%** | 277 / 50 / 172 |
| `7_V3.10_Logit_MetaLR` | 0.8418 | 25.50 | 14.44 | **89.77%** | 79.70% | 82.98% | **86.12%** | 60.80% | 71.28% | 0.7915 | 28.17% | **94.65%** | 273 / 44 / 176 |
| `8_V3.10_CB_SpikeDust_Single` | 0.8418 | 25.50 | 14.44 | 89.65% | 79.65% | 82.42% | 81.55% | 61.02% | 69.81% | 0.7825 | **33.10%** | **94.65%** | 274 / 62 / 175 |
| `9_V3.10_HGB_Focal_Single` | 0.8418 | 25.50 | 14.44 | 89.57% | 78.01% | 81.41% | 83.11% | 55.90% | 66.84% | 0.7742 | 23.94% | **94.65%** | 251 / 51 / 198 |
| `10_V3.10_Selected_P90_Mode` | 0.8418 | 25.50 | 14.44 | 89.53% | 75.47% | 80.03% | **91.45%** | 47.66% | 62.66% | 0.7937 | 18.31% | **94.65%** | 214 / 20 / 235 |
| `11_V3.9_RT_Snapshot_Hybrid (Live)` | 0.8050 | 28.30 | 16.52 | 88.01% | 73.80% | 77.82% | **87.34%** | 44.54% | — | 0.7461 | — | 93.10% | 200 / 29 / 249 |
| `12_V3.9_RT_CPCB_Only (0 CAMS)` | 0.8026 | 28.48 | 16.54 | 87.89% | 73.27% | 77.32% | 87.00% | 43.21% | — | 0.7429 | — | 92.43% | 194 / 29 / 255 |
| `13_V3.8.1_Ops_Clean (CAMS+NWP Only)` | 0.5958 | 40.75 | 26.09 | 82.16% | 75.25% | 72.02% | 47.06% | 62.36% | — | 0.5685 | — | 86.86% | 280 / 315 / 169 |

### B. `Unseen-12B` (`N=7,993, HR=194`) & `Sep–Nov 2026` (`N=1,573, HR=21`)
* **`Unseen-12B`:** `V3.8.1_2300_Clean` `R²=0.8301, Prec=77.27%, Rec=52.58%, PR-AUC=0.7414, SensRec=97.42%` | `V3.9_2300_Clean` `R²=0.8319, Prec=78.52%, Rec=54.64%, PR-AUC=0.7449, SensRec=96.91%` | `V3.10_Hierarchical+BasinCal` `R²=0.8293, Prec=78.91%, Rec=52.06%, PR-AUC=0.7432, SensRec=97.94%` | `V3.10_QuantileExc` achieved best **`Rec@P85 = 45.36%`** (`Prec=85.44%`, vs `44.33%` `V3.8.1`).
* **`Sep–Nov 2026`:** `V3.8.1_2300_Clean` `R²=0.8542, RMSE=18.94, MAE=11.56, Acc=90.46%, Prec=100.00%, Rec=57.14%, PR-AUC=0.8791, SensRec=95.24%` | `V3.10_Hierarchical+BasinCal` `R²=0.8543, RMSE=18.93, Acc=90.40%, Prec=100.00%, Rec=52.38%, PR-AUC=0.8781, SensRec=95.24%`.

### C. Precision-Matched `@85.0%` & Pareto Frontier (`Test All 2025–2026`)
* **At `>=85.0%` Precision (`Test All 2025–2026`):** `V3.8.1_2300_Clean = 62.14%` (`85.06%`), `V3.10_LogitMetaLR = 62.14%` (`85.06%`), `V3.10_HierarchicalBasin = 61.25%` (`85.14%`), `V3.10_spike_focal_basin_cal = 59.69%` (`85.08%`), `V3.10_QuantileExc = 59.69%` (`85.08%`).
* **Exact Tradeoff Along `V3.10` Pareto Frontier (`v310_pareto_frontier_test2526.csv`):**
  * `t=0.59`: `Prec = 85.21%`, `Rec = 59.02%`, `F1 = 69.74%`, `Acc = 89.69%`, `MacroF1 = 82.43%` (`TP=265, FP=46, FN=184`)
  * `t=0.35`: `Prec = 73.58%`, `Rec = 69.49%`, `F1 = 71.48%`, `Acc = 89.58%`, `MacroF1 = 82.89%` (`TP=312, FP=112, FN=137`)
  * `t=0.25`: `Prec = 65.89%`, `Rec = 75.72%`, `F1 = 70.47%`, `Acc = 89.34%`, `MacroF1 = 82.39%` (`TP=340, FP=176, FN=109`)
  * `t=0.09`: `Prec = 50.46%`, `Rec = 85.97%`, `F1 = 63.59%`, `Acc = 88.36%`, `MacroF1 = 79.45%` (`TP=386, FP=379, FN=63`)
  * `t=0.05`: `Prec = 42.95%`, `Rec = 89.53%`, `F1 = 58.05%`, `Acc = 87.48%`, `MacroF1 = 77.04%` (`TP=402, FP=534, FN=47`)
* **Val Overfit Warning (`spike_focal_basin_cal`):** On `Val-Cal-Ext 2024` (`HR=166`), `spike_focal_basin_cal` jumped to `69.88%` Recall @ `85.29%` Precision, but on untouched `Test All 2025–2026` (`HR=449`), Precision dropped **`-4.19 pp [-6.40, -1.94]`** (`84.64% -> 80.28%`, `ΔHR_Rec = +0.92 pp [-1.26, +3.20]`). Single-point `Rec@P85` optimization on modest validation counts overfits threshold noise — **hence retaining `V3.8.1_2300_Clean`**.

### D. Bootstrap CIs, Conformal Intervals, TreeSHAP & City/Seasonal Highlights
* **Weekly Paired Block-Bootstrap (`n_boot=500, block_len=7`, `V3.10_spike_focal_basin_cal - V3.8.1`):**
  * `Test All 2025–2026`: `d_hr_prec = -4.19 pp [-6.40, -1.94]`, `d_hr_rec = +0.92 pp [-1.26, +3.20]`, `d_hr_f1 = -0.97 pp [-2.75, +0.69]`, `d_macro_f1 = -0.35 pp [-1.01, +0.29]`, `d_r2 = -0.0007 [-0.0013, -0.0002]`, `d_rmse = +0.05 [+0.02, +0.10]`.
  * `Unseen-12B`: `d_hr_prec = -1.77 pp [-4.99, +1.21]`, `d_hr_rec = +1.60 pp [-1.47, +4.93]`, `d_hr_f1 = +0.45 pp [-2.26, +3.20]`, `d_macro_f1 = +0.11 pp [-0.82, +1.07]`.
* **Conformal Coverage (`Test All 2025–2026`):** `80%` half-width `±23.15 AQI` (`82.78%` empirical coverage), `90%` half-width `±36.61 AQI` (`91.39%` coverage).
* **Exact CatBoost TreeSHAP (`max_additivity_error_aqi = 0.000000`):** New `v310_*` nocturnal chemistry/slopes/dust account for **`7.64%`** of SHAP magnitude; top 5: `v38_aqi_21_22_exact (5.25)`, `v38_aqi_0022_minus_300 (5.24)`, `v38_max_conc_22_ratio (4.18)`, `cls_abs_dist_to_300 (3.00)`, `cls_dist_to_300 (2.66)`.
* **Seasonal & Key City Recall (`Test All 2025–2026`):** `Winter (276 HR)` `72.10%` (`Sens 97.83%`), `Post-Monsoon (109 HR)` `72.48%` (`Sens 98.17%`), `Summer (47 HR)` `14.89%` (`Sens 87.23%`), `Monsoon (17 HR)` `0.00%` (`Sens 41.18%`). **`Delhi (142 HR)` hits `R²=0.9084, Prec=90.85%, Rec=90.85%, Sens=100.00%`**; `Gurugram (133 HR)` `Rec=68.42%, Sens=97.74%`; `Talcher (47 HR)` `Rec=48.94%, Sens=97.87%`; `Amritsar (8 HR)` `R²=0.3422, Rec=0.00%, Sens=25.00%`; `Thiruvananthapuram (17 HR)` `R²=0.4154, Rec=0.00%, Sens=64.71%`.

---

## 5. Task 7 Scorecard & Additional Real-World Data Needed to Approach 85–90% Pooled Recall

| Metric (`Test All 2025–2026`, `23:00 IST`) | `V3.8.1_2300_Clean` | Best `V3.10` Variant | Target | Status |
| :--- | :---: | :---: | :---: | :---: |
| **General High-Risk Recall** | 62.58% | 63.70% *(79.9%P)* / 60.80% *(86.1%P)* | 85–90% | Not met nationally (**met in `Delhi`: `90.85%` @ `90.85%P`**) |
| **General High-Risk Precision** | 84.64% | **86.12%** (`Logit_MetaLR`) / **91.45%** (`P90`) | >=85% | **Met** (`Logit_MetaLR`, `P90`, `RT_Hybrid 87.34%`) |
| **Classification Accuracy** | 89.77% | 89.77% *(90.46% `Sep–Nov 2026`)* | >90% | Marginal miss (`-0.23 pp` pooled; met in `Sep–Nov`) |
| **Macro F1 / Balanced Accuracy** | 83.20% / 80.24% | 83.00% / 80.47% | >90% | Not met |
| **Regression R² / RMSE / MAE** | 0.8425 / 25.44 / 14.44 | 0.8441 / 25.31 / 14.23 (`V3.9`) | >0.90 / <20 / <12 | Not met pooled (**met in `Delhi R²=0.9096`**) |
| **Sensitive High-Risk Recall** | 94.21% | **94.65%** *(97.94% `Unseen-12B`)* | >=95% | Near target (`-0.35 pp` pooled; **met `Unseen-12B` & `Sep–Nov`**) |
| **PR-AUC** | 0.7985 | **0.7998** (`Hierarchical+BasinCal`) | >0.90 | Not met |

**What genuinely new inputs would move pooled `23:00 IST` recall toward `85%+` (beyond algorithmic tuning)?**
1. **Archived & Live Chemical-Transport `t+1` Forecasts (`>=2` years):** Historical `00Z`/`12Z` forecasts from **CAMS Global**, **IITM SAFAR/AQEWS (`4 km` WRF-Chem)**, and multi-year **FMI SILAM** (our short `Oct 15–Nov 8, 2026` `SILAM` test already boosted `RT-Hybrid` `R²` and `Prec=100%`).
2. **High-Resolution `t+1` Forecast BLH & Inversion Strength:** Multi-year archived NWP `boundary_layer_height`, `wind_speed_80m`, and `temperature_80m - temperature_2m` lapse rate issued strictly before `23:00 IST` (Open-Meteo `historical-forecast-api` lacks BLH before 2023–2024).
3. **`>=7` Consecutive Days of Incremental OGD `v39_cpcb_hourly_store` + Full-Day Refresh Coverage:** Solves Day-1 cold-start lags in `V3.9_RT_Snapshot_Hybrid` (`R² 0.8050 -> ~0.84+`) and addresses early-morning partial API refreshes (`3` vs `25` hubs observed `2026-12-19 06:30 IST`).
4. **Live Satellite Aerosol/Fire/Industrial Feeds:** Near-real-time `INSAT-3D/3DR` AOD, `NASA FIRMS` active fire detections for `2026+`, and continuous point-source emission proxies for coal/industrial belts (`Talcher`, `Brajrajnagar`, `Jorapokhar`).
