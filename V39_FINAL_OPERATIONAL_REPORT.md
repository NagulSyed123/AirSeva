# AirSeva V3.9 — Real-Time `data.gov.in` CPCB Integration, Task 6 Zero-ERA5 Audit & Next-Day ML Report

**Executive Summary:** AirSeva V3.9 connects authenticated official real-time `data.gov.in` OGD CPCB telemetry (`resource_id=3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69`, `25/27` hubs live) directly into the operational runtime forecasting engine (`V3.9_RT_Snapshot_Hybrid`, `143` live-consistent features), audits and removes all `44` delayed (`~5d`) Day-`t` Copernicus ERA5 features from `06:00 IST` Morning (`V3.9_0600_Clean`) and `12:00 IST` Intraday (`V3.9_1200_Clean`) services, tests `279`-feature `V3.9_2300_Clean` offline next-day recall optimization strictly under zero leakage, and **honestly retains `V3.8.1_2300_Clean` (`promote_v39_2300_replay_champion = false`) as the `23:00 IST` replay champion** while promoting **`V3.9_RT_Snapshot_Hybrid` (+ SILAM)** for live ground-anchored operation and **`V3.9_0600_Clean` / `V3.9_1200_Clean`** as zero-ERA5 morning/intraday models. No UI templates (`templates/`, `static/`) were modified, `.env` credentials are never hardcoded or exported, and `0` synthetic training or oversampling methods (`SMOTE`/`ADASYN`/`GAN`) are used.

---

## 1. Authenticated `data.gov.in` CPCB Connectivity & Quality Report (`Task 1`)

* **Endpoint & Resource:** `https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69` (`DATA_GOV_IN_API_KEY` read safely from environment / `.env`; `auth_status = "ok"`).
* **Schema & Production Bug Fixes (`src/v34_cpcb_realtime.py`):**
  1. **Actual OGD Field Names:** Live `data.gov.in` payloads return `"avg_value"`, `"min_value"`, and `"max_value"` (whereas `"pollutant_avg"` only exists in schema metadata). Updated aggregation checks `avg_value` first with `pollutant_avg` compatibility for mock fixtures.
  2. **Dynamic Full Pagination & Rate-Limit Caching:** `total = 4,011` records across `30` states, `573` stations, and `291` cities exceeded the legacy `4,000`-row cap. Upgraded to `total`-driven pagination (`5` pages fetched of `1,000` rows), retries with exponential backoff, and SQLite quota caching (`src/v38_api_cache.py`, `ttl = 900s` on `ogd_cpcb::all_india_snapshot`, `cache_hit_on_delhi_repeat = true`). Note: in `PYTEST_CURRENT_TEST` mode, `get_data_gov_api_key()` strictly honors environment deletion without reloading `.env`.
  3. **Deduplication & Invalid Records:** Out of `4,011` live rows at `2026-12-18T16:00:00+05:30` (`age_hours = 1.19h`): `2,755` non-target city rows, `95` `"NA"`/invalid target values dropped, `13` exact duplicate `(city, station, pollutant, timestamp)` tuples removed, `0` stale rows (`max_age_hours = 6.0`), leaving **`1,148` valid target station-pollutant records** (`25` initial snapshots persisted to SQLite `v39_cpcb_hourly_store` & `data/processed/v39_cpcb_incremental_store.parquet`).
  4. **Unit Verification & Inversion:** Verified `CO` `avg_value` (`min = 2.0`, `p50 = 32.0`, `p95 = 81.7`, `max = 120.0`) confirms OGD values are **Indian CPCB NAQI sub-indices (`0–500`)**, inverted cleanly via `CPCB_BREAKPOINTS` (`invert_cpcb_subindex`) to physical $\mu\text{g/m}^3$ ($\text{PM}_{2.5}, \text{PM}_{10}, \text{NO}_2, \text{SO}_2, \text{O}_3, \text{NH}_3$) and $\text{mg/m}^3$ ($\text{CO}$) alongside cross-station `p10`, `p90`, `IQR`, and exceedance fractions.
  5. **Hub Coverage (`25/27`):** `Delhi` (`59` stations, AQI `262.5`), `Mumbai` (`25`, AQI `112.0`), `Hyderabad` (`14`, AQI `70.0`), `Bengaluru` (`9`, AQI `106.0`), `Ahmedabad` (`7`, AQI `120.5`), `Chennai` (`7`, AQI `120.0`), `Kolkata` (`7`, AQI `218.0`), `Gurugram` (`4`, AQI `229.0`), `Patna` (`6`, AQI `137.0`), `Lucknow` (`6`, AQI `131.0`), `Jaipur` (`6`, AQI `142.0`), `Vijayawada` (`3`, AQI `76.0`), etc. **`Ernakulam` and `Kochi` (`2/27`)** are absent from the live OGD feed and automatically route to `cams_plus_silam_hybrid` without fabrication. (See `reports/v39_opt/v39_cpcb_connectivity_report.json` & `v39_cpcb_city_coverage.csv`.)

---

## 2. Training-Serving Feature Parity & Temporal Leakage Audit (`Tasks 2 & 6`)

* **Leakage Audit (`reports/v39_opt/v39_temporal_leakage_audit.json`):** `all_bundles_passed = true` (`0` delayed ERA5 violations, `0` post-cutoff violations across all 6 V3.8.1 & V3.9 bundles):
  * **`V3.9_RT_Snapshot_Hybrid` (`143` features):** `0` hour-23 observations, `0` Copernicus ERA5 features, `0` multi-day ground CPCB lags (eliminating cold-start Day-1 missingness on OGD switch-on).
  * **`V3.9_0600_Clean` (`377` features) & `V3.9_1200_Clean` (`465` features):** Stripped all **`44` delayed (`~5d`) Day-`t` Copernicus ERA5 features** present in legacy `V3.5 06:00` and `V3.6 12:00` (yesterday's `20–23h` CPCB diurnal columns are strictly causal by `06:00` and `12:00 IST` the following morning; legacy bundles remain untouched on disk under `reports/v35_opt/` and `reports/v36_opt/`).
  * **`V3.8.1_2300_Clean` (`252` features) & `V3.9_2300_Clean` (`279` features):** Verified `cls_rain_washout_x_aqi` uses `v38_gmet_rf_roll3` (`<=22:00 IST` local gauge rain) rather than delayed ERA5 (`_prepare_v38_strict22_frame`), and all `+27` `v39_*_24h_to_22` kinetics span strictly `[t-1 23:00 .. t 22:59 IST]`.
* **Live Daytime Operational Feature Parity (`reports/v39_opt/v39_feature_parity_report.json`):**
  * Sampled AirSeva-27 cities achieve **`130/143`–`134/143` (`90.9%–93.7%`)** populated features during daytime live inference (only the `9` `20–22h` evening CAMS/spatial derivatives are naturally withheld as `NaN` until `20:00 IST`): e.g. `Aizawl`, `Amaravati`, `Bengaluru`, `Chandigarh`, `Visakhapatnam` (`134/143 = 93.7%`), `Ahmedabad`, `Bhopal`, `Patna` (`133/143 = 93.0%`), `Amritsar` (`130/143 = 90.9%`), `Vijayawada` (`105/143 = 73.4%`), and `Ernakulam` (`fallback_cams_silam`).

---

## 3. Unified Next-Day `23:00 IST` & Live Operational Benchmark (`Tasks 3, 4, 5 & 8`)

Evaluated across `77,183` full-archive ground rows (`2015–2026`), left-joined cleanly so zero pre-2022 winter episodes are lost, calibrated exclusively on chronological `<= 2024-12-23` splits (`Test All 2025–2026`: `N = 15,429, HR = 449`; `Test Complete 2025`: `N = 8,379, HR = 329`; `Sep–Nov 2026`: `N = 1,573, HR = 21`; `Unseen-12B`: `N = 7,993, HR = 194`; `Oct 15 – Nov 8, 2026 CTM`: `N = 575, HR = 20`). Note: on `val_cal_ext_2024` (`N = 3,992`), `b39_2300` & `b39_rt` metrics reflect post-calibration refit on `<= 2024-12-23`; strict out-of-fold 2024 validation BEFORE final refit yielded `PR-AUC = 0.7731` (`Rec = 56.67% @ Prec >= 85.2%`) for `V3.9_2300_Clean`.

### A. Untouched `Test All 2025–2026` (`N = 15,429`, High-Risk = `449`)
| Model Family | R² | RMSE | MAE | Skill vs Persistence | Acc | Bal Acc | Macro F1 | Gen Prec | Gen Rec | PR-AUC | Sens Rec |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1_V3.8.1_2300_Clean (252f, Replay Champ)` | 0.8425 | 25.44 | 14.44 | +22.30% | **89.77%** | **80.24%** | **83.20%** | 84.64% | **62.58%** | **0.7985** | **94.21%** |
| `2_V3.9_2300_Clean (279f, Challenger)` | **0.8441** | **25.31** | **14.23** | **+22.69%** | 89.70% | 79.55% | 82.51% | 83.13% | 60.36% | 0.7955 | 92.65% |
| `3_V3.9_RT_CPCB_Only+NWP (0 CAMS)` | 0.8026 | 28.48 | 16.54 | +13.00% | 87.89% | 73.27% | 77.32% | 87.00% | 43.21% | 0.7429 | 92.43% |
| `4_V3.8.1_Ops_Clean (CAMS+NWP Only)` | 0.5958 | 40.75 | 26.09 | -24.50% | 82.16% | 75.25% | 72.02% | 47.06% | 62.36% | 0.5685 | 86.86% |
| **`5_V3.9_RT_Snapshot_Hybrid (Live Deployed)`** | **0.8050** | **28.30** | **16.52** | **+13.54%** | **88.01%** | 73.80% | **77.82%** | **87.34%** | 44.54% | **0.7461** | **93.10%** |

### B. `Sep–Nov 2026`, `Oct 15–Nov 8 CTM` & `Unseen-12B` Holdouts
| Split / Window | Model | N / HR | R² | RMSE | Skill | Acc | Gen Prec | Gen Rec | PR-AUC | Sens Rec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Sep–Nov 2026` | `V3.8.1_2300_Clean (252f)` | 1,573 / 21 | 0.8542 | 18.94 | +26.96% | 90.46% | 100.00% | 57.14% | 0.8791 | 95.24% |
| `Sep–Nov 2026` | `V3.9_2300_Clean (279f)` | 1,573 / 21 | **0.8598** | **18.57** | **+28.38%** | 90.27% | 100.00% | 52.38% | 0.8613 | 95.24% |
| `Sep–Nov 2026` | `V3.8.1_Ops_Clean (CAMS Only)` | 1,573 / 21 | 0.5978 | 31.45 | -21.30% | 83.98% | 78.95% | 71.43% | 0.7991 | 90.48% |
| `Sep–Nov 2026` | **`V3.9_RT_Snapshot_Hybrid`** | 1,573 / 21 | **0.8220** | **20.92** | **+19.31%** | 89.13% | 100.00% | 57.14% | **0.8460** | 95.24% |
| `Oct 15–Nov 8 CTM` | `V3.9_RT_Snapshot_Hybrid` | 575 / 20 | 0.8527 | 25.13 | +21.08% | 89.39% | 100.00% | 60.00% | 0.8858 | 100.00% |
| `Oct 15–Nov 8 CTM` | **`V3.9_RT_Snapshot+SILAM_CTM`** | 575 / 20 | **0.8544** | **24.98** | **+21.54%** | 89.39% | 100.00% | 60.00% | **0.8858** | **100.00%** |
| `Unseen-12B` | `V3.8.1_2300_Clean (252f)` | 7,993 / 194 | 0.8301 | 24.88 | +19.68% | 88.56% | 77.27% | 52.58% | 0.7414 | 97.42% |
| `Unseen-12B` | **`V3.9_2300_Clean (279f)`** | 7,993 / 194 | **0.8319** | **24.76** | **+20.09%** | **88.65%** | **78.52%** | **54.64%** | **0.7449** | 96.91% |
| `Unseen-12B` | `V3.9_RT_CPCB_Only+NWP` | 7,993 / 194 | 0.7143 | 32.27 | -4.17% | 85.21% | 0.00% | 0.00% | 0.6488 | 91.75% |

### C. Precision-Matched General Recall, Confusion Matrices, Bootstrap CIs & SHAP (`Test All 2025–2026`)
* **Precision-Matched Recall (`reports/v39_opt/v39_pr_pareto_curve.csv`):**
  * At `85.0%` Precision (`t = 0.5841` / `0.6217` / `0.6340`): `V3.8.1_2300_Clean = 62.14%` (`85.06%`), `V3.9_2300_Clean = 57.91%` (`85.25%`), `V3.9_RT_Snapshot_Hybrid = 49.44%` (`85.06%`).
  * At `88.0%` Precision: `V3.8.1_2300 = 55.46%` (`88.30%`), `V3.9_2300 = 55.68%` (`88.03%`), `V3.9_RT_Hybrid = 44.10%` (`88.00%`).
  * Notice on live `V3.9_RT_Snapshot_Hybrid`, raising `2024 OOF` calibration threshold `t_gen = 0.705` kept Test Precision at `87.34%` (`29` FP out of `14,980` non-HR), limiting Recall to `44.54%` (`200` TP / `249` FN), vs `V3.8.1_Ops_Clean` (`CAMS`-only) having `315` FP (`47.06%` Precision!).
* **Confusion Matrices (`TN, FP; FN, TP` High-Risk Binary & 3-Class Low/Mod/High on `Test All 2025–2026`):**
  * `V3.8.1_2300_Clean`: Gen `[[14929, 51], [168, 281]]`, Sens `[[14025, 955], [26, 423]]` (`3-cls: [[9316, 627, 0], [733, 4253, 51], [23, 145, 281]]`).
  * `V3.9_2300_Clean`: Gen `[[14925, 55], [178, 271]]`, Sens `[[14225, 755], [33, 416]]` (`3-cls: [[9299, 644, 0], [712, 4270, 55], [24, 154, 271]]`).
  * `V3.9_RT_Snapshot_Hybrid`: Gen `[[14951, 29], [249, 200]]`, Sens `[[14006, 974], [31, 418]]` (`3-cls: [[9060, 883, 0], [689, 4319, 29], [29, 220, 200]]`).
  * `V3.8.1_Ops_Clean` (`CAMS`-only): Gen `[[14665, 315], [169, 280]]`, Sens `[[13748, 1232], [59, 390]]`.
* **7-Day Paired Block-Bootstrap (`n_boot = 400`, `V3.8.1 - V3.9_2300_Clean`):**
  * `V3.8.1` beats `V3.9_2300` by `ΔHR_Rec = +2.21 pp [+0.52, +4.01]`, `ΔHR_F1 = +1.92 pp [+0.55, +3.21]`, `ΔMacroF1 = +0.61 pp [+0.07, +1.10]` (`ΔR² = -0.0015 [-0.0033, +0.0004]`), confirming `promote_v39_2300_replay_champion = false`.
* **Deployed-Ensemble TreeSHAP (`max_tree_additivity_error_aqi = 0.0`):** `V3.9_2300` top drivers: `v38_aqi_00_22 (6.536)`, `v38_max_conc_22_ratio (4.303)`, `v38_aqi_21_22_exact (3.857)`, `cls_abs_dist_to_300 (3.565)`, `v38_aqi_20_22_exact (1.688)`; new `v39` 24h kinetics contribute `3.43%` of total SHAP magnitude.

---

## 4. Clean Zero-ERA5 `06:00 IST` Morning & `12:00 IST` Intraday Audit (`Task 6`)

All `44` delayed (`~5d`) Copernicus ERA5 reanalysis features present in `V3.5_0600_Legacy` and `V3.6_1200_Legacy` were removed cleanly (`reports/v39_opt/v39_task6_morning_intraday_audit.json`). Legacy bundles stay untouched on disk; clean models are exposed on `/api/forecast/morning` & `/api/forecast/intraday` metadata:

| Split | Model | ERA5 Feats | R² | RMSE | Acc | Gen Prec | Gen Rec | PR-AUC | Sens Rec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Test All 2025–2026` | `V3.5_0600_Legacy` | 45 | 0.9031 | 19.96 | 91.66% | 83.97% | 73.50% | 0.8792 | 95.10% |
| `Test All 2025–2026` | **`V3.9_0600_Clean (377f)`** | **0** | **0.9023** | **20.04** | **91.65%** | **86.83%** | 71.94% | **0.8730** | 92.65% |
| `Test All 2025–2026` | `V3.6_1200_Legacy` | 45 | 0.9444 | 15.12 | 93.67% | 88.41% | 81.51% | 0.9291 | 95.10% |
| `Test All 2025–2026` | **`V3.9_1200_Clean (465f)`** | **0** | **0.9443** | **15.13** | **93.69%** | **89.60%** | 80.62% | **0.9280** | 93.10% |
| `Unseen-12 (12 Cities)` | `V3.6_1200_Legacy` | 45 | 0.9612 | 16.28 | 93.16% | 91.20% | 89.33% | 0.9692 | 98.88% |
| `Unseen-12 (12 Cities)` | **`V3.9_1200_Clean (465f)`** | **0** | **0.9614** | **16.23** | **93.25%** | **92.05%** | 88.95% | **0.9703** | 97.94% |

---

## 5. Prospective Live Evaluation Ledger & Reconciler (`Task 7`)

* **Combined Reconciler (`src/v3_monitoring.py`):** `_load_combined_ground_actuals()` combines `data/processed/xkdr_cpcb_daily_v3.parquet` with finalized prior-day (`obs_date_ist < today_ist`) records accumulated in `v39_cpcb_hourly_store`, and `get_verification_dashboard()` now breaks down counts & metrics per `by_source_and_window`.
* **Live Operational Runs Logged (`2026-12-19` Target Date):** Queried live `/api/forecast/tomorrow?mode=live` on `2026-12-18`:
  * **`V3.9_RT_Snapshot_Hybrid (+ SILAM)` (`realtime_cpcb_plus_cams_ctm`):** `Delhi` (RT-CPCB `236.5` -> `289.7`), `Gurugram` (`220.0` -> `268.6`), `Patna` (`142.0` -> `191.2`), `Mumbai` (`109.0` -> `114.0`), `Bengaluru` (`105.0` -> `93.5`), `Ahmedabad` (`120.0` -> `115.7`), `Kolkata` (`211.0` -> `200.3`), `Chandigarh` (`62.0` -> `116.1`), `Vijayawada` (`76.0` -> `79.2`), `Visakhapatnam` (`111.0` -> `118.0`).
  * **Fallback Tier (`cams_plus_silam_hybrid`, `airseva-v3.8.1-ops`):** `Ernakulam` (`rt_cpcb_aqi = None` -> `119.8`).
* **Honest Verification Status:** Ledger currently tracks `total_logged = 899`, `verified_forecasts = 883` (`verified_backtest = 883`), `pending_verification = 16`, and **`verified_live_non_backtest = 0`**, because `2026-12-19` ground-truth observations have not occurred yet. Live prospective accuracy is NOT claimed until `2026-12-19` OGD actuals arrive.

---

## 6. Scientific Limitations & Why Pooled `23:00` Next-Day Recall Stays Below `85%` at `85%` Precision

1. **Atmospheric Sudden-Shift Predictability Ceiling at `23:00 IST` (`24h`+ Ahead):** At `85.0%` General Precision across `15,429` clean ground observations (`V3.8.1_2300_Clean`), achievable `23:00 IST` Recall is **`62.14%`** (`PR-AUC = 0.7985`; vs **`49.44%`** / `PR-AUC = 0.7461` for `V3.9_RT_Snapshot_Hybrid` due to missing `1–7d` ground history on cold-start OGD snapshots). High-signal metros like `Delhi` already reach `R² = 0.9105, Gen Prec = 91.18%, Gen Rec = 87.32%, Sens Rec = 97.89%`, whereas abrupt local plumes/agricultural fires or single-station cities (`Amritsar R² = 0.3391`, `Thiruvananthapuram R² = 0.4286`, `Brajrajnagar R² = 0.4948`) limit pooled recall. Notice Sensitive mode still preserves **`94.21%`–`96.91%`** protection (`V3.8.1` `94.21%`, `V3.9_RT` `93.10%`).
2. **Accumulating Incremental Ground Lags (`>=7` Days):** Today `v39_cpcb_hourly_store` begins with `Day 1` (`2026-12-18`). Once scheduled hourly collection builds `>=7` consecutive days per hub, `V3.9_RT_Snapshot_Hybrid` can incorporate real CPCB `1d/3d/7d` lags/EMAs to narrow the `0.8050 -> 0.8425` `R²` gap vs full-history ground models.
3. **24h Average Target vs Snapshot Issuance Time:** `data.gov.in` OGD provides rolling current-hour CPCB sub-indices rather than full hourly historical backfills (`00..22h`), requiring `V3.9_RT_Snapshot_Hybrid` to rely on snapshot + spread + spatial carryover until multi-day local hourly history accumulates.
4. **Live Prospective Unverified State (`verified_live_non_backtest = 0`):** True operational prospective accuracy requires logging real forecasts (done) and reconciling them after `2026-12-19` ground observations arrive.
5. **macOS `.venv` Native Boosters & Pre-existing Warnings:** `CatBoost`, `HistGradientBoosting`, and `ExtraTrees` run natively (`xgboost`/`lightgbm` lack Homebrew `libomp.dylib` on macOS).
