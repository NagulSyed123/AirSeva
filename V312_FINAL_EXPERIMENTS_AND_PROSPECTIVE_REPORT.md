# AirSeva V3.12 — Copernicus ADS CAMS Experiments, Residual ΔAQI Challenger & Prospective Shadow Evaluation

> **Governance Decision:** Tuning on the `2025–2026` historical development benchmark is **frozen**. **`V3.8.1_2300_Clean`** remains the **active Champion** (`champion_replaced = false`). **`V3.12_Residual_Challenger` (`Blend50_ResCAMS_Exc25`)** is frozen strictly as a **shadow Challenger** running side-by-side at identical forecast cutoffs. Existing UI (`templates/`, `static/`) is preserved untouched.

---

## 1. Dataset Acquisition & Temporal Integrity Audits

### 1.1 Copernicus ADS `cams-global-atmospheric-composition-forecasts` (`00Z t+1` India Subset)
- **Script:** [`scripts/download_v312_cams_ads.py`](scripts/download_v312_cams_ads.py) (`--profile lean`, `time=['00:00']`, `area=[33.0, 71.0, 7.5, 94.0]` covering 27 supported + 12 unseen cities; paused safely with zero data deleted).
- **Coverage (`data/processed/cams_ads_chunks/`, `42` valid Parquet chunks):**
  - `sfc`: **`20/20` quarters (`2022-01-01 .. 2026-11-07`, `100.0%`, `0` missing dates)**, `207,324` rows, `unique_ref_utc_hours = [0]`, `non_t1_rows = 0`.
  - `ml137`: **`19/20` quarters (`94.86%`; `2022Q2` genuinely `NaN`)**, `262,236` rows, `unique_ref_utc_hours = [0]`, `non_t1_rows = 0`.
  - `3-lead [21,33,39]` vs `8-lead [21..42]` fidelity check on `sfc_2025_04.parquet`: `r = 0.99279–0.99495`.
  - Daily processed table: `data/processed/v312_cams_ads_00z_daily_t1.parquet` (`69,108 × 131`, `39` cities).
  - Dissemination caveat: ADS records `forecast_reference_time = 00:00 UTC`, not wall-clock receipt time; pre-`23:00 IST` availability (`~12:30–14:30 IST`) relies on ECMWF dissemination SLA.

### 1.2 Pipeline Audits & Fixes (`src/v312_cams_ads_features.py`, `src/v3_monitoring.py`)
1. Locked `load_merged_3h_chunks()` to quarterly `sfc_YYYYQ#.parquet` / `ml137_YYYYQ#.parquet` regex (prevents mixing `sfc_2025_04` 9-lead with 3-lead chunks).
2. Preserved genuine `NaN` in `cads_o3_is_dominant` and `cads_o3_minus_pm_sub` (`0` bogus `NaN → 0.0` coercions when `ml137` is absent) and added `cads_has_ml137`.
3. Fixed nonexistent default `ground_o3_col="v38_o3_00_22"` → `"v38_o3_max8h_00_22"`.
4. Replaced gap-unsafe row `shift(2)` / `rolling(3)` with **calendar-verified `pd.merge_asof` (`Target_Date_h1 <= Date - 1 day`)** and `rolling("3D")`.
5. Replaced irregular-gap unweighted `rolling(2)` (`ml137` `[9,3,6]h`, `sfc` `[12,6]h`) with hourly-interpolated `cads_o3_interp8h_est`, `cads_co_interp8h_est`, and trapezoidal `cads_*_tw_mean` (`float64` weighted sums).
6. **Adversarial future-perturbation test (`cutoff = 2025-04-14`):** `leaked_cols = {}` (bit-for-bit clean).
7. **Baseline sensitive recall mismatch fixed:** `run_v312_pm25_onset_init.py` evaluated `s38['p_gen'] >= 0.025` (`91.98%`, `FAR = 4.66%`) instead of frozen `V3.8.1`'s `s38['p_sen'] >= 0.025` (**`94.21%`, `FAR = 6.38%`**).
8. **Three-class paired 7-day block bootstrap fixed** (`_paired_3class_block_bootstrap` in `scripts/run_v312_opt1_o3_pm25_onset.py`).
9. **Legacy `O3_roll_3d` audit:** Verified `O3_roll_3d` in `airseva_v38_nextday22_supervised.parquet` includes Day-`t` hour-`23` (`MAE = 0.245` vs `4.010`), confirming why `b38` correctly relies only on clean `<=22:59 IST` ozone features (`v38_o3_max8h_00_22`, `v38_o3_12_17`, `v38_o3_20_22`, `O3_lag_1`).
10. **Reconciliation completeness guard fixed in `src/v3_monitoring.py`:** `_load_combined_ground_actuals()` now enforces `HAVING COUNT(DISTINCT obs_hour_ist) >= 16` so direct `POST /api/monitoring/reconcile` calls cannot verify predictions against partial-day snapshots.

---

## 2. Frozen Development Benchmark Experiments (`2025–2026`, NOT Fresh Independent Tests)

> **Validation Protocol:** All calibration (`sig_v`, Platt) used `Val-Opt 2024` (odd months, `d ≤ 23`); thresholds (`t_gen` at `Prec ≥ 85.2%`, `t_sens` at `Rec ≥ 95%`) and conformal half-widths used `Val-Cal-Ext 2024` (even months + Dec, `d ≤ 23`, `N = 5,034`, HR = `166`). **`2025–2026` (`N = 15,429`, HR = `449`) and `Unseen-12B` (`N = 7,993`, HR = `194`) are strictly development benchmarks.**

### 2.1 Experiment A — Initial PM₂.₅-Onset Evaluation (`reports/v312_cams_ads/v312_init_*.csv`)

**PM₂.₅ `> 120 µg/m³` & Onset (`t0 ≤ 120 → t+1 > 120`)**

| Split | Model | PM₂.₅ R² | RMSE | `>120` PR-AUC | Onset PR-AUC | Onset Rec (Gen / Sens) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `test_all_2025_2026` | `PM25_Base_NoCAMS_22_23` | 0.8146 | 14.04 | 0.8176 | 0.4905 | 28.38% / 79.05% |
| `test_all_2025_2026` | `PM25_PlusCAMS_CausalBias_22_23` | 0.8226 | 13.73 | 0.8308 | **0.5217** | 21.62% / 77.03% |
| `test_all_2025_2026` | `PM25_FullHist_CAMS_CausalBias_15_23` | **0.8310** | **13.40** | 0.8305 | 0.4956 | 25.68% / 75.00% |
| `unseen12b_2025_2026` | `PM25_Base_NoCAMS_22_23` | 0.8384 | 11.62 | 0.7389 | 0.3661 | 7.14% / 71.43% |
| `unseen12b_2025_2026` | `PM25_FullHist_CAMS_CausalBias_15_23` | **0.8519** | **11.12** | 0.7603 | 0.3894 | 19.05% / 75.00% |

**AQI Summary (`test_all_2025_2026`, `N = 15,429`, HR = `449`):** `V3.8.1_2300_Clean` (`R² 0.8425, RMSE 25.44, Prec 84.64%, Rec 62.58%, PR-AUC 0.7985, Rec@P85 62.14%`) vs `V3.12_Init_Blend_CausalBias` (`R² 0.8467, RMSE 25.10, Prec 85.02%, Rec 61.92%, PR-AUC 0.8042, Rec@P85 62.14%`). *(Note: Init script's `sens_recall` column reflected the fixed `p_gen >= 0.025` bug described in §1.2.7.)*

### 2.2 Experiment B — Option 1: Physical O₃ Regressor + PM₂.₅-Onset Specialist (`reports/v312_cams_ads/opt1/`)

**Ozone (`O3_max8h`, `µg/m³`) — Dev Benchmark `2025–2026` (`N = 15,166`, `>208 µg/m³` positives = `19`)**

| Model | R² | RMSE | MAE | Pearson r | `>168` PR-AUC | `>208` PR-AUC | `>208` Hits (`p ≥ 0.10`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `O3_Base_NoCAMS_15_23` | 0.7960 | 11.00 | 5.98 | 0.8932 | **0.3932** | 0.3217 | 0 / 19 |
| `O3_PlusCAMS_22_23` | 0.7942 | 11.05 | **5.86** | 0.8919 | 0.1760 | 0.2084 | 0 / 19 |
| `O3_FullHist_CAMS_15_23` | **0.8024** | **10.83** | 5.89 | **0.8967** | 0.3541 | **0.3307** | 0 / 19 |

- **Key finding on `19` O₃-driven HR events (`v312_opt1_o3_hr19_cases.csv`):** All `19` had `p_o3_gt208 = 0.0` (`o3_hr_tp = 0/19`), explaining why the `2025–2026` `38×` ozone tail regime shift remains unrecoverable from `00Z` CAMS `3h` coarse surface averages (e.g., Brajrajnagar `2025-05-31`: actual `357.41 µg/m³` vs CAMS `cads_o3_interp8h_est = 185.20 µg/m³`).
- **PM₂.₅-Onset Specialist (`dev_bench_2025_2026`, `N_at_risk = 14,606, pos = 148`):** `Onset_Specialist_CAMS` lifted PR-AUC **`0.4694 → 0.4930`** (`Rec@FAR=0.5%`: `43.24% → 44.59%`, `Prec = 50.00%`; `Unseen-12B`: `0.3696 → 0.3861`).
- **Combined AQI (`V3.12_Opt1_Combined`, `t_gen = 0.62`):** `Dev 2025–2026` `R² = 0.8465`, `RMSE = 25.11`, `Prec = 87.46%`, `Rec = 59.02%`, `PR-AUC = 0.8026`, `Sens Rec = 93.32% (FAR 5.19%)`, `Rec@P85 = 62.14%` (identical to `V3.8.1`).

### 2.3 Experiment C — Controlled Residual ΔAQI (`ΔAQI = Tomorrow_AQI − v38_aqi_00_22`, `reports/v312_cams_ads/residual_exp/`)

**Fixed defaults (`CatBoost 900` + `HistGB 450`, `55/45` blend; `Base = 89`, `+CAMS_Changes = 126`, zero tuning, zero SMOTE).**

| Split | Model | R² | RMSE | MAE | `delta_r` | `up40` RMSE (Dir%) | `dn40` RMSE (Dir%) | `big40` RMSE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dev_bench_2025_2026` | `V3.8.1_2300_Clean` | 0.8425 | 25.44 | 14.44 | 0.6327 | 75.19 (87.65%) | 51.26 (85.03%) | 64.66 |
| `dev_bench_2025_2026` | `Res_Base_NoCAMS_15_23` | 0.8342 | 26.10 | 14.90 | 0.6051 | 78.06 (87.04%) | 55.30 (84.64%) | 67.94 |
| `dev_bench_2025_2026` | `Res_PlusCAMS_15_23` | 0.8402 | 25.63 | 14.58 | 0.6253 | 76.20 (87.78%) | 53.79 (84.11%) | 66.25 |
| `dev_bench_2025_2026` | `Res_PlusCAMS_JumpWt_15_23` | 0.8356 | 25.99 | 15.21 | 0.6236 | **73.56** (88.40%) | 52.24 (83.72%) | 64.07 |
| `dev_bench_2025_2026` | **`Blend50_V381_Plus_ResCAMS`** | **0.8457** | **25.18** | **14.22** | **0.6412** | 75.39 (88.40%) | 51.89 (**85.16%**) | 65.02 |
| `dev_bench_2025_2026` | `Blend50_V381_Plus_ResJumpWt` | 0.8442 | 25.30 | 14.47 | 0.6403 | 74.05 (**88.89%**) | **51.08** (84.64%) | **63.91** |
| `dev_unseen12b_2025_2026` | `V3.8.1_2300_Clean` | 0.8301 | 24.88 | 16.22 | 0.6044 | 61.24 (88.39%) | 49.48 (85.17%) | 55.80 |
| `dev_unseen12b_2025_2026` | `Res_Base_NoCAMS_15_23` | 0.8248 | 25.27 | 16.43 | 0.5829 | 63.34 (88.17%) | 52.36 (84.04%) | 58.23 |
| `dev_unseen12b_2025_2026` | `Res_PlusCAMS_15_23` | 0.8303 | 24.87 | 16.60 | 0.6211 | 57.95 (91.83%) | 52.14 (82.70%) | 55.19 |
| `dev_unseen12b_2025_2026` | `Res_PlusCAMS_JumpWt_15_23` | 0.8209 | 25.55 | 17.44 | 0.6203 | **55.13** (**92.04%**) | 50.19 (82.92%) | **52.77** |
| `dev_unseen12b_2025_2026` | **`Blend50_V381_Plus_ResCAMS`** | **0.8365** | **24.42** | **16.03** | 0.6279 | 59.16 (89.89%) | 50.26 (85.17%) | 54.99 |

**High-Risk (`>300`) Classification (`dev_bench_2025_2026`, `N = 15,429`, HR = `449`)**

| Model | `t_gen` | Acc | BalAcc | Macro F1 | Prec | Rec | PR-AUC | Sens Rec (FAR) | Rec @ P85 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V3.8.1_2300_Clean` (Champion)** | 0.570 | 89.77% | 80.24% | 83.20% | 84.64% | 62.58% | 0.7985 | **94.21%** (6.38%) | 62.14% |
| **`Blend50_ResCAMS_Exc25` (Challenger)** | 0.576 | **89.80%** | **80.55%** | **83.49%** | **85.33%** | **63.47%** | 0.8040 | 93.10% (**5.18%**) | 63.47% |
| `Blend50_ResCAMS_Exc40` | 0.566 | 89.77% | 80.51% | 83.29% | 83.82% | **63.47%** | **0.8058** | 93.10% (**5.18%**) | 63.25% |
| `Blend50_ResJumpWt_Exc25` | 0.572 | **89.80%** | 80.54% | 83.46% | 85.07% | **63.47%** | 0.8046 | 93.10% (**5.18%**) | **63.70%** |

**Paired 7-Day Block Bootstrap (`n_boot = 2,000`, `Blend50_ResCAMS_Exc25 − V3.8.1`):**
- `Dev 2025–2026`: `d_r2 = +0.0034 [+0.0013, +0.0054]`, `d_rmse = −0.28 [−0.44, −0.10]`, `d_acc = +0.04 [0.00, +0.08]`, `d_bal_acc = +0.36 [0.00, +0.77]`, `d_macro_f1 = +0.31 [0.00, +0.64]`, `d_hr_prec = +0.53 [−0.49, +1.59]`, `d_hr_rec = +1.05 [0.00, +2.28]`, `d_hr_f1 = +0.88 [0.00, +1.81]`.
- `Unseen-12B Dev`: `d_r2 = +0.0066 [+0.0034, +0.0099]`, `d_rmse = −0.48 [−0.71, −0.24]`, `d_hr_prec = +1.76 [+0.17, +4.27]`, `d_hr_rec = +1.62 [−0.69, +3.80]`.

**Honest Conclusion:** Pooling Day-`t` CPCB + daily NWP + `00Z` CAMS hits a physical ceiling around **`~63.5%` HR recall at `≥85%` precision**. Further optimization against `2025–2026` is permanently halted.

---

## 3. Frozen Champion vs Shadow Challenger Registry

| Role | Model Version | Bundle Path | SHA-256 (prefix) | Thresholds (`t_gen` / `t_sens`) | `Val-Cal-Ext 2024` q80 / q90 |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Champion** | `V3.8.1_2300_Clean` | `reports/v38_opt/v38_2300_bundle.joblib` | `a83adb99325ac40f` | `0.5700 / 0.0250` | `±23.14 / ±37.36` |
| **Challenger** | `V3.12_Residual_Challenger (Blend50_ResCAMS_Exc25)` | `reports/v312_cams_ads/residual_exp/v312_res_challenger_bundle.joblib` | `4e7ce16298d91d93` | `0.5760 / 0.0410` | `±22.25 / ±35.94` |

- Manifest: [`reports/v312_cams_ads/residual_exp/v312_challenger_manifest.json`](reports/v312_cams_ads/residual_exp/v312_challenger_manifest.json)
- `Val-Cal-Ext 2024` reproduction (`freeze_v312_challenger_bundle.py`): `R² = 0.8714`, `RMSE = 24.65`, `MAE = 15.01`, `HR Prec = 85.25%`, `HR Rec = 62.65%`, `Sens Rec = 95.18%`, `sig_v = 24.5591`.

---

## 4. Activated Prospective Data Collection & Paired Shadow Evaluation

- **Engine:** [`src/v312_prospective_eval.py`](src/v312_prospective_eval.py) + CLI [`scripts/run_v312_prospective_cycle.py`](scripts/run_v312_prospective_cycle.py) + hourly hook in [`src/v311_continuous_collector.py`](src/v311_continuous_collector.py).
- **Read-only API:** `GET /api/prospective/comparison` (returns `live_prospective_verified_only` strictly separated from `dev_benchmark_2025_2026_reference`).
- **Tables & Mirrors:**
  - `v312_prospective_shadow_log` (SQLite, `UNIQUE(issue_date_ist, target_date_ist, city, cutoff_tag)`) + `data/processed/v312_prospective_shadow_log.parquet`.
  - Dual immutable entries logged in `v3_predictions` (`is_backtest = 0`, `model_version = 'V3.8.1_2300_Clean_Champion'` and `'V3.12_Residual_Challenger'`, identical `prediction_timestamp`, `forecast_date`, and `service_window`).
- **Strict Cutoff & Parity Tagging:**
  - `cutoff_tag = '2300_IST_strict'` only when issued during `23:00 IST` (`<= 22:59 IST` ground obs).
  - `cutoff_tag = 'pre23_shadow_snapshot'` for manual/initial daytime smoke captures outside `23:00 IST`.
  - `parity_status = 'full_2300_parity'` requires `≥16` observed hours on `t0` + genuine `lag7` + pre-issued `NWP t+1`; warmup days are labeled `'warmup_partial_history'`.
  - `cams_source` explicitly distinguishes `'open_meteo_cams_proxy'` vs `'cds_ads_cams_00z'` vs `'unavailable'`.
  - Reconciliation enforces **`≥16` distinct observed IST hours** on completed prior days (`target_date_ist < today_ist`). Missing observations are never fabricated.
- **macOS `launchd` Automation:** `~/Library/LaunchAgents/com.airseva.collector.plist` runs `scripts/run_hourly_collector.py --once --include-silam --log-prospective` every `3600s` (logs to `data/ops_cache/collector.{out,err}.log`).

### Live Verification Snapshot (`2026-12-22T18:02:33+05:30`)
- **Live Collector Tick (`scripts/run_hourly_collector.py --once --include-silam --log-prospective --snapshot-shadow-now`):**
  - `ogd_status = ok`, `ogd_total_reported = 3,976`, `ogd_cities_covered = 25/27 hubs`, `station_rows_upserted = 1,132` (`1,165` cumulative station-pollutant rows), `ctm_rows_upserted = 38` (`19` Open-Meteo CAMS + `19` NWP `t+1` forecasts for `2026-12-23`; `76` cumulative archived rows; `FMI SILAM 2026-12-21T00Z` returned `0` rows within the `10s` curl timeout).
  - Parquet mirrors refreshed: `hourly_city = 128`, `station_obs = 1,165`, `ctm_archive = 76`, `collector_runs = 2`, `trend_cities = 25`.
- **Paired Shadow Ledger (`v312_prospective_shadow_log` & `v3_predictions`, `is_backtest = 0`):**
  - Logged **`25` paired `2026-12-22 → 2026-12-23` snapshots** (`50` immutable `v3_predictions` rows: `25` `V3.8.1_2300_Clean_Champion` + `25` `V3.12_Residual_Challenger`), honestly tagged `cutoff_tag = 'pre23_shadow_snapshot'` and `parity_status = 'warmup_partial_history'` (`ground_hours_obs_t0 = 1`; e.g., `Ahmedabad`: `25/252` Champion features, `35/126` Challenger features, `cams_source = open_meteo_cams_proxy`).
  - `verified_live_non_backtest = 0`, `strict_2300_verified = 0`, `strict_2300_full_parity_verified = 0`, `complete_ground_days_available = 0` (`min_hours_required = 16`). Live performance **will be reported separately** only after genuine `≥16h` complete post-cutoff days accumulate.
  - Note: Existing `v3_predictions` also retains `883` `is_backtest = 1` Oct–Nov 2026 replay rows and `16` pending `2026-12-19` `operational_v381_live` rows (`verified_live_non_backtest = 0`).
- **Remaining Limitations:**
  - Pooled `23:00 IST` high-risk recall at `≥85%` precision remains capped around `~63.5%` on `2025–2026` dev benchmark; summer `O₃`-driven HR events (`0/19`) and abrupt single-station jumps require denser station coverage, higher-resolution regional CTMs, and multi-month accumulated prospective data.
  - `V3.8.1_2300_Clean` & `V3.12_Residual_Challenger` require `≥7` complete (`≥16h`) consecutive observed days from the active hourly collector before `parity_status` transitions from `warmup_partial_history` to `full_2300_parity`.
  - Free-tier `data.gov.in` OGD CPCB snapshots occasionally publish partial refreshes in early morning hours (as observed `2026-12-19 07:00 IST`, `3/27` hubs vs `25/27` hubs at `2026-12-22 18:02 IST`).
  - Copernicus ADS historical `ml137` archive omits `2022Q2` (genuinely `NaN`); live shadow logging uses `open_meteo_cams_proxy` (distinctly tagged, never conflated with `cds_ads_cams_00z`).
