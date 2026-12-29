# AirSeva V3.8.1 — Scientific Integrity, Temporal Leakage Audit & Operational Reliability Report

**Date:** December 18, 2026  
**Scope:** End-to-end scientific integrity & operational reliability audit across `23:00 IST` (ground & live CAMS), `06:00 IST` morning (`V3.4`/`V3.5`), and `12:00 IST` intraday (`V3.6`) pipelines, plus test fixture isolation and prospective verification initialization.

---

## Executive Compliance Summary (10-Point Audit Resolution)

| Audit Item | Resolution Status & Verified Technical Action |
|---|---|
| **1. Do not deploy legacy leaked models** | **Resolved:** Retired leaked `V3.0` (`225` feats, `30` Day-`t` ERA5 + `22` `hour==23`), `V3.3_2300` (`hour==23`), `V3.3_CAMS` (`lag14/30` skew + ERA5), and `V3.7` (`hour==23`) from runtime inference in [`src/predictor.py`](src/predictor.py). Active runtime now exclusively deploys zero-leakage **`V3.8.1_Ops_Clean`** (live CAMS+NWP) and **`V3.8.1_2300_Clean`** (ground/replay archive). |
| **2. Preserve legacy artifacts only for comparison** | Legacy artifacts remain read-only on disk (`artifacts/v3_champion/`, `reports/v3*_opt/`) purely for reproducible historical benchmark comparison and schema inspection, governed in [`artifacts/champion_registry.json`](artifacts/champion_registry.json). |
| **3. Morning & Intraday issuance-time / delayed ERA5 audit** | Audited **`V3.5 06:00 IST` (`418` feats)** and **`V3.6 12:00 IST` (`505` feats)** bundles: confirmed zero future CPCB `>=06h`/`>=12h` leakage, **but detected `45` delayed Day-`t` Copernicus ERA5 columns (~5-day publication lag) + `00–05h` ERA5 BLH (`morn_blh_early_00_05`)**. Empirical Zero-ERA5 ablation proves `06:00` (`R² 0.8997` vs `0.9005`) & `12:00` (`R² 0.9417` vs `0.9420`) preserve 99.9% skill without ERA5; legacy offline bundles remain strictly non-deployed in live runtime until updated without ERA5. |
| **4. Verify authenticated RT-CPCB integration** | Audited `.env` (`DATA_GOV_IN_API_KEY` length `= 0` chars -> unconfigured blocker; live unauthenticated requests return `missing_credentials` cleanly without fabrication). Added full mocked authenticated end-to-end verification in [`tests/test_airseva.py`](tests/test_airseva.py) covering API key query wiring, OGD sub-index inversion, SQLite persistence, and `"realtime_cpcb_plus_cams_ctm"` routing. |
| **5. Separate clean Regression vs Classification selection** | Track R (`HistGBR + CatBoost + Basin Residual`) and Track C (5 Platt-calibrated exceedance/classifier candidates selected on `Val-Opt` / `Val-Cal-Ext 2024`) were evaluated separately for clean `23:00 IST` (`V3.8.1_2300_Clean`: **`Hybrid_Exceedance+Classifiers`**, `Rec@P85=63.33%` vs Pure Classifiers `61.67%` and Pure Reg Exceedance `62.78%`). |
| **6. Improve general recall s.t. Precision >= 85% cleanly** | On `Test All 2025–2026` at equal **Precision >= 85.0%**, clean `V3.8.1_2300_Clean` (`0` hour-23, `0` `<5d` ERA5) achieves **`62.14%` Recall** (`Prec=85.06%`), outperforming legacy `V3.3 (61.69%)` and `V3.7 (61.25%)` despite stripping leaked inputs. Target `>85%` General Recall alongside `>=85%` Precision on `23:00 IST` unanchored inputs remains **not scientifically achievable** (`PR-AUC = 0.7985`); **Sensitive Mode preserves `94.21%`–`97.42%` Recall**. |
| **7. Separate synthetic test fixtures from ML & DB** | Audited `src/` & `scripts/` (`0` SMOTE/ADASYN/synthetic rows). Detected pytest mock-API writes (`200.9`, `288.6`, `289.6`) polluting `database/airseva.db`; isolated `client` fixture in `tests/test_airseva.py` to `tmp_path` DB & cache, and scrubbed all contaminated non-backtest rows from `database/airseva.db`. |
| **8. Freeze models & start genuine prospective eval** | Froze `V3.8.1_Ops_Clean` & `V3.8.1_2300_Clean`, updated [`app.py`](app.py) so operational routing executes *before* SQLite logging, and logged 5 live pending predictions for `2026-12-19` under `cams_plus_silam_hybrid` (`actual_aqi=NULL`, `is_backtest=0`). |
| **9. Honest live verification status** | Production SQLite counts: `total_logged = 888`, `verified_forecasts = 861` (historical `is_backtest=1` benchmark only), `pending_verification = 27`, **`verified_live_non_backtest = 0`**. Live operational accuracy is explicitly **not claimed** until actual CPCB ground data arrives. |
| **10. Preserve UI & pass full test suite** | Zero modifications to `templates/` or `static/`. All automated tests pass cleanly in both workspace and standalone unpacked archive (`23 passed, 0 failed`). |

---

## 1. Temporal Leakage & Delayed Weather Reanalysis Audit

### 1.1 Findings Across All Model Generations

| Service / Bundle | Features | `hour==23` CPCB/Met | Delayed `<5d` ERA5 | Runtime Deployment Status (`V3.8.1`) |
|---|---:|---:|---:|---|
| Legacy `V3.0` (`v3_champion`) | 225 | Yes (`22`) | Yes (`30`) | **RETIRED from runtime** (retained only for historical baseline comparison) |
| Legacy `V3.3_2300` & `V3.7_2300` | 212 / 441 | Yes | Yes (`45`) | **RETIRED from runtime** |
| Legacy `V3.3_CAMS_Specialist` | 93 | Yes (`blh_eve`) | Yes (`34`) + `lag14/30` skew | **RETIRED from runtime** |
| Archived `V3.5_0600` (`06:00 IST`) | 421 | Past at `06h` | Yes (`45` + `morn_blh_00_05`) | Offline benchmark only (live `/api/forecast/morning` routes via clean `V3.8.1_Ops_Clean`) |
| Archived `V3.6_1200` (`12:00 IST`) | 509 | Past at `12h` | Yes (`45` Day-`t` ERA5) | Offline benchmark only (live `/api/forecast/intraday` routes via clean `V3.8.1_Ops_Clean`) |
| Prior `V3.8_Ops_Live` & `V3.8_2300` | 119 / 251 | `1` / `0` | Yes (`34` / `7 lag1`) | Upgraded & replaced by `V3.8.1` zero-reanalysis models below |
| **`V3.8.1_Ops_Clean` (Live Runtime)** | **99** | **0** | **0 (`100%` Open-Meteo NWP)** | **DEPLOYED LIVE (`airseva-v3.8.1-ops (cams-specialist)`)** |
| **`V3.8.1_2300_Clean` (Ground Replay)** | **252** | **0** | **0 (`t-1 gmet` + `lag5` BLH)** | **DEPLOYED REPLAY (`airseva-v3.8.1 (strict22h-ground)`)** |

### 1.2 Morning (`06:00 IST`) & Intraday (`12:00 IST`) Delayed-ERA5 Ablation (`Test All 2025–2026`, `N=15,429`)
Replacing Copernicus ERA5 (~5-day publication delay) cleanly with 0-delay CPCB local meteorology + Open-Meteo NWP:
- **`06:00 IST` Morning (`V3.5`):** `With_Delayed_ERA5 (418 feats)` `R²=0.9005, RMSE=20.22, PR-AUC=0.8642` vs **`Zero_ERA5_Clean (366 feats)` `R²=0.8997, RMSE=20.31, PR-AUC=0.8612`** (`-0.0008 R²`).
- **`12:00 IST` Intraday (`V3.6`):** `With_Delayed_ERA5 (505 feats)` `R²=0.9420, RMSE=15.43, PR-AUC=0.9222` vs **`Zero_ERA5_Clean (453 feats)` `R²=0.9417, RMSE=15.48, PR-AUC=0.9215`** (`-0.0003 R²`).

---

## 2. Clean Operational Live Reliability (`V3.8.1_Ops_Clean` — 99 Features, 0 ERA5)

Purging all `34` Day-`t` Copernicus ERA5 columns and mapping Day-`t` surface weather to Open-Meteo NWP (`hist_fc_b1..b3` -> live `/v1/forecast` `nwp_t0_*`) eliminated Copernicus ERA5 distribution shift and outperformed both `V3.3_CAMS_Specialist` and `V3.8_Ops_Live`:

| Window | Model | N / HR | R² | RMSE | MAE | Skill vs Ground Persist | Acc (%) | HR Prec (%) | HR Rec (%) | PR-AUC | Sens Rec (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Test All 2025–2026 | `V3.3_CAMS_Specialist (93 feats)` | 15,429 / 449 | 0.5759 | 41.74 | 27.39 | -30.48% | 81.31 | 44.37 | 62.36 | 0.5543 | — |
| Test All 2025–2026 | **`V3.8.1_Ops_Clean (99 feats, 0 ERA5)`** | 15,429 / 449 | **0.5974** | **40.67** | **26.05** | -27.13% | **82.10** | **46.63** | 61.69 | **0.5667** | **86.86** |
| Sep–Nov 2026 | `V3.3_CAMS_Specialist (93 feats)` | 1,550 / 21 | 0.5453 | 33.60 | 23.82 | -32.46% | 82.65 | 65.22 | 71.43 | 0.7625 | — |
| Sep–Nov 2026 | **`V3.8.1_Ops_Clean (99 feats, 0 ERA5)`** | 1,550 / 21 | **0.6000** | **31.52** | **21.68** | -24.25% | **83.87** | **78.95** | 71.43 | **0.7983** | **90.48** |
| Oct 15 – Nov 8, 2026 | `V3.3_CAMS_Specialist (93 feats)` | 575 / 20 | 0.5487 | 43.98 | 32.65 | -42.55% | 77.91 | 65.22 | 75.00 | 0.8059 | — |
| Oct 15 – Nov 8, 2026 | **`V3.8.1_Ops_Clean_Standalone`** | 575 / 20 | **0.6237** | **40.16** | **28.00** | -30.18% | **80.35** | **78.95** | **75.00** | **0.8434** | **95.00** |
| Oct 15 – Nov 8, 2026 | `V3.8.1_Ops_Clean + FMI_SILAM_Hybrid` | 575 / 20 | **0.7176** | **34.79** | **24.77** | -12.77% | 79.30 | 100.00 | 25.00 | 0.8393 | — |
| Oct 15 – Nov 8, 2026 | `V3.8.1_RT_CPCB(<=22h)+CAMS+SILAM` *(if key set)* | 575 / 20 | **0.8456** | **25.72** | **16.33** | **+16.61%** | **80.52** | 100.00 | 60.00 | 0.8323 | — |

### 2.1 Live Source Availability & Daytime Parity (`2026-12-18` `12:30 IST`)
- `Open-Meteo Weather+NWP`, `CAMS+Dust+AOD`, `FMI SILAM Global CTM`, and `NASA FIRMS NRT`: **100.0%** available across `Delhi`, `Mumbai`, `Bengaluru`, `Patna`, `Visakhapatnam` (`cache_hit_on_repeat = True`, zero host cooldowns).
- `CPCB Real-Time OGD API`: **0.0%** (**`DATA_GOV_IN_API_KEY` missing (`0` chars) in `.env`**).
- **Live Feature Parity:** **`90/99` (`90.9%`)** at `12:30 IST` (`9` evening `20–22h` CAMS features withheld as `NaN` until evening rather than leaked from future hours; `99/99 = 100.0%` at `23:00 IST`).

---

## 3. Clean `23:00 IST` Ground Benchmarks & Separate Model Selection (`V3.8.1_2300_Clean`)

Purging `<5`-day delayed ERA5 (`v38_era5_*_lag1` -> zero-delay `v38_gmet_*_lag1` + `>=5d` finalized `v38_era5_*_lag5`, `252` strict `<=22:59 IST` features):

### 3.1 Separate Track-R vs Track-C Validation Candidates (`Val-Cal-Ext 2024`, Disjoint from `Val-Opt`)
- **Pre-2024 Walk-Forward CV (inside `Train <= 2023`):** `2021` `R²=0.8874 (PRAUC 0.8950)`, `2022` `R²=0.8572 (0.8274)`, `2023` `R²=0.8704 (0.8703)`.
- `Pure_Classifiers_Cal`: `PR-AUC = 0.8002`, `Rec@P852 = 61.67%` (`Prec = 85.38%, t = 0.595`)
- `Pure_Reg_TrackR_Exceedance`: `PR-AUC = 0.7954`, `Rec@P852 = 62.78%` (`Prec = 85.61%, t = 0.575`)
- `Pure_Boundary_TrackC_Exceedance`: `PR-AUC = 0.7787`, `Rec@P852 = 62.22%` (`Prec = 85.50%, t = 0.565`)
- `Joint_Boundary+Reg_Exceedance`: `PR-AUC = 0.7902`, `Rec@P852 = 62.78%` (`Prec = 85.61%, t = 0.570`)
- **`Hybrid_Exceedance+Classifiers` (Selected Separate Track-C Champion):** **`PR-AUC = 0.8037`**, **`Rec@P852 = 63.33%`** (`Prec = 85.71%, Macro F1 = 83.70%, t_general = 0.570`; `t_general_p90 = 0.745`, `t_sensitive = 0.025`).

### 3.2 Full Held-Out Benchmarks (`V3.3 Legacy` vs `V3.7 Legacy` vs `V3.8.1 Clean`)

| Split | Model | N / HR | R² | RMSE | MAE | Skill | Acc | BalAcc | MacroF1 | HR Prec | HR Rec | PR-AUC | Gen FPR | Sens Rec | Sens Prec | Sens FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `val_cal_ext_2024` | `V3.3 / V3.7 Legacy` | 5,194 / 180 | 0.8715 / 0.8766 | 24.89 / 24.39 | 15.24 / 14.77 | 23.08 / 24.63 | 90.01 / 90.10 | 84.38 / 82.29 | 85.53 / 84.72 | 81.99 / 85.61 | 73.33 / 66.11 | 0.8154 / 0.8253 | 0.58 / 0.40 | 95.00 / 96.67 | 27.63 / 27.06 | 8.93 / 9.35 |
| `val_cal_ext_2024` | **`V3.8.1_Clean_P85`** | 5,194 / 180 | 0.8678 | 25.24 | 15.49 | 21.99% | 89.49 | 80.92 | 83.70 | **85.71** | 63.33 | 0.8037 | 0.38 | **96.67** | 27.44 | 9.17 |
| `test_2025_complete` | `V3.3 / V3.7 Legacy` | 8,379 / 329 | 0.8363 / 0.8438 | 28.59 / 27.92 | 15.89 / 15.33 | 20.70 / 22.53 | 89.44 / 89.33 | 81.17 / 80.29 | 82.99 / 82.82 | 78.89 / 82.59 | 64.74 / 62.01 | 0.7999 / 0.8050 | 0.71 / 0.53 | 92.71 / 94.22 | 33.96 / 32.16 | 7.37 / 8.12 |
| `test_2025_complete` | **`V3.8.1_Clean_P85`** | 8,379 / 329 | 0.8347 | 28.72 | 15.93 | 20.33% | 89.44 | 80.10 | 82.89 | **83.82** | 61.40 | 0.7884 | **0.48** | **93.01** | 31.88 | 8.12 |
| `test_all_2025_2026` | `V3.3_Legacy_h23` | 15,429 / 449 | 0.8446 | 25.27 | 14.38 | 21.02% | 89.82 | 81.65 | 83.42 | 79.31 | 66.59 | 0.8095 | 0.52 | 93.10 | 32.63 | 5.76 |
| `test_all_2025_2026` | `V3.7_Legacy_h23` | 15,429 / 449 | 0.8520 | 24.66 | 13.92 | 22.91% | 89.84 | 80.68 | 83.32 | 83.33 | 63.47 | 0.8151 | 0.38 | 94.88 | 30.91 | 6.36 |
| `test_all_2025_2026` | **`V3.8.1_Clean_P85`** | 15,429 / 449 | 0.8425 | 25.44 | 14.44 | 20.49% | 89.77 | 80.24 | 83.20 | **84.64** | 62.58 | 0.7985 | **0.34** | **94.21** | 30.70 | 6.38 |
| `test_all_2025_2026` | `V3.8.1_Clean_P90` | 15,429 / 449 | 0.8425 | 25.44 | 14.44 | 20.49% | 89.56 | 75.77 | 80.31 | **91.60** | 48.55 | 0.7985 | 0.13 | 94.21 | 30.70 | 6.38 |
| `sep_nov_2026` | **`V3.8.1_Clean_P85`** | 1,550 / 21 | **0.8543** | **19.02** | **11.59** | 25.01% | **90.52** | 76.73 | 82.54 | **100.00** | **57.14** | 0.8792 | 0.00 | **95.24** | 34.48 | 2.49 |
| `unseen12b_cpcb_2025_2026` | `V3.3 / V3.7 Legacy` | 7,993 / 194 | 0.8379 / 0.8465 | 24.31 / 23.66 | 15.55 / 15.23 | 19.17 / 21.34 | 88.62 / 88.93 | 80.26 / 79.93 | 81.35 / 82.20 | 71.18 / 79.05 | 62.37 / 60.31 | 0.7584 / 0.7755 | 0.63 / 0.40 | 96.91 / 97.94 | 23.47 / 23.40 | 7.86 / 7.98 |
| `unseen12b_cpcb_2025_2026` | **`V3.8.1_Clean_P85`** | 7,993 / 194 | 0.8301 | 24.88 | 16.22 | 17.26% | 88.56 | 77.07 | 80.02 | 77.27 | 52.58 | 0.7414 | **0.38** | **97.42** | 22.26 | 8.46 |

### 3.3 Precision-Matched Recall Comparison & Block-Bootstrap Confidence Intervals

| Split | Model | Recall @ >=79.3% Prec | Recall @ >=83.3% Prec | Recall @ >=85.0% Prec | Recall @ >=88.0% Prec |
|---|---|---:|---:|---:|---:|
| `val_cal_ext_2024` | V3.3 / V3.7 / **V3.8.1 Clean** | 73.33% / 74.44% / **71.67%** | 70.00% / 70.00% / **66.11%** | 63.89% / 66.11% / **63.33%** | 63.33% / 64.44% / **57.22%** |
| `test_2025_complete` | V3.3 / V3.7 / **V3.8.1 Clean** | 64.74% / 64.74% / **65.35%** | 59.57% / 61.40% / **62.61%** | 57.45% / 60.18% / **61.09%** | 54.41% / 54.10% / **53.80%** |
| `test_all_2025_2026` | V3.3 / V3.7 / **V3.8.1 Clean** | 67.71% / 66.37% / **65.70%** | 62.36% / 63.47% / **64.37%** | 61.69% / 61.25% / **62.14%** | 57.68% / 59.47% / **55.46%** |
| `sep_nov_2026` | V3.3 / V3.7 / **V3.8.1 Clean** | 66.67% / 80.95% / **80.95%** | 66.67% / 80.95% / **76.19%** | 66.67% / 80.95% / **76.19%** | 61.90% / 80.95% / **76.19%** |
| `unseen12b_cpcb_2025_2026` | V3.3 / V3.7 / **V3.8.1 Clean** | 57.22% / 60.31% / **51.03%** | 49.48% / 56.70% / **46.39%** | 47.94% / 53.09% / **44.33%** | 46.39% / 48.45% / **41.75%** |

- **7-Day Paired Block-Bootstrap (`Test All 2025–2026`, `400` resamples, `V3.8.1_Clean_P85 - V3.3_Legacy_h23`):** `ΔHR_Prec = +5.50 pp [+3.18, +7.95]`, `ΔHR_Rec = -4.28 pp [-6.60, -2.09]`, `ΔR² = -0.0033 [-0.0059, -0.0004]`, `ΔRMSE = +0.26 [+0.03, +0.47]`.
- **Conformal Coverage (`V3.8.1_Clean`):** `Test All` 80% = **`81.94%`** (`43.16` width), 90% = **`90.75%`** (`60.60` width); `Unseen-12B` 80% = **`77.94%`**, 90% = **`88.80%`**.
- **Confusion Matrices (`V3.8.1_Clean_P85`):** `Test All` General `[[9316, 627, 0], [733, 4253, 51], [23, 145, 281]]`, Sensitive `[[9286, 598, 59], [716, 3425, 896], [17, 9, 423]]`; `Unseen-12B` General `[[4095, 447, 0], [345, 2882, 30], [0, 92, 102]]`, Sensitive `[[4088, 429, 25], [339, 2283, 635], [0, 5, 189]]`.
- **Deployed-Ensemble TreeSHAP:** Weights `0.0799 HistGBR + 0.9201 CatBoost`, **`max additivity error = 0.0 AQI`**, top drivers: `v38_max_conc_22_ratio` (`5.13`), `v38_aqi_00_22` (`4.11`), `cls_abs_dist_to_300` (`3.87`), `cls_dist_to_300` (`3.83`), `v38_aqi_21_22_exact` (`3.72`).

---

## 4. Prospective Verification Ledger (`database/airseva.db`) & Honest Verdict

- Logged 5 clean live pending forecasts on `2026-12-18` for **`target_date = 2026-12-19`** (`model_version = 'airseva-v3.8.1-ops (cams-specialist)'`, `source_tier = 'cams_plus_silam_hybrid'`, `is_backtest=0`, `actual_aqi=NULL`): `Delhi (256.3)`, `Mumbai (98.6)`, `Bengaluru (79.5)`, `Patna (213.8)`, `Visakhapatnam (147.5)`.
- Ledger counts after scrubbing test contamination: `total_logged = 888`, `verified_forecasts = 861` (`is_backtest=1` benchmark only), `pending_verification = 27`, **`verified_live_non_backtest = 0`**.
- **Honest Scientific Verdict:** AirSeva now enforces zero post-cutoff leakage, zero `<5d` delayed ERA5 in active models, isolated test fixtures, and genuine prospective logging. Until `DATA_GOV_IN_API_KEY` is configured and live ground outcomes verify pending predictions, real-time unanchored `23:00 IST` predictions carry operational RMSE ~34.8–40.2 (CAMS+SILAM) and clean `23:00 IST` ground forecasts hit `R² = 0.8425` / `62.14%` Recall at `85%` Precision — **not 90% real-time next-day accuracy**.
