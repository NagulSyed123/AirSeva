# AirSeva V3.4 — Operational Reliability & Data Integration Report

## 1. Executive Summary
AirSeva V3.4 executes a focused operational reliability and data integration upgrade while **strictly preserving all V3.0, V3.1, V3.2, and V3.3 models, weights, and evaluation baselines**. Night (`23:00 IST`), Morning (`06:00 IST`), and Operational (`CAMS / CTM + real-time ground`) services remain strictly separated across training datasets, model bundles, SQLite prospective logs, and verification metrics.

### Key Verified Achievements & Honest Trade-Offs
- **Morning `06:00 IST` Regression Exceeded `R² > 0.90`:** Adding overnight intraday build-up trajectory features (`00–01h -> 04–05h -> exact 05h IST` slopes), overnight cross-city upwind/basin `04–05h` spillover (`sp_morn_*`), NWP dispersion interactions, morning-to-full-day residual regressors, and validation-fitted Ridge stacking lifted Morning `R²` from **`0.8975` → `0.9031`** (`test_all_2025_2026`, `N=15,429`, block-bootstrap Δ`R² = +0.006 [0.004, 0.007]`) and **`0.8946` → `0.9007`** (`test_2025_complete`, `N=8,379`).
- **Morning `06:00 IST` High-Risk (`AQI > 300`) Precision-Recall Frontier Improved:** PR-AUC increased across every partition (`0.8597 → 0.8655` 2024 Val; `0.8701 → 0.8769` Test 2025; `0.8706 → 0.8763` Test 2025–2026; `0.7914 → 0.8106` Sep–Nov 2026), and Sensitive-mode Recall rose `92.65% → 93.32%`. Because V3.3's `87.13%` Precision / `72.38%` Recall sits near the tight tail of `2025–2026` high-risk events (`HR_Pos = 449`), a single threshold cannot jump Recall sharply without dipping Precision toward `~83–84%`. Two validation-frozen operating points are reported transparently:
  - `t = 0.46` (`Val Prec >= 84.5%`): **`Precision = 86.70%` (`>= 85%`), `Recall = 72.61%` (+0.23pp vs V3.3), `Accuracy = 91.72%`, `Sensitive Recall = 93.32%`**.
  - `t = 0.49` (`Val Prec >= 85.0%`): **`Precision = 88.22%` (+1.09pp), `Recall = 71.71%`, `Accuracy = 91.74%`**.
- **FMI SILAM Global CTM Causal Fusion Dramatically Reduced Operational CAMS Error:** On an untouched prospective window (`2026-10-15 .. 2026-11-08`, `N=575, HR_Pos=20`), blending key-free archived FMI SILAM `00Z` `t+1` composition (`PM2.5`, `BLH`, `AOD`) with `V3.3 CAMS Operational Specialist` (fitted causally on `2026-09-08 .. 2026-10-14`) lifted operational `R²` from **`0.5487` → `0.6985` (+0.1498)** and reduced RMSE from **`43.98` → `35.95` (-8.03 AQI)** with **`100%` High-Risk Precision** and `70.0%` Recall.

---

## 2. External Environmental Data Source Audit (Verified 2026-12-16)

| Source | Endpoint / ID | Auth & Key Status | Historical Availability | Freshness / Spatial Coverage | Integrated Action |
|---|---|---|---|---|---|
| **CPCB Real-Time (`data.gov.in`)** | `api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69` | Requires personal `DATA_GOV_IN_API_KEY` (unauth returns `HTTP 400`); **not configured** in `.env` | None (live hourly station snapshot only) | ~500+ CPCB stations across India, ~1h delay | Client implemented (`src/v34_cpcb_realtime.py`) with alias mapping, `<=6h` staleness filter & SQLite ledger |
| **FMI SILAM Global CTM (`v6.1`)** | `thredds.silam.fmi.fi/thredds/ncss/grid/silam_glob_v6_1_sfc` | **Open, key-free (`HTTP 200`)** | 100 daily `00:00Z` runs (`2026-09-07` .. `2026-12-15`) | 0.2° global grid across all **27/27 AirSeva cities** | Downloaded & evaluated `1,674` zero-leakage `RUN_{d-1}T00Z` forecasts (`2026-09-08 .. 2026-11-08`) |
| **Open-Meteo CAMS Global** | `air-quality-api.open-meteo.com/v1/air-quality` | **Open, key-free (`HTTP 200`)** | Reanalysis 2022+; archived `*_previous_day1` returns `0/168` null | `forecast_days=4` (`t+1..t+3` composition) across 27 cities | Live CAMS client upgraded to `forecast_days=4` (`cams_daily_outlook` strictly `> cutoff_dt_ist`) |
| **Copernicus ADS CAMS Archive** | `ads.atmosphere.copernicus.eu` | Requires ADS API account (`.adsapirc`); unauth returns `404` | Multi-year GRIB/NetCDF forecasts | Global CAMS forecasts | Documented as optional external key source |
| **Open-Meteo Historical NWP** | `historical-forecast-api.open-meteo.com` | Open | 2022–present (`v33` cached `fc_t1_*` intact) | Timed out during probe (`curl exit 28`, 0 bytes/12s) | Non-blocking fallback preserved cached V3.3 `fc_t1_*` cleanly |
| **IITM EWS / SAFAR** | `ews.tropmet.res.in`, `safar.tropmet.res.in` | `/api/` returns `HTTP 403`; HTML ECharts/PNG only | No systematic historical API | 5 metros only (Delhi, Pune, Mumbai, Hyderabad, Ahmedabad) | Audited & documented as incompatible for programmatic 27-city use |

### Configuring `DATA_GOV_IN_API_KEY` (Official Real-Time CPCB Ground Data)
1. Register a free Open Government Data Platform account at: **https://www.data.gov.in/user/register**
2. View API documentation at: **https://data.gov.in/resource/real-time-air-quality-index-various-locations** and generate your personal API key under *My Account -> Generate API Key*.
3. Add the key to `<PROJECT_ROOT>/.env`:
   ```env
   DATA_GOV_IN_API_KEY=your_personal_data_gov_in_key
   ```
4. AirSeva automatically detects `DATA_GOV_IN_API_KEY`, ingests `<=6h` official CPCB station medians via `src/v34_cpcb_realtime.py`, logs snapshots to `v34_realtime_cpcb_snapshots`, and elevates Morning/Live source tier from `cams_modeled` to `realtime_cpcb_plus_cams`.

---

## 3. Morning `06:00 IST` Feature Ablation & Benchmark Comparison (Strict Horizon Separation)

### Feature Ablation (Identical HGB Base Settings, Untouched `Test 2025`, `N=8,379`)
| Step | Feature Set | Feats | Test 2025 `R²` | Test 2025 `PR-AUC` | Test 2025 `HR F1` |
|---|---|---:|---:|---:|---:|
| `M0` | V3.3 `06:00 IST` Baseline | 380 | 0.8933 | 0.8574 | 75.95% |
| **`M1`** | **`M0 +` Overnight Slopes (`00-01h -> 04-05h -> 05h`) + Spatial `04-05h` + NWP Disp** | **417** | **0.8983** | **0.8592** | **76.68%** |

### Full Preserved Service & V3.4 Challenger Comparison

| Service Window | Model / Operating Point | Partition | N (HR Pos) | `R²` | RMSE | MAE | Acc (%) | HR Prec (%) | HR Rec (%) | HR F1 (%) | PR-AUC | Sens Rec (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`23:00 IST` Next-Day (Preserved)** | V3.3 `23:00` Champion (`t=0.40`) | `test_2025` | 8,379 (329) | 0.8363 | 28.59 | 15.89 | 89.44 | 78.89 | 64.74 | 71.12 | 0.7999 | 92.71 |
| **`23:00 IST` Next-Day (Preserved)** | V3.3 `23:00` Champion (`t=0.40`) | `test_all_25_26` | 15,429 (449) | 0.8446 | 25.27 | 14.38 | 89.82 | 79.31 | 66.59 | 72.40 | 0.8095 | 93.10 |
| `06:00 IST` Morning | V3.3 `06:00` Preserved (`t=0.38`) | `val_cal_ext_24` | 5,194 (180) | 0.9130 | 20.48 | 12.51 | 91.66 | 83.23 | 74.44 | 78.59 | 0.8597 | 95.00 |
| `06:00 IST` Morning | V3.4 `06:00` (`t=0.46`, Val P>=84.5%) | `val_cal_ext_24` | 5,194 (180) | **0.9177** | **19.92** | **11.98** | 91.61 | 84.71 | 73.89 | 78.93 | **0.8655** | **95.56** |
| `06:00 IST` Morning | V3.3 `06:00` Preserved (`t=0.38`) | `test_2025` | 8,379 (329) | 0.8946 | 22.93 | 12.76 | 91.25 | 85.82 | 73.56 | 79.21 | 0.8701 | 92.40 |
| **`06:00 IST` Morning** | **V3.4 `06:00` (`t=0.46`, Val P>=84.5%)** | `test_2025` | 8,379 (329) | **0.9007** | **22.26** | **12.16** | **91.35** | 85.41 | 72.95 | 78.69 | **0.8769** | **93.31** |
| `06:00 IST` Morning | V3.3 `06:00` Preserved (`t=0.38`) | `test_all_25_26` | 15,429 (449) | 0.8975 | 20.52 | 11.65 | 91.65 | 87.13 | 72.38 | 79.08 | 0.8706 | 92.65 |
| **`06:00 IST` Morning** | **V3.4 `06:00` (`t=0.46`, Val P>=84.5%)** | `test_all_25_26` | 15,429 (449) | **0.9031** | **19.96** | **11.11** | **91.72** | 86.70 | **72.61** | 79.03 | **0.8763** | **93.32** |
| `06:00 IST` Morning | V3.4 `06:00` (`t=0.49`, Val P>=85.0%) | `test_all_25_26` | 15,429 (449) | **0.9031** | **19.96** | **11.11** | **91.74** | **88.22** | 71.71 | **79.12** | **0.8763** | **93.32** |
| `06:00 IST` Morning | V3.4 `06:00` (`t=0.38`, Val F1-Opt) | `test_all_25_26` | 15,429 (449) | **0.9031** | **19.96** | **11.11** | 91.67 | 83.88 | **74.16** | 78.72 | **0.8763** | **93.32** |

---

## 4. Prospective FMI SILAM Global CTM & CAMS Evaluation (`2026-09-08 .. 2026-11-08`)

### A. Full 62-Day Causal Pollutant Skill (`RUN_{d-1}T00Z` -> Target Day `d`)
| Variable | Matched N | Pearson `r` | True Mean | SILAM Mean | Bias (SILAM - True) | RMSE |
|---|---:|---:|---:|---:|---:|---:|
| `CPCB_AQI` | 1,416 | 0.4558 | 85.23 | 161.51 | +76.28 | 104.35 |
| `PM2.5` (ug/m³) | 1,339 | **0.5692** | 38.33 | 44.09 | +5.76 | 26.10 |
| `PM10` (ug/m³) | 1,410 | **0.6731** | 82.60 | 63.15 | -19.45 | 43.66 |
| `NO2` (ug/m³) | 1,414 | 0.3665 | 17.65 | 21.14 | +3.49 | 15.70 |
| `O3` (ug/m³) | 1,406 | 0.3560 | 35.19 | 136.29 | **+101.10** | 114.95 |
| `CO` (mg/m³) | 1,409 | 0.3210 | 0.75 | 0.79 | +0.03 | 0.49 |

*Finding:* Raw SILAM surface O₃ overestimation (+101.10 ug/m³ bias) yields `6.0%` raw dominant-pollutant agreement and negative raw AQI `R²`, making uncalibrated global CTM unsafe alone. However, `PM10` (`r=0.6731`) and `PM2.5` (`r=0.5692`) carry strong future boundary-layer dispersion signal when combined cleanly with CAMS.

### B. Untouched Severe-Haze Out-of-Sample Evaluation (`2026-10-15 .. 2026-11-08`, `N=575, HR_Pos=20`)
*(Fusion weights strictly fit on `2026-09-08 .. 2026-10-14`, `N=841`)*

| Model / Tier | `R²` | RMSE | MAE | Acc (%) | Macro F1 (%) | HR Prec (%) | HR Rec (%) | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Persistence Baseline (Ground CPCB Day `t`) | 0.7779 | 30.85 | 17.39 | 89.04 | 84.95 | 100.00 | 65.00 | 0.6622 |
| FMI SILAM Raw CTM (`00Z t+1`) | -1.3632 | 100.64 | 82.09 | 61.22 | 36.65 | 16.92 | 55.00 | 0.1389 |
| FMI SILAM Calibrated CTM (`t+1`) | 0.3122 | 54.29 | 32.03 | 62.43 | 25.62 | 0.00 | 0.00 | 0.2556 |
| V3.3 CAMS Operational Specialist (Preserved) | 0.5487 | 43.98 | 32.65 | 77.91 | 74.81 | 65.22 | 75.00 | 0.8059 |
| **V3.4 CAMS + SILAM CTM Operational Blend** | **0.6985** | **35.95** | **25.31** | **79.13** | **79.69** | **100.00** | **70.00** | **0.8059** |
| V3.3 Night `23:00 IST` Ground Champion | 0.8649 | 24.06 | 13.99 | 89.57 | 84.03 | 100.00 | 60.00 | 0.8487 |
| V3.4 Morning `06:00 IST` Ground Service | 0.8949 | 21.23 | 11.22 | 90.96 | 85.10 | 100.00 | 60.00 | 0.8423 |
| V3.4 Morning `06:00` + SILAM CTM Blend | **0.8968** | **21.03** | 11.46 | 90.96 | 85.10 | 100.00 | 60.00 | 0.8423 |

---

## 5. Operational Automation, Prospective Ledger & Verification
- **Automatic `06:00 IST` Morning Updater:** Implemented idempotent `src/v34_morning_updater.py`, CLI `scripts/run_morning_forecast_update.py`, Flask routes `GET /api/forecast/morning` and `POST /api/scheduler/morning/run`, and opt-in daemon `AIRSEVA_AUTO_MORNING_SCHEDULER=true`.
- **Separated SQLite Prospective Tracking:** `v3_predictions` (`src/v3_monitoring.py`) adds `service_window` (`23:00_IST_next_day`, `06:00_IST_same_day`), keeping live morning predictions (`5` live pending records logged for `2026-12-17`) completely separated from `861` verified historical-prospective Night forecasts.
- **Automated Verification:** `pytest -v tests/test_airseva.py` passed **16/16 tests in 13.05s** (`12` existing + `4` new V3.4 tests).
- **Remaining Limitations:**
  1. `DATA_GOV_IN_API_KEY` is not yet configured in `.env`, so live Flask forecasts currently rely on modeled Open-Meteo CAMS + CTM rather than real-time official CPCB station anchors (`RMSE ~36-44` modeled vs `20-25` with ground inputs).
  2. Achieving simultaneous Morning Recall `> 80%` with Precision `>= 85%` remains bounded by unpredictable daytime traffic/crop-burning jumps occurring after `06:00 IST` (reflected in the precision-recall frontier on `test_all_2025_2026`, `PR-AUC = 0.8763`).
  3. Open-Meteo's `historical-forecast-api` timed out during archival NWP extreme backfill (`2022–2026`), preserving V3.3 cached archived `fc_t1_*` forecasts.
