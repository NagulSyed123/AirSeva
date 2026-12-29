# AirSeva — Live-Native Model Feasibility Audit & Future Training Plan

**Date:** 2026-12-29  
**Decision:** **DO NOT TRAIN TODAY — INSUFFICIENT GENUINELY ARCHIVED OPERATIONAL DATA.**  
**Status:** Read-only audit & pre-registered future training plan. Existing models, thresholds, databases, and Zstd archival remain unchanged.

---

## 1. Local Operational vs Reconstructed Research Data Audit

### A. Genuinely Archived Live Operational Data (`AirSevaCollector` Runtime)

| Store / Archive | Rows | Cities | Distinct Dates | Span (IST/UTC) | Complete `>=16h` City-Days | `AQI > 300` Events |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `v39_cpcb_hourly_store` | `528` | `25` | `7` | `2026-12-18` → `2026-12-29` | **`0`** *(max `8h`/day)* | **`0` complete** *(`6` partial)* |
| `v34_realtime_cpcb_snapshots` | `528` | `25` | `7` | `2026-12-18` → `2026-12-29` | `0` | `0` complete |
| `v311_cpcb_station_obs` | `2,294` | `25` | `3` | `2026-12-19` → `2026-12-29` | `0` | `0` |
| `bg292_pilot/ogd_all_india_*.parquet` (Zstd) | `3,927` | `283` (`561` stns) | `1` *(1 hr)* | `2026-12-29 05:00 IST` | `0` | `0` |
| `v311_ctm_forecast_archive` (`open_meteo_nwp_fc`) | `57` | `19` | `3` issue dates | `2026-12-19` → `2026-12-29` | n/a | n/a |
| `v311_ctm_forecast_archive` (`open_meteo_cams_fc`) | `57` | `19` | `3` issue dates | `2026-12-19` → `2026-12-29` | n/a | n/a |
| `v311_ctm_forecast_archive` (`fmi_silam_00z_fc`) | `19` | `19` | `1` issue date | `2026-12-22` | n/a | n/a |
| `v312_prospective_shadow_log` | `25` | `25` | `1` | `2026-12-22` | `0` | `0` verified |

### B. Reconstructed Historical Research Archives *(Strictly Separated — NOT Live OGD Snapshots)*

| Archive | Rows × Cols | Size | Span | Role & Caveat |
| :--- | ---: | ---: | :--- | :--- |
| `option_c_hourly_hr/data/optc_full_27c.parquet` | `79,250 × 487` | `138.5 MB` | `2015-01-01` → `2026-11-07` | XKDR hourly CAAQM research features (raw 1h + 8 ground met sensors — **not** OGD API) |
| `xkdr_bg_292cities_station_day_h22.parquet` | `618,801 × 27` | `38.6 MB` | `2015-01-01` → `2026-11-08` | XKDR `<=22h` research archive (not live OGD sub-indices) |
| `openmeteo_tier1/hist_fc_lean_daily.parquet` | `47,871 × 72` | `4.4 MB` | `2022-01-01` → `2026-11-08` | Open-Meteo historical forecast archive (research reconstruction) |
| `openmeteo_tier1/prev_runs_lean_daily.parquet` | `9,690 × 43` | `0.7 MB` | `2024-03-15` → `2026-11-08` | Open-Meteo `previous-runs` archive |
| `data/processed/v311_silam_ctm_sep_dec_2026.parquet` | `2,754 × 12` | `111.1 KB` | `Sep–Dec 2026` | Pre-fetched FMI SILAM point archive |
| `data/processed/open_meteo_cams_2022_2026.parquet` | `42,066 × 20` | `1.6 MB` | `2022–2026` | Historical CAMS archive |

### C. Verdict on Chronological Live-Native Training Feasibility
**NO valid chronological Live-Native training dataset can be constructed from genuinely archived live operational data today** (`0` complete `>=16h` city-days, `0` complete `AQI > 300` targets, `1` hour of `bg292` Zstd data, `3` live forecast-vintage issue dates). Training right now would require fabricating or substituting XKDR hourly features as if they were live OGD snapshots — introducing severe train-serve skew and violating scientific integrity.

---

## 2. OGD `avg_value` Semantics Status (**PROVISIONAL**)

- **Authoritative source check (`data.gov.in` resource `3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69`):**
  - The API header defines `pollutant_min` (`min_value`), `pollutant_max` (`max_value`), and `pollutant_avg` (`avg_value`) with **no `pollutant_unit` field**, **no explicit codebook stating sub-index vs concentration**, and **no averaging-window field** in the JSON payload.
  - Third-party documentation/blogs disagree (some describe raw concentrations; some describe sub-indices).
  - Official CPCB NAQI documentation defines `CO` breakpoints on an **8-hour rolling average in `mg/m³`** (`0–1.0` Good, `1.1–2.0` Satisfactory, `2.1–10` Moderate, `10.1–17` Poor, `17.1–34` Very Poor, `>34` Severe) and `PM2.5/PM10/NO2/SO2/NH3` on a **24-hour average in `µg/m³`**.
- **Empirical check (`ogd_all_india_2026-12-29.parquet`, `3,590` valid triples):**
  - `100.0%` integer-like (`avg == round(avg)`), `100.0%` satisfy `min <= avg <= max`, `0` values `> 500`, `CO` = `1.0–158.0` (`median=38.5`).
- **Status:** **PROVISIONAL (`sub-index 0–500` interpretation strongly indicated empirically, NOT yet conclusively certified by official API codebook).**
- **Conclusive verification plan (zero extra downloads):** Once XKDR publishes `2026-12` raw hourly data (`2026-12-29 05:00 IST`), perform an exact station-by-station comparison of our archived `ogd_all_india_2026-12-29.parquet` `avg_value` against both (a) raw XKDR hourly concentrations and (b) CPCB-computed 24h/8h rolling sub-indices across all 7 pollutants (`PM2.5, PM10, NO2, SO2, CO, O3, NH3`). Do not hardcode an irreversible unit assumption into future training until that cross-check closes.

---

## 3. Existing Operational Baselines (Reconstructed Historical Benchmarks — Reference Only)

Verified from `reports/v39_opt/v39_rt_operational_comparison.csv` on **identical reconstructed records** *(distinct from genuinely archived live prospective verification)*:

| Window | Model | `N` | `HR_Pos` | `R²` | `RMSE` | `MAE` | `Acc` | `BalAcc` | `Macro F1` | `HR Prec` | `HR Rec` | `PR-AUC` | `SensR` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Test All 2025–2026` | `V3.8.1_Ops_Clean` *(CAMS+NWP)* | `15,429` | `449` | `0.5958` | `40.75` | `26.09` | `82.16%` | `75.25%` | `72.02%` | `47.06%` | `62.36%` | `0.5685` | `86.86%` |
| `Test All 2025–2026` | `V3.9_RT_CPCB_Snapshot+NWP` | `15,429` | `449` | `0.8026` | `28.48` | `16.54` | `87.89%` | `73.27%` | `77.32%` | `87.00%` | `43.21%` | `0.7429` | `92.43%` |
| `Test All 2025–2026` | **`V3.9_RT_Snapshot_Hybrid`** | `15,429` | `449` | **`0.8050`** | **`28.30`** | **`16.52`** | **`88.01%`** | **`73.80%`** | **`77.82%`** | **`87.34%`** | **`44.54%`** | **`0.7461`** | **`93.10%`** |
| `Sep–Nov 2026` | `V3.8.1_Ops_Clean` | `1,550` | `21` | `0.5978` | `31.60` | `21.75` | `83.87%` | `78.51%` | `78.50%` | `78.95%` | `71.43%` | `0.7991` | `90.48%` |
| `Sep–Nov 2026` | **`V3.9_RT_Snapshot_Hybrid`** | `1,550` | `21` | **`0.8220`** | **`21.02`** | **`13.45`** | **`89.10%`** | **`77.25%`** | **`81.78%`** | **`100.0%`** | **`57.14%`** | **`0.8461`** | **`95.24%`** |
| `Oct 15–Nov 8, 2026` | `V3.9_RT_Snapshot_Hybrid` | `575` | `20` | `0.8527` | `25.13` | `16.35` | `89.39%` | `80.28%` | `84.25%` | `100.0%` | `60.00%` | `0.8858` | `100.0%` |
| `Oct 15–Nov 8, 2026` | `V3.9_RT_Snapshot+SILAM_CTM` | `575` | `20` | **`0.8544`** | **`24.98`** | **`16.10`** | `89.39%` | `80.28%` | `84.25%` | `100.0%` | `60.00%` | `0.8858` | `100.0%` |
| `Unseen-12B` | `V3.9_RT_CPCB_Snapshot+NWP` | `7,993` | `194` | `0.7143` | `32.27` | `20.71` | `85.21%` | `57.82%` | `57.11%` | `0.00%` | `0.00%` | `0.6488` | `91.75%` |

*(No Live-Native candidate was trained, so no invented comparison rows are reported.)*

---

## 4. Pre-Registered Future Live-Native Training Plan *(Awaiting Data & Approval)*

### A. Minimum Data Gates Before Commencing Training
| Gate | Pilot Feasibility Run | Full Training & Evaluation Run |
| :--- | :--- | :--- |
| Continuous collector runtime | `>= 60` days *(Winter/Post-Monsoon)* | **`>= 365` days** *(full 4-season cycle: Winter, Summer, Monsoon, Post-Monsoon)* |
| Complete `>=16h/day` OGD city-days (`25` hubs) | `>= 1,200` city-days | **`>= 7,500` city-days** |
| Genuine `bg292` Zstd Parquet neighbor coverage | `>= 60` days (`>=450` active sites/hr) | **`>= 365` days** (`501+` XKDR-mapped `site_XXXX` sites) |
| Genuine pre-issued forecast vintages (`NWP`, `CAMS`, `SILAM`) | `>= 60` consecutive `<=22:55 IST` issue dates | **`>= 365` consecutive issue dates** |
| High-risk `AQI > 300` events *(strict `>=16h` canonical outcomes)* | `>= 60` *(validation only; wide CIs)* | **`>= 250–400` total** (`>= 100` held-out test, spanning `>= 10` cities incl. Non-Delhi) |
| OGD `avg_value` semantics audit | Cross-checked against raw `2026-12` XKDR once exported | Closed & documented unit specification |

### B. Exact Live-Native Feature Contract (100% Available at `22:55 IST` — Zero Skew)
1. **OGD Core + `bg292` Station Sub-Index Sequences (strictly `obs_hour_ist <= 21` and `fetched_at_utc <= 22:55 IST`):**
   - Native raw `avg_value`, `min_value`, `max_value` (never mislabeled as instantaneous 1h conc.!) across `7` pollutants (`PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `O3`, `NH3`).
   - Cross-station dispersion (`p10`, `p25`, `p50`, `p75`, `p90`, `IQR`, `frac_gt200`, `frac_gt300`) across stations reporting at that hour.
   - `K=16` wind-aligned upwind/nearby `bg292` neighbor aggregates (`542` 1:1 XKDR-mapped stations, `dist<=500 km`, `cos²` upwind kernel using **native `fc_t1_wind_dir`**).
   - Observed-history lags (`1, 2, 3, 7, 14, 30d`), EMAs (`3, 7, 14d`), and streaks computed strictly from verified `>=16h` prior days + explicit `obs_age_minutes` and `n_stations_reporting` masks.
2. **Native Forecast Vintages (captured strictly `<=22:55 IST` before target day `t+1`):**
   - Open-Meteo `NWP` (`t0` + `t+1`: temp, RH, surface pressure, precip, 10m wind/dir/u/v, cloud, afternoon-to-evening collapse, CAPE, BLH, 80m/925/850 hPa stability & shear where verified in live API).
   - Open-Meteo `CAMS` (trained **explicitly as modeled proxy** — never merged into ground columns).
   - `FMI SILAM 00Z` (`t+1` PM2.5/PM10/O3/NO2 point forecasts).
3. **Satellite & Reanalysis:** NASA FIRMS NRT (`13` upwind FRP features, `acq_date <= issue_date_ist`), settled Open-Meteo ERA5 `lag-5` BLH/wind (`3` features).
4. **Static & Calendar:** `city_id`, `basin_id`, `elevation_m`, lat/lon, cyclic doy/month/dow, weekend, Diwali window, smoothed train-only Empirical-Bayes priors.

### C. Target & Honest Evaluation Protocol
- **Primary target:** Next-day (`t+1`) canonical daily CPCB NAQI (`>=16h` observed IST hours, `>=3` pollutants incl. PM2.5 or PM10) + 3-class tier (`<=100`, `101–300`, `>300`) + binary high-risk (`AQI > 300`).
- **Chronological split & embargo:** Rolling-origin / strict forward split (earliest `60%` Train, next `20%` Val-Opt/Val-Cal with `>=7d` embargo, final `20%` untouched Test) — zero shuffling, zero peeking at test labels for thresholds.
- **Comparison baselines (identical records):** `V3.9_RT_Snapshot_Hybrid`, `V3.8.1_Ops_Clean`, and persistence.
- **Metrics reported (all genuine, with paired 7-day block bootstrap 95% CIs + Holm/BH-FDR):**
  - Regression: `R²`, `RMSE`, `MAE`, skill vs persistence, conformal 80%/90% coverage & width.
  - 3-Class: Accuracy, Balanced Accuracy, Macro F1, ROC-AUC (OvR), confusion matrix.
  - Binary High-Risk (`>300`): Precision, Recall, PR-AUC, ROC-AUC, FAR (`FP/(FP+TN)`), Brier, ECE, Sensitive Recall, Non-Delhi vs Delhi slices, seasonal slices, and `AQI 275–325` boundary slice.
- **Targets vs realistic bounds:**
  - *Aspirational stretch targets:* `Acc > 90%`, `HR Recall 80–85%` at `HR Precision >= 85%`. *(Note: prior historical audits with full raw hourly CPCB + 8 ground met sensors peaked at `89.81%` 3-class accuracy because `47.1%` of errors fall in `AQI 90–110`, and `~61–63%` recall at `>=85%` precision; treat `>90%` and `80–85%` as stretch goals rather than guaranteed outcomes.)*
  - *Minimum promotion gates (no auto-promotion):* Strictly beat `V3.9_RT_Snapshot_Hybrid` on `R²`, `MAE`, `RMSE`, 3-class `Acc`, `Macro F1`, and `Balanced Accuracy` with non-degraded `HR Precision >= 85%`, `FAR`, `Sensitive Recall`, and `Unseen-city` generalization across `>= 1,000` verified prospective pairs (`>= 60` days, `>= 15` cities, `>= 4` regions, `>= 2` seasons).

### D. Candidate Model Suite (Only Once Data Gates Pass)
1. **Baseline anchors:** Frozen `V3.9_RT_Snapshot_Hybrid` & `V3.8.1_Ops_Clean` + persistence.
2. **Tabular boosting:** CatBoost + HistGradientBoosting (regression + residual + multi-quantile + 3-class ordinal/multiclass) on live-native OGD + `bg292` + NWP/CAMS/SILAM/FIRMS.
3. **Lightweight spatio-temporal neural (optional):** `TCN`/`GRU` over native `<=21 IST` OGD sub-index sequences + `K=16` wind-aligned `bg292` graph (trained in isolated `AirSevaE1Env`, MPS-verified).
4. **Ensemble + calibration:** Validation-only simplex blending + split/Mondrian conformal intervals.

---

## 5. Ongoing Operations & Preservation Check

- `launchd` `com.airseva.collector`: **`- 0 com.airseva.collector`**, `collector.err.log = 0 B`, hourly Zstd `bg292` Parquet (`68 KB` for `3,927` unique rows at `05:00 IST`) + `V3.9_RT_Snapshot_Hybrid` prospective logging nightly at **`22:55 IST`**.
- `AirSeva/database/airseva.db`: `91f6377d3b28efbb4294167a7eec28d09b32d2c09e4029861d9aa2f9473b9c97` (unchanged).
- Non-DB frozen artifacts: **`22/22` exact** · `E1` components: **`17/17` exact**.
