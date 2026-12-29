# AirSeva V3.11 — Continuous Hourly Collection, CTM Archive Audit & Root-Cause Report

**Executive Summary:** Rather than repeating saturated model-tuning loops on the same `2015–2023` archive, AirSeva V3.11 deploys **automated continuous hourly real-time CPCB + station-level + `CAMS/NWP/SILAM` `t+1` forecast archiving**, builds **genuine `1d / 3d / 7d` ground pollution trends** with zero fabrication, archives **`102` days (`2,754` rows, `2026-09-08..2026-12-18`) of `FMI SILAM v6.1 00Z` runs** before THREDDS rolls them off, audits **`CAMS` / `SILAM` / `IITM` / `Copernicus ADS`** availability live, and quantitatively explains **(a) why `Delhi` hits `~90%+` while other cities lag**, **(b) why `Summer/Monsoon` fail (`38×` `O3` distribution shift!)**, and **(c) exact category-boundary error anatomy**. Morning (`V3.9_0600_Clean`), intraday (`V3.9_1200_Clean`), `V3.8.1_2300_Clean`, `V3.9_RT_Snapshot_Hybrid`, `templates/`, and `static/` remain completely preserved; zero synthetic/SMOTE data or leakage was introduced.

---

## 1. Continuous Automated Hourly Collector & Genuine `1d / 3d / 7d` Trends

Implemented in [`src/v311_continuous_collector.py`](src/v311_continuous_collector.py), CLI [`scripts/run_hourly_collector.py`](scripts/run_hourly_collector.py), macOS `launchd` unit [`scripts/com.airseva.collector.plist`](scripts/com.airseva.collector.plist), and read-only Flask endpoint `GET /api/collector/status` in [`app.py`](app.py).

* **What each hourly tick persists (deduplicated SQLite + atomic Parquet exports):**
  1. **City-hour snapshots:** `v39_cpcb_hourly_store` → `data/processed/v39_cpcb_incremental_store.parquet` (`103` rows, `25` cities, `2026-12-18..2026-12-19`).
  2. **Station-level raw observations:** `v311_cpcb_station_obs` → `data/processed/v311_cpcb_station_obs.parquet` (`42` rows, `7` stations from the `2026-12-19 07:03 IST` early-morning OGD partial refresh).
  3. **Permanent `t+1` CTM + NWP forecast archive:** `v311_ctm_forecast_archive` → `data/processed/v311_ctm_forecast_archive.parquet` (`19` `open_meteo_cams_fc` + `19` `open_meteo_nwp_fc` rows permanently captured for `target_date = 2026-12-20` before rolling windows expire).
  4. **Genuine `1d / 3d / 7d` trend builder (`compute_genuine_cpcb_trends()`):** Computes `aqi_lag1_obs`, `aqi_lag2_obs`, `aqi_lag3_obs`, `aqi_lag7_obs`, `aqi_roll3_obs`, `aqi_roll7_obs`, `trend_1d_diff`, `trend_3d_diff`, `trend_7d_diff`, `pm25_slope_17_22_today`, and `ready_for_lag1/3/7_model` strictly from real observed rows (**returns `None` when fewer days exist — never fabricated**). Current readiness (`2026-12-19`): `ready_for_lag1=0`, `ready_for_lag3=0`, `ready_for_lag7=0`, **`days_needed_for_lag7_retraining = 7`**.
  5. **Strict `≥16h` Prospective Reconciliation Gate (`reconcile_complete_days_only()`):** Pending `is_backtest=0` forecasts (`16` live pending) are reconciled ONLY against prior days with `≥16/24` distinct observed IST hours (`verified_live_non_backtest = 0` today).
* **Live Tick Verified (`2026-12-19T07:03:28+05:30`, `61.86s`):** `ogd_status = "ok"`, `ogd_total_reported = 145` (`3/27` hubs live during early-morning OGD refresh lag vs `4,011` records / `25/27` hubs at `2026-12-18 16:00 IST`), `station_rows_upserted = 42`, `ctm_rows_upserted = 38`, `reconciled_predictions = 0`.
* **Enable automatic hourly collection on macOS (`launchd`) or `cron`:**
  ```bash
  # macOS launchd (every 3600s, survives reboot):
  cp <PROJECT_ROOT>/scripts/com.airseva.collector.plist ~/Library/LaunchAgents/
  launchctl load ~/Library/LaunchAgents/com.airseva.collector.plist

  # Or cron (every hour at :05 IST):
  # 5 * * * * cd <PROJECT_ROOT> && <WORKSPACE_ROOT>/.venv/bin/python scripts/run_hourly_collector.py --once --include-silam >> data/ops_cache/collector.log 2>&1
  ```

---

## 2. Historical Chemical-Transport Forecast Audit (`CAMS`, `SILAM`, `IITM`)

| Source | Endpoint / Dataset Probed (`2026-12-19`) | Reachable? | Historical Archive Depth | Action Taken |
| :--- | :--- | :---: | :--- | :--- |
| **FMI SILAM v6.1** | `thredds.silam.fmi.fi/.../silam_glob_v6_1_sfc/runs/` | Yes (`200`) | **Rolling `99`-day catalog (`2026-09-10..2026-12-17`)**; zero 2024/2025 runs; ~1–2d lag (`2026-12-18` pending) | **Archived `2026-09-08..2026-12-18` (`102` days, `2,754` rows, `27` cities)** permanently to `v311_silam_ctm_sep_dec_2026.parquet` + `v34_silam_ctm_sep_nov_2026.parquet` |
| **Open-Meteo CAMS** | `previous-runs-api.open-meteo.com/v1/air-quality` | **404** | **None publicly archived** (live `forecast_days=4` works key-free) | Archiving live `t+1` CAMS forecasts daily in `v311_ctm_forecast_archive` starting `2026-12-19` |
| **Copernicus ADS (CAMS)** | `ads.atmosphere.copernicus.eu/.../cams-global-atmospheric-composition-forecasts` | Yes (`200` meta) | **Multi-year `00Z`/`12Z` global composition forecasts** (requires free `ADS_API_KEY`) | Documented exact dataset ID for next-phase multi-year historical CTM download |
| **IITM Pune (`SAFAR` / `AQEWS`)** | `ews.tropmet.res.in`, `safar.tropmet.res.in` | Web `200`, WMS `404` | **No documented open public REST archive API** | Noted blocker; do not scrape/bypass portals |

* **Clean `SILAM 00Z t+1` CTM Fusion Test (`Cal: Sep 8–Oct 14, N=841, HR=1` → `Test: Oct 15–Nov 8, 2026, N=575, HR=20`):**
  * `SILAM 00Z t+1` standalone: `Pearson r = 0.5499`, **`R² = −1.3632`, `RMSE = 100.64`** (coarse global grid bias without multi-year local calibration).
  * `V3.8.1_2300_Clean`: **`R² = 0.8886, RMSE = 21.85, MAE = 13.44, PR-AUC = 0.9283, Prec = 100.00%, Rec = 60.00%`** (`12 TP / 0 FP / 8 FN`).
  * `V3.8.1_2300_Clean + SILAM_00Z_t1` (`w=[0.9498, 0.0105]`): `R² = 0.8826, RMSE = 22.43, MAE = 13.60, PR-AUC = 0.9283, Prec = 100.00%, Rec = 60.00%` (no improvement over strong ground history).
  * `V3.9_RT_Snapshot_Hybrid`: `R² = 0.8527, RMSE = 25.13, MAE = 16.35, PR-AUC = 0.8858, Prec = 100.00%, Rec = 60.00%`.
  * `V3.9_RT_Snapshot_Hybrid + SILAM_00Z_t1` (`w=[0.9470, 0.0]`): `R² = 0.8547, RMSE = 24.95, MAE = 15.97, PR-AUC = 0.8858, Prec = 100.00%, Rec = 60.00%`.

---

## 3. Why `Delhi` Hits `~90%+` While Other Cities Perform Poorly (`Test All 2025–2026`)

Full table: [`reports/v311_ctm_and_collector/v311_delhi_vs_cities_diagnostics.csv`](reports/v311_ctm_and_collector/v311_delhi_vs_cities_diagnostics.csv).

| Metric | `Delhi` (`N=670, HR=142`) | Median Non-Delhi Hub (`HR≥3`, `13` cities) | Factor / Insight |
| :--- | :---: | :---: | :--- |
| Median Active `PM2.5` Stations | **`38.3`** | `3.0` | **`12.8×` denser** sensor averaging |
| `Train ≤ 2023` High-Risk Samples | **`1,067`** | `82` | **`13.0×` more** HR training examples |
| Day-to-Day Persistence Corr (`r`) | **`0.8999`** | `0.8332` | Synoptic winter smog vs local spikes |
| HR Events with `Δ≥+50` AQI Jump | **`19.7%`** | `42.9%` | **`2.2×` fewer** abrupt shocks |
| HR Borderline `301–315` Share | `16.2%` | — | Much clearer margin above `300` |
| `PM2.5`-Dominant / Winter+Post-Mon | **`97.9%` / `97.2%`** | — | Regime matches `Train` (`91.8%` `PM2.5`) |
| **`R²` / `Skill vs Persist` / `Prec` / `Rec` / `Sens`** | **`0.9096 / +32.71% / 91.37% / 89.44% / 100.00%`** | `0.8096 / — / — / 42.11% / —` | **`2.1×` higher recall** |

* **Spearman Correlations Across Cities:**
  * `Persist_Corr_r` vs `R²` (`n=25`): **`ρ = +0.937, p < 0.0001`**
  * `Median_Active_Stns` vs `R²` (`n=25`): **`ρ = +0.544, p = 0.005`**
  * **`HR_Jump_ge50_pct` vs `HR_Gen_Recall`** (`n=14`): **`ρ = −0.576, p = 0.031`**
  * `Test_HR_Prevalence_pct` vs `HR_Gen_Recall` (`n=14`): **`ρ = +0.536, p = 0.048`**

---

## 4. Weak Summer/Monsoon (`38×` `O3` Shift!) & AQI Category-Boundary Errors

* **Major `O3` Distribution Shift Discovery (`Train → Val → Test`):**
  * `Train ≤ 2023`: `5 / 4,464` (`0.11%`) HR days `O3`-dominant (`PM2.5: 4,099`, `PM10: 318`, `CO: 41`, `NO2: 1`).
  * `Val 2024`: `1 / 371` (`0.27%`) HR days `O3`-dominant (`PM2.5: 346`, `PM10: 24`).
  * **`Test 2025–2026`: `19 / 449` (`4.23%` — `38×` higher!)** HR days `O3`-dominant (`Gurugram: 12`, `Brajrajnagar: 6`, `Chennai: 1`) — explaining **`19 / 64` (`29.7%`)** of all missed Summer+Monsoon HR events! Notably, `Gurugram 2025-04-11..15` stayed `AQI 304–321` for 5 consecutive `O3` days while `V3.8.1` predicted `185–229` (no `sub_idx_O3` feature in `b38`, and negligible `O3` HR support in `2015–2023`).
* **Summer (`HR=47`: `8 TP / 39 FN / 39 Sens`):** `Median_Dust_Max = 877.0`, `46.8%` jump `≥+50`, `31.9%` start `<200` (`PM2.5: 31, O3: 12, PM10: 4`).
* **Monsoon (`HR=17`: `0 TP / 17 FN / 7 Sens`):** **`Median_T0_22 = 129.1` → `Median_True = 310.9` (`+181.0` AQI jump!)**, `82.4%` jump `≥+50`, `70.6%` start `<200` (`O3: 7, PM2.5: 7, PM10: 3`).
* **All 5 CPCB Category Boundaries (`Test All 2025–2026`, `v311_boundary_errors_test2526.csv`):**
  * `50`: `MAE=8.18, bias=+4.33, CatAcc±30=81.86%` | `100`: `MAE=13.13, bias=+2.55, CatAcc±30=79.24%` | `200`: `MAE=31.75, bias=−2.15, CatAcc±30=62.63%` | **`300`**: `MAE=45.19, bias=−37.53, miss(300..325)=57.44%, FA(275..300)=11.65%, CatAcc±30=54.75%` | **`400`**: `MAE=48.49, bias=−38.95, miss(400..425)=82.35%, CatAcc±30=54.55%`.

---

## 5. Cost-Sensitive vs Regional vs Regression-Classification Hybrid Comparison (`Test All 2025–2026`)

| Approach | Example Model | R² | RMSE | Acc | BalAcc | MacroF1 | HR Prec | HR Rec | PR-AUC | Spike Rec | Sens Rec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid (`Reg Exc + Cls`, Champ)** | `V3.8.1_2300_Clean (252f)` | **0.8425** | **25.44** | **89.77%** | 80.24% | **83.20%** | 84.64% | 62.58% | 0.7985 | 28.87% | 94.21% |
| **Regional + Hierarchical Hybrid** | `V3.10_Hierarchical+BasinCal` | 0.8418 | 25.50 | 89.75% | 79.95% | 83.00% | 84.71% | 61.69% | **0.7998** | 28.87% | **94.65%** |
| **Precision-Locked Meta-LR** | `V3.10_Logit_MetaLR` | 0.8418 | 25.50 | **89.77%** | 79.70% | 82.98% | **86.12%** | 60.80% | 0.7915 | 28.17% | **94.65%** |
| **Cost-Sensitive + Spike/Dust** | `V3.10_CB_SpikeDust_Single` | 0.8418 | 25.50 | 89.65% | 79.65% | 82.42% | 81.55% | 61.02% | 0.7825 | **33.10%** | **94.65%** |
| **Focal + Regime Ensemble** | `V3.10_SpikeFocalRegime_Ens` | 0.8418 | 25.50 | 89.66% | **80.47%** | 82.77% | 79.89% | **63.70%** | 0.7930 | 31.69% | **94.65%** |

---

## 6. Exact Next Steps Required to Move Toward `85%+` Pooled Recall

1. **Let `com.airseva.collector.plist` / `cron` run continuously for `7–30+` days:** Unlocks real `1d/3d/7d` lags in `V3.9_RT_Snapshot_Hybrid`, handles OGD partial early-morning refreshes automatically, produces the first verified live non-backtest predictions (`≥16h` completeness gate), and builds a multi-month `CAMS + NWP + SILAM` `t+1` archive.
2. **Fetch Multi-Year `cams-global-atmospheric-composition-forecasts` from Copernicus ADS** (free `ADS_API_KEY` at `https://ads.atmosphere.copernicus.eu/`) so `23:00 IST` models receive genuine archived `00Z`/`12Z` `t+1` `PM2.5/PM10/O3/Dust` chemical-transport forecasts instead of relying solely on Day-`t` ground + NWP.
3. **Add `CPCB O3` max-8h sub-index + recent `2025–2026` incremental ground data** once fresh ground observations accumulate, specifically closing the `38×` `O3` distribution shift (`Gurugram`/`Brajrajnagar` Summer/Monsoon events).
4. **Add Point-Source & Satellite Feeds:** `INSAT-3D/3DR` AOD, `NASA FIRMS` `2026+` NRT aggregation, and industrial emission indicators for single-station coal hubs (`Talcher`, `Brajrajnagar`, `Jorapokhar`).
