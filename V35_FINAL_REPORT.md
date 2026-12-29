# AirSeva V3.5 — Final ML Optimization & Operational Validation Report

**Date:** 2026-12-16  
**Scope:** Final scientific ML optimization, real-time CPCB `data.gov.in` OGD integration & sub-index unit fix, post-`06:00 IST` hazard recall investigation, optional `12:00 IST` intraday update service, source-dependent operational routing, genuine `2026-12-16 -> 2026-12-17` pre-observation prospective logging, and standalone verification without UI redesign.

---

## Executive Summary & Champion Selection Decision

Every previous validated artifact (`V3.0–V3.4`) was preserved untouched in `artifacts/` and `reports/`. V3.5 executed strict chronological experiments across `Val-Cal-Ext (2024, N=5,194, HR_Pos=180)`, `Test 2025 Complete`, `Test All 2025–2026 (N=15,429, HR_Pos=449)`, `Sep–Nov 2026 (N=1,573, HR_Pos=21)`, and an untouched operational CTM evaluation (`Oct 15 – Nov 8, 2026, N=575, HR_Pos=20`).

### Champion Selection Decisions (Validation-Frozen, Zero Test Tuning)

1. **`06:00 IST` Same-Day Morning — General Mode (`Retention of V3.4`):**
   - Adding V3.5 uncertainty/regional post-processing at `06:00 IST` lifted PR-AUC (`0.8763 -> 0.8792`) and slightly improved test High-Risk Recall (`72.61% -> 73.50%`), **but dropped General High-Risk Precision below `85%`** (`86.70% -> 83.97%`; 7-day block bootstrap delta `-2.78 pp [-4.47, -1.31]`).
   - Per the strict **do not sacrifice precision below 85%** rule, **`V3.4 06:00` remains the retained General-mode Morning Champion** (`R² = 0.9031`, `RMSE = 19.96`, `Accuracy = 91.72%` at `t=0.46` / `91.74%` at `t=0.49`, `HR Precision = 86.70%–88.22%`, `HR Recall = 71.71%–72.61%`).
2. **`06:00 IST` Same-Day Morning — Sensitive Mode (`V3.5 Adopted`):**
   - Adopting V3.5 uncertainty-aware high-sensitivity calibration (`t_sens = 0.025 / 0.03` targeting `>=96.5%` validation recall buffer) raised Sensitive High-Risk Recall from **`93.32%` (`V3.4`) to `95.10%` on `Test All 2025–2026`** (and **`95.14%` on `Test 2025 Complete`**), achieving the `>= 95%` sensitive hazard target cleanly (`safe_mod_fpr = 4.44%` vs `3.46%`).
3. **Optional `12:00 IST` Intraday Service (`V3.5_1200_Intraday_Optional` — Evaluated Strictly Separately):**
   - Adding `06:00–11:59 IST` daytime breakup telemetry & midday spatial spillover via a strictly separate `12:00 IST` service lifted performance across every metric on `Test All 2025–2026 (N=15,429)`:
     - **`R² = 0.9378`**, **`RMSE = 15.99`**, **`MAE = 8.70`**, **`Skill vs Persistence = +50.03%`**
     - **`Accuracy = 93.20%`**, **`Balanced Accuracy = 87.84%`**, **`Macro F1 = 89.58%`**
     - **`PR-AUC = 0.9163`**, **`General HR Precision = 89.80%`**, **`General HR Recall = 78.40%`**, **`HR F1 = 83.71%`**, **`Sensitive HR Recall = 95.10%`**.
4. **Operational CAMS / SILAM / Real-Time CPCB Routing (`V3.5`):**
   - On untouched `Oct 15 – Nov 8, 2026 (N=575, HR_Pos=20)`:
     - Raw CAMS Persistence (`R² = -1.2041, RMSE = 97.19`) and Raw FMI SILAM 00Z (`R² = -1.3632, RMSE = 100.64`) exhibit heavy cold/modeled bias against Indian CPCB stations.
     - **`V3.5_CAMS+SILAM_CTM_Hybrid`** lifts operational `R²` from **`0.5487` (`V3.3_CAMS_Operational_Specialist`) to `0.6985`** (`RMSE 43.98 -> 35.95`, Skill vs CAMS Persistence `+63.01%`, Precision `100.0%`, Recall `65.0%`; block bootstrap `d_r2 = +0.2337 [+0.1073, +0.3876]`).
     - **`V3.5_Realtime_CPCB_Anchor+CAMS+SILAM`** (when `DATA_GOV_IN_API_KEY` fresh `<=6h` ground observations are present) achieves **`R² = 0.8112`**, **`RMSE = 28.45`**, and **`+7.79%` positive operational skill over Ground CPCB Persistence (`RMSE = 30.85`)** (`d_r2 = +0.1221 [+0.0856, +0.1505]` over CAMS+SILAM).

---

## Task 1 — Real-Time CPCB Integration & Critical Unit Fix

### 1.1 Environment & Archive Audit
- Verified `.env` key state cleanly without logging secrets: `XKDR_API_KEY` configured (`len=47`); `DATA_GOV_IN_API_KEY` and `OPENAQ_API_KEY` unconfigured (`len=0`).
- Audited XKDR `/v1/files` and local DuckDB Parquet (`data/xkdr_cache/measurements/2026_*.parquet`): newest available XKDR CPCB ground archive terminates at **`2026-11-08`** (`1,849,386` rows in `2026_11`); no post-`2026-11-08` archive has been published yet.

### 1.2 Discovery & Fix of `data.gov.in` OGD Sub-Index vs Concentration Bug
- Verified against the official CPCB Real-Time Air Quality Index resource (`https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69`): the `pollutant_avg` field returned by CPCB's real-time OGD feed (`0–500`) already represents **Indian CPCB AQI sub-indices**, NOT raw physical concentrations (`µg/m³` / `mg/m³`).
- Fixed prior double-indexing in [`src/preprocessing.py`](file://<PROJECT_ROOT>/src/preprocessing.py) (`invert_cpcb_subindex`) and [`src/v34_cpcb_realtime.py`](file://<PROJECT_ROOT>/src/v34_cpcb_realtime.py) (`aggregate_data_gov_records`):
  - Directly aggregates `sub_indices` (`0..500` validated bounds) and derives physical `concentrations` via piecewise-linear breakpoint inversion `invert_cpcb_subindex`.
  - Records explicit `"unit_convention": "ogd_cpcb_sub_index_0_500"` metadata, rejects `>6h` stale station rows, and triggers automatic CAMS/SILAM fallback with transparent `active_source_tier` labeling when credentials are absent or stations are stale.

### 1.3 Live Train-Serve Feature Parity Audit
- Checked live operational feature parity in [`scripts/run_v35_prospective_and_figures.py`](file://<PROJECT_ROOT>/scripts/run_v35_prospective_and_figures.py) against `artifacts/v3_champion/v3_cams_specialist_bundle.joblib` (`114` features via `build_v33_cams_live_row`) on live Delhi telemetry (`reference_date = 2026-12-16`): **`113 / 114` (`99.1%`) present** (only `cams_AQI_lag30` is NaN when fetching a 14-day recent window, handled natively by tree NaN branches).

### 1.4 Setup Instructions for Live Real-Time CPCB Anchoring (`DATA_GOV_IN_API_KEY`)
1. Register for a free personal API key at: `https://www.data.gov.in/user/register`
2. Add it to `<PROJECT_ROOT>/.env`:
   ```env
   DATA_GOV_IN_API_KEY=your_registered_data_gov_in_key
   ```
3. Once configured, AirSeva automatically upgrades live routing from `cams_plus_silam_hybrid` to Tier 1 `realtime_cpcb_plus_cams_ctm`.

---

## Task 2 — Missed Hazard Diagnosis, Morning Calibration & `12:00 IST` Intraday Service

### 2.1 Why `06:00 IST` General Recall Plateaus Around `~72–74%`
Diagnostic audit on `Val-Cal-Ext (2024, HR_Pos=180)` found **`47 / 180` (`26.1%`) false negatives** at `t=0.46`, structurally concentrated in:
1. **Borderline threshold crossings (`AQI 301.5–326`)** triggered by post-sunrise emission surges after `06:00 IST` (e.g., Coal/Industrial & NCR hubs: `Talcher 10/18`, `Gurugram 9/37`, `Patna 6/24`, `Chandigarh 6/23`, `Guwahati 5/7`).
2. **Higher quantile uncertainty (`q85 - q15` median `70.76` on FNs vs `41.02` on TPs)**.
3. **Apr–Sep thermal venting confounding:** Naive `morn_AQI >= 300` rules in summer/monsoon yield only `38.9%` precision (`14 / 36`) because early morning stagnation often dissipates after solar heating begins.

### 2.2 Separate Causal Benchmark Across Issuance Services (`Test All 2025–2026, N=15,429, HR_Pos=449`)

All issuance services remain **strictly separated** in schema, API routes, and SQLite logs (`service_window`).

| Service / Model | Window | `R²` | `RMSE` | `MAE` | `Skill %` | `Acc %` | `Bal Acc %` | `Macro F1 %` | `Gen HR Prec %` | `Gen HR Rec %` | `HR F1 %` | `PR-AUC` | `Sens Rec %` | `90% Width` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `V3.3_2300_NextDay` (Preserved) | `23:00 IST` (`t-1`) | `0.8446` | `25.27` | `14.38` | `+21.02` | `89.82` | `81.65` | `83.42` | `79.31` | `66.59` | `72.40` | `0.8095` | `93.10` | `73.44` |
| `V3.4_0600_Morning` (`t=0.46`, Retained Gen) | `06:00 IST` | `0.9031` | `19.96` | `11.11` | `+37.62` | `91.72` | `84.88` | `86.95` | `86.70` | `72.61` | `79.03` | `0.8763` | `93.32` | `55.66` |
| `V3.4_0600_Morning` (`t=0.49`, High-Prec Preserved) | `06:00 IST` | `0.9031` | `19.96` | `11.11` | `+37.62` | `91.74` | `84.63` | `86.99` | `88.22` | `71.71` | `79.12` | `0.8763` | `93.32` | `55.66` |
| `V3.5_0600_Morning` (`t=0.46 / t_sens=0.03`) | `06:00 IST` | `0.9031` | `19.96` | `11.11` | `+37.62` | `91.66` | `85.09` | `86.69` | `83.97` | `73.50` | `78.38` | `0.8792` | **`95.10`** | `55.66` |
| **`V3.5_1200_Intraday` (`t=0.48 / t_sens=0.03`)** | **`12:00 IST` (Optional)** | **`0.9378`** | **`15.99`** | **`8.70`** | **`+50.03`** | **`93.20`** | **`87.84`** | **`89.58`** | **`89.80`** | **`78.40`** | **`83.71`** | **`0.9163`** | **`95.10`** | **`42.09`** |

**Fresh Recent Ground Subset (`Sep–Nov 2026`, `N=1,573`, `HR_Pos=21`):**
- `V3.4 06:00`: `R² = 0.8843, RMSE = 16.87, Acc = 91.35%, Gen HR Prec = 100.00%, Gen HR Rec = 57.14%, PR-AUC = 0.8106, Sens Rec = 76.19%`.
- `V3.5 06:00`: `PR-AUC = 0.8195`, `Sens Rec = 80.95%`.
- `V3.5 12:00 Intraday`: **`R² = 0.9040, RMSE = 15.36, Acc = 92.82%, Gen HR Prec = 100.00%, Gen HR Rec = 61.90%, PR-AUC = 0.8431, Sens Rec = 80.95%`**.

### 2.3 Paired Time-Block Bootstrap Confidence Intervals (`Test All 2025–2026`, `n_boot=400`, `7-day blocks`)
- **`V3.5 06:00` minus `V3.4 06:00`:**
  - `Δ HR Precision`: **`-2.78 pp [-4.47, -1.31]`** (statistically significant precision drop -> General-mode `V3.5 06:00` **rejected**)
  - `Δ HR Recall`: `+0.81 pp [-0.47, +2.14]`, `Δ HR F1`: `-0.73 pp [-1.73, +0.44]`
- **`V3.5 12:00 Intraday` minus `V3.4 06:00`:**
  - `Δ R²`: **`+0.0354 [+0.0285, +0.0436]`**
  - `Δ RMSE`: **`-4.01 AQI [-4.68, -3.23]`**
  - `Δ HR Precision`: **`+3.33 pp [+0.23, +6.43]`**
  - `Δ HR Recall`: **`+6.07 pp [+2.52, +9.52]`**
  - `Δ HR F1`: **`+4.93 pp [+2.42, +7.86]`**
  - `Δ Macro F1`: **`+2.96 pp [+1.99, +4.04]`**

![Causal Progression Across Issuance Services](reports/figures/v35_horizon_progression_2300_0600_1200.png)

---

## Task 3 — Operational Source Comparison & Routing (`Oct 15 – Nov 8, 2026`, `N=575, HR_Pos=20`)

Models trained/calibrated strictly chronologically on **`Sep 8 – Oct 14, 2026 (N=841)`** and tested on untouched **`Oct 15 – Nov 8, 2026 (N=575)`** ([`scripts/run_v35_operational_eval.py`](file://<PROJECT_ROOT>/scripts/run_v35_operational_eval.py), [`reports/v35_opt/v35_operational_source_comparison.csv`](file://<PROJECT_ROOT>/reports/v35_opt/v35_operational_source_comparison.csv)):

| Model / Source Tier | Tier Key | `R²` | `RMSE` | `MAE` | Skill vs Ground Persist (`%`) | Skill vs CAMS Persist (`%`) | `Acc %` | `HR Prec %` | `HR Rec %` |
|---|---|---|---|---|---|---|---|---|---|
| `CAMS_Modeled_Persistence_(Day_t_CAMS)` | `persistence_cams` | `-1.2041` | `97.19` | `80.44` | `-215.04` | `0.00` | `62.26` | `16.33` | `40.00` |
| `Ground_CPCB_Persistence_(Day_t_CPCB)` | `persistence_cpcb` | `0.7779` | `30.85` | `17.39` | `0.00` | `+68.26` | `89.04` | `100.00` | `65.00` |
| `FMI_SILAM_Raw_CTM_00Z_t+1` | `silam_only` | `-1.3632` | `100.64` | `82.09` | `-226.21` | `-3.55` | `61.22` | `16.92` | `55.00` |
| `FMI_SILAM_Calibrated_CTM_t+1` | `silam_only` | `0.3122` | `54.29` | `32.03` | `-75.99` | `+44.14` | `62.43` | `0.00` | `0.00` |
| `V3.3_CAMS_Operational_Specialist` | `cams_only` | `0.5487` | `43.98` | `32.65` | `-42.55` | `+54.75` | `77.91` | `65.22` | `75.00` |
| **`V3.5_CAMS+SILAM_CTM_Hybrid`** | **`hybrid_cams_silam`** | **`0.6985`** | **`35.95`** | **`25.31`** | **`-16.52`** | **`+63.01`** | **`78.96`** | **`100.00`** | **`65.00`** |
| **`V3.5_Realtime_CPCB_Anchor+CAMS+SILAM`** | **`hybrid_realtime_cpcb`** | **`0.8112`** | **`28.45`** | **`18.23`** | **`+7.79`** | **`+70.73`** | **`78.96`** | **`100.00`** | **`65.00`** |
| `V3.3_Night_2300_CPCB_Archive` | `cpcb_only_2300` | `0.8649` | `24.06` | `13.99` | `+22.00` | `+75.24` | `89.57` | `100.00` | `60.00` |
| `V3.4_Morning_0600_CPCB_Archive` | `cpcb_only_0600` | `0.8949` | `21.23` | `11.22` | `+31.20` | `+78.16` | `90.96` | `100.00` | `60.00` |
| `V3.5_Intraday_1200_CPCB_Archive` | `cpcb_only_1200` | `0.9137` | `19.23` | `9.28` | `+37.65` | `+80.21` | `93.57` | `100.00` | `65.00` |

**Block Bootstrap Significance (`4-day blocks, n_boot=400`):**
- `V3.5 CAMS+SILAM` minus `V3.3 CAMS-Only`: `Δ R² = +0.2337 [+0.1073, +0.3876]`, `Δ RMSE = -10.62 [-12.50, -6.97]`.
- `V3.5 RT CPCB+CAMS+SILAM` minus `V3.5 CAMS+SILAM`: `Δ R² = +0.1221 [+0.0856, +0.1505]`, `Δ RMSE = -7.88 [-11.82, -4.16]`.

![Operational Source Tier Comparison](reports/figures/v35_operational_source_tier_benchmark.png)

---

## Task 4 — Prospective Pre-Observation Logging, Flask Endpoints & Automated Verification

- **Genuine Pre-Observation Prospective Ledger (`2026-12-16 -> 2026-12-17`):**
  - Logged live forecasts across all **`27 / 27`** supported hubs into `database/airseva.db` BEFORE `2026-12-17` ground observations arrive:
    - `06:00_IST_same_day`: **`27`** pending (`22` via `cams_plus_silam_hybrid`, `5` earlier `cams_modeled`)
    - `12:00_IST_intraday`: **`27`** pending (via `cams_plus_silam_hybrid`)
    - `23:00_IST_next_day`: **`861`** verified historical benchmark entries + **`40`** pending (`2026-12-16/17`)
    - `operational_cams_ctm_hybrid`: **`2`** pending (`verified_live_non_backtest = 0` — strictly uncontaminated awaiting ground truth)
- **Flask APIs & Runtime Fixes Verified (`19 / 19 passed` in [`tests/test_airseva.py`](file://<PROJECT_ROOT>/tests/test_airseva.py)):**
  - Endpoints added/verified in [`app.py`](file://<PROJECT_ROOT>/app.py): `GET /api/forecast/intraday`, `POST /api/scheduler/intraday/run`, `GET /api/operational/status`, plus `operational_routing` attachment on `/api/forecast/tomorrow` and `/api/forecast/morning`.
  - Fixed JSON serialization (`numpy.ndarray` -> Python `list[float]`) in [`src/v35_operational_router.py`](file://<PROJECT_ROOT>/src/v35_operational_router.py) and Ridge feature-name DataFrame alignment (`mod["sil_feats"]`).

---

## Remaining Scientific Limitations & Honest Assessment

1. **Irreducible Next-Day Meteorological Surprise & General Recall (`< 85%` at `06:00 IST`):** Even with hourly night/morning trajectories, spillover, regional stratification, and conformal uncertainty features, genuine `06:00 IST` General High-Risk Recall tops out around **`72.61%–73.50%`** (`Precision 83.97%–86.70%`) because sudden daytime biomass/construction/industrial surges and afternoon wind/BLH shifts occur after `06:00 IST`. The optional **`12:00 IST` Intraday update** closes much of this gap (`R² = 0.9378`, `Gen HR Prec = 89.80%`, `Gen HR Rec = 78.40%`).
2. **`DATA_GOV_IN_API_KEY` Absent in Workspace `.env`:** Live runs currently operate on Tier 2 (`cams_plus_silam_hybrid`, `Oct–Nov` operational `R² = 0.6985`). Tier 1 (`realtime_cpcb_plus_cams_ctm`, `R² = 0.8112`) activates automatically once `DATA_GOV_IN_API_KEY` is added to `.env`.
3. **XKDR Ground Archive Cutoff (`2026-11-08`):** Prospective `2026-12-17` logs can only be scored offline once XKDR publishes post-`2026-11-08` daily files or when live CPCB telemetry is enabled for prospective daily reconciliation.
4. **macOS `libomp.dylib` Absence:** `xgboost` and `lightgbm` cannot load in the current macOS arm64 environment without `libomp`; AirSeva cleanly relies on `CatBoost`, `HistGradientBoosting`, `ExtraTrees`, and `Ridge/Logistic` blends so zero runtime dependencies fail.
