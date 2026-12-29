# AirSeva — AI-Powered Air Quality Forecasting & Environmental Risk Intelligence

[![AirSeva CI](https://github.com/NagulSyed123/AirSeva/actions/workflows/ci.yml/badge.svg)](https://github.com/NagulSyed123/AirSeva/actions/workflows/ci.yml)
[![Champion Model](https://img.shields.io/badge/Champion-V3.8.1__2300__Clean-10b981.svg)](#7-performance-summary-production--consolidated-research)
[![Operational Model](https://img.shields.io/badge/Operational-V3.9__RT__Hybrid-0ea5e9.svg)](#7-performance-summary-production--consolidated-research)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)](runtime.txt)
[![Flask 3.1.3](https://img.shields.io/badge/Flask-3.1.3-0f766e.svg)](requirements.txt)
[![CatBoost 1.2.10](https://img.shields.io/badge/CatBoost-1.2.10-d97706.svg)](requirements.txt)
[![Model Release](https://img.shields.io/badge/Assets-v3.12.0--models-64748b.svg)](https://github.com/NagulSyed123/AirSeva/releases/tag/v3.12.0-models)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

> **Know the air ahead.**  
> An end-to-end, zero-leakage environmental intelligence platform that forecasts air quality across Indian cities, estimates split-conformal uncertainty intervals, separates historical benchmarks from prospective live monitoring, and translates forecasts into personalized non-clinical outdoor exposure guidance.

**Author:** Syed Nagulmeera · B.Tech CSE (AIML), SRM University AP

### Active Model Governance at a Glance

> **Why does the platform release say `v3.12` when `V3.8.1` won?**  
> **`v3.12`** is the **software platform release milestone** (integrating the Flask dashboard, Health Intelligence 360°, Weather Intelligence, AirSeva Voice, and MLOps pipeline). In ML benchmarking, **`V3.8.1_2300_Clean` remains the winning frozen champion (`champion_replaced = false`)** — `V3.12_Residual_Challenger` is retained in **shadow mode only** and has *not* replaced the champion.

| Role | Model | Horizon / Input | Status |
|---|---|---|---|
| **Historical Benchmark Champion (Winner)** | **`V3.8.1_2300_Clean`** (`252f`) | `23:00 IST → Day +1` | **Frozen Champion** (`champion_replaced = false`) |
| **Current Live Operational Model** | **`V3.9_RT_Snapshot_Hybrid`** (`143f`) | Live OGD CPCB + CAMS/NWP (+ SILAM) | **Active Live Service** |
| **Operational Fallback** | `V3.8.1_Ops_Clean` (`99f`) | Open-Meteo CAMS + NWP (no CPCB snapshot) | Active Fallback |
| **Shadow Challenger** | `V3.12_Residual_Challenger` (`252 + 126 Δ`) | `23:00 IST → Day +1` (ADS CAMS ΔAQI) | Shadow Only (*Not Deployed*) |
| **Same-Day Services** | `V3.9_0600_Clean` (`377f`) · `V3.9_1200_Clean` (`465f`) | `06:00` / `12:00 IST → Same Day` | Active Service (Separate Horizons) |

---

## 1. Problem Statement & Objectives

Urban air pollution in India fluctuates rapidly across seasons, boundary-layer inversions, and localized spikes. Raw pollutant numbers rarely help citizens answer everyday questions: *What will tomorrow's AQI be? How uncertain is the forecast? Should I run outdoors, modify duration, or stay indoors?*

**AirSeva** addresses this through five focused engineering objectives:
1. **Leakage-Safe Causal Forecasting:** Strict issuance-time cutoffs (`22:59:59 IST` for next-day Day +1; separate `06:00 IST` morning and `12:00 IST` midday same-day windows) with zero future-hour or delayed reanalysis leakage.
2. **Honest Benchmark Separation:** Frozen `2025–2026` historical development benchmarks (`N=15,429` frozen snapshot; `N=15,715` recovered consolidation panel) are strictly separated from live operational backtests and ongoing prospective shadow verification (`is_backtest=0`, `≥16h` completeness gate).
3. **Uncertainty & Explainability:** Distribution-free `80%`/`90%` split-conformal prediction intervals calibrated on disjoint `2024 Val` data plus deployed-ensemble `TreeSHAP` attributions.
4. **Actionable Everyday UX:** Map-first India dashboard, monthly provenance-separated AQI calendar, 4-city analytics with CSV export, Health Intelligence 360°, AirSeva Voice (EN/HI/TE), and non-clinical 5-tier outdoor recommendations.
5. **Security & Efficiency:** Strict CSP (`style-src 'self'`, zero external CDNs), CSRF/admin guards on mutating `POST` routes, allowlisted report downloads, zero synthetic training data, and lightweight server caching.

---

## 2. Key Innovations

- **Unified `State → City` Location Hierarchy & Searchable Combobox:** Single shared accessible combobox across Dashboard, Forecast, Activity Planner, Health Intelligence, and City Comparison (`State / UT → Searchable City Selector → Data Mode → Search Button`).
- **Clear Color-Coded 5-Tier Recommendation Cards:** Presentation-only mapping over the unchanged evidence-based advisory engine (*You can go outside — normal precautions recommended*, *You can go outside, but be careful*, *Limit outdoor activities*, *Prefer staying indoors*, *Insufficient information to recommend*), shown separately for current conditions and tomorrow's forecast, with concise `Why?` reasons, practical precautions, dynamic avatars, and honest non-guarantee wording.
- **Environmental Health Intelligence 360° (`/health-intelligence`):** Multi-select profiles, `No Known Condition`, `Not Sure`, searchable `Other Health Condition` catalog (`26` evidence-referenced educational entries awaiting clinical review), interactive anatomical SVG body explorer, and independent emergency helplines (`112` / `108` / `102`).
- **AirSeva Voice (EN / HI / TE, Push-to-Talk Only):** Zero-LLM grounded voice assistant with dedicated speech normalization (`src/voice_speech_normalizer.py`) for `AQI`, `PM2.5`, `PM10`, `NO₂`, `SO₂`, `CO`, `O₃`, `CPCB`, `CAMS`, `COPD`, `R²`, `RMSE`, `MAE`, units, and Indian cities/states, with ambiguity confirmation and zero audio/transcript persistence.
- **Shadow Champion–Challenger MLOps:** `V3.8.1_2300_Clean` (frozen historical benchmark champion), `V3.9_RT_Snapshot_Hybrid` (current real-time operational model), `V3.8.1_Ops_Clean` (no-CPCB-snapshot fallback), and `V3.12_Residual_Challenger` (shadow challenger) operate cleanly alongside `06:00`/`12:00 IST` same-day models. `V3.8.2` KD and `S0_DropRobust` research branches are closed and archived without production promotion.
- **Strict Zero-Synthetic Integrity:** Verified across `src/` and `scripts/` — `0` SMOTE, `0` ADASYN, `0` GAN-generated rows, and `0` fabricated observations.

---

## 3. Application Screenshots & Consolidated Evaluation Figures

### India AQI Map Dashboard, Monthly Planner & City Analytics
| India AQI Map Dashboard (`1366×860`) | Monthly Planner (`390×844` Mobile) | City Analytics (`1366×860`) |
|---|---|---|
| ![Dashboard Desktop](docs/screenshots/dashboard_desktop.png) | ![Planner Mobile](docs/screenshots/planner_mobile.png) | ![Analytics Desktop](docs/screenshots/analytics_desktop.png) |

### Consolidated Next-Day ML Evaluation (`Dev 2025–2026`, `N=15,715`)
| Actual vs Predicted Next-Day AQI | Regression `R²`, RMSE & MAE Comparison |
|---|---|
| ![Actual vs Predicted AQI](docs/figures/01_actual_vs_predicted_aqi.png) | ![Regression Comparison](docs/figures/02_regression_r2_rmse_mae.png) |

| 3-Class Accuracy, Macro F1 & Balanced Accuracy | 3-Class Confusion Matrices (Raw Counts) |
|---|---|
| ![3-Class Performance](docs/figures/03_3class_accuracy_macro_f1_balacc.png) | ![3-Class Confusion Matrices](docs/figures/05_confusion_matrices_counts.png) |

| Residual Error Distribution & Band Heteroscedasticity | Separate Forecast Horizons (`23:00` / `06:00` / `12:00`) |
|---|---|
| ![Residual Distribution](docs/figures/04_residual_distribution_and_bands.png) | ![Forecast Horizons](docs/figures/07_forecast_horizon_progression.png) |

---

## 4. Core Features

- **Interactive India AQI Map (`/`):** Offline `3.5 KB` India SVG outline, `27` hub markers (`25` active in `2025–2026`), state/city cascade, pollutant orbs, Live vs Historical Replay toggle, Today vs Tomorrow gauges, 3-tab forecast chart, 3 issuance windows (`23:00`, `06:00`, `12:00`), and General/Sensitive risk advisory.
- **Monthly Outdoor Planner (`/planner`):** Month/year/Today navigation, strictly separated observed/modeled/forecast summaries, arrow-key accessible calendar grid, sticky date inspector, intensity selector, modeled hourly lower-risk windows (CAMS proxy), immutable forecast revision history, and RFC-5545 `.ics` export.
- **Consolidated City Analytics (`/analytics`):** Compares 1–4 cities under consistent forecast windows and CPCB units with CSV export.
- **Watchlist, Favourites, Recents & Alerts (`/`):** Stored solely in `localStorage` (zero server PII) with stateless alert evaluator (`/api/alerts/check`) and 6h cooldown.
- **Data & Reliability Centre (`/reliability`):** Data taxonomy, 3-window feature parity contracts, 7 source licenses & attributions, collector/prospective ledger counts, and future enhancements.
- **Model Insights (`/evaluation`):** Interactive 5-tab evaluation dashboard showcasing **Accuracy, Macro F1, Balanced Accuracy, Precision, `R²`, MAE, RMSE, ROC-AUC**, residual histograms, raw-count 3-class confusion matrices, historical prediction trends, separate horizon progression, TreeSHAP, conformal band coverage, sortable 25-city metrics, allowlisted reports, and live shadow monitoring.
- **Methodology (`/about`):** System overview, frozen governance, future enhancements, and non-clinical health disclaimer.

---

## 5. System Architecture & ML Pipeline

```mermaid
flowchart LR
  A["Data Collection\nXKDR CPCB · OGD API\nOpen-Meteo · CAMS · SILAM · FIRMS"] --> B["Preprocessing\nOfficial CPCB NAQI\n>=16/24h · >=6/8h (8h roll)"]
  B --> C["Feature Engineering\nStrict Cutoff Gates\n22:59 / 06:00 / 12:00 IST"]
  C --> D["Model Inference\nV3.8.1 Historical Champion\nV3.9 RT Operational · V3.12 Shadow"]
  D --> E["Uncertainty Estimation\nSplit-Conformal 80% / 90%\n(2024 Val-Cal-Ext)"]
  E --> F["Risk Advisory & UI\nGeneral / Sensitive Modes\nFlask + SQLite WAL"]
```

- **Backend:** Python (`3.9.6` local dev / `3.11` Docker target), Flask `3.1.3`, Gunicorn `23.0.0`, SQLite (`WAL` mode).
- **ML & Data:** CatBoost `1.2.10`, scikit-learn `1.6.1`, SHAP `0.49.1`, Optuna `5.0.0`, DuckDB `1.4.5`, PyArrow `23.0.1`, pandas `2.3.3`, NumPy `2.0.2`, SciPy `1.13.1`, joblib `1.5.3`.
- **Frontend:** Semantic HTML5, modular CSS (`dark`/`light` midnight-navy/teal/off-white tokens), vanilla ES JS, pure SVG charts — **zero external CDNs**.

---

## 6. Dataset Sources & Chronological Splits

- **Primary Archive:** `xKDR India Air Quality Database` (`143` monthly Parquet shards, `2015-01..2026-11`; `152.47M` hourly rows in production baseline, `182.28M` recovered rows across `39` cities in the research archive).
- **Atmospheric & Real-Time Feeds:** `data.gov.in` OGD CPCB live snapshots, Copernicus ADS CAMS `00Z t+1` (`SFC 20/20`, `ML137 19/20` — `2022Q2` genuinely NaN), Open-Meteo ERA5/NWP/CAMS proxy (`94.6%` BLH), FMI SILAM v6.1, NASA FIRMS VIIRS (`5.46M` recovered fire detections).
- **Official CPCB NAQI Rules:** `≥16/24h` for PM₂.₅/PM₁₀/NO₂/SO₂/NH₃; max 8h rolling mean (`≥6/8h`) for CO/O₃; `≥3` pollutants including PM₂.₅ or PM₁₀; clipped `[0, 500]`.
- **Chronological Partitions:** `Train ≤ 2023-12-23` (`N=53,207` frozen / `≤ 2023-12-30, N=54,999` recovered) · `Val 2024` (disjoint odd `Val-Opt` / even `Val-Cal`) · `Dev Benchmark 2025–2026` (`N=15,429` frozen / `N=15,715` recovered, `25` active cities) · `Unseen-12B` (`N=7,993` frozen / `N=8,036` recovered).

See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for provider attribution and licensing.

---

## 7. Performance Summary (Production & Consolidated Research)

> **Important interpretation notices:**
> - All tables below report **frozen `2025–2026` historical development benchmarks**; live operational monitoring is tracked separately through the prospective shadow ledger (`≥16h` completeness gate).
> - **`R²` is NOT classification accuracy.** `R²` measures AQI variance explained, *3-class accuracy* measures broad risk-tier agreement (`≤100` / `101–300` / `>300 AQI`), and `MAE` / `RMSE` report exact AQI prediction error.
> - **High-risk pollution events (`>300 AQI`) can be missed**, especially near category thresholds, during sudden onset spikes, outside Delhi, in summer/monsoon, and for peak ozone episodes.
> - **Complete Technical Evaluation Report:** All individual metrics — including class-wise diagnostics, row-normalized confusion matrices, calibration details, unresolved empirical limitations, and archived research runs — are published openly in **[`docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md`](docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md)**.

### A. Active & Service Models — Frozen Dev Benchmark (`N = 15,429`)

| Model / Role | Horizon | Features | R² | RMSE | MAE | Skill vs Persist | Accuracy % | Balanced Acc % | Macro F1 % | HR Precision % | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`V3.8.1_2300_Clean`** (Historical Benchmark Champion) | `23:00 IST → Day +1` | `252` | `0.8425` | `25.44` | `14.44` | `+20.49%` | `89.77%` | `80.24%` | `83.20%` | `84.64%` | `0.9787` |
| **`V3.9_RT_Snapshot_Hybrid`** (Current Operational Model) | `Live Snapshot → Day +1` | `143` | `0.8050` | `28.30` | `16.52` | `+13.54%` | `88.01%` | `73.80%` | `77.82%` | `87.34%` | `0.9719` |
| **`V3.12_Residual_Challenger`** (Shadow) | `23:00 IST → Day +1` | `252+126 Δ` | `0.8457` | `25.18` | `14.22` | `N/R` | `89.80%` | `80.55%` | `83.49%` | `85.33%` | `0.9789` |
| **`V3.9_0600_Clean`** (Morning)* | `06:00 IST → Same Day` | `377` | `0.9023` | `20.04` | `11.20` | `+37.37%` | `91.65%` | `84.66%` | `86.79%` | `86.83%` | `N/R` |
| **`V3.9_1200_Clean`** (Intraday)* | `12:00 IST → Same Day` | `465` | `0.9443` | `15.13` | `8.19` | `+52.71%` | `93.69%` | `88.99%` | `90.34%` | `89.60%` | `N/R` |

*\*Morning (`06:00`) and Intraday (`12:00`) evaluate shorter same-day horizons with overnight/morning readings unavailable at `23:00 IST` and cannot be equated with next-day forecasting. Persistence Day +1 RMSE = `31.99` (`R²=0.7509`). `N/R` = not saved in source artifact.*

### B. Consolidated Next-Day Research Comparison (Recovered Dev `N = 15,715`, Not Deployed)

| Model | Task | R² | RMSE | MAE | Accuracy % | Macro F1 % | Balanced Acc % | HR Precision % | ROC-AUC OvR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R_Ens_Simplex_RMSE` (`V3.8.1 + M1/M3 + CB384`) | Regression | **`0.8411`** | **`25.53`** | `14.16` | — | — | — | — | — |
| `R_Ens_RMSE_RegBias` *(Val-Opt selected)* | Regression | `0.8408` | `25.56` | `14.26` | — | — | — | — | — |
| `R_Ens_Simplex_MAE` | Regression | `0.8402` | `25.60` | **`14.07`** | — | — | — | — | — |
| `V3.8.1` *(matched baseline on N=15,715)* | Both | `0.8368` | `25.88` | `14.69` | `89.28%` | `82.53%` | `79.56%` | `85.19%` | `0.9679` |
| `C3_CB384_MultiClass` | 3-Class | — | — | — | **`89.81%`** | `83.07%` | `80.22%` | `83.33%` | **`0.9682`** |
| `C3_Protected_V381T2_Opt01` | 3-Class | — | — | — | **`89.81%`** | `82.87%` | `79.67%` | **`85.19%`** | `0.9679` |
| `C3_Protected_E1T2_Opt01` | 3-Class | — | — | — | `89.80%` | `83.09%` | `80.40%` | `82.71%` | `0.9681` |
| `C3_Stack_ValCal_MacroF1` | 3-Class | — | — | — | `89.60%` | **`83.22%`** | `83.48%` | `71.19%` | `0.9674` |

Paired 7-day block bootstrap vs `V3.8.1` (`N=15,715`): `R_Ens_RMSE_RegBias` achieved `ΔR² = +0.0041 [+0.0015, +0.0063]` and `ΔRMSE = -0.32 [-0.51, -0.12]` (`p=0.004`); `C3_Protected_V381T2_Opt01` achieved `ΔAcc = +0.53 pp [+0.25, +0.80]` (`p=0.004`). **Active production decision (`champion_replaced = false`):** `V3.8.1_2300_Clean` remains deployed pending independent prospective live validation.

### C. Separate Live Operational & Fallback Tier (`V3.9_RT_Snapshot_Hybrid` / `V3.8.1_Ops_Clean`)
- **`V3.9_RT_Snapshot_Hybrid` (`143` features — Current Operational Model):**
  - `Test All 2025–2026` (`N=15,429`): `R² = 0.8050`, `RMSE = 28.30`, `MAE = 16.52`, `Accuracy = 88.01%`, `Balanced Acc = 73.80%`, `Macro F1 = 77.82%`, `HR Precision = 87.34%`, `ROC-AUC = 0.9719`
  - `Sep–Nov 2026` (`N=1,550`): `R² = 0.8220`, `RMSE = 21.02`
  - `Oct 15–Nov 8, 2026` (`+SILAM CTM`, `N=575`): `R² = 0.8544`, `RMSE = 24.98`
- **`V3.8.1_Ops_Clean` (`99` features — No-CPCB-Snapshot Fallback):** Used strictly when real-time CPCB snapshot telemetry is unavailable (labeled modeled estimate, never ground truth).

---

## 8. Explainability & Uncertainty Estimation

- **Deployed-Ensemble TreeSHAP:** Verified on `V3.8.1` (`92.01% CatBoost + 7.99% HistGBR`, max additivity error `0.0 AQI`).
- **Split-Conformal Coverage (`Dev 2025–2026`, calibrated on `2024 Val-Cal-Ext`):**
  - `V3.8.1`: `80%` cov = **`82.84%`** (`±23.14`), `90%` cov = **`91.75%`** (`±37.36`)
  - `V3.12`: `80%` cov = **`82.15%`** (`±22.25`), `90%` cov = **`91.75%`** (`±35.94`)
  - *Honest band caveat:* Constant-width intervals over-cover low/moderate days (`>97%` at 90% target) and under-cover volatile poor/severe days (`59.0%–61.7%` vs `90%` nominal).

---

## 9. Local Installation, API Configuration & Deployment

```bash
# 1. Clone repository & fetch versioned frozen model artifacts (v3.12.0-models)
git clone https://github.com/NagulSyed123/AirSeva.git && cd AirSeva
gh release download v3.12.0-models --pattern "AirSeva_Model_Artifacts.zip" --dir /tmp
unzip -o /tmp/AirSeva_Model_Artifacts.zip -d /tmp/airseva_models
cp -R /tmp/airseva_models/AirSeva/. .

# 2. Verify SHA-256 checksums of all 8 frozen runtime model bundles
python3 scripts/verify_models.py
# Expected: Model verification summary: 8/8 EXACT MATCH, 0 failed/missing.

# 3. Create Python 3.11 virtual environment & install runtime dependencies
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 4. Configure optional environment variables (never commit .env!)
cp .env.example .env
chmod 600 .env
# Optional keys: XKDR_API_KEY, DATA_GOV_IN_API_KEY, OPENAQ_API_KEY, AIRSEVA_ADMIN_TOKEN

# 5. Launch locally (debug=False, binds loopback 127.0.0.1)
PORT=5050 python app.py
# Production WSGI: gunicorn --bind 0.0.0.0:5050 --workers 1 --threads 4 --timeout 90 app:app

# 6. Run optional hourly collector separately from the web server
python scripts/run_hourly_collector.py --loop --interval-sec 3600 --include-silam --log-prospective
```

*(Note: port `5050` avoids macOS Control Center on `:5000`. Without `.env` keys, AirSeva runs cleanly using Open-Meteo CAMS/NWP fallback via `V3.8.1_Ops_Clean`.)*

Health check: `GET /health` returns HTTP `200` when SQLite and models are ready. See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) and [`docs/DATA_SETUP_AND_LICENSING.md`](docs/DATA_SETUP_AND_LICENSING.md).

---

## 10. Testing & Verification

- **Automated Tests:** Full `pytest` suite (`83` tests passing, `0` failed) covering CPCB NAQI rules, zero-leakage cutoffs, domain shift, morning/intraday time gating, continuous collector completeness (`≥16h`), shadow reconciliation, Weather Intelligence, Multi-Condition Health 360°, pure-environmental caching, AirSeva Voice speech normalization/security, strict RFC 8259 JSON, CSP/download allowlist, CSRF/admin token guards, and frozen SHA-256 checksums (`23/23` immutable + documented DB invariants exact).
- **Measured Cold → Warm Response Times (2026-12-29 isolated temp DB):** Cold model startup `12.0 s`; `/api/aqi/current` `24,386 ms → 1.1 ms`; `/api/analytics/compare` (2-city live) `10,069 ms → 14.2 ms`; `/api/forecast/tomorrow` `744 ms → 11.0 ms`; `/api/weather/intelligence` `0.6 ms → 0.4 ms`; `/api/map/snapshot` `6.3 ms → 4.2 ms`; `/api/collector/status` `0.6 ms → 0.4 ms`.

---

## 11. Future Enhancements & Technical Documentation

- **Ongoing Live Prospective Validation:** Continuous hourly collection (`com.airseva.collector`) is active outside `~/Desktop` and accumulating live OGD + `bg292` Zstd Parquet snapshots (`v39_cpcb_hourly_store: 578`, `v311_cpcb_station_obs: 3,422`, `10` runs as of `2026-12-29`). Once sufficient complete (`≥16h/day`) paired observations accumulate, live prospective performance will be evaluated independently of `2025–2026` historical benchmarks.
- **Extreme-Pollution Forecasting:** Future work targets adaptive uncertainty calibration for severe pollution episodes, finer peak ozone forecasting, live feature-pipeline parity for same-day `06:00`/`12:00 IST` windows, and expanded multi-station coverage.
- **Clinical & Linguistic Review:** Complete expert review of the `26` draft Health Knowledge Base entries and Hindi/Telugu translations.
- **Full Research & Evaluation Record:** Detailed empirical limitations, complete class-wise metrics, and all archived experiments (including closed `V3.8.2` KD/`S0_DropRobust`, `GFS`, `GEFS-Aerosols`, `E1 Hybrid`, and neural/trajectory studies) are preserved transparently in **[`docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md`](docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md)**, [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md), and [`docs/LIMITATIONS_AND_FUTURE_RESEARCH.md`](docs/LIMITATIONS_AND_FUTURE_RESEARCH.md).

---

## Author & License

**Syed Nagulmeera**  
B.Tech CSE (AIML), SRM University AP  
Code licensed under the [MIT License](LICENSE). Third-party datasets governed by [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
