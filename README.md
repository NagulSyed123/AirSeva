<h1 align="center">AirSeva — Predictive Air Quality &amp; Environmental Health Intelligence</h1>

**Predict the Air. Understand the Risk. Plan Your Day.** AirSeva turns multi-source atmospheric observations into next-day AQI forecasts, split-conformal uncertainty intervals, personalized non-clinical Health 360° guidance, and a multilingual Voice Assistant across 27 Indian urban hubs.

**Video Player** [https://nagulsyed123.github.io/AirSeva/](https://nagulsyed123.github.io/AirSeva/) · **Demo Release** [v3.12.0-demo](https://github.com/NagulSyed123/AirSeva/releases/tag/v3.12.0-demo) · **Models** [v3.12.0-models](https://github.com/NagulSyed123/AirSeva/releases/tag/v3.12.0-models)

<p align="center">
  <a href="https://nagulsyed123.github.io/AirSeva/" title="Watch the 4-minute AirSeva product walkthrough (1920x1080 MP4, narrated)">
    <img src="docs/assets/airseva_video_poster.png" alt="AirSeva — Click to watch the 4m 36s narrated Full HD product walkthrough" width="100%" />
  </a>
</p>

▸ **[Watch the 4-minute product walkthrough](https://nagulsyed123.github.io/AirSeva/)** (1920×1080 MP4, narrated). It shows the live India map dashboard (`Delhi 166 → 208 Poor` vs `Amaravati 85 → 69`), dynamic AQI avatars, Health 360° (No Known Condition vs Asthma + interactive anatomy explorer), full October 2026 Activity Planner (`31/31` observed days), multi-city comparison, multilingual `EN/HI/TE` Voice Assistant, seven-stage data pipeline, and `V1 → V3.12` ML engineering journey.  
*Direct files:* [Download MP4 (90.4 MB)](https://github.com/NagulSyed123/AirSeva/releases/download/v3.12.0-demo/AirSeva_LinkedIn_Premium_Final.mp4) · [Subtitles (.srt)](https://github.com/NagulSyed123/AirSeva/releases/download/v3.12.0-demo/AirSeva_Premium_Final_Subtitles.srt)

<p align="center">
  <a href="https://github.com/NagulSyed123/AirSeva/actions/workflows/ci.yml"><img src="https://github.com/NagulSyed123/AirSeva/actions/workflows/ci.yml/badge.svg" alt="AirSeva CI" /></a>
  <a href="#9-verified-evaluation-results"><img src="https://img.shields.io/badge/Champion-V3.8.1__2300__Clean-10b981.svg" alt="Champion Model V3.8.1" /></a>
  <a href="#9-verified-evaluation-results"><img src="https://img.shields.io/badge/Operational-V3.9__RT__Hybrid-0ea5e9.svg" alt="Operational Model V3.9 RT Hybrid" /></a>
  <a href="runtime.txt"><img src="https://img.shields.io/badge/Python-3.11-3776AB.svg" alt="Python 3.11" /></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/Flask-3.1.3-0f766e.svg" alt="Flask 3.1.3" /></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/CatBoost-1.2.10-d97706.svg" alt="CatBoost 1.2.10" /></a>
  <a href="https://github.com/NagulSyed123/AirSeva/releases/tag/v3.12.0-models"><img src="https://img.shields.io/badge/Models-v3.12.0--models-64748b.svg" alt="Model Release v3.12.0-models" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-slate.svg" alt="MIT License" /></a>
</p>

<p align="center">
  <a href="#2-project-overview">Overview</a> ·
  <a href="#5-system-architecture">Architecture</a> ·
  <a href="#6-dataset--api-ecosystem">Datasets</a> ·
  <a href="#9-verified-evaluation-results">Benchmarks</a> ·
  <a href="#10-environmental-health-intelligence">Health 360°</a> ·
  <a href="#11-application-screenshots">Screenshots</a> ·
  <a href="#13-installation--usage">Quickstart</a> ·
  <a href="#15-technical-documentation-data-attribution--license">Docs</a>
</p>

<details>
  <summary><strong>Video chapters &amp; animated overview banner</strong></summary>

| Timestamp | Chapter |
|---|---|
| `00:00` | Hook & Immediate Live Dashboard Reveal (`Delhi 166 Moderate → 208 Poor`) |
| `00:17` | State/City Search, Conformal Bounds, Avatars (`Delhi` vs `Amaravati`) & Historical Playback |
| `01:11` | **Health 360°** End-to-End Scenario (`No Known Condition` vs `Asthma`, Anatomy & `COPD` Search) |
| `02:03` | Dedicated Forecast, Full `October 2026` Activity Planner (`31/31` Observed Days), 4-City Comparison & `EN / HI / TE` Voice |
| `02:55` | Animated Seven-Stage Data & Decision Architecture (`11` Verified Sources) |
| `03:19` | `V1 → V3.12` ML Engineering Journey, Frozen `2025–2026` Benchmark Bars, Model Insights & Data Reliability |
| `04:18` | Closing & Developer Credits |

<p align="center">
  <img src="docs/assets/airseva_hero_animated.gif" alt="AirSeva — 15-Second Seamless Animated Overview Banner" width="100%" />
</p>

*Additional references: **[Storyboard](airseva_storyboard.md)** · **[Demo Walkthrough Script](docs/DEMO_VIDEO_WALKTHROUGH.md)** · **[Animation Rendering Guide](docs/animation_src/RENDER_INSTRUCTIONS.md)**.*

</details>

---

## 2. Project Overview

**AirSeva** is an end-to-end, leakage-safe environmental intelligence platform that forecasts next-day air quality across Indian urban hubs, quantifies forecast uncertainty with distribution-free split-conformal intervals, separates historical development benchmarks from live operational serving, and translates atmospheric forecasts into explainable, non-clinical outdoor activity guidance.

Rather than stopping at raw AQI numbers, AirSeva connects five tightly disciplined engineering layers — from multi-source atmospheric ingestion and strict IST cutoff validation, through frozen ensemble ML inference and `TreeSHAP` explainability, to multi-condition preventive exposure guidance, monthly outdoor planning, and a multilingual push-to-talk voice assistant.

### Active Model Governance at a Glance

> **Why is the platform release labeled `v3.12` when `V3.8.1` won?**  
> **`v3.12`** is the **software platform release milestone** (integrating the Flask dashboard, Health Intelligence 360°, Weather Intelligence, AirSeva Voice, and MLOps infrastructure). In model benchmarking, **`V3.8.1_2300_Clean` remains the winning frozen historical champion (`champion_replaced = false`)**. `V3.12_Residual_Challenger` is retained in **shadow mode only** and has *not* replaced the champion.

| Role | Model | Horizon / Primary Inputs | Serving Status |
|---|---|---|---|
| **Historical Benchmark Champion (Winner)** | **`V3.8.1_2300_Clean`** (`252f`) | `23:00 IST → Day +1` (full causal archive) | **Frozen Champion** (`champion_replaced = false`) |
| **Current Live Operational Model** | **`V3.9_RT_Snapshot_Hybrid`** (`143f`) | Live OGD CPCB + CAMS/NWP (+ SILAM CTM) | **Active Live Service** |
| **Operational Fallback** | `V3.8.1_Ops_Clean` (`99f`) | Open-Meteo CAMS Proxy + NWP (no CPCB snapshot) | Active Graceful Fallback |
| **Shadow Challenger** | `V3.12_Residual_Challenger` (`252 + 126 Δ`) | `23:00 IST → Day +1` (ADS CAMS ΔAQI) | Shadow Only (*Not Deployed*) |
| **Same-Day Services** | `V3.9_0600_Clean` (`377f`) · `V3.9_1200_Clean` (`465f`) | `06:00` / `12:00 IST → Same Day` | Active Service (Separate Horizons) |

---

## 3. Problem Statement & Initialization

Conventional air quality portals are predominantly **reactive**: they display the current hour's pollutant concentration or a single city average, leaving citizens, parents, athletes, commuters, and outdoor workers to guess what tomorrow's air will look like and what precautions actually fit their context.

**AirSeva was initiated to close four concrete gaps:**

1. **Current AQI Alone Cannot Plan Tomorrow:** Urban pollution in India shifts sharply overnight due to nocturnal boundary-layer collapse, thermal inversions, wind-direction reversals, regional transport, and seasonal biomass burning. Planning a morning run, school commute, or outdoor shift requires a **next-day forecast issued strictly before tomorrow begins**.
2. **Geographic & Meteorological Diversity Across India:** Forecasting across `27` registered hubs — spanning the Indo-Gangetic Plain (Delhi, Lucknow, Patna, Amritsar), western/central cities (Ahmedabad, Mumbai, Bhopal, Jaipur), and peninsular/coastal basins (Bengaluru, Hyderabad, Chennai, Visakhapatnam, Thiruvananthapuram) — requires region-aware temporal modeling rather than a single static heuristic.
3. **Lack of Forecast Honesty & Uncertainty:** Point predictions hide boundary risk around CPCB thresholds (`100`, `200`, `300 AQI`). AirSeva pairs every forecast with split-conformal intervals, explicit source provenance badges (`Live Ground-Anchored` vs `CAMS Proxy` vs `Historical Replay`), and strict separation between shorter same-day windows and true `23:00 IST` next-day forecasts.
4. **Disconnect Between Numbers and Human Exposure:** Knowing `PM2.5 = 76 µg/m³` does not automatically tell someone with asthma, cardiovascular sensitivity, or an unverified condition whether to postpone outdoor exertion — nor warn them about simultaneous heat stress, thunderstorms, or strong winds.

---

## 4. Key Innovations

- **Zero-Leakage Causal Cutoff Discipline:** Separate strict issuance gates (`22:59:59 IST` for Day +1; `06:00 IST` and `12:00 IST` for same-day services) with delayed reanalysis data (`ERA5`, ~5-day lag) excluded from live runtime inference.
- **Unified `State → City` Location Hierarchy & Searchable Combobox:** Consistent accessible cascade (`State / UT → Searchable City Selector → Data Mode → Search`) across Dashboard, Forecast, Activity Planner, Health Intelligence, and City Comparison.
- **Color-Coded 5-Tier Outdoor Recommendation Cards:** User-friendly primary decisions mapped cleanly over the unchanged advisory engine (*Green*, *Yellow*, *Orange*, *Red*, *Gray*), displayed separately for **current conditions** and **tomorrow's forecast**, with concise `Why?` reasons, practical precautions, dynamic avatars, and honest uncertainty cues.
- **Environmental Health Intelligence 360° (`/health-intelligence`):** Multi-select profiles, `No Known Condition`, `Not Sure`, searchable `Other Health Condition` catalog (`26` evidence-referenced educational entries awaiting clinical review), interactive SVG anatomical explorer, weather hazard integration, and India emergency helplines (`112` / `108` / `102`).
- **AirSeva Voice (EN / HI / TE, Push-to-Talk Only):** Grounded zero-LLM voice assistant with a dedicated scientific speech normalizer (`src/voice_speech_normalizer.py`) covering `AQI`, `PM2.5`, `PM10`, `NO₂`, `SO₂`, `CO`, `O₃`, `CPCB`, `CAMS`, `COPD`, `R²`, `RMSE`, `MAE`, units, and Indian cities/states, with ambiguity confirmation and zero audio persistence.
- **Shadow Champion–Challenger MLOps:** `8` SHA-256-verified frozen `.joblib` runtime bundles (`341.30 MB` raw / `150.93 MB` compressed release asset) with quota-aware caching, automatic `V3.9 RT → V3.8.1_Ops` fallback, and prospective shadow logging.
- **Strict Zero-Synthetic & Zero-CDN Engineering:** Verified across `src/` and `scripts/` — `0` SMOTE, `0` ADASYN, `0` GAN rows, `0` fabricated readings — served with a strict nonce-based Content Security Policy, zero external frontend CDNs, CSRF/admin token guards on mutating `POST` routes, and allowlisted report downloads.

---

## 5. System Architecture

<p align="center">
  <img src="docs/images/airseva_system_overview.png" alt="AirSeva 5-Layer System Architecture Overview" width="100%" />
</p>

*Editable source diagram: [`docs/diagrams/airseva_system_overview.mmd`](docs/diagrams/airseva_system_overview.mmd) · Full architectural reference: [`ARCHITECTURE.md`](ARCHITECTURE.md)*

AirSeva separates **environmental data acquisition**, **causal data engineering**, **predictive ML intelligence**, **explainable health synthesis**, and **citizen-facing decision support** into five decoupled layers so UI changes, health rules, and model governance evolve independently without risking prediction leakage.

---

## 6. Dataset & API Ecosystem

AirSeva integrates **`11` unique implemented data sources** (plus `1` optional unconfigured OpenAQ v3 hook), audited with **zero double-counting** — Open-Meteo's forecast and historical-forecast NWP endpoints are counted once as a single weather provider, and unintegrated external portals (such as IITM EWS / SAFAR, which expose HTML dashboards rather than programmatic feeds) are explicitly excluded.

### A. Active Operational Sources (`6`)

| Source | Endpoint / Archive | Coverage & Role | Runtime Usage |
|---|---|---|---|
| **xKDR India Air Quality Database** | `airquality.xkdr.org` (`143` monthly Parquet shards) | `2015-01-01 → 2026-11-07` · `152.47M` hourly rows / `197` stns / `27` cities (prod baseline); `182.28M` rows / `39` cities (research archive) | Historical ground-truth archive, seasonal climatology, replay mode |
| **OGD India Real-Time CPCB API** | `api.data.gov.in` (`3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69`) | Live rolling snapshots (`~3,955` records, `566` stns / `287` cities nationwide; `25/27` hubs live; `Ernakulam`/`Kochi` absent) | Primary live ground anchor for `V3.9 RT` & hourly collector |
| **Open-Meteo NWP & Boundary Layer** | `api.open-meteo.com/v1/forecast` & `historical-forecast-api` | Temperature, humidity, wind speed/direction/gusts, pressure, precip, WMO code, UV, sunrise/sunset, BLH | Live weather intelligence, hazards & forecast meteorology |
| **Open-Meteo Air Quality (CAMS Proxy)** | `air-quality-api.open-meteo.com/v1/air-quality` | Gridded `PM2.5`, `PM10`, `NO₂`, `SO₂`, `CO`, `O₃`, dust, AOD (`forecast_days=4`; proxy, not ADS `00Z`) | Live atmospheric input, fallback features & hourly lower-risk windows |
| **FMI SILAM v6.1 Global CTM** | `thredds.silam.fmi.fi` | `0.2° × 0.2°` hourly chemical transport model (runs from `2026-09-07`) | Optional live augmentation for `V3.9 RT` |
| **NASA FIRMS VIIRS Active Fires** | `firms.modaps.eosdis.nasa.gov` | NRT 7-day + historical archive (`5.46M` recovered detections) | Upwind fire radiative power (FRP) transport features |

### B. Optional Unconfigured Hook (`1`)

| Source | Endpoint | Status |
|---|---|---|
| **OpenAQ v3** | `api.openaq.org/v3/locations` | Optional hook (`OPENAQ_API_KEY` blank by default; not an active dependency) |

### C. Offline / Research / Archived Sources (`5` — Not Live Runtime Dependencies)

| Source | Period & Scale | Role / Disposition |
|---|---|---|
| **Open-Meteo ERA5 Reanalysis** | `2015–2026` · `117,842` cache rows (`94.6%` BLH) | Offline historical meteorology only (excluded live due to ~5-day lag) |
| **ECMWF Copernicus ADS CAMS `00Z t+1`** | `42` chunks (`2022 → 2026-11-07`, `SFC 20/20`, `ML137 19/20`; `2022Q2` NaN) | Offline `V3.12_Residual_Challenger` ΔAQI research |
| **Legacy CPCB Daily (`city_day.csv`)** | `29,531` rows (`24,850` valid AQI, `2015–2020`, `26` cities) | Preserved `V1/V2` baseline archive |
| **NOAA GFS `850/925 hPa` Meteorology** | `2023–2024` (`731/731` dates, `4.604 GB`) | Closed research branch (did not improve operational target) |
| **NOAA GEFS-Aerosols `PM2.5/PM10`** | `2023–2024` (`731/731` dates, `2.587 GB`, `0.25° 00Z`) | Archived research (bootstrap CIs crossed zero; not promoted) |

---

## 7. Data Engineering & Processing Pipeline

<p align="center">
  <img src="docs/images/airseva_data_flow.png" alt="AirSeva Dual-Track Historical vs Live Operational Data Flow" width="100%" />
</p>

*Editable source diagram: [`docs/diagrams/airseva_historical_vs_operational.mmd`](docs/diagrams/airseva_historical_vs_operational.mmd)*

- **Official CPCB NAQI Computation:** `≥16/24` valid hourly observations for `PM₂.₅`, `PM₁₀`, `NO₂`, `SO₂`, and `NH₃`; maximum `8`-hour rolling mean (`≥6/8h`) for `CO` and `O₃`; `≥3` pollutants required including `PM₂.₅` or `PM₁₀`; final sub-index maximum clipped to **`[0, 500]`**.
- **Missing-Value Honesty:** `NaN`-safe downstream handling with zero fabricated sensor imputation. When live CPCB snapshot telemetry is missing, stale (`>6h`), or absent for a city (e.g., `Ernakulam`/`Kochi`), the runtime routes transparently to `V3.8.1_Ops_Clean` and marks the UI as **`CAMS Proxy`** — never silently substituting historical replay.
- **Chronological Zero-Leakage Splits:**
  - `Train`: `≤ 2023-12-23` (`N=53,207` frozen snapshot) / `≤ 2023-12-30` (`N=54,999` recovered archive)
  - `Val 2024`: Disjoint odd months (`Val-Opt` model/threshold selection) & even months (`Val-Cal-Ext` split-conformal calibration)
  - `Dev Benchmark (2025–2026)`: `N=15,429` (`449` high-risk `>300 AQI`, `25` active cities) frozen snapshot · `N=15,715` (`454` high-risk, `25` active cities) recovered consolidation panel
  - `Unseen-12B`: `N=7,993` frozen / `N=8,036` recovered disjoint city holdout (`12` cities)
- **Quota-Aware Runtime Caching:** Parallel `ThreadPoolExecutor` upstream fetches, SQLite WAL persistence, `15–30 min` TTL caching with bounded retries, and `≤18s` operational timeout guards ensure fast warm responses without hammering government APIs.

---

## 8. Machine Learning Architecture

AirSeva maintains a disciplined **multi-horizon, frozen-artifact ML stack** spanning three distinct issuance windows (never conflated on a single leaderboard):

1. **`V3.8.1_2300_Clean` — Historical Benchmark Champion (`252` causal features, `23:00 IST → Day +1`):**  
   Hybrid gradient-boosted ensemble (**`92.01% CatBoost + 7.99% HistGBR`**) using hourly kinetics, rolling lags, diurnal curvature, spatial peer gradients, boundary-layer trapping, meteorology, and upwind FIRMS FRP features — strictly gated at `≤ 22:59:59 IST`.
2. **`V3.9_RT_Snapshot_Hybrid` — Current Live Operational Model (`143` features, Live → Day +1):**  
   Designed for real-world operational feature availability, combining live OGD CPCB rolling station snapshots with Open-Meteo CAMS/NWP (+ optional FMI SILAM v6.1 CTM augmentation).
3. **`V3.8.1_Ops_Clean` — Graceful Fallback (`99` features):**  
   Modeled-only fallback using Open-Meteo CAMS proxy and NWP meteorology when real-time CPCB snapshots are unavailable, explicitly badged in the UI.
4. **`V3.12_Residual_Challenger` — Shadow Challenger (`252 + 126 Δ` features):**  
   Residual `ΔAQI` challenger trained with offline Copernicus ADS CAMS `00Z t+1` atmospheric composition changes; retained in shadow mode only (`champion_replaced = false`).
5. **Same-Day Windows — `V3.9_0600_Clean` (`377f`) & `V3.9_1200_Clean` (`465f`):**  
   Separate `06:00 IST` morning and `12:00 IST` intraday models observing overnight/morning readings unavailable at `23:00 IST`, delivering progressively tighter same-day estimates.
6. **Uncertainty & Explainability:**  
   Distribution-free **`80%` / `90%` split-conformal intervals** calibrated strictly on disjoint `2024 Val-Cal-Ext`, paired with deployed-ensemble **`TreeSHAP`** local attributions (verified **`0.0 AQI` max additivity error**).
7. **Closed Research Branches (Preserved Separately):**  
   Extensive offline experiments — including `E1 Grand Hybrid`, `V3.8.2` Knowledge Distillation, `S0_DropRobust`, `GFS 850/925 hPa`, `GEFS-Aerosols`, neural sequence/TCN/Transformer models, and regional error-correction studies — are preserved in the separate research archive and documented honestly in [`docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md`](docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md).

### Model Evolution Journey (`V1 → V3.12`)

Every major model milestone was preserved read-only and evaluated under explicit promotion gates — newer version numbers never automatically replaced a stronger validated baseline.

| Stage | Key Engineering / Scientific Advance | Outcome & Report |
|---|---|---|
| **`V1 / V2` Baseline** | Legacy CPCB daily dataset (`city_day.csv`, `29,531` rows, `2015–2020`, `26` cities) | Initial proof-of-concept forecasting baseline (*archived*) |
| **`V3.0` Foundation** | Multi-city hourly xKDR CPCB pipeline (`R² = 0.8386`, `RMSE = 25.76`, `MAE = 14.61`) | First multi-city ensemble baseline (*retired from runtime after `V3.8.1` leakage audit*) |
| **`V3.1`** | Classification threshold & calibration study | Preserved `V3.0` champion (`champion_promoted = False`) · [`Report`](CLASSIFICATION_OPTIMIZATION_REPORT.md) |
| **`V3.2`** | Cross-city spatial IDW/upwind transport, station IQR dispersion, hierarchical Global+Basin (`0.75/0.25`) | Precision & `R²` gains; `V3.0` preserved · [`Report`](V32_OPTIMIZATION_REPORT.md) |
| **`V3.3`** | Physical meteorology, BLH, archived NWP (`t+1..t+7`) & CAMS-to-tomorrow specialist | Promoted operational CAMS specialist · [`Report`](V33_OPTIMIZATION_REPORT.md) |
| **`V3.4`** | Overnight intraday buildup trajectory for `06:00 IST` same-day window | Morning `06:00` regression exceeded `R² > 0.90` · [`Report`](V34_REPORT.md) |
| **`V3.5`** | Real-time `data.gov.in` OGD CPCB integration, sub-index unit fix & `12:00 IST` midday service (`R² = 0.9378, RMSE = 15.99`) | Expanded operational horizons · [`Report`](V35_FINAL_REPORT.md) |
| **`V3.6`** | `00–11h` exact CPCB mean, afternoon NWP & festival calendar for `12:00 IST` intraday | Promoted `V3.6_1200_Frozen_P85` (`promote_v36 = True`) · [`Report`](V36_FINAL_REPORT.md) |
| **`V3.7`** | Next-day `23:00 IST` continuous regression & ranking improvements | `promote_v37 = False`; retained `V3.3` fallback pending leakage audit · [`Report`](V37_NEXTDAY_OPTIMIZATION_REPORT.md) |
| **`V3.8.1` (Winner)** | **10-point temporal-leakage & scientific integrity audit:** removed hour-23 & delayed ERA5 features (`252f` strict `≤22:59:59 IST`), retired legacy `V3.0` | **Frozen Historical Benchmark Champion (`R² = 0.8425, RMSE = 25.44`)** · [`Report`](V38_OPERATIONAL_RELIABILITY_REPORT.md) |
| **`V3.9` (Live Ops)** | Live `data.gov.in` OGD snapshot hybrid (`143f`, `25/27` hubs) + zero-ERA5 `06:00` / `12:00` service audit | **Active Live Operational Model** (`V3.9_RT_Snapshot_Hybrid`) · [`Report`](V39_FINAL_OPERATIONAL_REPORT.md) |
| **`V3.10`** | Next-day regime & city-level diagnostic audit (NCR Delhi `R² = 0.9084` vs pooled national bottleneck) | Preserved `V3.8.1` & `V3.9 RT` (`promote_v310 = false`) · [`Report`](V310_NEXTDAY_RECALL_OPTIMIZATION_REPORT.md) |
| **`V3.11`** | Automated continuous hourly collector & standalone FMI SILAM `00Z t+1` audit (`R² = −1.36` raw uncalibrated) | Operationalized live hourly archival · [`Report`](V311_CONTINUOUS_COLLECTION_AND_ROOT_CAUSE_REPORT.md) |
| **`V3.12` (Platform)** | Copernicus ADS CAMS `00Z t+1` residual `ΔAQI` challenger (`R² = 0.8457, RMSE = 25.18`), Health 360°, Weather Intel, AirSeva Voice & MLOps shadow suite | **Shadow Challenger Only** (`champion_replaced = false`); **`v3.12` platform release** · [`Report`](V312_FINAL_EXPERIMENTS_AND_PROSPECTIVE_REPORT.md) |

---

## 9. Verified Evaluation Results

> **Important interpretation notices:**
> - All tables below report **frozen `2025–2026` historical development benchmarks**, strictly separate from ongoing live operational monitoring.
> - **`R²` is NOT classification accuracy.** `R²` measures variance explained in continuous AQI predictions; *3-class accuracy* measures agreement on broad risk tiers (`≤100` / `101–300` / `>300 AQI`); `MAE` and `RMSE` measure exact AQI error.
> - **High-risk pollution events (`>300 AQI`) can be missed**, particularly near category boundaries, during sudden onset spikes, outside Delhi, in summer/monsoon, and for peak ozone episodes.
> - **Full Audit Record:** Complete class-wise diagnostics, row-normalized confusion matrices, calibration curves, archived experiments, and unresolved empirical limitations are published transparently in **[`docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md`](docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md)**.

### A. Production & Service Models — Frozen Dev Benchmark (`N = 15,429`, `25` Cities)

| Model / Role | Horizon | Features | R² | RMSE | MAE | Skill vs Persist | Accuracy % | Balanced Acc % | Macro F1 % | HR Precision % | PR-AUC | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`V3.8.1_2300_Clean`** (Historical Champion) | `23:00 IST → Day +1` | `252` | **`0.8425`** | **`25.44`** | **`14.44`** | `+20.49%` | `89.77%` | `80.24%` | `83.20%` | `84.64%` | `0.7985` | `0.9787` |
| **`V3.9_RT_Snapshot_Hybrid`** (Live Operational) | `Live Snapshot → Day +1` | `143` | `0.8050` | `28.30` | `16.52` | `+13.54%` | `88.01%` | `73.80%` | `77.82%` | **`87.34%`** | `0.7461` | `0.9719` |
| `V3.8.1_Ops_Clean` (No-CPCB Fallback) | `Modeled Only → Day +1` | `99` | `0.5958` | `40.75` | `26.09` | — | `82.16%` | `75.25%` | `72.02%` | `47.06%` | `0.5685` | — |
| `V3.12_Residual_Challenger` (Shadow Only) | `23:00 IST → Day +1` | `252+126 Δ` | `0.8457` | `25.18` | `14.22` | — | `89.80%` | `80.55%` | `83.49%` | `85.33%` | `0.8040` | `0.9789` |
| `V3.9_0600_Clean` (Morning)* | `06:00 IST → Same Day` | `377` | `0.9023` | `20.04` | `11.20` | `+37.37%` | `91.65%` | `84.66%` | `86.79%` | `86.83%` | `0.8730` | — |
| `V3.9_1200_Clean` (Intraday)* | `12:00 IST → Same Day` | `465` | `0.9443` | `15.13` | `8.19` | `+52.71%` | `93.69%` | `88.99%` | `90.34%` | `89.60%` | `0.9280` | — |

*\*Shorter same-day horizons (`06:00` and `12:00 IST`) observe overnight/morning readings unavailable at `23:00 IST` and cannot be equated with next-day forecasting. Persistence Day +1 baseline: `RMSE = 31.99`, `R² = 0.7509`.*

### B. Operational Live-Model Sub-Period Stability (`V3.9_RT_Snapshot_Hybrid`)

| Evaluation Window | Samples (`N`) | R² | RMSE | PR-AUC |
|---|---:|---:|---:|---:|
| Full `2025–2026` Dev Benchmark | `15,429` | `0.8050` | `28.30` | `0.7461` |
| `Sep–Nov 2026` Recent Window | `1,550` | `0.8220` | `21.02` | `0.8461` |
| `Oct 15–Nov 8, 2026` (`+SILAM CTM`) | `575` | **`0.8544`** | `24.98` | **`0.8858`** |

### C. Consolidated Next-Day Research Panel (`Dev 2025–2026`, `N = 15,715`, Not Deployed)

| Model | Task | R² | RMSE | MAE | Accuracy % | Macro F1 % | Balanced Acc % | HR Precision % | ROC-AUC OvR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `R_Ens_Simplex_RMSE` (`V3.8.1 + M1/M3 + CB384`) | Regression | **`0.8411`** | **`25.53`** | `14.16` | — | — | — | — | — |
| `R_Ens_RMSE_RegBias` *(Val-Opt selected)* | Regression | `0.8408` | `25.56` | `14.26` | — | — | — | — | — |
| `R_Ens_Simplex_MAE` | Regression | `0.8402` | `25.60` | **`14.07`** | — | — | — | — | — |
| `V3.8.1` *(matched baseline on N=15,715)* | Both | `0.8368` | `25.88` | `14.69` | `89.28%` | `82.53%` | `79.56%` | `85.19%` | `0.9679` |
| `C3_CB384_MultiClass` | 3-Class | — | — | — | **`89.81%`** | `83.07%` | `80.22%` | `83.33%` | **`0.9682`** |
| `C3_Protected_V381T2_Opt01` | 3-Class | — | — | — | **`89.81%`** | `82.87%` | `79.67%` | **`85.19%`** | `0.9679` |
| `C3_Stack_ValCal_MacroF1` | 3-Class | — | — | — | `89.60%` | **`83.22%`** | `83.48%` | `71.19%` | `0.9674` |

Paired 7-day block bootstrap vs `V3.8.1` (`N=15,715`): `R_Ens_RMSE_RegBias` achieved `ΔR² = +0.0041 [+0.0015, +0.0063]` and `ΔRMSE = −0.32 [−0.51, −0.12]` (`p = 0.004`); `C3_Protected_V381T2_Opt01` achieved `ΔAcc = +0.53 pp [+0.25, +0.80]` (`p = 0.004`).

### D. Split-Conformal Uncertainty Coverage (`2024 Val-Cal-Ext → Dev 2025–2026`)

| Model | `80%` Target Coverage (Half-Width) | `90%` Target Coverage (Half-Width) | Band Behavior Note |
|---|---:|---:|---|
| **`V3.8.1_2300_Clean`** | **`82.84%`** (`±23.14 AQI`) | **`91.75%`** (`±37.36 AQI`) | Constant-width bands over-cover low/moderate days (`>97%`) and under-cover volatile poor/severe days (`59.0%–61.7%` vs `90%` nominal) |
| `V3.12_Residual_Challenger` | **`82.15%`** (`±22.25 AQI`) | **`91.75%`** (`±35.94 AQI`) | Same heteroscedastic band caveat |

### Visual Evaluation Suite (`Dev 2025–2026`)

| Actual vs Predicted Next-Day AQI | Regression `R²`, RMSE & MAE Comparison |
|---|---|
| ![Actual vs Predicted AQI](reports/figures/fc_01_actual_vs_predicted_aqi.png) | ![Regression Comparison](reports/figures/fc_02_regression_r2_rmse_mae.png) |

| 3-Class Accuracy, Macro F1 & Balanced Accuracy | 3-Class Confusion Matrices (Raw Counts) |
|---|---|
| ![3-Class Performance](reports/figures/fc_03_3class_accuracy_macro_f1_balacc.png) | ![3-Class Confusion Matrices](reports/figures/fc_05_confusion_matrices_counts.png) |

| Residual Error Distribution & Band Heteroscedasticity | Separate Forecast Horizons (`23:00` / `06:00` / `12:00`) |
|---|---|
| ![Residual Distribution](reports/figures/fc_04_residual_distribution_and_bands.png) | ![Forecast Horizons](reports/figures/fc_07_forecast_horizon_progression.png) |

### E. Research Methodology & Archived Experimentation Summary

AirSeva enforces **chronological validation**, **disjoint calibration splits (`Val-Opt` vs `Val-Cal-Ext`)**, **paired 7-day block bootstrap confidence intervals (`B = 1,000`)**, **BH-FDR multiple-testing guards**, and **explicit documentation of negative results** across `16` archived research suites plus `2` closed `V3.8.2` operational branches. Full quantitative tables (including all class-wise diagnostics and empirical ceilings) live in [`docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md`](docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md).

| Research Suite | Hypothesis Tested | Key Finding / Disposition |
|---|---|---|
| `final_consolidation_reg_3class` | Simplex ensembles + residual bias + 3-class stacking (`N=15,715`) | Statistically significant gains (`+0.0041 R²`, `−0.32 RMSE`, `+0.53 pp Acc`, `p = 0.004`); **not deployed** pending prospective live verification |
| `V3.8.2` KD & `S0_DropRobust` | Teacher–student distillation & structured fire/CAMS dropout | Closed — showed `V3.8.1 → V3.9 RT` gap is **inference-time observability** (`222` missing hourly features), not label supervision; dropout stabilized outage behavior but hurt `ROC-AUC` (`−0.0062, p = 0.006`) |
| `gfs_2023_2024_option1` | Upper-air NOAA GFS `850/925 hPa` temperature & wind shear (`4.604 GB`) | **Rejected / Closed** — `731`-date run disproved the `11`-date pilot (winner's curse); shear flipped sign (`+0.130 → −0.0341`), highlands sit above `925 hPa` |
| `gefs_aerosols_2023_2024` | NOAA GEFS-Aerosols `0.25° 00Z` `PM2.5/PM10` forecasts (`2.587 GB`) | Not promoted — city calibration lifted `PM2.5 R²` (`−0.43 → +0.44`), but all AP bootstrap CIs crossed zero (`q = 0.53–0.94`) |
| `neural_quantile_correction_v2` | Fixed neural quantile-head compression (`ANN/TCN/GRU/Trans/GNN`, MPS) | Produced `E1_GrandHybrid_Fixed_Causal` (`PR-AUC = 0.8050`) & `M3_GaussCopula` (`0.8005`); retained as research challengers |
| `station_level_trajectory_ssl` | Multi-station aggregation (`59` Delhi stns), `8×3h` TCN/Transformer & SSL | Delhi station aggregation `0.9557 > 0.9518`; `T2_TCN168` achieved `PR-AUC = 0.7971` with `0%` GBDT |
| `final_predictive_information_discovery` | Day-A vs Day-B physical separability & pollutant-level copulas | Small single-feature effect (`|d| = 0.13–0.29`); verified live CAMS ADS fetch (`84.8s`); `P7a` causal ensemble `PR-AUC = 0.8036` |
| `final_error_correction_ranking` | 7-fold OOF rescue/veto, `YetiRank` & residual-logit stacks | Unsuccessful (`NO_SIGNIFICANT_IMPROVEMENT`, `q = 0.708`) — preserved openly |
| `final_regional_adaptive_hr` | Regional transfer & adaptive modeling (Delhi vs Non-Delhi) | Unsuccessful — `0` BH-FDR significant gains over `V3.8.1`; documented geographic shift |
| `ablation_window_opt` & `tier1_expansion` | Feature pruning, recent-window weighting & `401` extra `bg291` stations | Proved strong temporal prevalence shift & CAMS-outage fragility when over-relying on single sources |
| `op_reliability_research` | Zero-retrain fallback & heteroscedastic/Mondrian conformal intervals | Age-gated persistence (`−4.43` RMSE at `k=0`) & regime-aware intervals proposed for future release |

---

## 10. Environmental Health Intelligence

<p align="center">
  <img src="docs/images/airseva_health_intelligence.png" alt="AirSeva Environmental Health Intelligence 360 Infographic" width="100%" />
</p>

*Editable source diagram: [`docs/diagrams/airseva_health_intelligence.mmd`](docs/diagrams/airseva_health_intelligence.mmd) · Knowledge base spec: [`docs/HEALTH_KNOWLEDGE_BASE.md`](docs/HEALTH_KNOWLEDGE_BASE.md)*

The Health Intelligence layer (`src/health_intelligence.py` + `src/condition_kb.py`) translates **environmental exposure** into **transparent, non-clinical precautionary guidance** using rule-based public-health logic rather than black-box predictions:

- **Multi-Select Optional Profiles:** Users can combine multiple self-reported conditions, choose **`No Known Condition`** or **`Not Sure`**, or search **`Other Health Condition`** backed by `data/health_kb/conditions_kb.json` (`26` evidence-referenced condition entries, `19` ambiguous-term confirmations, `16` urgent symptom flags, `schema v1.0 / KB 2026.12.2`).
- **Unified Pollution + Weather Hazards:** Evaluates `PM2.5`, `PM10`, `NO₂`, `SO₂`, `CO`, `O₃`, forecast uncertainty, activity intensity, and duration alongside **heat stress, thunderstorms, heavy rainfall, and strong winds**, listing separate drivers so users see *why* caution is advised.
- **Interactive Anatomical Body Explorer:** Educational SVG visualization highlighting upper airway (nasal & throat), respiratory airways/lungs, cardiovascular system, eyes, child respiratory development, and pregnancy-related exposure considerations — explicitly labeled **not a medical scan**.
- **Privacy & Safety Guardrails:** Health selections stay optional, client-side, and deletable in one click (`Delete Local Data`). Urgent symptom messaging surfaces India's emergency helplines (**`112`**, **`108`**, **`102`**). **AirSeva never diagnoses disease, prescribes medication, or estimates personal disease probability.**

### Dynamic Human-Face AQI Risk Indicator (`static/js/risk_avatar.js`)

<p align="center">
  <img src="docs/images/airseva_aqi_face_avatars.png" alt="AirSeva Dynamic Human-Face AQI Risk Indicator Across All 6 CPCB Bands" width="100%" />
</p>

On the Dashboard, a custom editorial SVG avatar smoothly interpolates face fill gradient, eyebrows, eyes, mouth, cheek tension, and halo directly from backend `0–500` CPCB AQI values — paired with the color-coded 5-tier outdoor decision card immediately underneath (`CSP`-safe, zero external images). Percentages reflect **scale position only**, never disease probability or organ damage.

---

## 11. Application Screenshots

*All screenshots below are captured directly from the running AirSeva Flask application (`dark` midnight-navy & teal design system, zero external CDNs).*

| Interactive India Map Dashboard (`/`) | Dedicated Forecast & Integrated Advisory (`/forecast`) |
|---|---|
| ![AirSeva Dashboard Desktop](docs/screenshots/dashboard_desktop.png) | ![AirSeva Forecast Desktop](docs/screenshots/forecast_desktop.png) |

| Environmental Health Intelligence 360° (`/health-intelligence`) | Monthly Outdoor Activity Planner (`/planner`) |
|---|---|
| ![AirSeva Health Intelligence Desktop](docs/screenshots/health_intelligence_desktop.png) | ![AirSeva Activity Planner Desktop](docs/screenshots/planner_desktop.png) |

| Multi-City Comparison & Uncertainty (`/analytics`) | Model Insights & Evaluation Hub (`/evaluation`) |
|---|---|
| ![AirSeva City Comparison Desktop](docs/screenshots/analytics_desktop.png) | ![AirSeva Model Insights Desktop](docs/screenshots/evaluation_desktop.png) |

| AirSeva Voice Assistant (EN / HI / TE, Push-to-Talk) | Responsive Mobile Layout (`390×844`) |
|---|---|
| ![AirSeva Voice Assistant Desktop](docs/screenshots/voice_assistant_desktop.png) | ![AirSeva Dashboard Mobile](docs/screenshots/dashboard_mobile.png) |

*Demo walkthrough script & shot list (3-minute narration guide; hosted video recording not yet published): [`docs/DEMO_VIDEO_WALKTHROUGH.md`](docs/DEMO_VIDEO_WALKTHROUGH.md).*

---

## 12. Technology Stack

| Layer | Technologies & Pinned Versions |
|---|---|
| **Backend & Serving** | Python `3.11.11` (`runtime.txt`) · Flask `3.1.3` · Gunicorn `23.0.0` · SQLite (`WAL` mode) |
| **Machine Learning & Explainability** | CatBoost `1.2.10` · scikit-learn `1.6.1` (`HistGradientBoostingRegressor`) · SHAP `0.49.1` · Split-Conformal Calibration · joblib `1.5.3` |
| **Data Engineering & Science** | DuckDB `1.4.5` · PyArrow `23.0.1` · pandas `2.3.3` · NumPy `2.0.2` · SciPy `1.13.1` |
| **Frontend & Visualization** | Semantic HTML5 · Modular CSS (`dark`/`light` themes) · Vanilla ES JavaScript · Pure SVG India Map & Charts (*Zero external CDNs*) |
| **Speech & Localization** | Web Speech API (optional browser STT/TTS) + custom scientific speech normalizer (`src/voice_speech_normalizer.py`, EN / HI / TE) |
| **Testing, Security & CI** | pytest `9.0.3` · `pip-audit` · Nonce-based CSP · CSRF & admin token guards · GitHub Actions CI |
| **Research Tooling *(Optional)*** | Optuna `5.0.0` · Matplotlib `3.9.4` · Seaborn `0.13.2` · nbformat `5.10.4` (`requirements-research.txt`) |

---

## 13. Installation & Usage

### Quick Start (Local Development)

```bash
# 1. Clone the repository
git clone https://github.com/NagulSyed123/AirSeva.git
cd AirSeva

# 2. Download the 8 frozen runtime model binaries (v3.12.0-models, 150.93 MB zip)
gh release download v3.12.0-models --pattern "AirSeva_Model_Artifacts.zip" --dir /tmp
unzip -o /tmp/AirSeva_Model_Artifacts.zip -d /tmp/airseva_models
cp -R /tmp/airseva_models/AirSeva/. .

# 3. Verify SHA-256 checksums against MODEL_CHECKSUMS.json
python3 scripts/verify_models.py
# Expected: Model verification summary: 8/8 EXACT MATCH, 0 failed/missing.

# 4. Create a Python 3.11 virtual environment & install runtime dependencies
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 5. Optional API configuration (never commit .env!)
cp .env.example .env
chmod 600 .env
# Optional keys: XKDR_API_KEY, DATA_GOV_IN_API_KEY, OPENAQ_API_KEY, AIRSEVA_ADMIN_TOKEN

# 6. Start AirSeva (port 5050 avoids macOS Control Center on :5000)
PORT=5050 python app.py
```

- **No-Key Fallback Mode:** Without API keys in `.env`, AirSeva starts cleanly and serves forecasts via Open-Meteo CAMS Proxy + NWP using **`V3.8.1_Ops_Clean`**, clearly badged as modeled estimates.
- **Health Check:** `GET http://127.0.0.1:5050/health` returns HTTP `200` when SQLite and all frozen models are ready.
- **Production WSGI:**
  ```bash
  gunicorn --bind 0.0.0.0:5050 --workers 1 --threads 4 --timeout 90 app:app
  ```
- **Optional Continuous Hourly Collector** *(run separately from the web server)*:
  ```bash
  python scripts/run_hourly_collector.py --loop --interval-sec 3600 --include-silam --log-prospective
  ```
- **Run Automated Tests (clean clone — matches GitHub Actions CI):**
  ```bash
  pip install -r requirements-dev.txt
  AIRSEVA_AUTO_MORNING_SCHEDULER=false pytest tests -v \
    --ignore=tests/test_airseva.py \
    -k "not test_playback_dates_and_frame_no_interpolation and not test_stations_endpoint_readonly_and_resolution_honesty"
  ```
  *Note:* Tests in `tests/test_airseva.py` require excluded local raw datasets (`data/raw/`), archived research bundles, or live authorized API keys and are excluded in CI; the two pre-populated archive-DB tests in `tests/test_final_enhancements.py` now automatically skip with explicit reasons on an empty database. On a clean clone with the `v3.12.0-models` artifacts restored, the command above executes all standard release tests (`0` failures).

### Measured Endpoint Latency (Isolated Temp DB, Cold → Warm Cache)

| Endpoint | Cold | Warm Cache |
|---|---:|---:|
| Model Startup Initialization | `12.0 s` | *Reused in-process* |
| `GET /api/aqi/current` | `24,386 ms` | **`1.1 ms`** |
| `GET /api/analytics/compare` (2-city live) | `10,069 ms` | **`14.2 ms`** |
| `GET /api/forecast/tomorrow` | `744 ms` | **`11.0 ms`** |
| `GET /api/weather/intelligence` | `0.6 ms` | **`0.4 ms`** |
| `GET /api/map/snapshot` | `6.3 ms` | **`4.2 ms`** |
| `GET /api/collector/status` | `0.6 ms` | **`0.4 ms`** |

---

## 14. Future Enhancements

- **Ongoing Prospective Shadow Verification:** Continuous hourly collection (`com.airseva.collector`) gathers fresh live OGD and `bg292` Zstd-compressed Parquet snapshots to enable independent prospective evaluation of operational models under the `≥16h/day` completeness protocol.
- **Adaptive Severe-Band Uncertainty Calibration:** Replace constant-width conformal half-widths with quantile/heteroscedastic intervals calibrated separately for volatile poor and severe pollution regimes.
- **Peak Ozone & Extreme-Episode Modeling:** Investigate finer photochemical precursors and atmospheric chemistry inputs targeting sudden onset and warm-season ozone spikes.
- **Live Feature Parity for Same-Day Windows:** Extend live real-time hourly pipelines to full operational parity for the `06:00 IST` morning and `12:00 IST` intraday services.
- **Expanded Station Network & Multi-City Coverage:** Integrate additional regional CAAQM monitoring stations outside major metro hubs.
- **Clinical & Linguistic Review:** Complete specialist public-health review of the `26` draft Health Knowledge Base entries and native-speaker validation of Hindi and Telugu translations.

---

## 15. Technical Documentation, Data Attribution & License

| Document | Purpose |
|---|---|
| [`docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md`](docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md) | Full transparent evaluation record (all class-wise metrics, confusion matrices, bootstrap CIs & archived experiments) |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Detailed module layout, API contracts, caching, and runtime routing |
| [`docs/HEALTH_KNOWLEDGE_BASE.md`](docs/HEALTH_KNOWLEDGE_BASE.md) | Condition KB schema, evidence rules, and clinical review checklist |
| [`docs/KNOWN_LIMITATIONS.md`](docs/KNOWN_LIMITATIONS.md) | Concise summary of current empirical and operational constraints |
| [`docs/LIMITATIONS_AND_FUTURE_RESEARCH.md`](docs/LIMITATIONS_AND_FUTURE_RESEARCH.md) | Research agenda and closed-branch findings |
| [`docs/DATA_SETUP_AND_LICENSING.md`](docs/DATA_SETUP_AND_LICENSING.md) | Dataset download instructions and credential setup |
| [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) | Production WSGI, Docker, environment, and collector runbook |
| [`docs/SECURITY_AUDIT_REPORT.md`](docs/SECURITY_AUDIT_REPORT.md) | CSP, CSRF/admin guard, and dependency audit verification |
| [`docs/DEMO_VIDEO_WALKTHROUGH.md`](docs/DEMO_VIDEO_WALKTHROUGH.md) | 3-minute recruiter/demo walkthrough script & shot list |
| [`V312_FINAL_EXPERIMENTS_AND_PROSPECTIVE_REPORT.md`](V312_FINAL_EXPERIMENTS_AND_PROSPECTIVE_REPORT.md) | `V3.12` ADS CAMS ΔAQI challenger & shadow evaluation report |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`SECURITY.md`](SECURITY.md) | Contribution guidelines and vulnerability disclosure policy |
| [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | Attribution & redistribution terms for xKDR, CPCB/OGD, ECMWF/CAMS, Open-Meteo, FMI SILAM, and NASA FIRMS |
| [`LICENSE`](LICENSE) | MIT License (AirSeva source code) |

> **Repository Security Hygiene (Verified across `324` tracked files):** `0` exposed API keys or secrets · `0` personal `/Users/<name>/` filesystem paths · `0` `.env`, `.db`, or `.joblib` binaries committed (frozen models distributed separately via versioned GitHub Release [`v3.12.0-models`](https://github.com/NagulSyed123/AirSeva/releases/tag/v3.12.0-models)).

### Editable Diagram Sources
- [`docs/diagrams/airseva_system_overview.mmd`](docs/diagrams/airseva_system_overview.mmd)
- [`docs/diagrams/airseva_historical_vs_operational.mmd`](docs/diagrams/airseva_historical_vs_operational.mmd)
- [`docs/diagrams/airseva_health_intelligence.mmd`](docs/diagrams/airseva_health_intelligence.mmd)

---

## 16. Developer Information

**Syed Nagulmeera**  
B.Tech in Computer Science & Engineering (AI & ML) · SRM University AP  
GitHub: [@NagulSyed123](https://github.com/NagulSyed123) · Repository: [NagulSyed123/AirSeva](https://github.com/NagulSyed123/AirSeva)

*Source code is released under the [MIT License](LICENSE). Third-party atmospheric and environmental datasets remain subject to their respective provider licenses listed in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).*
