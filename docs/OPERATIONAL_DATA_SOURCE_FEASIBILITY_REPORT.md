# AirSeva — Operational Data-Source Feasibility Report (Strict `23:00 IST` Cutoff)

**Date:** 2026-12-29  
**Scope:** Continuous `bg292` Zstd archival verification, authorized live source audit (`data.gov.in` OGD, XKDR API, OpenAQ/CPCB CCR, Open-Meteo, NASA FIRMS), OGD `avg_value` semantics verification, `22:00 IST` publication-lag audit, and honest feature-parity verdict for frozen `V3.8.1_2300_Clean` (`252f`) and `E1_GrandHybrid_Fixed_Causal` (`384f`).  
**Constraints Preserved:** Zero model retraining, zero threshold tuning, zero large historical downloads, zero fabricated inputs, zero auto-promotion, zero permanent deletion or retention pruning.

---

## 1. Approved Continuous `bg292` Zstd Archival (Active in `launchd`)

- **LaunchAgent updated:** `~/Library/LaunchAgents/com.airseva.collector.plist` (`plutil -lint: OK`, `- 0 com.airseva.collector`, `collector.err.log = 0 B`).
- **Flag enabled:** `--include-bg292-parquet` runs every hour at **`:05`** and daily at **`22:55 IST`** (`StartCalendarInterval`, no retention pruning).
- **Verified live `launchd` output (`2026-12-29 06:50:43 IST`):**
  - `ogd_all_india_2026-12-29.parquet`: **`3,927` unique rows** (`obs_hour_ist=5`), **`561` stations**, **`283` cities**, **`0` errors**, `4` paginated calls, `8.08s`.
  - Actual disk size (Zstd compressed): **`69,357 B` (`68 KB`)** for 1 hour-tick → projected **`~0.45–0.60 GB/yr`** (all-India, `~13×` smaller than indexed SQLite `~6.05 GB/yr`; `298 GiB` free on disk).
  - Deduplication verified: `UNIQUE(geo_station_key, pollutant_id, obs_date_ist, obs_hour_ist) == 3,927` (an earlier `06:41` tick showed `3,846` unique rows due to live pagination overlap; the `06:50` tick converged cleanly to `3,927/3,927`).
- **Exact 1:1 station-ID mapping (`OGD ↔ XKDR site_XXXX`):**
  - Matching `561` live OGD stations against XKDR `/v1/stations` (`610` `cpcb_caaqm` records) by Haversine distance `<= 0.5 km`:
    - **`542 / 561`** matched 1:1 (`542` unique `site_XXXX` IDs, `0` collisions)
    - **`501 / 564` (`88.8%`)** of exact required `E1` `bg292` neighbor `site_XXXX` IDs matched live
    - Nearest-neighbor distance: **`median = 0.0000 km`, `p95 = 0.000 km`**.

---

## 2. Authorized Data-Source Audit (Pre-`23:00 IST` Availability)

| Source | Auth Configured | Hourly Pollutant Conc.? | Ground Met (`WS/WD/RH/AT/BP/SR/RF`)? | Live Recency / Latency | Pre-`23:00 IST` Feasible? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`data.gov.in` OGD (`3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69`)** | Yes (`DATA_GOV_IN_API_KEY`) | **No** — integer `0–500` **sub-indices** (rolling avg) | **No** (`0` met fields in official schema) | `45.6–123.5 min` lag (**median `79.6 min`**; header `updated_date` lag `38.8 min` at `05:00 IST`) | **Partial** — up to `~20:00–21:00 IST`, **not `22:00 IST`** |
| **XKDR API (`https://airquality.xkdr.org`)** | Yes (`XKDR_API_KEY`) | **Yes** (raw hourly CAAQM) | **Yes** (`WD, WS, RH, SR, TOT-RF, AT, RF, BP`) | **`exported_at: 2026-11-24T06:54Z`** (`last_month: 2026-11`, **`35 days stale`**; `0` rows for `2026-11-29`→`2026-12-29`) | **NO** (archive/batch only, not live) |
| **OpenAQ v3 API** | No (`OPENAQ_API_KEY` absent) | Hourly aggregated from CPCB | Partial (subset of stations) | `3+` hours cumulative lag (CPCB + aggregator poll) | **NO** (lags past `23:00 IST`) |
| **Open-Meteo NWP Forecast** | Key-free | No | Modeled forecast (`fc_t1_*`) | Live pre-issued | **Yes** (`22/24` `fc_t1_*` live today) |
| **Open-Meteo ERA5 `archive-api`** | Key-free | No | Reanalysis (`lag-5` settled) | `~5 day` settlement | **Yes** (`3/3` `era5_lag5`) |
| **Open-Meteo CAMS** | Key-free | Modeled proxy (`+71 AQI` bias; PM10 `r=0.351`) | No | Live | Proxy only (never ground obs) |
| **NASA FIRMS NRT (NOAA-20 + MODIS)** | Key-free CSV | Active fire FRP | No | Rolling 7d NRT | **Yes** (`13/13` `firms_nrt`) |

---

## 3. OGD `avg_value` Semantics Verification (Source Metadata + Empirical Proof)

Official `data.gov.in` resource `3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69` metadata lists `pollutant_id`, `pollutant_min` (`min_value`), `pollutant_max` (`max_value`), and `pollutant_avg` (`avg_value`) — **no `pollutant_unit` field is exposed in the API JSON payload**.

Empirical check across all **`3,590` valid triples** in `ogd_all_india_2026-12-29.parquet` proves conclusively that **`avg_value` is a CPCB integer sub-index (`0–500`), NOT an instantaneous 1-hour physical concentration**:
- `100.0%` integer-like (`avg == round(avg)`), `100.0%` satisfy `min <= avg <= max`, **`0` values `> 500`** across all 7 pollutants.
- `CO`: `min=1.0`, `p10=15.0`, **`median=38.5`**, `p90=85.5`, **`max=158.0`** (impossible in `mg/m³`, where Indian ambient CO is typically `0.3–3.5 mg/m³`; exact match for CPCB CO 8h sub-index `0–500`).
- `PM2.5`: `6–422` · `PM10`: `10–411` · `NO2`: `1–196` · `OZONE`: `0–290` · `SO2`: `1–111` · `NH3`: `0–30`.

> **Key Integrity Note:** Some third-party guides describe `pollutant_avg` as raw concentration. In the actual live `data.gov.in` JSON feed, `avg_value` behaves strictly as a **rounded rolling CPCB NAQI sub-index** (`24h` window for PM2.5/PM10/NO2/SO2/NH3; `8h` max for CO/O3). Inverting a `24h` rolling sub-index yields an *estimated* `24h` average concentration, **not** an instantaneous 1-hour reading — so intraday ramp features (`22h`, `20_22 - 18_20`, `std_00_22`, `frac_gt120`) cannot achieve true semantic equivalence from OGD alone.

---

## 4. `22:00 IST` Publication Delay Audit (`N = 528` Stored City-Hour Rows)

- **Overall lag (`fetched_at_utc - last_update_ist`):** `min=45.6 min`, `p25=62.9 min`, **`median=79.6 min`**, `p75=84.6 min`, `p95=114.3 min`, `max=123.5 min`.
- **By hour (IST):** `19h` median `82.0 min` · `20h` median `62.3 min` (`58.9–65.7`) · `21h` `58.5 min` · `23h` `51.7 min`.
- **Server `updated_date` check (`2026-12-29 05:00 IST`):** `00:08:47Z` (`05:38:47 IST`, **`38.8 min`** baseline server publish lag).
- **Operational conclusion:** Under a strict `<=23:00:00 IST` cutoff (`22:55 IST` scheduled tick), **`obs_hour_ist = 22` is systematically unavailable** (`22:00` publishes roughly `22:52–23:55 IST`), and `obs_hour_ist = 21` is unavailable during slow refreshes (`p95 = 114 min`).

---

## 5. Final Honest Feature-Parity Matrix (`V3.8.1_2300_Clean` & `E1_GrandHybrid_Fixed_Causal`)

| Feature Family | `V3.8.1` (`252f`) | `E1` (`384f`) | Pre-`23:00 IST` Status | Exact Blocker |
| :--- | ---: | ---: | :--- | :--- |
| `calendar_static_priors` | `18` | `+static` | **AVAILABLE (`100%`)** | None |
| `era5_lag5` | `3` | `3` | **AVAILABLE (`100%`)** | None (`archive-api` `t-5`) |
| `firms_nrt` | `13` | `13` | **AVAILABLE (`100%`)** | None (key-free 7d CSV) |
| `fc_t1_nwp` | `24` | `16+` | **AVAILABLE (`91.7%`+)** | Live pre-issued Open-Meteo NWP |
| `cams_t0` | `6` | `6` | **PROXY ONLY** | Open-Meteo CAMS (`+71 AQI` bias; PM10 `r=0.351`) |
| `lags_and_ema` (`>=16h/d`) | `27` | incl. | **ACCUMULATING** | Needs `1–30` continuous verified days (zero fabrication) |
| `spatial_peer` (`bg292` / core) | `10` | `109` | **PARTIAL / DELAYED** | `bg292` Zstd now archiving (`88.8%` mapped), but OGD is rolling sub-index & lags `~60–80 min` |
| `hourly_cpcb_kinetics` (`00..22h`) | `78` | `171` | **IMPOSSIBLE SEMANTICALLY** | OGD is `24h` rolling sub-index (not 1h conc.) & `22h` lags past `23:00 IST` |
| `station_dispersion` (`>=11h/stn`) | `13` | incl. | **SEMANTIC MISMATCH** | OGD lacks raw 1h station concentrations |
| **`ground_met_gmet` (`WS/WD/RH/AT/BP/SR/RF`)** | **`22`** | incl. | **UNAVAILABLE** | `0` met fields in OGD; XKDR is `35d` stale; Open-Meteo `WS` (`+4.21 km/h`, `r=0.060`) & `BP` (mmHg/hPa) are **non-equivalent** |
| `cls_derived` | `38` | incl. | **PARTIAL** | Blocked by upstream `gmet`, `hourly`, and `lags` |
| `72h / 168h` continuous hourly tensors | — | `M1–M4` (`41.1%` wt) | **IMPOSSIBLE SEMANTICALLY** | Requires live 1h raw concentrations + met |

### Honest Verdict
**Complete semantic live feature parity for frozen `V3.8.1_2300_Clean` (`252f`) and frozen `E1_GrandHybrid_Fixed_Causal` (`384f`) is *NOT* operationally achievable from existing authorized live APIs before `23:00 IST`**, because:
1. No authorized live feed exposes **instantaneous 1-hour CPCB concentrations** or **ground CAAQM meteorological sensors** (`WS/WD/RH/AT/BP/SR/RF`).
2. `data.gov.in` OGD publishes **rolling integer sub-indices** with a **`45.6–123.5 min` lag (median `79.6 min`)**, making `22:00 IST` systematically unavailable by `22:55 IST`.
3. `XKDR` has true 1h concentrations + all 8 met sensors, but is **`35` days stale** (`exported_at: 2026-11-24`).

Both frozen models **remain preserved intact** and **strictly gated (`BLOCKED_FEATURE_GAP`)** from issuing masqueraded predictions, while **`V3.9_RT_Snapshot_Hybrid`** continues genuine prospective live verification separately at `22:55 IST`.

---

## 6. Recommended Future Live-Compatible Architecture *(Design Only — Not Trained)*

When you choose to open a future modeling phase, design a **strictly live-native `21:00/22:55 IST` architecture** trained exclusively on sources genuinely available before cutoff (zero train-serve skew):
1. **Inputs (100% live-feasible today):**
   - `data.gov.in` OGD **integer rolling sub-indices** (`0–500`) across core + `bg292` stations (`542` 1:1 XKDR-mapped sites, lagged up to **`obs_hour_ist <= 20–21 IST`** to absorb the `60–80 min` median lag!).
   - Open-Meteo **surface & upper-air NWP forecasts** (`t0` + `t+1`, natively matched in both train and serve — eliminating the sheltered-anemometer `WS` `+4.21 km/h` and `BP` `mmHg/hPa` domain shift!).
   - Open-Meteo **ERA5 `lag-5`**, **Open-Meteo CAMS** (trained *as* CAMS proxy rather than substituted into ground columns), **FMI SILAM `00Z`**, **NASA FIRMS NRT**, and deterministic **calendar/festival** features.
2. **Historical training data requirement:** Accumulate `>=90–180+` days of our newly running `bg292_pilot` Zstd Parquet archive + `v311_ctm_forecast_archive` (zero synthetic/retrofitted sub-indices!) before training a live-native model.
3. **Architecture:** Compact CatBoost + regularized residual quantile head (or lightweight `TCN`/`GRU` over native **OGD sub-index sequences** ending at `20–21 IST` + `K=16` wind-aligned `bg292` spatial graph), paired with conformal prediction intervals — verified prospectively alongside frozen `V3.9_RT_Snapshot_Hybrid`.

---

## 7. Checksum & Preservation Verification

- `AirSeva/database/airseva.db`: `91f6377d3b28efbb4294167a7eec28d09b32d2c09e4029861d9aa2f9473b9c97` (unchanged)
- `production_baseline_checksums.json` (non-DB frozen models/reports): **`22/22` exact**
- `E1_GrandHybrid_Fixed_Causal` components: **`17/17` exact**
- `prospective_e1_v381.db`: immutable triggers intact (`19` `V3.8.1` `BLOCKED_FEATURE_GAP`, `19` `E1` `BLOCKED_FEATURE_GAP`, `6` pre-fix `V3.9` `FAILED_API` historical audit rows; live `2300_IST_strict` fires nightly at **`22:55 IST`**).
