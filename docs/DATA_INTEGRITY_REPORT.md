# AirSeva V3.12 — Data Integrity, Provenance & Collector Audit Report

**Audit Date:** 2026-12-29 IST

---

## 1. Frozen ML Architecture & Checksum Integrity

| Role | Model | Features | Status |
|---|---|---:|---|
| Historical Next-Day Benchmark Champion | `V3.8.1_2300_Clean` | `252` | **Frozen** (`≤22:59:59 IST`, zero `h=23`, zero Day-t ERA5) |
| Current Operational Real-Time Model | `V3.9_RT_Snapshot_Hybrid` | `143` | **Active operational** (live ground snapshot + CAMS/NWP/FIRMS) |
| Operational Fallback | `V3.8.1_Ops_Clean` | `99` | **Active fallback** (no-CPCB-snapshot modeled estimate) |
| Shadow Challenger | `V3.12_Residual_Challenger` | `252+126 Δ` | **Shadow only** (no auto-promotion) |
| Same-Day Services | `V3.9_0600_Clean` / `V3.9_1200_Clean` | `377` / `465` | **Separate horizons** (never mixed with `23:00 IST`) |
| Archived Research / Closed Branches | `E1 Hybrid`, `V3.8.2` KD Pilot, `S0_DropRobust`, `17` prior suites | Various | **Preserved separately & closed** |

- **SHA-256 verification (`production_baseline_checksums.json` via `tests/_baseline_check.py`):** **`23/23` immutable model/bundle/report/metadata files exact** + `database/airseva.db` SHA-256 **`91f6377d3b28efbb4294167a7eec28d09b32d2c09e4029861d9aa2f9473b9c97`** matches forensically documented Dec-25 invariant counts (`docs/DB_CHECKSUM_FORENSICS.md`).
- **Audit incident caught & restored:** An earlier profiling call passed `AIRSEVA_DB_PATH` instead of the real env var **`AIRSEVA_DATABASE_PATH`**, momentarily writing test rows to `AirSeva/database/airseva.db`. It was immediately detected by our checksum tests and restored byte-for-byte from `AirSevaCollector_Backups/20261229_053122/airseva.db` (`91f6377d...`). `tests/_baseline_check.py` was also hardened to use `mode=ro&immutable=1` on WAL-mode DBs without `-shm`.

---

## 2. Live Collector Health & Operational Completeness (`2026-12-29 12:05 IST`)

- **Service:** `launchctl list` → **`- 0 com.airseva.collector`** (relocated outside macOS TCC `~/Desktop` into `~/Library/Application Support/AirSevaCollector/`).
- **Database (`AirSevaCollector/AirSeva/database/airseva.db`, `2.34 MB` WAL mode):**
  - `PRAGMA integrity_check = ok`, `foreign_key_check = []`, **`0` exact duplicates** on `v311_cpcb_station_obs (city, station, pollutant, obs_date_ist, obs_hour_ist)` and **`0` exact duplicates** on `v39_cpcb_hourly_store (city, obs_date_ist, obs_hour_ist)`. Repo `database/airseva.db` (`1.62 MB`, journal `delete`) also passes `integrity_check = ok` and `foreign_key_check = []`.
  - `v311_collector_runs`: **`10` logged runs** (`2026-12-19` → `2026-12-29 09:09 IST`; run `#10` reported `ogd_status='ok', 25/27 hubs, station_rows_upserted=0` — clean idempotent deduplication while awaiting the next hourly OGD publish!).
  - `v39_cpcb_hourly_store`: **`578` rows** (`2026-12-29` `75` rows, `25/27` hubs, `05:00–10:00 IST`).
  - `v311_cpcb_station_obs`: **`3,422` station-pollutant rows**.
  - `v311_ctm_forecast_archive`: **`133` archived forecast rows**.
  - `v312_prospective_shadow_log`: **`25` immutable pending rows** (`0` reconciled target days so far — `≥16h` completeness gate strictly enforced!).
- **Zstd-compressed `bg292` Parquet archive:** `bg292_pilot/ogd_all_india_2026-12-29.parquet` (`100.7 KB`, zero deletion/pruning; projected `~0.45–0.60 GB/year`).
- **Unresolved Live Feature Availability Gaps (Honestly Reported):**
  1. **`0` verified `≥16h` live non-backtest days** accumulated yet — live validation remains **`INCONCLUSIVE_CONTINUE_COLLECTION`**.
  2. **`XKDR` API** remains `35` days stale (`exported_at: 2026-11-24`), blocking live hourly raw concentrations and ground meteorology.
  3. **`data.gov.in` OGD `avg_value`** carries **provisional sub-index semantics** (pending cross-check against fresh `XKDR`), zero ground met fields, and a `~79.6 min` median publication lag.
  4. **Open-Meteo vs CAAQM:** Non-equivalent wind speed (`bias +4.21 km/h, r = +0.060`), mixed mmHg/hPa CAAQM pressure, and CAMS AQI bias (`+71.00 AQI`) — never silently relabeled as ground observations.
  5. **`fire_upwind_frp`:** `0.0%` coverage in `2026` historical panel (`optc_full_27c.parquet`).

---

## 3. Environmental, Weather & Health Data Integrity

- **Concentrations vs. sub-indices:** Stored separately (`pm25_si` / `pm10_si` vs `pm25_conc` / `pm10_conc` in `v39_cpcb_hourly_store`; CPCB NAQI breakpoints applied without confusing units).
- **Weather non-fabrication:** `bento_weather.js` explicitly displays `WMO {code ?? "—"} · Obs {HH:MM IST ?? "—"} · Never equates clear sky with safe air`; missing weather values render `—` rather than inferring sunny/rainy/windy.
- **Replay isolation verified:** `GET /api/weather/intelligence?city=Delhi&mode=replay` returns `200`, `available: false`, `current_weather: null`, `tomorrow_weather: null` — live weather never leaks into historical replay.
- **Upstream outage simulation verified:** Forcing `TimeoutError` on `_http_get_json` in `/api/aqi/current?city=Jaipur&mode=live` returned HTTP `200` valid JSON graceful response (zero `500` crash).
- **Clinical review status:** All **`26` Health KB entries** remain marked `draft_pending_expert_review` with non-clinical educational disclaimers and emergency helplines (`112`/`108`/`102`).
- **Zero synthetic training data:** `0` SMOTE, `0` ADASYN, `0` GAN rows anywhere in `src/` or `scripts/`.
