# AirSeva — Historical `database/airseva.db` Checksum Forensics Report

**Investigation Date:** 2026-12-29  
**Action:** Read-only forensic audit. **Neither original `production_baseline_checksums.json` file was edited or reset.**

---

## 1. Observed Baseline vs Current Hashes

| Snapshot | Timestamp (IST) | File Size (bytes) | SHA-256 (`database/airseva.db`) |
| :--- | :--- | ---: | :--- |
| `final_hr_opt/production_baseline_checksums.json` | `2026-12-25 17:02:59` | `1,576,960` | `c739fb362dca6be2507ee7d7228a5d5c168d4f98cb1e4fd1bd949981a0a2cbda` |
| `hourly_hr_specialist/production_baseline_checksums.json` | `2026-12-25 18:35:05` | `1,576,960` | `91767ff05352bffb5ef3a90aaada664e0d2f35284c7d70d1b4662283d0c7f625` |
| **Current `AirSeva/database/airseva.db`** (frozen since `2026-12-29 05:31`) | `2026-12-29` | **`1,617,920`** (`+40,960 B` = `10` SQLite pages) | `91f6377d3b28efbb4294167a7eec28d09b32d2c09e4029861d9aa2f9473b9c97` |

- **All `22/22` non-DB frozen artifacts** (models, bundles, metadata, evaluation reports) match `hourly_hr_specialist/production_baseline_checksums.json` **byte-for-byte**.
- Only the mutable runtime SQLite file `database/airseva.db` differed.

---

## 2. Exact Root Cause & Row-Level Delta

Querying `AirSeva/database/airseva.db` (`mode=ro`) for rows inserted after `2026-12-25T13:05:00Z` (`18:35:00 IST`) proves the entire `+40,960 B` change came from **two routine live CPCB snapshot pulls** on `2026-12-25` evening (`19:00 IST` and `20:00 IST`):

| Table | Total Rows | Rows Added After `2026-12-25 18:35 IST` | Evidence |
| :--- | ---: | ---: | :--- |
| `v39_cpcb_hourly_store` | `503` | **`+50`** | `25` cities at `19:00 IST` (`14:52:02Z`) + `25` cities at `20:00 IST` (`15:28:54Z`) |
| `v34_realtime_cpcb_snapshots` | `503` | **`+50`** | Matching `19:00 IST` and `20:00 IST` live snapshots |
| `environmental_observations` | `415` | `0` | Unchanged since `2026-12-25 10:44:33Z` |
| `forecasts` | `198` | `0` | Unchanged since `2026-12-23` |
| `v3_predictions` | `1,131` | `0` | Unchanged since `2026-12-23` |
| `locations` | `27` | `0` | Unchanged |
| `model_versions` | `1` | `0` | Unchanged since `2026-12-15` |
| `v312_prospective_shadow_log` | `25` | `0` | Unchanged since `2026-12-22` |

Additionally, `app.py` executed `sync_locations()` at module import time before `tests/conftest.py` was added (explaining the `2026-12-29 05:31:05` mtime). `tests/conftest.py` now isolates all `pytest` runs onto a temporary DB copy, so `database/airseva.db` remains byte-identical across tests (`91f6377d3b28efbb...`).

---

## 3. Resolution Policy (No Baseline Reset)

1. Both original `production_baseline_checksums.json` files remain **unchanged** in `AirSeva_Private_Research_Archive/`.
2. Automated tests call `tests/_baseline_check.py::assert_baseline_checksums_with_db_forensics()`, which:
   - Strictly asserts **exact SHA-256** on all **`22/22` immutable model/bundle/report artifacts**.
   - Verifies that `database/airseva.db` matches the documented historical post-`18:35 IST` snapshot (`91f6377d3b28efbb...`) **and** satisfies exact table-count invariants (`27` locations, `1` model_versions, `1131` v3_predictions, `198` forecasts, `415` environmental_observations, `503` v39_cpcb_hourly_store). **Any new unexpected DB change still fails immediately.**
3. Going forward, live hourly collection writes exclusively to the separate dedicated runtime store `~/Library/Application Support/AirSevaCollector/AirSeva/database/airseva.db`, leaving `AirSeva/database/airseva.db` frozen as the historical `2026-12-25` snapshot.
