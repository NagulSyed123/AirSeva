# AirSeva — Independent Prospective Live Champion vs Challenger Validation Protocol

**Protocol Version:** `1.0.0`  
**Status Date:** `2026-12-27 IST`  
**Current Decision:** **`INCONCLUSIVE_CONTINUE_COLLECTION`** *(0 verified live pairs; `V3.8.1_2300_Clean` retained unchanged; zero auto-promotion)*  
**Manifest:** [`reports/prospective_e1_v381/prospective_protocol_and_manifest.json`](../reports/prospective_e1_v381/prospective_protocol_and_manifest.json)

---

## 1. Frozen Candidates & Cryptographic Checksums

| Model | Role | Features / Runtime | Frozen SHA-256 (prefix) | Live Feature Readiness |
|---|---|---|---|---|
| **`V3.8.1_2300_Clean`** | Champion (Next-Day `23:00 IST`) | `252` clean (`AirSeva/.venv`, CatBoost + HGBR) | `a83adb99325ac40f…` | **`PARTIAL_BLOCKED_FEATURE_PIPELINE`** |
| **`E1_GrandHybrid_Fixed_Causal`** | Challenger (Composite Ensemble) | `384` causal + `168h`/`72h` tensors (`CatBoost` + `PyTorch 2.8.0`) | `81c97e32f4ba3549…` (`17` files) | **`BLOCKED_NOT_LIVE_READY`** |
| **`V3.9_RT_Snapshot_Hybrid`** | Deployed Live Operational Tier | `143` snapshot features *(evaluated separately)* | `351b300844271d98…` | **`LIVE_OPERATIONAL_READY`** |
| **`V3.8.1_Ops_Clean`** | Operational Fallback Tier | `99` features *(evaluated separately)* | Preserved in manifest | **`LIVE_FALLBACK_READY`** |

No model weights, preprocessing pipelines, thresholds (`t_gen=0.57`, `t_sens=0.025`), ensemble weights (`E1`: `31.36% P7a + 23.59% M4 + 17.67% V3.8.1 + 17.48% M2 + 9.84% P5a + 0.06% M1`), or calibration parameters may be altered during prospective evaluation.

---

## 2. Live Collector Reliability Audit (Read-Only Findings)

- **`launchd` agent:** `~/Library/LaunchAgents/com.airseva.collector.plist` is loaded in `launchctl` with exit status **`78` (`EX_CONFIG`)**.
- **Exact error (`data/ops_cache/collector.err.log`):**
  ```text
  PermissionError: [Errno 1] Operation not permitted: '<HOME>/Desktop/anty/.venv/pyvenv.cfg'
  ```
- **Root cause:** macOS TCC blocks background `launchd` agents from reading `~/Desktop` without Full Disk Access (which weakens OS security and is **not recommended**).
- **Consequence:** `v311_collector_runs` shows only **`3` runs** (latest `2026-12-22 19:00 IST`, `no_matching_fresh_records`), `v39_cpcb_hourly_store` has `6` dates (`503` rows), and `v312_prospective_shadow_log` holds **`25` `pre23_shadow_snapshot` / `warmup_partial_history` rows** and **`0` verified `≥16h` live pairs**.
- **API keys verified (presence only; zero values logged):** `DATA_GOV_IN_API_KEY` = configured, `XKDR_API_KEY` = configured, `OPENAQ_API_KEY` = unset, `AIRSEVA_ADMIN_TOKEN` = unset.

### Remediation Options (Require Explicit User Approval Before Changing Services)
1. **macOS Local (Recommended locally):** Relocate a dedicated collector runtime + venv outside `~/Desktop` (e.g. `~/Library/Application Support/AirSevaCollector/`), point `com.airseva.collector.plist` there, and use `StartCalendarInterval` at `:05` past every hour (including `23:05 IST`) — see [`COLLECTOR_RELIABILITY_RUNBOOK.md`](COLLECTOR_RELIABILITY_RUNBOOK.md).
2. **Production Linux Worker (Recommended for hosting):** Run `scripts/run_hourly_collector.py --once --include-silam --log-prospective` from a dedicated cron/worker container with persistent SQLite volume (never inside Gunicorn web workers).

---

## 3. Exact Operational Feature-Parity Audit (Why Neither Frozen Candidate Runs at Full Parity Yet)

### `V3.8.1_2300_Clean` (`252` features) — `PARTIAL_BLOCKED_FEATURE_PIPELINE`
- Existing live shadow rows show only **`9.1%` (`~23/252`)** features populated.
- Required groups: `150` `v38_/v310_` hourly kinetics, `16` `fc_t1_*` NWP forecasts, `17` spatial peer `20–22h` aggregates, `13` NASA FIRMS active-fire counts/FRP, `6` `cams_t0`, `3` `era5_lag5`, `47` lags/calendar.
- **Exact blockers:** `src/v312_prospective_eval.py::_build_city_causal_row` does not yet wire the `13` live FIRMS active-fire features, `17` spatial-peer `20–22h` features, `3` ERA5 `lag-5` features, or full `lag1–30` history, and `launchd` has not built continuous hourly history.

### `E1_GrandHybrid_Fixed_Causal` (`384` causal + `168h`/`72h` tensors) — `BLOCKED_NOT_LIVE_READY`
- All `17` frozen component files exist on disk (`P4b`, `4×P5a` `.cbm`, `11×M1..M4` `.pt`, `v2_model_metadata.json`).
- **Exact blockers preventing honest live execution today:**
  1. **`109` `t1sp_*` spatial features** require live hourly ingestion of **`401` unused `bg291` regional monitoring stations** (collector currently tracks hub cities only).
  2. **`M4_Fixed_MT_TCN168` (`23.59%` weight)** requires **`168` continuous observed hours (`7` full days)**; **`M2`/`M1` (`17.54%` weight)** require **`72` continuous hours**.
  3. **Dual runtime requirement:** `PyTorch 2.8.0` (`.dl_venv`) + `CatBoost` (`AirSeva/.venv`) — PyTorch is not bundled in the Flask production container.
  4. **`13` FIRMS active-fire + `3` ERA5 `lag-5` extractors** are not yet wired into live runtime.

**Strict Integrity Rule:** Neither candidate receives reconstructed, substituted, or fallback features under its frozen label. Incomplete runs are recorded immutably as **`BLOCKED_FEATURE_GAP`**. The deployed **`V3.9_RT_Snapshot_Hybrid`** (`143f`) operational tier is evaluated **separately**.

---

## 4. Immutable Prospective Shadow Infrastructure

Implemented in [`src/prospective_e1_v381.py`](../src/prospective_e1_v381.py) and verified on isolated temp SQLite DBs in [`tests/test_prospective_e1_v381.py`](../tests/test_prospective_e1_v381.py):
- **Append-only immutability:** SQLite `BEFORE UPDATE` and `BEFORE DELETE` triggers abort any mutation of `prospective_eval_forecasts` or `prospective_eval_outcomes`. Duplicate/revision attempts are logged to `prospective_eval_audit_log` without overwriting the original forecast.
- **Pre-observation gate:** Rejects any forecast with `issued_at_ist ≥ target_date_ist 00:00:00 IST`.
- **Canonical ground-truth gate:** Reconciles strictly against observed CPCB ground records with **`≥16` distinct IST hours**, **`≥3` pollutants incl. `PM2.5` or `PM10`**, and excludes any replay, modeled, CAMS, SILAM, simulated, or synthetic source.
- **Head-to-head fairness:** Compares `V3.8.1_2300_Clean` vs `E1_GrandHybrid_Fixed_Causal` exclusively on **identical verified `(city, target_date_ist)` pairs** with `status='ISSUED'` and `≥90%` feature parity.
- **Anti-noise suppression:** Suppresses all live performance percentages whenever `verified_pairs < 25`.

---

## 5. Pre-Registered Milestones & Promotion Criteria

- **Monitoring Milestones *(monitoring ONLY — never auto-promotion triggers)*:** `25`, `50`, `100`, and `200` verified paired city-dates.
- **Minimum Sample Before Declaring a Winner:**
  - `≥ 1,000` verified paired city-dates
  - `≥ 60` distinct calendar days across **`≥ 2` distinct seasons**
  - `≥ 15` distinct cities across **`≥ 4` Indian regions**
  - `≥ 30` verified High-Risk (`>300 AQI`) ground-truth events
  - Dependence-aware **paired `7`-day calendar block bootstrap (`B = 2,000`)** accounting for cross-city same-day spatial correlation and multi-day episode autocorrelation.
- **Safety & Reliability Non-Regression Guards:** Sensitive recall `Δ ≥ −1.0 pp`, HR Precision `≥ 80%`, API success `≥ 95%`, inference `p95 ≤ 5s/city`, peak `RSS ≤ 2.0 GB`, full `≥90%` required feature parity.
- **Promotion Rule:** Explicit human approval required. Recall, FAR, and full confusion matrices are preserved in internal/technical reports.

---

## 6. Actions Requiring Explicit User Approval Before Proceeding

- [ ] Approve relocating collector runtime + `.venv` outside `~/Desktop` and updating `~/Library/LaunchAgents/com.airseva.collector.plist` (or deploying a Linux worker).
- [ ] Approve creating/enabling live scheduled writes to `data/prospective_e1_v381.db` (and backing up `database/airseva.db`).
- [ ] Approve whether to build live extractors for: (a) `13` NASA FIRMS NRT + `17` spatial-peer + `3` ERA5 `lag-5` (`V3.8.1` full parity), and (b) `401` `bg291` stations + PyTorch worker (`E1` full parity) — OR evaluate `V3.9_RT_Snapshot_Hybrid` live prospectively alongside `V3.8.1` only.
