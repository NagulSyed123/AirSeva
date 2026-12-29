# AirSeva V3.12 — Hourly Collector Reliability & Prospective Verification Runbook

**Status Date:** 2026-12-29  
**Action Taken:** Relocated dedicated collector runtime outside macOS TCC-protected `~/Desktop` (`~/Library/Application Support/AirSevaCollector/`), backed up prior config/database/logs, enabled single-instance lock (`fcntl.flock`), initialized append-only `prospective_e1_v381.db`, and configured `com.airseva.collector` (`StartCalendarInterval` hourly `:05` + `22:55 IST`). No macOS security/TCC protections were weakened.

---

## 1. Prior Diagnosed Failure (Resolved)

- **Original LaunchAgent:** `com.airseva.collector` pointing into `~/Desktop/anty/.venv/` → exit `78` (`PermissionError: [Errno 1] Operation not permitted: '<HOME>/Desktop/anty/.venv/pyvenv.cfg'`).
- **Root cause:** macOS TCC restricts background `launchd` agents from reading `~/Desktop`, `~/Documents`, or `~/Downloads` without Full Disk Access.
- **Remediation:** Dedicated runtime + clean `.venv` installed outside `~/Desktop` at:
  - Runtime root: `~/Library/Application Support/AirSevaCollector/`
  - App copy: `~/Library/Application Support/AirSevaCollector/AirSeva/`
  - Python venv: `~/Library/Application Support/AirSevaCollector/.venv/` (installed from `requirements.txt`; `src/v39_rt_hybrid_model.py` updated to lazy-import `regression_metrics` only during training so live inference does not require `optuna`)
  - Logs: `~/Library/Application Support/AirSevaCollector/AirSeva/data/ops_cache/collector.out.log` and `collector.err.log`
  - Lock file: `~/Library/Application Support/AirSevaCollector/AirSeva/data/ops_cache/collector.lock` (`fcntl.flock` single-instance guard)
  - Separate append-only prospective DB: `~/Library/Application Support/AirSevaCollector/AirSeva/data/prospective_e1_v381.db`
  - Pre-restoration backup: `~/Library/Application Support/AirSevaCollector_Backups/20261229_053122/` (`com.airseva.collector.plist`, `airseva.db`, `v312_prospective_shadow_log.parquet`, `collector.err.log`)

---

## 2. Active LaunchAgent Schedule & Commands

Plist path: `~/Library/LaunchAgents/com.airseva.collector.plist`

- **Command:** `run_hourly_collector.py --once --include-silam --log-prospective --log-e1-prospective`
- **Schedule (`StartCalendarInterval`):**
  - Every hour at `:05` (hourly CPCB/NWP/CAMS/SILAM observation accumulation & outcome reconciliation)
  - Daily at `22:55 IST` (strict `<=23:00 IST` cutoff window for `2300_IST_strict` prospective issuance)
- **`RunAtLoad`:** `true`

### Load / Reload
```bash
launchctl bootout "gui/$(id -u)/com.airseva.collector" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$HOME/Library/LaunchAgents/com.airseva.collector.plist"
launchctl list | grep -i airseva
```

### Status & Diagnostics
```bash
"$HOME/Library/Application Support/AirSevaCollector/.venv/bin/python" \
  "$HOME/Library/Application Support/AirSevaCollector/AirSeva/scripts/run_hourly_collector.py" --status
tail -n 40 "$HOME/Library/Application Support/AirSevaCollector/AirSeva/data/ops_cache/collector.out.log"
tail -n 40 "$HOME/Library/Application Support/AirSevaCollector/AirSeva/data/ops_cache/collector.err.log"
```

### Sync Runtime Script Updates (When Needed)
Copy only updated Python scripts (`src/prospective_e1_v381.py`, `src/v381_live_feature_extractor.py`, `src/v39_rt_hybrid_model.py`, `scripts/run_hourly_collector.py`) into `~/Library/Application Support/AirSevaCollector/AirSeva/`. Never overwrite frozen model artifacts or `prospective_e1_v381.db`.

---

## 3. Production Hosting Alternative (Linux Worker / Cron / Docker)

Keep `AIRSEVA_AUTO_MORNING_SCHEDULER=false` and `AIRSEVA_DISABLE_SCHEDULER=1` on Gunicorn web workers. Run collection in a dedicated worker container:

```cron
5 * * * * cd /app && /usr/local/bin/python scripts/run_hourly_collector.py --once --include-silam --log-prospective --log-e1-prospective >> /var/log/airseva_collector.log 2>&1
55 22 * * * cd /app && TZ=Asia/Kolkata /usr/local/bin/python scripts/run_hourly_collector.py --once --include-silam --log-prospective --log-e1-prospective >> /var/log/airseva_collector.log 2>&1
```

---

## 4. Data Integrity, Strict Cutoff & Four-Tier Separation

- **Strict `23:00 IST` cutoff:** `prospective_e1_v381.py` rejects any `2300_IST_strict` forecast referencing `obs_availability_ts > issue_date_ist 23:00:00 IST` (even before midnight) and logs `REJECTED_POST_CUTOFF_OBS`.
- **Mandatory feature parity:** `V3.8.1_2300_Clean` never assumes `>=90%` suffices; any missing column in `MANDATORY_V381_FEATURES` logs `BLOCKED_FEATURE_GAP` (`BLOCKED_MISSING_MANDATORY`).
- **Four strictly separated tiers:**
  1. `V3.8.1_2300_Clean` (frozen `252f` champion)
  2. `E1_GrandHybrid_Fixed_Causal` (frozen `384f` challenger — remains `BLOCKED_FEATURE_GAP` until approved `bg292` station expansion, `168h` continuity, and PyTorch worker)
  3. `V3.9_RT_Snapshot_Hybrid` (deployed live operational tier)
  4. `V3.8.1_Ops_Clean` (emergency fallback tier)
- **Canonical outcome gate:** `≥16` distinct IST observed hours AND `≥3` valid pollutants including `PM2.5` or `PM10`, canonical CPCB source only (`data_gov_in_cpcb_realtime` / `xkdr_cpcb_verified`).
- **Immutability:** SQLite `BEFORE UPDATE` and `BEFORE DELETE` triggers abort modifications on `prospective_eval_forecasts` and `prospective_eval_outcomes`.
- **Log rotation:** Cap `collector.out.log` / `collector.err.log` at `10 MB` (rotate monthly, keep `3` backups).

---

## 5. Rollback

```bash
launchctl bootout "gui/$(id -u)/com.airseva.collector"
launchctl list | grep -i airseva || echo "Unloaded cleanly"

# Optional: restore prior plist/DB from backup (20261229_053122)
BACKUP="$HOME/Library/Application Support/AirSevaCollector_Backups/20261229_053122"
cp -p "$BACKUP/com.airseva.collector.plist" "$HOME/Library/LaunchAgents/com.airseva.collector.plist"
```
Do **not** delete `prospective_e1_v381.db` or backup snapshots without explicit archival.
