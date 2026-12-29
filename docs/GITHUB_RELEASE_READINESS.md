# AirSeva V3.12 — Security Audit & GitHub Release Readiness Checklist

**Status Date:** 2026-12-26  
**Git Status:** Not yet initialized (`NO_GIT_REPO` — **no commits, remotes, pushes, or deployments performed**).

---

## 1. Automated Security & Hygiene Scan (`AirSeva/`)

| Check | Result | Notes |
| --- | --- | --- |
| Hardcoded API keys / tokens / private keys (`AIza`, `sk-`, `ghp_`, `AKIA`, PEM, inline `api_key=`) | **PASS (`0` hits)** | Scanned non-ignored code, templates, scripts, and docs (values never printed). |
| `.env` protection | **PASS** | File mode `0600` (`-rw-------`); excluded by `.gitignore`. |
| `.env.example` placeholders only | **PASS** | Contains blank placeholders only (`PORT`, `WEB_CONCURRENCY`, `AIRSEVA_ADMIN_TOKEN`, `XKDR_API_KEY`, `DATA_GOV_IN_API_KEY`, `OPENAQ_API_KEY`, cache/scheduler flags). |
| `.cdsapirc` / `*.pem` / `*.key` / `*.zip` inside `AirSeva/` | **PASS (`0` found)** | Only `.env` matched; covered by `.gitignore`. |
| Absolute local `/Users/` paths in repo files | **PASS (after fix)** | Removed from `docs/DEPLOYMENT.md`; remaining hit is gitignored `scripts/com.airseva.collector.plist` (public template `scripts/com.airseva.collector.plist.example` uses `/PATH/TO/...` placeholders). |
| Database & runtime caches excluded | **PASS** | `database/*.db*`, `data/ops_cache/`, `*.log` ignored by `.gitignore`. |
| Large binaries (`>10 MB`) excluded | **PASS** | All `8` files `>10 MB` (`*.joblib` up to `75 MB` + `xkdr_cpcb_daily_v3.parquet` `25 MB`) are covered by `.gitignore`. |
| Third-party datasets & private research archive excluded | **PASS** | `data/raw/`, `data/processed/*.parquet`, `data/processed/*.csv`, `experiments/`, `AirSeva_Private_Research_Archive/` ignored. |

### Minor Pre-Release Observations (Non-Blocking)
1. **Optional env vars to document:** Code checks `AIRSEVA_DATABASE_PATH`, `AIRSEVA_READONLY_GET`, `AIRSEVA_DISABLE_SCHEDULER`, `AIRSEVA_REQUIRE_ADMIN_TOKEN`, `AIRSEVA_ENABLE_LIVE_SILAM`, `AIRSEVA_USE_V38_OPS_LIVE`, `AIRSEVA_USE_V39_RT_HYBRID` — already covered across `docs/DATA_SETUP_AND_LICENSING.md` and `docs/DEPLOYMENT.md`.
2. **Legacy `v39_opt`/`v38_opt` `.joblib` release assets:** Host the `15` frozen production `.joblib` bundles as versioned **GitHub Release** assets alongside their SHA-256 checksums (`ARCHIVE_MANIFEST.json`), never inside standard Git history.
3. **Clinical & i18n disclaimer:** Keep existing non-clinical educational notice visible (`26` KB entries pending expert clinical review; `HI`/`TE` voice phrasing pending native-speaker review).
4. **Before running `git commit`:** Run `git status --ignored=no` to confirm zero `.env`, `.db`, `.parquet`, `.joblib`, `.log`, or `AirSeva_Private_Research_Archive/` files are staged.

---

## 2. Preserved Research Archive Inventory (Kept Strictly Outside Public Git)

Location: `../AirSeva_Private_Research_Archive/experiments/` (`570` files, `1,107.84 MB` total; **nothing deleted or promoted**):

| Experiment Directory | Files | Size (MB) | Key Outcome |
| --- | ---: | ---: | --- |
| `ablation_window_opt/` | `26` | `9.44` | `108` Phase 1 + `79` Phase 2 daily ablation & temporal-window runs (none promoted) |
| `final_hr_opt/` | `30` | `82.94` | Daily-feature Stages A–G optimization & notebook (none promoted) |
| `hourly_hr_specialist/` | `4` | `0.01` | Recovery plan & `22`-model `production_baseline_checksums.json` |
| `op_reliability_research/` | `8` | `2.01` | TCC root-cause audit, backup-model outage test, regime-conditional conformal audit |
| `option_c_hourly_hr/` | `198` | `822.49` | Recovered `182.28M` XKDR hourly rows + `5.46M` FIRMS fires + `S0–S8` specialists (`S8c` `0.7994` AP) |
| `final_regional_adaptive_hr/` | `28` | `6.68` | Delhi vs Non-Delhi gap diagnostics + `R0–R7` regional/MoE/calibration tests (none sig) |
| `tier1_expansion_and_pruning/` | `241` | `175.62` | `401` unused `bg291` stations + `27/27` Open-Meteo upper-air + `10/10` `previous_day1` vintage audit + `E0–E3` pruning |
| `final_error_correction_ranking/` | `35` | `8.65` | 7-fold chronological OOF (`2017–2023`), FN rescue, FP veto, cascade, `CatBoostRanker`, hard-example & residual-logit (`NO_SIGNIFICANT_IMPROVEMENT`) |

*`ARCHIVE_MANIFEST.json` tracks `364` earlier archive entries + `15` retained production model SHA-256 checksums (`15/15` verified matching). New experiment directories added after that manifest snapshot remain intact on disk.*

---

## 3. Exact Commands to Publish (WAIT FOR EXPLICIT USER APPROVAL!)

Do **not** execute any of the following without explicit approval:

```bash
cd /path/to/AirSeva
git init -b main
git status --short
# Confirm .env, database/*.db, *.joblib, data/raw/, data/processed/*.parquet do NOT appear!
git add .
git diff --cached --stat
git commit -m "AirSeva V3.12: verified forecasting platform, docs, tests, and research synthesis"
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

---

## 4. Automated Test Run & Protected Production Resources

- **Automated `pytest` suite (`2026-12-26`):** **`71 passed, 7 skipped, 0 failed`** (`48.17s`; `14` harmless matplotlib/pyparsing deprecation warnings).
- **`15/15` retained production `.joblib` model bundles (`ARCHIVE_MANIFEST.json`):** **MATCH (`0` mismatches)**.
- **`22/22` baseline model checksums (`production_baseline_checksums.json`):** **MATCH (`0` mismatches)**.
- **`V3.8.1_2300_Clean` thresholds (`t_general = 0.57`, `t_sensitive = 0.025`), routing, Flask routes, and `V3.12_Residual_Challenger` shadow role:** untouched.
- **Transparency note — `database/airseva.db` during `pytest`:** `airseva.db` changed SHA-256 during the `pytest` run (`4596c20a131fab00...` → `6f4c51fc8a431373...`, timestamp `11:38`, `airseva.db-wal = 0 B`, row counts intact: `locations=27`, `v3_predictions=1131`, `v312_prospective_shadow_log=25`, `forecasts=198`), indicating a test module opened/checkpointed the default SQLite path before `AIRSEVA_DATABASE_PATH` was redirected. Recommend adding a `tests/conftest.py` isolation fixture (upon approval) before CI/release.
- **GitHub/Deployment status:** No `git init`, commit, remote, push, `launchctl` load, or deployment performed.
