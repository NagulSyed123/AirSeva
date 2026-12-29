# AirSeva V3.12 — Final Verification Test Results

**Execution Date:** 2026-12-29 IST  
**Policy:** Every row below reflects an actually executed check — clearly distinguishing **`PASS`**, **`FAIL`**, **`NOT TESTED`**, and **`BLOCKED`**.

---

## 1. Automated, Security, Stress & Integration Tests

| Test Category | Executed Check | Result | Evidence |
|---|---|---|---|
| **Full `pytest` Suite** | `AirSeva/tests/` (`AIRSEVA_DATABASE_PATH` isolated, `immutable=1`) | **PASS** | **`83 passed, 0 failed`** (`75` functional + `8` SHA-256 checksum tests) |
| **Python AST & Imports** | `app.py` + `61` `src/*.py` modules (Python `3.9.6`) | **PASS** | `0` syntax errors; `pip check` → `No broken requirements found.` |
| **Pinned Dependency Parity** | `11` packages in `requirements.txt` vs installed `.venv` | **PASS** | **`11/11` exact version match** (`flask 3.1.3`, `catboost 1.2.10`, `sklearn 1.6.1`, etc.) |
| **JavaScript Syntax** | `node --check` (`v24.14.1`) across `static/js/*.js` | **PASS** | **`16/16` OK** (`JS_FAIL=0`) |
| **HTML Accessibility Lint** | `lang`, skip-link, theme toggle, `img alt`, duplicate IDs | **PASS** | `<html lang="en">`, skip link, dark/light toggle, `0` missing `alt`, `0` dup `id=` |
| **Speech Normalizer (`EN/HI/TE`)** | `normalize_for_speech()` on `PM2.5/PM10/NO₂/SO₂/CO/O₃/CPCB/CAMS/COPD/R²/RMSE/MAE` + 6 AP/KA/TS/KL cities | **PASS** | Natural spoken phonetic output verified in all 3 languages |
| **Input Validation & Edge Cases** | Empty/6-city compare, `MarsCity`, SQLi, Unicode `दमा`, malformed JSON, `±days`, `..%2F..%2F.env` | **PASS** | `400`, `400`, `404`, `404`, `200`, `200`, `200`, `404` — zero `500` crashes |
| **Security Headers & Fail-Closed Auth** | `AIRSEVA_ENV=production` `POST /api/monitoring/reconcile` + CSP/HSTS/COOP/Permissions-Policy | **PASS** | `503` (no token), `403` (wrong token), `microphone=(self)`, `COOP: same-origin`, HTTPS `HSTS` |
| **Rate Limiting** | `95` rapid hits to `/api/states` (`AIRSEVA_ENFORCE_RATELIMIT_IN_TEST=1`) | **PASS** | **`200 = 90`, `429 = 5`** (exact sliding-window `90/min` limit) |
| **Upstream Disconnection / Timeout** | Mocked `TimeoutError` (`Jaipur`) & `ConnectionError` (`Bhopal`) | **PASS** | HTTP `200` JSON truthful `unavailable` (`cw=None`), zero `500` or fabricated weather |
| **Replay Weather Isolation** | `GET /api/weather/intelligence?city=Delhi&mode=replay` | **PASS** | `200`, `available=False`, `current_weather=None`, `tomorrow_weather=None` |
| **Concurrent Load Test** | `8` threads × `40` requests across 5 warm endpoints | **PASS** | **`200 = 40`, `500 = 0`**, `p50 = 0.7 ms`, `p95 = 340.4 ms`, `max = 395.1 ms`, peak RSS `1,055.4 MB` |
| **Database Integrity (Both DBs)** | `PRAGMA integrity_check`, `foreign_key_check`, exact natural-key dups | **PASS** | Repo `1.62 MB` & Collector `2.34 MB` WAL: `ok`, `[]`, **`0` exact dups** |
| **Secret Scan & Release ZIP Hygiene** | Regex scan across `AirSeva/` + `zipfile` manifest assertion | **PASS** | `0` secrets outside private `.env`; `0` `.env`/DB/plist/log/`.joblib` in ZIP |
| **Recall-Free Public UI / Docs** | `templates/`, `static/`, `README.md`, `DEMO_VIDEO_WALKTHROUGH.md` | **PASS** | **`0` numerical recall values** on public surfaces |
| **Browser E2E QA (`1280×800` + `390×844`)** | All `8` routes, `State → City` switch, Voice `POST`, mobile layout | **PASS** | `0` console errors; expected `AbortController` cancellations; `390px` mobile `0` overflow |
| **Clean-Unzip Startup (w/ 8 `.joblib`)** | Unzip `AirSeva_Final_Release.zip` to temp dir + fresh `AIRSEVA_DATABASE_PATH` | **PASS** | **`9/9` routes HTTP `200` OK** |
| **Clean-Unzip Startup (w/o `.joblib`)** | Unzip without Release model bundles | **FAIL (expected, documented)** | `FileNotFoundError` in `AirSevaPredictor.__init__()` — documented in `DEPLOYMENT_GUIDE.md` |
| **SHA-256 Baseline Checksums** | `production_baseline_checksums.json` via `tests/_baseline_check.py` | **PASS** | **`23/23` immutable exact** + `airseva.db` `91f6377d...` exact |
| **Live Collector Health** | `launchctl` + `AirSevaCollector` SQLite + `bg292` Zstd | **PASS** | `- 0`, `10` runs, `578` city-hrs, `3,422` station rows, `100.7 KB` Zstd |

---

## 2. Honestly `NOT TESTED` or `BLOCKED` Items

| Check | Status | Reason |
|---|---|---|
| Fresh PyPI `pip install -r requirements.txt` inside a brand-new Python `3.11` venv | **NOT TESTED** | Offline sandbox without PyPI access; `.venv` lacks `pip` executable (`python -m pip check` passed; `11/11` pins verified). Run in CI Docker build before deploying. |
| `pip-audit` / CVE dependency scan | **NOT TESTED** | `pip-audit` not installed offline; run in GitHub Actions CI before release. |
| Real microphone audio capture + live `HI`/`TE` OS voice synthesis | **NOT TESTED** | Automated headless browser lacks hardware mic and native OS Hindi/Telugu TTS packs; DOM controls, consent gate, and `POST /api/voice/query` verified. |
| Prospective live model verification (`is_backtest=0`) | **BLOCKED (time/data)** | **`0` complete `≥16h` live days** accumulated since `2026-12-29` collector restoration (`XKDR` API `35d` stale). |
| Expert clinical & native `HI`/`TE` linguistic sign-off | **BLOCKED (external)** | Requires qualified clinician/public-health reviewer and native speakers (`docs/CLINICAL_REVIEW_CHECKLIST.md`). |
| Tablet `768×1024` & Light-mode full visual capture | **NOT TESTED** | Verified `1280×800` desktop + `390×844` mobile in dark mode and `<meta name="color-scheme" content="dark light">` + toggle presence; run quick manual light-mode/tablet eyeball before demo video. |
