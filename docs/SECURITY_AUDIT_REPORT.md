# AirSeva V3.12 — Security, Privacy & Licensing Audit Report

**Audit Date:** 2026-12-29 IST  
**Scope:** Entire `AirSeva/` release tree (`579` files), `scripts/`, `templates/`, `static/js/`, `requirements.txt`, `.env.example`, `.gitignore`, and `AirSeva_Final_Release.zip`.  
**Git History Note:** Neither `AirSeva/` nor parent `anty/` is currently initialized as a Git repository (no `.git/` history to scan; initialize fresh after unzipping `AirSeva_Final_Release.zip`).

---

## 1. Executive Summary & Overall Posture

| Check | Status | Details |
|---|---|---|
| Secret scan (source, JS, templates, configs, notebooks) | **PASS** | **`0` secret hits** outside local private `.env` (redacted keys only: `PORT`, `OPENAQ_API_KEY`, `XKDR_API_KEY`, `AIRSEVA_CACHE_TTL`, `AIRSEVA_MAX_AGE_HOURS`, `DATA_GOV_IN_API_KEY`). Zero secret values printed. |
| Release ZIP secret/DB exclusion | **PASS** | Verified programmatically: **`0`** `.env`, `*.db*`, `*.pem`, `*.key`, `*.log`, `*.joblib`, or local `com.airseva.collector.plist` inside `AirSeva_Final_Release.zip`. |
| `.env.example` & `.gitignore` | **PASS** | `.env.example` holds blank placeholders only. `.gitignore` blocks `.env*`, `.cdsapirc`, `*.pem`, `*.key`, `database/*.db*`, `*.log`, `com.airseva.collector.plist`, `*.joblib`, `data/raw/`, `data/processed/*.parquet`, caches, and archives. |
| Absolute local paths (`/Users/...`) | **PASS** | **`0`** hits in `app.py`, `config.py`, `src/`, `templates/`, `static/`, `README.md`, `ARCHITECTURE.md`, `Dockerfile`, `docker-compose.yml`, `render.yaml`. Only ignored private `scripts/com.airseva.collector.plist` had local paths (excluded from release ZIP; safe `.plist.example` shipped). |
| XSS / DOM injection | **PASS** | **`0`** `innerHTML`, `outerHTML`, `insertAdjacentHTML`, `document.write`, `eval(`, or `new Function` in active `static/js/` code. All dynamic rendering uses safe DOM creation + `textContent`. |
| CSP & HTTP security headers | **PASS (fixed!)** | Nonce-based strict CSP (`default-src 'self'; script-src 'self' 'nonce-…'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'`), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, `Cross-Origin-Resource-Policy: same-origin`, **`Cross-Origin-Opener-Policy: same-origin` (added)**, conditional **`Strict-Transport-Security` (added for HTTPS)**, and **`Permissions-Policy: camera=(), geolocation=(), microphone=(self)` (fixed from `microphone=()`, which blocked same-origin AirSeva Voice push-to-talk!)**. |
| Path traversal & allowlisted downloads | **PASS** | `download_report()` enforces strict `ALLOWED_REPORTS` allowlist + `abspath` prefix guard. Tested: `/reports/download/../../.env` → `404`, `/reports/download/.env` → `404`, `/api/aqi/current?city=../../etc/passwd` → `404`. |
| SQL injection | **PASS** | Parameterized queries on all user inputs. Two internal f-strings reviewed: `src/v311_continuous_collector.py:494` (`SELECT * FROM {tbl}` over hardcoded 3-table tuple) and `src/xkdr_ingestion.py:278` (internal `tmp_out` parquet path in offline ingestion script). |
| Debug mode & rate limiting | **PASS** | `app.run(..., debug=False)` bound to `127.0.0.1`; sliding-window rate limiter verified live (`95` hits to `/api/states` with `AIRSEVA_ENFORCE_RATELIMIT_IN_TEST=1` → **`200 = 90`, `429 = 5`**); `0` bare `except:`, `0` exception traceback leaks, `0` hardcoded emails/PII. |
| Admin endpoint authentication | **PASS** | Verified with `AIRSEVA_ENV=production`: `POST /api/monitoring/reconcile` fails closed **`503`** when `AIRSEVA_ADMIN_TOKEN` is unset, and rejects wrong `X-Admin-Token` with **`403`** via constant-time `hmac.compare_digest`. *(Note: on loopback non-production `TESTING` mode with blank token, local dev access returns `200`; always set `AIRSEVA_ENV=production` + strong `AIRSEVA_ADMIN_TOKEN` in hosting.)* |
| Health-data privacy | **PASS** | `/api/health/conditions/search` and `/api/health/assess` are stateless with zero server-side persistence or query logging; browser `localStorage` persistence in `health_360.js` is opt-in, consent-gated, and deletable. |
| Voice Assistant privacy & API keys | **PASS** | Push-to-talk only with explicit external-speech-service consent checkbox; zero audio/transcript persistence; zero LLM or frontend API keys exposed. |
| External CDNs / trackers | **PASS** | **`0`** external CDN scripts, webfonts, or analytics trackers in `templates/`. |

---

## 2. Findings Fixed & Residual Recommendations

1. **FIXED — `Permissions-Policy` blocked Voice Assistant microphone (`app.py`):** Changed `microphone=()` → `microphone=(self)` so same-origin push-to-talk works in Chromium while blocking cross-origin iframes. Added `Cross-Origin-Opener-Policy: same-origin` and conditional HTTPS `Strict-Transport-Security`.
2. **FIXED — `THIRD_PARTY_NOTICES.md` dependency wording:** Clarified core runtime pins (`requirements.txt`) vs dev/research pins (`requirements-dev.txt`, `requirements-research.txt`).
3. **Key Rotation Reminder (Preventive):** Local `.env` (`chmod 0600`) holds `DATA_GOV_IN_API_KEY`, `XKDR_API_KEY`, and `OPENAQ_API_KEY`. None were leaked in code or release artifacts; rotate keys if `.env` was ever shared outside this machine, and set a fresh 32-byte `AIRSEVA_ADMIN_TOKEN` before cloud deployment.
4. **Dependency Vulnerability Audit Limitation:** `pip-audit` / `safety` was not installed in the offline sandbox environment; all runtime pins in `requirements.txt` are recent (`flask==3.1.3`, `gunicorn==23.0.0`, `scikit-learn==1.6.1`, `catboost==1.2.10`, `pandas==2.3.3`, `numpy==2.0.2`, `scipy==1.13.1`, `pyarrow==21.0.0`, `duckdb==1.4.5`). Run `pip-audit -r requirements.txt` in CI before public deployment.
5. **Licensing & Redistribution:** MIT License governs AirSeva code only (`LICENSE`). Raw third-party datasets (`xKDR`, `data.gov.in` OGD, `Copernicus ADS CAMS`, `Open-Meteo`, `FMI SILAM`, `NASA FIRMS`) are **excluded** from `AirSeva_Final_Release.zip` per `THIRD_PARTY_NOTICES.md` and `docs/DATA_SETUP_AND_LICENSING.md`.
