# AirSeva V3.12 — Production Deployment Guide

This guide covers clean-environment installation, container deployment, cloud hosting (Render / Railway / VM), separate live collector orchestration, security hardening, monitoring, and rollback.

---

## 1. Minimum Hosting Requirements

| Component | Minimum | Recommended | Notes |
|---|---|---|---|
| **Python** | `3.11` (matches `runtime.txt`; tested also on `3.9.6`) | `3.11` | Avoid mixing venvs across architectures |
| **RAM (Web Server)** | `2 GB` | `4 GB` | Peak RSS `~1.54 GB` with loaded CatBoost/sklearn bundles; **always set `WEB_CONCURRENCY=1`** |
| **CPU** | `2 vCPU` | `2–4 vCPU` | `--threads 4` handles concurrent I/O without duplicating model memory |
| **Disk (App + Models)** | `1 GB` | `5 GB` | Code/static `~7 MB`; model bundles downloaded via Release assets (`~250–330 MB`); live SQLite + Zstd `bg292` grows `~0.5–0.6 GB/year` |
| **Collector Worker** | Separate process / cron | `1 vCPU, 1 GB RAM` | Must run outside macOS TCC-protected folders (`~/Desktop`, `~/Documents`) |

---

## 2. Clean-Environment Local Setup

```bash
# 1. Extract BOTH release packages into the SAME parent directory
unzip AirSeva_Final_Release.zip
unzip AirSeva_Model_Artifacts.zip
cd AirSeva

# 2. Verify SHA-256 checksums of all 8 frozen runtime model binaries
python3 scripts/verify_models.py

# 3. Create Python 3.11 virtual environment & install pinned runtime dependencies
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 4. Configure environment variables (NEVER commit .env!)
cp .env.example .env
chmod 600 .env
# Generate admin token: openssl rand -hex 32
# Fill optional API keys you own: DATA_GOV_IN_API_KEY, XKDR_API_KEY, OPENAQ_API_KEY

# 5. Launch server (creates fresh SQLite DB automatically at AIRSEVA_DATABASE_PATH)
PORT=5050 AIRSEVA_AUTO_MORNING_SCHEDULER=false python app.py
# Open http://127.0.0.1:5050 and verify http://127.0.0.1:5050/health returns HTTP 200
```

> **Note on Model Artifacts (Required at Startup):** All `8` required frozen runtime `.joblib` bundles (`341.30 MB` uncompressed) are packaged separately in **`AirSeva_Model_Artifacts.zip`** at their exact original relative paths alongside **`MODEL_CHECKSUMS.json`**. Extract both ZIPs into the same parent folder so `AirSeva/artifacts/` and `AirSeva/reports/` receive every bundle, then run `python3 scripts/verify_models.py` (`8/8 EXACT MATCH`).

---

## 3. Production WSGI (Gunicorn) & Docker

```bash
# Direct Gunicorn (recommended for Render / Railway / Linux VM)
gunicorn --bind 0.0.0.0:${PORT:-5050} --workers 1 --threads 4 --timeout 90 app:app

# Docker Compose (includes healthcheck and persistent volume)
docker compose up --build -d
docker compose logs -f web
```

### Mandatory Production Environment Variables
- `AIRSEVA_ENV=production` — enables **fail-closed** admin authentication (`503` if `AIRSEVA_ADMIN_TOKEN` is missing!).
- `AIRSEVA_ADMIN_TOKEN=<64-hex-chars>` — required header `X-Admin-Token` for `POST /api/scheduler/*` and `POST /api/monitoring/reconcile`.
- `WEB_CONCURRENCY=1` — prevents duplicating loaded model bundles across worker forks.
- `AIRSEVA_AUTO_MORNING_SCHEDULER=false` — run the collector in a separate cron/worker container instead of inside the web process.
- `AIRSEVA_DATABASE_PATH=/path/to/airseva.db` — override SQLite location for persistent volumes or isolated testing.
- `AIRSEVA_CACHE_TTL=900`, `AIRSEVA_MAX_AGE_HOURS=36` — prevents serving stale data as fresh.

---

## 4. Security Hardening Checklist

- Terminate TLS (HTTPS) at reverse proxy / Render / Cloudflare — `app.py` automatically emits `Strict-Transport-Security: max-age=31536000; includeSubDomains` when `X-Forwarded-Proto: https`.
- Active security headers on every response:
  - Strict nonce-based `Content-Security-Policy` (`default-src 'self'`, `script-src 'self' 'nonce-…'`, `style-src 'self'`, `object-src 'none'`, `frame-ancestors 'none'`).
  - `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`.
  - `Permissions-Policy: camera=(), geolocation=(), microphone=(self)` (permits same-origin push-to-talk AirSeva Voice while blocking cross-origin iframes).
  - `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Resource-Policy: same-origin`.
- Keep `.env` chmod `0600`, rotate `DATA_GOV_IN_API_KEY` / `XKDR_API_KEY` / `AIRSEVA_ADMIN_TOKEN` if ever exposed, and keep `database/airseva.db` on an encrypted persistent volume (never committed to Git).

---

## 5. Separate Continuous Hourly Collector

Run the collector independently from the web server so hourly API polls never block user requests:

```bash
# Linux cron / systemd / Render Cron Job (hourly at :05 + 22:55 IST)
python scripts/run_hourly_collector.py --once --include-silam --log-prospective --log-e1-prospective --include-bg292-parquet
```

On **macOS**, relocate the collector runtime **outside** `~/Desktop` (e.g. `~/Library/Application Support/AirSevaCollector/`) to avoid TCC exit `78` errors (template: `scripts/com.airseva.collector.plist.example`). Point the web app at the active collector DB via `AIRSEVA_COLLECTOR_DB_PATH` (read-only `mode=ro`).

---

## 6. Verification & Rollback

- **Post-deploy smoke check:**
  1. `GET /health` → HTTP `200`, `db_ok: true`.
  2. `POST /api/monitoring/reconcile` (no token) → HTTP `503` (token unset) or `403` (wrong token).
  3. `GET /reports/download/.env` → HTTP `404`.
  4. Verify `/` (`Dashboard`), `/forecast`, `/planner`, `/analytics`, `/health-intelligence`, `/evaluation`, `/reliability`, `/about` return HTTP `200` with zero console errors.
- **Rollback:** Pin previous Docker image tag / Git commit, keep `database/airseva.db` backups immutable (never overwrite append-only prospective logs), and re-verify model bundle SHA-256 checksums before restarting Gunicorn.
