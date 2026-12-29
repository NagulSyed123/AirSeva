# AirSeva V3.12 — System Architecture & Engineering Reference

## 1. Repository & Directory Structure

```text
AirSeva/
├── app.py                     # Flask app (5 views, REST APIs, /health, CSP, admin POST guards, mtime/TTL caches)
├── config.py                  # Paths, 27-city CPCB registry & Indian NAQI breakpoints
├── requirements.txt           # Pinned Python packages (Python 3.11 target in Dockerfile / runtime.txt)
├── runtime.txt                # python-3.11.11
├── Procfile                   # Gunicorn WSGI entrypoint (WEB_CONCURRENCY=1 default for 2 GB RAM hosts)
├── Dockerfile                 # Non-root python:3.11-slim container with /health HEALTHCHECK
├── docker-compose.yml         # Separated web + collector services with persistent volumes
├── render.yaml                # Render Blueprint (>=2 GB Standard plan + persistent SQLite disk)
├── .dockerignore              # Excludes .env*, .cdsapirc, DBs, logs, caches, ZIPs
├── .gitignore                 # Excludes secrets, DBs, caches, .playwright-mcp/, ZIPs
├── .env.example               # Placeholder-only environment template
├── LICENSE                    # MIT License (code only; see THIRD_PARTY_NOTICES.md)
├── THIRD_PARTY_NOTICES.md     # Dataset licensing, attribution & redistribution boundaries
├── .github/workflows/ci.yml   # GitHub Actions syntax, CSP, secret-hygiene & test workflow
├── docs/
│   ├── DEPLOYMENT.md          # Hosting comparison, RAM/disk sizing, Git LFS & deploy steps
│   └── screenshots/           # Host-verified desktop & mobile screenshots (Phases 4–7)
├── templates/                 # base.html, dashboard.html, planner.html, analytics.html, evaluation.html, about.html, error.html
├── static/
│   ├── css/                   # style.css, dashboard_map.css, intro.css, planner.css, analytics.css, evaluation.css
│   ├── js/                    # common.js, map_dashboard.js, intro3d.js, planner.js, analytics.js, evaluation.js
│   │                          # (legacy dashboard.js retained unused on disk for reference)
│   └── data/india_outline.json # Offline 3.5 KB India SVG map outline
├── src/                       # Modular ingestion, NAQI, feature engineering, inference, XAI, advisory & monitoring
├── scripts/                   # download_xkdr.py, run_hourly_collector.py, setup_collector_launchd.sh, training scripts
├── notebooks/                 # AirSeva_Model_Evaluation.ipynb
├── tests/                     # 28 automated pytest checks (leakage, NAQI, APIs, security, caching, Phase 6 regressions)
├── artifacts/                 # champion_registry.json + frozen v3_champion / backups (354 MB locally; outside Git)
├── reports/                   # figures/, v312_prospective/, v38_opt..v312_cams_ads/ saved metrics & bundles (892 MB locally)
├── data/                      # processed/, xkdr_cache/, wx_cache/, firms_cache/, silam_cache/, ops_cache/, raw/ (1.9 GB locally)
└── database/airseva.db        # SQLite WAL ledger (excluded from public ZIP & Git; auto-created fresh on boot)
```

---

## 2. Production Model Configuration (Frozen — V3.12)

| Role | Model | Horizon / Window | Features | Status |
|---|---|---|---|---|
| **Historical Next-Day Replay Champion** | `V3.8.1_2300_Clean` | `23:00 IST → Day +1` | `252` clean (0 hour-23, 0 `<5d` ERA5) | Active (`champion_replaced = false`) |
| **Shadow Challenger** | `V3.12_Residual_Challenger` (`Blend50_ResCAMS_Exc25`) | `23:00 IST → Day +1` | `252 + 126` ADS CAMS ΔAQI | Frozen shadow only |
| **Live Operational Model** | `V3.9 RT Snapshot Hybrid` | Eligible live snapshots | RT-CPCB + Open-Meteo CAMS + NWP + FIRMS | Active live routing (fallback: `V3.8.1 Ops Clean 99f`) |
| **Morning Service** | `V3.9_0600_Clean` | `06:00 IST → Same Day` | `377` zero-ERA5 | Active (shorter horizon) |
| **Intraday Service** | `V3.9_1200_Clean` | `12:00 IST → Same Day` | `465` zero-ERA5 | Active (shorter horizon) |

---

## 3. Application Routes & REST APIs

### Views (6 Pages)
- `/` — Cinematic 3D Intro (`intro3d.js`, `inert` + Tab focus trap, optional/replayable) + Interactive India AQI Map, Next-Day Forecast, Watchlist/Alerts & Personalized Risk Advisory
- `/planner` — Interactive Monthly AQI Calendar, Intelligent Activity Planner, Lower-Risk Windows, Pollutant Status, Revisions & `.ics` Export
- `/analytics` — Consolidated Multi-City Comparison (1–4 cities, consistent issuance window, RFC 4180 CSV export)
- `/evaluation` — 5-Tab ML Research & Model Insights Dashboard (with accuracy vs. exact AQI & severe-regime conformal caveats)
- `/reliability` — Data & Reliability Centre (source licenses, 3-window feature contracts, collector health, limitations)
- `/about` — Methodology & System Documentation
- Removed routes preserved at `404`: `/simulator`, `/compare`, `/network`

### Key Endpoints
- **Health & Assets:** `GET /health`, `GET /figures/<name>`, `GET /reports/download/<allowlisted_name>`
- **Locations & Map:** `GET /api/states`, `/api/cities`, `/api/locations`, `/api/map/snapshot?mode=live|replay`
- **Unified Forecasts & Activity:** `GET /api/forecast/unified`, `/api/forecast/tomorrow` (`?record=0` / `AIRSEVA_READONLY_GET=1`), `/api/forecast/morning` & `/api/forecast/intraday` (honest parity audit — never mislabeled), `/api/forecast/weekly`, `POST /api/advisory`, `GET/POST /api/activity/plan`, `GET /api/calendar/export.ics`, `GET /api/alerts/check`, `GET /api/i18n/pack`
- **Calendar, Revisions & Comparison:** `GET /api/calendar`, `/api/calendar/day`, `/api/forecasts/revisions`, `/api/analytics/compare`
- **Evaluation, Reliability & Monitoring:** `GET /api/models/evaluation`, `/api/models/explanation`, `/api/data/reliability`, `/api/operational/status`, `/api/data/status`, `/api/collector/status`, `/api/prospective/comparison`, `/api/monitoring/verification`
- **Protected Admin POSTs** (CSRF Origin check + fail-closed `AIRSEVA_ADMIN_TOKEN` in production + rate limiting): `POST /api/forecasts/record`, `POST /api/scheduler/morning/run`, `POST /api/scheduler/intraday/run`, `POST /api/monitoring/reconcile`

---

## 4. Security, Caching & Persistence Design
- **Strict CSP:** `default-src 'self'; script-src 'self' 'nonce-...'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; frame-ancestors 'none'`.
- **Unified Service & Locking:** `src/forecast_service.py` serves as the single canonical forecast layer across views; `src/security.py` provides fail-closed prod admin auth, Origin CSRF validation, and thread-safe sliding-window rate limiting (`90/min` API, `12/min` admin). All 4 module caches in `app.py` use `threading.Lock()`.
- **Caching:** `Cache-Control: public, max-age=3600` on `/static/*` and `/figures/*`; `no-store` on `/api/*`. Server-side mtime-keyed caches cover frozen static evaluation artifacts only (`v312_prospective_live`, `collector_status`, and `v3_verification_monitoring` are always queried fresh). `/api/analytics/compare` caches historical `replay` responses for `120s` (live mode uncached).
- **Persistence:** SQLite runs in `WAL` mode (`database/airseva.db`) with composite indexes on `(city, obs_date_ist, obs_hour_ist)`, `(city, target_date_ist)`, and `(city, forecast_date)`. In production (`docker-compose.yml`), the hourly collector runs in a **separate container** sharing the persistent volume so Gunicorn web workers remain lightweight and responsive.
