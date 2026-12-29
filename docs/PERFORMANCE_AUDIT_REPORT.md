# AirSeva V3.12 — Performance Profiling & Responsiveness Audit

**Date:** 2026-12-29 IST  
**Method:** Cold vs. warm single-request timings measured via Flask `test_client()` against an isolated copy of `database/airseva.db` (Python `3.9.6`, Apple M5, `WEB_CONCURRENCY=1`, `AIRSEVA_AUTO_MORNING_SCHEDULER=false`).

---

## 1. Cold Startup & Endpoint Latency Table

- **Cold import + model bundle initialization:** **`12,031 ms` (`12.0 s`)** — models are loaded once at module startup and reused safely across requests (zero per-request reloading).

| Route / Endpoint | HTTP | Cold (`ms`) | Warm (`ms`) | Payload (`B`) | Assessment |
|---|---:|---:|---:|---:|---|
| `/health` | `200` | `4.0` | `1.3` | `180` | Excellent |
| `/` (Dashboard) | `200` | `21.4` | `2.3` | `126,637` | Excellent |
| `/forecast` | `200` | `8.0` | `1.6` | `102,650` | Excellent |
| `/planner` | `200` | `9.4` | `1.7` | `111,029` | Excellent |
| `/analytics` | `200` | `5.0` | `1.5` | `96,811` | Excellent |
| `/health-intelligence` | `200` | `12.4` | `2.2` | `153,132` | Excellent |
| `/evaluation` | `200` | `187.2` | `8.5` | `92,274` | Good (JSON/CSV memoized on warm) |
| `/about` | `200` | `2.1` | `0.5` | `15,509` | Excellent |
| `/reliability` | `200` | `22.4` | `7.6` | `19,154` | Excellent |
| `/api/states` | `200` | `0.4` | `0.3` | `1,203` | Excellent |
| `/api/cities?state=Andhra+Pradesh` | `200` | `0.3` | `0.3` | `3,270` | Excellent |
| `/api/map/snapshot?mode=live` | `200` | `6.3` | `4.2` | `38,831` | Excellent |
| `/api/aqi/current?city=Delhi&mode=live` | `200` | **`24,385.5`** | **`1.1`** | `31,046` | Cold bounded by external OGD/Open-Meteo upstream; warm `22,168×` faster via TTL cache |
| `/api/forecast/tomorrow?city=Delhi&mode=live` | `200` | `744.2` | `11.0` | `65,790` | Good (parallel upstream + cached) |
| `/api/weather/intelligence?city=Delhi` | `200` | `0.6` | `0.4` | `5,904` | Excellent (reuses shared weather fetch) |
| `/api/analytics/compare?cities=Delhi,Mumbai&mode=live` | `200` | **`10,069.2`** | **`14.2`** | `7,634` | Cold bounded by external API for uncached Mumbai; warm `709×` faster |
| `/api/health/conditions/search?q=asthma` | `200` | `8.8` | `9.0` | `338` | Excellent |
| `/api/operational/status` | `200` | `218.8` | `188.6` | `24,927` | Acceptable (reads status JSON + SQLite snapshot) |
| `/api/collector/status` | `200` | `0.6` | `0.4` | `2,198` | Excellent |
| `/reports/download/COMPLETE_TECHNICAL_EVALUATION_REPORT.md?inline=1` | `200` | `1.0` | `0.5` | `20,784` | Excellent |

---

## 2. Frontend Concurrency & Race-Condition Protection

Verified across `static/js/*.js` (`16/16` pass `node --check`):
- **`AbortController` cancellation implemented on every async page module** so switching cities immediately aborts stale in-flight fetches and prevents previous-city data from flashing under the newly selected city:
  - `map_dashboard.js` (`winAbort`, `dashAbort`), `bento_weather.js` (`wxAbort`), `forecast_page.js` (`wxAbort`, `advAbort`, `fcAbort`), `planner.js` (`canonAdvAbort`, `plState.abort`), `analytics.js` (`state.abort`), `health_360.js` (`assessAbort`), `risk_avatar.js` (`activeCtrl`), `voice_assistant.js` (`activeAbort`).
- **Cache-busting & caching:** Static assets (`/static/`, `/figures/`) serve `Cache-Control: public, max-age=3600` with file-mtime `?v=` query busting; `/api/` serves `Cache-Control: no-store`.
- **Zero external CDNs:** Eliminates third-party DNS/TLS/font-render blocking (zero CLS from webfont swaps).
- **Memory & Concurrency (2026-12-29 live stress test):** Cold model load peak RSS **`896.8 MB`**; peak RSS after full stress suite **`1,055.4 MB`** (bounded thread-safe caches: `_ENV_CTX_CACHE ≤ 96`, `_ANALYTICS_REPLAY_CACHE ≤ 48`, `RATE_LIMITER ≤ 2048`). `8`-thread × `40`-request concurrent warm load: **`40/40` HTTP `200`, `0` `500`**, `p50 = 0.7 ms`, `p95 = 340.4 ms`, `max = 395.1 ms`.
- **Recommended future optimization (non-blocking):** Optional startup pre-warm thread for top hub cities (`Delhi`, `Mumbai`, `Amaravati`) and memoizing `/api/operational/status` (`188.6 ms` → `<5 ms`) for `30 s` to reduce cold-click latency on cloud hosting.
