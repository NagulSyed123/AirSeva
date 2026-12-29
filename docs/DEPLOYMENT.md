# AirSeva V3.12 — Deployment, Hosting & GitHub Publication Guide

> **Important:** **GitHub Pages cannot host AirSeva's Flask backend**, Python ML inference bundles, or SQLite collector. Use GitHub for source code & documentation only, and deploy the Dockerized Flask + collector stack to a container host or VPS with adequate RAM.

---

## 1. Measured Resource Footprint (Basis for Hosting Selection)

| Resource | Measured Value | Implication |
|---|---:|---|
| Process RSS after import | `~900 MB` | Too large for `512 MB` free tiers (OOM risk) |
| Process RSS after requests | **`~1,538 MB`** | Use **`WEB_CONCURRENCY=1`** (`--threads 4`) on `2 GB` RAM hosts |
| Active model artifacts (`artifacts/` + `reports/v38..v312` bundles) | `~650 MB` | Keep outside regular Git; mount or attach via release/object storage |
| Full local `data/` (processed + raw + caches) | `1.9 GB` | Not needed on GitHub; replay archive optional in cloud |
| Live SQLite DB (`database/airseva.db`) | `~1.3 MB` growing slowly | Mount a **persistent disk/volume** (`5 GB` suffices for years of snapshots) |
| Frontend static assets | `~356 KB` total | Tiny, zero external CDNs, fast cold page loads |

---

## 2. Hosting Options Comparison

| Option | RAM / Storage | Collector Support | Est. Cost | Verdict |
|---|---|---|---|---|
| **GitHub Pages** | Static only | None | Free | **Not supported** (no Python/Flask runtime) |
| **Render Free (`512 MB`)** | `512 MB`, ephemeral disk | No | Free | **Will OOM** & lose SQLite on restart |
| **Render Standard (`render.yaml`)** | `2 GB` RAM + `5 GB` persistent disk | Separate Cron Job service | Paid tier | Good managed option (`render.yaml` included) |
| **Railway (Docker + Volume)** | Flexible up to `8 GB` RAM + persistent volume | Separate Worker service (`--loop`) | Usage-based | Strong managed option for web + collector |
| **Fly.io (`shared-cpu-2x`, `2 GB`)** | `2 GB` RAM + Fly Volume | Separate machine or cron | Low paid tier | Good developer experience & predictable pricing |
| **VPS (Hetzner / DigitalOcean, `2 vCPU / 4 GB`)** | `4 GB` RAM, `40–80 GB` SSD | Native `docker-compose.yml` (`web` + `collector`) | ~$5–12/mo | **Best value & reliability** for full AirSeva (`web` + hourly collector) |

---

## 3. Large Files & Artifact Strategy for GitHub

Do **not** push multi-GB `data/` or `.joblib` binaries into standard Git history:
1. Keep the GitHub repository lightweight (`~12 MB`, prepared in `AirSeva_GitHub_Ready/`).
2. Store frozen `.joblib` model bundles (`v38_2300_bundle.joblib`, `v312_res_challenger_bundle.joblib`, `v39_*_bundle.joblib`) in **GitHub Releases**, **Cloudflare R2 / S3**, or **Hugging Face Hub**, and download them during container build/boot.
3. Alternatively, use **Git LFS** only for the minimal runtime bundles (check provider storage/bandwidth quotas first).
4. Provide reproducible download instructions (`scripts/download_xkdr.py`) for historical datasets rather than redistributing raw third-party archives.

---

## 4. Publishing the Lightweight GitHub Repository (Run Only After Approval)

```bash
cd /path/to/AirSeva
git init -b main
# Verify no secrets or DBs are staged BEFORE committing:
ls -la .env database/*.db 2>/dev/null || echo "Clean: no .env or DB present"
git add .
git status --short | head -n 40
git commit -m "AirSeva V3.12: initial public release (code, docs, screenshots, CI)"
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main
```

---

## 5. Production Deployment Steps (Docker Compose on a 4 GB VPS)

```bash
# 1. Clone repo & fetch/copy your frozen runtime bundles (artifacts/, reports/, optional data/processed/)
cp .env.example .env
chmod 600 .env
# Edit .env: set AIRSEVA_ADMIN_TOKEN (openssl rand -hex 32) and optional API keys

# 2. Launch separated web + hourly collector services
docker compose up -d --build

# 3. Verify liveness & collector logs
curl -fsS http://127.0.0.1:5050/health
docker compose logs -f collector --tail=50
```

Place Caddy, Nginx, or Cloudflare Tunnel in front of `127.0.0.1:5050` for **TLS/HTTPS**, request rate limiting (especially on `/api/advisory` and `/api/forecast/*`), and HSTS. Never run `app.py` with `debug=True` in production.

---

## 6. macOS Local Collector Note

macOS TCC prevents background `launchd` agents from reading `~/Desktop/anty/.venv/pyvenv.cfg` (`PermissionError: [Errno 1] Operation not permitted`). Do **not** weaken SIP or grant unnecessary OS permissions. Either:
- Run the collector in a terminal: `python scripts/run_hourly_collector.py --loop --interval-sec 3600 --include-silam --log-prospective`, or
- Relocate the project outside `~/Desktop` (e.g., `~/Projects/AirSeva`), rebuild `.venv`, and run `bash scripts/setup_collector_launchd.sh`.
