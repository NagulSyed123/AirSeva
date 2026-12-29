# Dataset Setup, Licensing & Private Research Archive

AirSeva code is released under the **MIT License** ([`../LICENSE`](../LICENSE)). Third-party datasets, atmospheric forecasts, and trained binary artifacts are **excluded from standard Git history** and governed by their original providers' terms ([`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)).

## 1. Required Runtime Environment Variables

Copy `.env.example` to `.env` (`chmod 600 .env`) and fill only the keys you own:

| Variable | Purpose | Required? |
|---|---|---|
| `DATA_GOV_IN_API_KEY` | Official real-time CPCB station snapshots (`data.gov.in` resource `3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69`) | Optional (recommended for live ground data) |
| `XKDR_API_KEY` | Optional xKDR historical archive API key | Optional |
| `OPENAQ_API_KEY` | Optional OpenAQ station check | Optional |
| `AIRSEVA_ADMIN_TOKEN` | Protects mutating `POST /api/scheduler/*` and `/api/monitoring/reconcile` | Recommended in production |
| `AIRSEVA_READONLY_GET` | Set `1` to prevent GET endpoints from writing to SQLite | Optional |
| `AIRSEVA_DISABLE_SCHEDULER` | Set `1` when running collectors separately | Optional |

Never commit `.env`, `.cdsapirc`, API keys, SQLite databases, or runtime logs.

## 2. External Data Sources & Attribution

| Source | Usage | Attribution / Terms |
|---|---|---|
| **xKDR India Air Quality Database** | Historical daily/hourly CPCB archive (`2015–2026`, `27` hubs) | Do not redistribute raw third-party archive dumps in public Git. Download directly via `scripts/` with attribution. |
| **data.gov.in / CPCB (OGD India)** | Live ground-monitoring snapshots | Register personally at `data.gov.in`; governed by NDSAP / Open Government Data License (India). |
| **Open-Meteo** | Live weather intelligence, NWP & CAMS proxy feeds | Non-commercial free tier / commercial key for high volume; attribute Open-Meteo. |
| **Copernicus ADS (CAMS)** | Offline atmospheric forecast archives (`cams-global-atmospheric-composition-forecasts`) | Requires personal ADS account (`~/.cdsapirc`) and acceptance of Copernicus license terms. |
| **FMI SILAM v6.1** | Chemical-transport forecast fusion | Finnish Meteorological Institute open data terms; attribute FMI SILAM. |
| **NASA FIRMS (VIIRS)** | Active fire observations (research/parity) | NASA EOSDIS open data acknowledgment. |

## 3. Frozen Model Artifacts (`.joblib` Bundles)

Trained model binaries (`~332 MB` across `15` runtime `.joblib` bundles) are **not** stored in Git history:

1. Host frozen bundles as versioned **GitHub Release** assets (or Cloudflare R2 / S3 / Hugging Face Hub).
2. Download into the original relative paths (`artifacts/v3_champion/`, `artifacts/v2_champion_backup/`, `reports/v38_opt/`, `reports/v39_opt/`, `reports/v35_opt/`, `reports/v312_cams_ads/residual_exp/`).
3. Verify SHA-256 checksums against `ARCHIVE_MANIFEST.json` (`retained_production_model_checksums`) before running production traffic.

## 4. Private Research Archive (Kept Outside Public Repo)

To preserve scientific reproducibility without bloating the production repository, completed research experiments, legacy caches, notebooks, figures, and checksum baselines are stored outside Git in:

```text
../AirSeva_Private_Research_Archive/
├── ARCHIVE_MANIFEST.json     # 268 files, 92.52 MB, SHA-256 verified + 15 prod model checksums
├── experiments/
│   ├── final_hr_opt/         # Stages A–G daily research panel (67.3 MB), figures, notebook, specialist bundle
│   └── hourly_hr_specialist/ # Hourly data recovery audit & 23-file production baseline checksums
├── data/                     # Backup copies of wx_cache/, silam_cache/, holdout/research processed files
├── reports/figures/          # Archived unreferenced v33 figures
├── scripts/                  # Full snapshot of training & evaluation scripts
├── notebooks/                # Evaluation notebook
└── *.md                      # Historical V3.1–V3.12 & Phase 8–11 reports
```

Restore any archived directory simply by copying it back to the same relative path recorded in `ARCHIVE_MANIFEST.json` and checking its SHA-256 hash.
