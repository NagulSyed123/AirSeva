# Third-Party Data Sources, Attribution & Redistribution Notices

AirSeva's source code is licensed under the MIT License (`LICENSE`). **Raw third-party datasets, satellite products, and downloaded model inputs are NOT redistributed inside the lightweight GitHub repository** — users must review each provider's license and download data using their own credentials where required.

| Data Source | Provider | Usage in AirSeva | Redistribution / License Guidance |
|---|---|---|---|
| **XKDR India Air Quality Database** (`2015–2026` hourly CPCB + US Embassy) | xKDR Forum (`airquality.xkdr.org`) | Primary historical ground-truth archive (`152.47M` hourly rows, `143` monthly shards, `197` stations) | Do **not** mirror raw shards publicly without checking xKDR's API/data terms. Fetch via personal `XKDR_API_KEY` (`scripts/download_xkdr.py`). |
| **CPCB Real-Time AQI Snapshot** (Resource `3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69`) | Central Pollution Control Board / Open Government Data Platform India (`data.gov.in`) | Live operational ground observations & prospective collector | Governed by India's Government Open Data License (GODL) — cite CPCB / `data.gov.in`; fetch using personal `DATA_GOV_IN_API_KEY`. |
| **Copernicus ADS CAMS Global Atmospheric Composition Forecasts** (`00Z t+1`) | ECMWF / Copernicus Atmosphere Monitoring Service (CAMS) | Offline `V3.12` Residual ΔAQI challenger research (`2022–2026`) | Requires personal Copernicus ADS license acceptance (`~/.cdsapirc`) and attribution: *"Generated using Copernicus Atmosphere Monitoring Service information [2026]. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data."* |
| **Open-Meteo Weather, ERA5 Reanalysis & CAMS Air Quality Proxy** | Open-Meteo (`open-meteo.com`) | Historical meteorology/BLH, NWP forecasts & live CAMS proxy | Review Open-Meteo non-commercial / CC BY 4.0 terms for commercial production hosting. |
| **FMI SILAM v6.1 Global CTM** | Finnish Meteorological Institute (`silam.fmi.fi`) | Optional supplemental chemical-transport forecast archive | Cite FMI SILAM v6.1; check FMI open-data attribution terms. |
| **NASA FIRMS VIIRS Active Fire Detections** | NASA EOSDIS / FIRMS (`firms.modaps.eosdis.nasa.gov`) | Historical (`2015–2025`) & NRT upwind smoke advection / FRP features | Acknowledge NASA FIRMS / LANCE. |
| **CPCB National AQI (NAQI) & WHO Air Quality Guidelines** | CPCB India / WHO | Sub-index breakpoints & non-clinical outdoor exposure advisory thresholds | Reference standards only; AirSeva is **not** a clinical diagnostic tool. |

## Open-Source Software Libraries

Key core runtime Python dependencies are pinned in `requirements.txt` (Flask, Gunicorn, scikit-learn, CatBoost, SHAP, DuckDB, PyArrow, pandas, NumPy, SciPy, joblib), while development and research extras (pytest, Optuna, Matplotlib, Seaborn, nbformat) are separated in `requirements-dev.txt` and `requirements-research.txt`; all remain under their respective upstream open-source licenses. The web frontend uses **zero external CDN scripts, fonts, or third-party trackers**.
