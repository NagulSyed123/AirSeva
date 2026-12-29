# AirSeva V3.12 — 3-Minute LinkedIn / Recruiter Demo Video Walkthrough

> **Editorial Guardrail:** Keep narration and screen overlays focused on **R², RMSE, MAE, 3-class Accuracy, Macro F1, Balanced Accuracy, Precision, ROC-AUC, uncertainty intervals, data provenance, and real-world engineering rigor**. Do **not** quote numerical recall values on screen or in voiceover — point viewers to `docs/COMPLETE_TECHNICAL_EVALUATION_REPORT.md` for full scientific transparency including missed-event limitations.

---

## Setup Checklist Before Recording (`1280×800` or `1920×1080`, Dark Mode)
- Start local server cleanly with `PORT=5050 AIRSEVA_AUTO_MORNING_SCHEDULER=false python app.py`.
- Pre-warm `/api/aqi/current?city=Delhi&mode=live` and `Amaravati` once so the live demo feels snappy (`~1–15 ms` warm responses).
- Open browser in a clean incognito window (`0` bookmarks bar, `0` console errors).

---

## Script & Shot List (`~2 min 55 sec`)

### `0:00 – 0:20` | Hook & Problem
- **Screen:** `http://127.0.0.1:5050/` — India interactive AQI bento dashboard showing `Andhra Pradesh → Amaravati`.
- **Voiceover:** *"Raw AQI numbers don't tell citizens whether it's safe to run outdoors tomorrow — or how confident the forecast actually is. I built AirSeva: an end-to-end, leakage-safe environmental intelligence platform for India that pairs operational ML forecasting with weather hazards, uncertainty intervals, and non-clinical health guidance."*

### `0:20 – 0:50` | Unified Location Hierarchy, Map & Dynamic Avatar
- **Screen:** Switch State → City (`Andhra Pradesh → Amaravati` → `Delhi`), pan/zoom the India map, point out the dynamic human risk avatar, `State → City` heading, and 5-tier color-coded recommendation (*"Prefer staying indoors"*, *"Why?"*, precautions).
- **Voiceover:** *"Every page shares one `State → City` selector with stale-request cancellation so switching cities never flashes old data. Separate avatars and plain-language recommendations distinguish observed current conditions from tomorrow's forecast, always labeling provenance — measured station snapshot, modeled fallback, or replay — and never hiding stale data."*

### `0:50 – 1:15` | Multi-Horizon Forecasting (`/forecast`)
- **Screen:** Navigate to `/forecast`, show the `23:00 IST` next-day forecast card with `80%`/`90%` split-conformal uncertainty interval, expandable metadata, and clearly separated `06:00` morning / `12:00` intraday same-day tabs.
- **Voiceover:** *"AirSeva strictly enforces causal cutoffs — zero hour-23 or delayed reanalysis leakage. Next-day `23:00 IST` forecasts (`V3.9_RT_Snapshot_Hybrid` live; `V3.8.1_2300_Clean` frozen benchmark champion) are never mixed with shorter `06:00` or `12:00` same-day horizons, and every prediction carries a calibrated split-conformal interval."*

### `1:15 – 1:45` | Health Intelligence 360° & Monthly Planner (`/health-intelligence`, `/planner`)
- **Screen:** Open `/health-intelligence`, multi-select `Asthma` + search `COPD`, show anatomical SVG body regions highlighting and the `pending clinical review` notice. Jump to `/planner`, show weather icons + AQI + daily recommendation + activity filter.
- **Voiceover:** *"Citizens can select multiple conditions or search an extensible 26-entry catalog without persisting private health data to any server. The advisory engine combines AQI, dominant pollutant, uncertainty, activity intensity, duration, and weather hazards — clearly labeled non-clinical guidance pending expert review."*

### `1:45 – 2:10` | City Comparison & AirSeva Voice (`/analytics`, Floating Mic)
- **Screen:** Open `/analytics`, compare `Delhi` vs `Mumbai` vs `Amaravati` + click CSV export. Tap AirSeva Voice floating mic (EN / HI / TE), type or speak *"Tomorrow's AQI in Amaravati"*.
- **Voiceover:** *"Compare cities side by side with one-click CSV export, or ask AirSeva Voice in English, Hindi, or Telugu. It's a zero-LLM push-to-talk assistant backed strictly by live AirSeva APIs, with a custom speech normalizer so `PM2.5`, `NO₂`, `O₃`, `CPCB`, and Indian city names sound natural while keeping scientific notation on screen."*

### `2:10 – 2:40` | Scientific Rigor, Model Insights & Security (`/evaluation`, `/reliability`)
- **Screen:** Open `/evaluation`, highlight **frozen historical benchmark metrics** (`V3.8.1`: `R² = 0.8425, RMSE = 25.44, Accuracy = 89.77%, Macro F1 = 83.20%, ROC-AUC = 0.9787`; `V3.9_RT` operational: `R² = 0.8050, RMSE = 28.30, Accuracy = 88.01%, Precision = 87.34%, ROC-AUC = 0.9719`) and click the link to `Complete Technical Evaluation Report`. Briefly flash `/reliability` showing active hourly collector telemetry.
- **Voiceover:** *"Scientific honesty matters most: historical benchmarks are separated from live prospective tracking, `R²` is never confused with classification accuracy, and unsuccessful experiments — including `19` archived runs like knowledge distillation and feature-dropout ablations — are documented openly. The full technical evaluation report publishes every class-wise metric, missed-event limitation, and confusion matrix. Under the hood: nonce-based strict CSP, zero external CDNs, fail-closed admin auth, `83/83` passing tests, and `24/24` verified model checksums."*

### `2:40 – 2:55` | Closing Frame
- **Screen:** Show GitHub README hero card + author banner.
- **Voiceover:** *"AirSeva V3.12 — built for scientific honesty, real-world reliability, and everyday usefulness. Source code, architecture diagrams, and full technical evaluation report are linked below."*
