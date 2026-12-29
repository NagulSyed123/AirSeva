# AirSeva — Cinematic Animation & Product Demo Storyboard

**Visual Identity:** Midnight navy (`#060B14`), slate cards (`#0C1726`), emerald (`#34D399`), teal (`#2DD4BF`), cyan (`#38BDF8`), atmospheric blue (`#60A5FA`), restrained amber (`#FBBF24`) for offline/shadow distinctions.  
**Data Integrity Rule:** Every plotted curve, hub coordinate, model role, metric, and UI capture comes directly from verified AirSeva repository artifacts (`animation_data.json`, `india_outline.json`, `docs/screenshots/*.png`, `docs/images/*.png`).

---

## Part 1 — GitHub Seamless Animated Banner (`15.0s`, `20:9` Aspect Ratio)

- **Outputs:**
  - `docs/assets/airseva_hero_animated.gif` — `800×360` @ `10 fps`, `150` frames, shared 64-color global palette, seamless loop (`~3.14 MB`).
  - `docs/assets/airseva_hero_static.png` — `1600×720` crisp static fallback matching Scene 5.
  - `docs/assets/airseva_cinematic_intro.mp4` — `1600×720` @ `30 fps`, `450` frames, H.264 High Profile (stored in media exports / release assets rather than heavy git blobs if desired).

| Scene | Time | Visual Composition & Camera Motion | On-Screen Headline | Scientific Guardrails |
|---|---|---|---|---|
| **1. The Environmental Challenge** | `0.0–3.0s` | Layered parallax twilight Indian metropolitan skyline silhouette, stratified atmospheric haze, periodic airborne PM2.5 flecks, and laminar teal-cyan wind ribbons dissolving smoothly into the real `india_outline.json` map. | **Air quality changes. Tomorrow matters.** | Zero fabricated readings; subtle atmospheric pacing (no flashing). |
| **2. Multi-Source Atmospheric Intelligence** | `3.0–6.0s` | All `27` real hubs pulse cleanly (`25` live emerald OGD hubs vs `2` muted slate archive-only `Ernakulam`/`Kochi`). Solid arcs + travelling pulses show operational feeds (`OGD CPCB`, `Open-Meteo CAMS Proxy`, `NWP + BLH`, `SILAM v6.1`, `NASA FIRMS VIIRS`); dashed amber/slate arcs mark offline/research archives (`xKDR`, `ERA5`, `ADS CAMS 00Z`). | **Multi-Source Atmospheric Intelligence** | Operational feeds visually separated from historical/research archives. |
| **3. Next-Day AQI Forecasting** | `6.0–9.0s` | Left vertical pipeline (`Data Validation → Causal Features ≤22:59 IST → Ensemble ML → Conformal Spread`). Right animated curve using **32 genuine paired Delhi rows (`2026-10-08 → 2026-11-08`)** — Observed CPCB vs frozen `V3.8.1_2300_Clean` prediction + `±23.14 AQI` 80% split-conformal band + `>300 AQI` threshold line. Bottom pills separate `V3.8.1` Champion vs `V3.9 RT` Live Operational. | **Next-Day AQI Forecasting** | Genuine paired series; `R²` never conflated with accuracy; zero recall percentages. |
| **4. Environmental Health Intelligence** | `9.0–12.0s` | Restrained editorial cardiopulmonary anatomy with calm rhythmic respiratory/cardiac glow, accurate lung & heart callouts (`Airways & Lungs: PM2.5·PM10·O3·NO2`, `Cardiovascular: Systemic PM2.5/CO strain`), paired with the 5-tier guidance framework (`Green / Yellow / Orange / Red / Gray`) and explicit disclaimer box. | **From Pollution Forecasts to Personalized Exposure Guidance** | Explicitly non-clinical; never diagnoses disease or guarantees safety. |
| **5. Brand Reveal & Seamless Loop** | `12.0–15.0s` | Harmonic synthesis of India monitoring map, wind streams, subtle lungs silhouette, and bottom-right Delhi `V3.8.1` mini sparkline. Left editorial lockup reveals `AirSeva`, full title, tagline, and 4 role chips. Final `0.55s` crossfades cleanly back into Scene 1 (`t = 0.0`). | **AirSeva — Predictive Air Quality & Environmental Health Intelligence** / *Predict the Air. Understand the Risk. Plan Your Day.* | Periodic wind/particles ensure zero jump cut on GitHub loop. |

---

## Part 2 — Extended Narrated Product Demo Video (`75.04s`, `1920×1080`, `30 fps`, H.264 + AAC)

- **Outputs (exported outside the lightweight git repository in `../AirSeva_Media_Exports/`):**
  - `airseva_product_demo.mp4` (`1920×1080`, `30 fps`, H.264 High Profile + AAC `48 kHz` stereo)
  - `airseva_narration.srt` (frame-accurate English subtitles with scientific notation)
  - `airseva_narration_mix.wav` (mastered `Aman en_IN` voiceover + original synthesized ambient pad ducked under speech)
  - `narration_timeline.json` (exact per-scene timestamps)

| # | Window | Section | Visual Asset | Spoken Narration (Display Text) |
|---|---|---|---|---|
| 01 | `0.70–4.47s` | The Environmental Challenge | Animated India vector map + hub pulses | *Air quality shifts fast across India. Today's AQI alone can't plan tomorrow.* |
| 02 | `4.82–9.16s` | Introducing AirSeva | 3-pillar product overview cards | *AirSeva forecasts next-day AQI and turns atmospheric risk into daily guidance.* |
| 03 | `9.46–15.04s` | Multi-Source Atmospheric Data | 6 active vs 5 offline/archived + 1 optional hook | *Live CPCB, CAMS, weather, FIRMS, and SILAM join offline XKDR and ERA5 archives.* |
| 04 | `15.34–21.43s` | Leakage-Safe Architecture | `airseva_system_overview.png` + `airseva_data_flow.png` | *Official CPCB NAQI rules, strict IST cutoffs, and zero synthetic data keep inference honest.* |
| 05 | `21.73–28.72s` | Model Evolution (`V1 to V3.12`) | Animated horizontal promotion-gate timeline | *From V1 to V3.8.1, V3.9 live, and V3.12 shadow, every model faced strict promotion gates.* |
| 06 | `29.02–34.91s` | Disciplined Scientific Selection | 6-card archived research mosaic (`16` suites + `2` `V3.8.2` branches) | *Sixteen research suites tested ensembles, neural models, GFS, and GEFS — keeping rejected runs out.* |
| 07 | `35.21–46.95s` | Verified Benchmark & Live Performance | Animated bar charts (`R²`, `Acc%`, `Macro F1%`, `HR Prec%`, `RMSE`, `MAE`) | *V3.8.1 benchmark: R² 0.8425, RMSE 25.44, 89.8% acc. Live V3.9 RT: R² 0.8050, 87.3% precision.* |
| 08 | `47.25–52.04s` | Live India Dashboard | Real `dashboard_desktop.png` in dark browser frame | *The Flask dashboard maps 27 Indian hubs with source badges and dynamic face risk avatars.* |
| 09 | `52.34–57.32s` | Forecast & Conformal Uncertainty | Real `forecast_desktop.png` + 6-band avatar strip | *PM2.5 forecasts include split-conformal intervals and clear five-tier outdoor advice.* |
| 10 | `57.62–62.44s` | Health Intelligence 360° | `airseva_health_intelligence.png` → real `health_intelligence_desktop.png` | *Health 360° adapts non-clinical guidance with multi-select profiles and an anatomy explorer.* |
| 11 | `62.74–68.69s` | Planner, Analytics & Voice | Real `planner_desktop.png` → `analytics_desktop.png` → `voice_assistant_desktop.png` | *Also inside: monthly planner, four-city analytics, and AirSeva Voice in English, Hindi, and Telugu.* |
| 12 | `69.04–75.04s` | Brand Reveal | Full hero visual + GitHub URL + author credit | *AirSeva — Predict the Air. Understand the Risk. Plan Your Day. Explore it on GitHub.* |

### Pronunciation Normalization Map (`generate_narration.py`)
| Display Text | Spoken Phonetic String |
|---|---|
| `AirSeva` | `Air Say-va` |
| `AQI` | `A Q I` |
| `CPCB` | `C P C B` |
| `CAMS` | `Cams` |
| `XKDR` | `X K D R` |
| `PM2.5` | `P M two point five` |
| `R²` | `R squared` |
| `SILAM` / `FIRMS` / `ERA5` | `Sye-lam` / `Firms` / `E R A five` |

### Original Background Music
Synthesized procedurally in `generate_narration.py` (NumPy/SciPy warm low-passed ambient chord progression `Dm9 – Bbmaj7 – Fmaj7 – Csus2`, stereo shimmer, `780 Hz` Butterworth low-pass, side-chain ducked `-20.5 dBFS` peak beneath narration). 100% original — zero third-party copyright restrictions.
