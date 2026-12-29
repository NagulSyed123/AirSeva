# AirSeva V3.12 — Known Limitations, Risks & Future Scope

All limitations below are disclosed honestly without exaggeration or synthetic workarounds.

---

## 1. Scientific & Forecasting Limitations
- **Missed High-Risk Pollution Events (`>300 AQI`):** Next-day `23:00 IST` models can miss sudden high-risk spikes caused by unforecast overnight wind collapses, localized construction/biomass plumes, and sparse monitoring outside dense networks like Delhi. Exact missed-event counts and recall figures live in [`COMPLETE_TECHNICAL_EVALUATION_REPORT.md`](COMPLETE_TECHNICAL_EVALUATION_REPORT.md).
- **Repeatedly Inspected Dev Benchmark:** `Dev 2025–2026` (`N=15,429` frozen / `N=15,715` recovered) informed multiple research phases and is **not** an untouched prospective test set.
- **Historical vs. Live Feature Parity (`V3.8.1` `252f` vs `V3.9_RT` `143f`):** `222` teacher-only features (hourly CAAQM kinetics, ground meteorology, ERA5 BLH, historical peer lags) are unavailable in real time today. Closed `V3.8.2` KD and `S0_DropRobust` experiments proved this gap is an **observability gap**, not a label-supervision gap.
- **Constant-Width Conformal Intervals:** `V3.8.1` split-conformal intervals (`±23.14` / `±37.36`) over-cover calm days (`>97%`) and under-cover volatile poor/severe days (`59.0%–61.7%` vs `90%` nominal).
- **Targets Not Reached at `23:00 IST`:** Next-day `R²` (`0.8425` frozen / `0.8411` recovered) and 3-class Accuracy (`89.77%` / `89.81%`) / Macro F1 (`83.20%` / `83.22%`) remain below aspirational `0.90` / `92%` / `85%` targets; only shorter `06:00` and `12:00` same-day horizons exceed `0.90 R²`.
- **Distant Calendar Dates:** Monthly Activity Planner intentionally never fabricates precise daily AQI forecasts beyond genuine forecast horizons.

## 2. Live Data & Atmospheric Source Limitations
- **Zero Verified Live Prospective Days (`INCONCLUSIVE_CONTINUE_COLLECTION`):** Collector `com.airseva.collector` was restored `2026-12-29` (`25` pending shadow rows, `0` reconciled `≥16h` target days so far).
- **`XKDR` API Staleness:** Currently `35` days behind (`exported_at: 2026-11-24`).
- **`data.gov.in` OGD `avg_value` Semantics:** Sub-index vs concentration inversion remains **provisional** pending cross-check against fresh `XKDR` data; `0` ground meteorology fields; `~79.6 min` median publication lag.
- **Non-Equivalent Proxy Weather:** Open-Meteo wind speed diverges sharply from CAAQM (`bias +4.21 km/h, r = +0.060`); CAMS AQI carries `+71.00 AQI` bias. Never relabeled as ground truth.
- **Missing `2026` Fire Features:** `fire_upwind_frp` dropped to `0.0%` coverage in `2026` inside `optc_full_27c.parquet`.

## 3. Clinical, Accessibility & Localization Limitations
- **Pending Clinical Review:** All **`26` Health KB entries** remain `draft_pending_expert_review` (non-clinical educational guidance only — never diagnostic).
- **Voice & Localization:** Real microphone hardware capture and native OS `HI`/`TE` TTS voices depend on the user's browser/OS; `HI`/`TE` strings await native-speaker review.
- **Accessibility / Theme Notes:** Dark mode tested end-to-end on desktop `1280×800` and mobile `390×844`; light-mode and tablet `768×1024` manual visual pass recommended before promotional recording.

## 4. Packaging, Infrastructure & Security Limitations
- **Model Binaries Distributed Separately:** `AirSeva_Final_Release.zip` (`5.46 MB`) excludes `8` required `.joblib` files (`341.30 MB`) for lightweight GitHub distribution; **users must download and place them before running `app.py`** (`FileNotFoundError` otherwise).
- **Memory & Cold Latency:** Peak RSS `~1.06 GB` under stress (`~1.54 GB` ceiling estimate with heavier SHAP/CAMS loads) → `≥2 GB` RAM, `WEB_CONCURRENCY=1`. Cold startup `12.0 s`; uncached `/api/aqi/current` takes `~24 s` due to external API latency (`1.1 ms` warm).
- **Offline Sandbox Checks:** Run `pip install -r requirements.txt` inside a fresh Python `3.11` Docker build and `pip-audit -r requirements.txt` in CI prior to public cloud deployment.
- **Asset Duplication (Resolved):** Duplicate `docs/figures/01..07*.png` copies (`1.37 MiB`) were consolidated to the canonical `reports/figures/fc_01..07*.png` set referenced by both `README.md` and `/evaluation`.
- **Legacy Unreferenced Modules (`6` files):** `src/{train_pipeline,v33_feature_builder,v33_overnight_0600_pipeline,v35_intraday_1200_pipeline,v3_charts,v3_domain_shift}.py` are preserved for historical reproducibility rather than deleted.

## 5. Future Scope
- Accumulate `≥60`-day pilot / `≥365`-day full live Zstd OGD + `bg292` Parquet toward a true **Live-Native OGD + delayed-`XKDR` LUPI** model (incorporating structured feature-group dropout documented in `v382_s0_droprobust_ablation`).
- Upgrade split-conformal intervals to heteroscedastic / Mondrian per-band intervals (validated in `op_reliability_research`).
- Add startup cache pre-warming for top hub cities and `30 s` memoization on `/api/operational/status`.
- Complete qualified clinical review of all `26` Health KB entries and native `HI`/`TE` review.
