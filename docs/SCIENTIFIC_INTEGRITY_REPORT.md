# AirSeva V3.12 — Scientific Integrity & Model Governance Report

**Audit Date:** 2026-12-29 IST  
**ML Phase Status:** **PERMANENTLY CLOSED FOR THIS RELEASE** (zero retraining, zero recalibration, zero threshold or boundary edits).

---

## 1. Frozen Final Model Hierarchy (No Cherry-Picking / No Blended Fictional Metrics)

All metrics below come from **separate, explicitly labeled historical `2025–2026` development benchmarks** — **NOT** live prospective accuracy (`0` verified `≥16h` live days accumulated yet).

| Model / Role | Horizon | Features | Eval Slice | `R²` | `RMSE` | `MAE` | `Acc%` | `BalAcc%` | `Macro F1%` | `HR Prec%` | `ROC-AUC` | Status |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`V3.8.1_2300_Clean`** | `23:00 IST → Day +1` | `252` | Frozen `N=15,429` | `0.8425` | `25.44` | `14.44` | `89.77` | `80.24` | `83.20` | `84.64` | `0.9787` | **Frozen Benchmark Champion** |
| **`V3.9_RT_Snapshot_Hybrid`** | Live snapshot → `Day +1` | `143` | Frozen `N=15,429` | `0.8050` | `28.30` | `16.52` | `88.01` | `73.80` | `77.82` | `87.34` | `0.9719` | **Active Operational Model** |
| **`V3.8.1_Ops_Clean`** | No-CPCB fallback → `Day +1` | `99` | Frozen `N=15,429` | `0.5958` | `40.75` | `26.09` | `82.16` | `75.25` | `72.02` | `47.06` | `0.9286` | **Active Fallback (modeled)** |
| **`V3.12_Residual_Challenger`** | `23:00 IST → Day +1` | `252+126 Δ` | Frozen `N=15,429` | `0.8457` | `25.18` | `14.22` | `89.80` | `80.55` | `83.49` | `85.33` | `0.9789` | **Shadow Only (no auto-promo)** |
| **`V3.9_0600_Clean`*** | `06:00 IST → Same Day` | `377` | Shorter horizon | `0.9023` | `20.04` | `11.20` | `91.65` | `84.66` | `86.79` | `86.83` | `N/R` | **Separate Same-Day Service** |
| **`V3.9_1200_Clean`*** | `12:00 IST → Same Day` | `465` | Shorter horizon | `0.9443` | `15.13` | `8.19` | `93.69` | `88.99` | `90.34` | `89.60` | `N/R` | **Separate Same-Day Service** |

*\*`06:00` and `12:00` same-day models observe overnight/morning readings unavailable at `23:00 IST` and are never mixed into next-day comparisons. `R²` measures variance explained — never presented as classification accuracy. Persistence Day +1 baseline: `R² = 0.7509, RMSE = 31.99`.*

- **Complete recall values, row-normalized confusion matrices, calibration curves, and all `19` archived experiments** (including unsuccessful high-risk recall optimization, `GFS`, `GEFS`, `E1 Hybrid`, **`V3.8.2` KD Pilot**, and **`S0_DropRobust`**) are published openly in [`COMPLETE_TECHNICAL_EVALUATION_REPORT.md`](COMPLETE_TECHNICAL_EVALUATION_REPORT.md).
- **Public UI / README / Video recall check:** **`0`** numerical recall values displayed on `/`, `/evaluation`, `/about`, `README.md`, `reports/figures/fc_01..07*.png`, or `DEMO_VIDEO_WALKTHROUGH.md`.

---

## 2. Temporal Leakage, Uncertainty & Zero-Synthetic Verification

- **Strict cutoffs:** Next-day `23:00 IST` enforces `≤ 22:59:59 IST` with zero hour-23 observations and zero delayed Day-`t` ERA5 reanalysis. Train `≤ 2023-12-23`, disjoint `Val-Opt 2024` / `Val-Cal-Ext 2024`, held-out `Dev 2025–2026` *(disclosed as repeatedly inspected across prior phases — NOT an untouched prospective test set)*.
- **Zero synthetic data:** Verified `0` SMOTE, `0` ADASYN, `0` GAN-generated training rows across `src/` and `scripts/`.
- **Split-conformal uncertainty honesty:** `V3.8.1` `80%`/`90%` intervals (`±23.14` / `±37.36`) achieve `82.84%` / `91.75%` marginal coverage on `Dev 2025–2026` — **caveat:** constant-width intervals over-cover calm days (`>97%`) and under-cover volatile poor/severe days (`59.0%–61.7%`).
- **Closed `V3.8.2` branches (`2026-12-29`):**
  - `V3.8.2` KD Pilot (`HISTORICAL_RESEARCH_ONLY`, `N=15,436`): Pure distillation (`S1–S3`) failed to significantly beat matched hard-label `S0_Direct`, confirming the `V3.8.1 → V3.9_RT` gap is an inference-time **observability** gap (`222` missing privileged features).
  - `S0_DropRobust` (`0.000000` exact repro vs `S0_Direct`): Improved outage-threshold stability under `no_cams`/`no_fire_and_cams`, **but** closed due to `ROC-AUC` drop (`−0.0062, p = 0.006`), `FPR` rise (`+0.060 pp, p = 0.033`), and `no_fire_and_cams` `PR-AUC` drop (`−0.0086, p = 0.003`).

---

## 3. Health Advisory & Atmospheric Science Integrity

- **Evidence-based non-clinical engine:** Distinguishes **`short_term_effects`** vs **`long_term_associations`** (explicitly stating lung cancer / chronic risks reflect cumulative exposure, *not* a single poor-AQI day). Zero disease diagnosis, zero medication prescribing, zero unconditional safety guarantees.
- **Clinical review transparency:** All **`26` Health KB entries** remain marked `draft_pending_expert_review` pending qualified clinical/public-health specialist review.
- **Atmospheric provenance rules:** Measured CPCB/OGD station readings, modeled Open-Meteo/CAMS/SILAM estimates, NASA FIRMS fire advection, and historical `XKDR` replay are labeled separately and never silently fused or relabeled. Clear skies never imply clean air.
