# AirSeva V3.12 — Model Limitations, Ablation Findings & Future Research Extension

**Status Date:** 2026-12-26  
**Active Benchmark Champion:** `V3.8.1_2300_Clean` *(retained; NO experimental classifiers promoted)*  
**ML Optimization Status:** **Suspended** *(additional ML algorithm experimentation, threshold tuning, and historical data downloads paused; focus shifted to collector reliability preparation, verification, security auditing, documentation, and GitHub release readiness)*

---

## 1. Honest Precision–Recall Trade-Off (Retained Champion vs Targets)

AirSeva **does not conceal or alter** the next-day high-risk (`Tomorrow_AQI > 300`) recall metric. On the frozen `2025–2026` historical development benchmark (`N = 15,429`, `HR = 449`, prevalence `2.91%`):

| Metric | `V3.8.1_2300_Clean` (Champion) | `V3.12_Residual_Challenger` (Shadow) | Original Research Target | Status |
| --- | ---: | ---: | ---: | --- |
| General HR Precision (`>300`) | **84.64%** | **85.33%** | ≥ 85% | Met by shadow; ~0.4 pp shy on champion |
| General HR Recall (`>300`) | **62.58%** (`281/449`) | **63.47%** (`285/449`) | 80–90% | **Not achieved** (gap: ~17–27 pp) |
| Sensitive HR Recall (`>300`) | **94.21%** | **93.10%** | ≥ 95% | Slightly below target |
| Binary Accuracy / Balanced Acc / Macro F1 | 98.58% / 81.12% / 85.62% | 98.62% / 81.57% / 86.04% | — | Disclosed separately from 3-class |
| 3-Class Accuracy / Balanced Acc / Macro F1 | 89.77% / 80.24% / 83.20% | 89.80% / 80.55% / 83.49% | > 90% | Disclosed honestly |
| PR-AUC / ROC-AUC | **0.7985** / **0.9787** | **0.8040** / **0.9789** | > 0.90 PR-AUC | Not achieved |
| Regression R² / RMSE / MAE | `0.8425` / `25.44` / `14.44` | `0.8457` / `25.18` / `14.22` | > 0.90 R² | Not achieved (`R²` ≠ % accuracy) |

On `V3.8.1_2300_Clean`, **no probability threshold simultaneously reaches ≥ 85% precision and ≥ 80% recall** on either `Val 2024` or `Dev 2025–2026`. Pushing recall to `80%` drops precision to `~57–59%`, producing substantial false alarms; raising precision to `90%` drops recall to `~48–52%`.

*(Note: `V3.9_0600_Clean` morning and `V3.9_1200_Clean` midday models evaluate shorter same-day horizons and cannot be equated with the `23:00 IST` next-day cutoff.)*

---

## 2. Completed Ablation & Temporal-Window Optimization Summary

All **`108` Phase 1** ablation/window/feature-selection runs and **`79` Phase 2** continuation runs (`2×2 ERA5 × BLH` matrix, multi-seed recent windows, matched-city controls, and missing-feature outage stress tests) are preserved with SHA-256 checksums inside the separate **`AirSeva_Private_Research_Archive/experiments/ablation_window_opt/`** directory. **Zero** experimental classifiers were promoted into production.

On the strict-`t-1` daily research panel (`76,478` rows, `2015-01-02..2026-11-07`, `27` cities; locked `Dev 2025–2026`: `N = 15,321, HR = 451`, zero dropped hard cases, all selections/thresholds frozen strictly on `Val 2024`):

| Candidate (Archived Experimental Only) | `t*` (Val24) | P% | R% | Macro F1% | FAR% | PR-AUC | ROC-AUC | ORACLE R@P85% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BASE_FG4_2015_23_3s` (3-seed CB, matched `t-1`) | 0.703 | 88.71% | **48.78%** | 81.04% | 0.19% | 0.7546 | 0.9598 | 54.55% |
| `W21_noEB_CB` (`2021+`, no ERA5/BLH) | 0.720 | 88.93% | 48.12% | 80.79% | 0.18% | 0.7471 | 0.9632 | 52.77% |
| `ENS_W22_08_CB_HGB` (`2022-08+` only, 17 mo CAMS) | 0.803 | 92.06% | 43.68% | 79.17% | 0.11% | 0.7565 | **0.9667** | 54.10% |
| `ENS_Tri_NoEB_CB_W22_HGB` (no ERA5/BLH) | 0.745 | 90.48% | 46.34% | 80.20% | 0.15% | **0.7578** | 0.9658 | 57.87% |
| `EBM_W15_noEB_HGB` (no ERA5/BLH) | 0.778 | 90.87% | 41.91% | 78.21% | 0.13% | 0.7495 | 0.9629 | **58.09%** |
| `BLEND_OP_noERA5_CB_HGB22` (Phase 1 no-ERA5) | 0.805 | **92.23%** | 39.47% | 77.16% | **0.10%** | 0.7558 | 0.9650 | 54.77% |

Paired bootstrap (`n=1,000`) of the top Phase 2 ensemble vs `BASE_FG4_2015_23_3s` yielded `ΔPR-AUC = +0.0034` (`95% CI [-0.0064, +0.0128]`, not statistically significant).

---

## 3. Temporal Distribution Shift vs Geographical Composition Shift

Matched-city cohort analysis separated true temporal regime change from the addition of cleaner South/North-East Indian cities after 2018:

- **`2015 → 2025` (full calendar years):** All-cities HR prevalence fell **`16.84% → 3.96%` (`-12.88 pp`)**. Inside the exact same **`6` continuously reporting cities** (`Bengaluru, Chennai, Delhi, Hyderabad, Lucknow, Mumbai`), HR fell **`14.89% → 4.75%` (`-10.14 pp` — `79%` pure temporal shift, `21%` geographical composition)**.
- **`2018 → 2025` (full calendar years):** All-cities HR fell **`14.14% → 3.96%` (`-10.18 pp`)**. Inside the exact same **`16` matched cities**, HR fell **`14.45% → 4.96%` (`-9.49 pp` — `93%` pure temporal shift, `7%` geographical composition)**.
- **`2025 → 2026` truncation effect:** `2026` ends on `2026-11-07` (missing peak Nov–Dec winter). Under `Jan 01 – Nov 07` seasonal parity, the apparent `3.96% → 1.73%` drop narrows to **`2.41% → 1.73%` (`-0.68 pp`)**, and inside the fixed 16-city cohort to only **`2.84% → 2.49%` (`-0.35 pp`)**.

---

## 4. Feature Availability & Operational Limitations

1. **Missing `≤22:59 IST` hourly V3.8.1 features (`164/252`, `65.1%`):** Intermediate hourly supervised parquets (`airseva_v38_nextday22_supervised.parquet`, `v38_unseen12b_nextday22_holdout.parquet`, raw `data/xkdr_cache/`, `data/raw/cams_ads/`, and NASA FIRMS inputs) are not present on disk after earlier storage cleanup. This explains the `~14–15 pp` gap between strict-`t-1` daily models (`~48% R`) and the frozen `V3.8.1_2300_Clean` reference (`62.58% R`).
2. **Inconsistent reanalysis / lag coverage:**
   - `l1_blh_mean` is **`0%` non-null during Feb–Jun `2024`** (`49.9%` missing across `Val 2024`).
   - `l1_era5` collapses from **`100%` (`2021–2024`) to `76.4%` (`2025`) and `4.4%` (`2026`)**.
   - *(Weather display and Health Intelligence APIs remain unaffected and separate from ML feature selection.)*
3. **CAMS historical proxy caveat:** `t1_cams_*` / `t1_cams_dust_*` / `t1_cams_aod_*` (`open_meteo_cams_2022_2026.parquet`, starting `2022-08-03`, `78.2%` missing across `2015–2023`) lack verified `≤23:00 IST` issue-vintage stamps.
4. **Catastrophic CAMS-outage brittleness in CAMS-only training:** In simulated `100%` CAMS outage stress tests on `Val 2024`, every `2022-08+` CatBoost model dropped to **`0.00%` recall** because it never encountered missing CAMS in training. Train-only `(City, month)` climatology + missingness indicators preserved `38.96%–40.78%` recall, and in-place real-row block dropout (`40% ERA5 / 30% BLH / 10% gmet`) preserved recall under double `ERA5+BLH` outages (`45.97% → 45.45%`).
5. **Boundary concentration & regional/seasonal gaps (`Dev 2025–2026`):** `54.1%` of HR days (`244/451`) sit in the narrow `301–325 AQI` band (`R ≈ 29.5%`), `68.5%` (`309/451`) occur outside Delhi (`R ≈ 30.7%` vs Delhi `R ≈ 82–87%`), Summer recall is `12.8%` (`47` HR), and Monsoon recall is `0.0%` (`18` HR).
6. **Live prospective & runtime limitations:** `v312_prospective_shadow_log` currently has `25` pending rows and **`0` verified non-backtest pairs** (`≥16h` completeness gate); `forecasts` has `10` duplicate groups (`169` extra rows); `macOS launchd` collector TCC permission issue requires user-approved environment relocation or cloud cron; `lightgbm`/`xgboost` cannot load locally due to missing `libomp.dylib`.
7. **Clinical / Localization review:** `26` health knowledge base entries and `HI`/`TE` phrasing remain pending expert clinical and native-language review; AirSeva is strictly educational and non-diagnostic.

---

## 5. Unsuccessful Optimization Approaches (Recorded Honestly)

The following approaches **did NOT meaningfully improve** High-Risk recall at `Precision ≥ 85%` on locked chronological validation and were rejected:

- **Cost-sensitive / class weighting (`scale_pos_weight 1.5–10.83`, `balanced`):** Did not improve `PR-AUC` (`0.7430 → 0.7362–0.7413`) or recall at `P ≥ 85%`, and worsened Brier calibration (`0.0217 → 0.0294`).
- **CAMS-availability multiplier weighting (`CAMS2x` × decay `540d`):** Underperformed unweighted `2020+` / `2021+` windows (`Val 2024 PR-AUC 0.7386` vs `0.7445–0.7458`).
- **Two-stage long-history → CAMS transfer:** `Val 2024 PR-AUC 0.7290` (`R = 41.3%`), weaker than recency-weighted single models.
- **Matched-city filtering & city-share reweighting:** Filtering to matched `16`/`21` cities gave only `+0.0033` `Val 2024` PR-AUC, while equal-city and `2023`-share weighting degraded it (`0.7222 / 0.7271`).
- **Strict `t-1` spatial peer features alone:** Helped ranking slightly in train gain (`sp_l1_nw_aqi_mean` ranked #6), but hurt `Dev PR-AUC` (`0.7535 → 0.7448`, `Δ = -0.0083 [-0.0176, +0.0014]`).
- **Missingness pruning (`miss ≤ 40%`):** Accidentally removed CAMS and NWP (`78%`/`63%` missing pre-2022), collapsing `Val 2024 PR-AUC` to `0.6906` (`R = 28.1%`).
- **Over-aggressive pruning (`top-25`):** Dropped `Val 2024 PR-AUC` to `0.6770`.
- **Over-aggressive recency decay (`hl = 180d`):** Dropped `Val 2024 PR-AUC` to `0.7274`.
- **Complex stacking / logit blending & daily-feature Stages A–G (`final_hr_opt`):** Failed to beat simple blends or clear `63.5%` recall at `85%` precision; repeated tuning against `2025–2026` was halted to prevent benchmark overfitting.

---

## 6. Completed Post-Recovery Research Synthesis (2026-12-26)

Following hourly data recovery (`182,284,417` XKDR hourly rows across `39` cities and `5,456,734` NASA FIRMS VIIRS-SNPP fire detections for `2015–2025`), four additional isolated studies were executed strictly outside production inside `AirSeva_Private_Research_Archive/experiments/`. **No experimental candidate was promoted**; `V3.8.1_2300_Clean` remains the retained benchmark champion.

| Study (Archived) | Key Methodologies Tested | Headline Result (`Dev 2025–2026`, `N=15,715, HR=454` recovered panel) | Outcome |
| --- | --- | --- | --- |
| **Option C (`option_c_hourly_hr`)** | Hourly profiles, onset/spike/pollutant-OR specialists, log-normal multi-quantile exceedance, neural hourly-seq MLP, recency weighting, parsimonious ensembles (`S0–S8`) | `S8c_Parsimonious4_Ens` `PR-AUC 0.7994` (`Δ=+0.0060`, 95% CI `[+0.0001, +0.0131]`); `S2_LogMultiQ` `0.7976`; `MLP` `0.6521`; `Onset AP 0.3732`, `Spike40 AP 0.3867`; max oracle `P@R≥80% = 62.01%` | Not promoted (target `80–85% R @ 85% P` unmet) |
| **Regional Adaptive (`final_regional_adaptive_hr`)** | Delhi vs Non-Delhi diagnostics, partial-pooling transfer, MoE pre-issuance router, hierarchical Bayes Platt calibration, global+residual-logit (`R0–R7`) | Delhi `89.44% R / 91.37% P` vs Non-Delhi `47.76% R / 80.54% P`; `R7_FreezeDelhi_RegionGrand` `63.44% R` (`ND 50.32%`); `R3` `Unseen-12B AP 0.7546`; `R2` transfer hurt ND (`−0.0224`); `0` BH-FDR sig gains vs `V3.8.1` (`q≥0.315`) | Not promoted |
| **Tier 1 Expansion & Pruning (`tier1_expansion_and_pruning`)** | `401` unused `bg291` stations (`618,801` `h≤22` station-days, `12B` quarantined), `27/27` Open-Meteo upper-air (`hist_fc` stitched diag), `10/10` `previous_day1` vintage audit, LOGO & gain pruning (`E0–E3`) | `E1` pruned (`120f`) `U12B AP 0.7509`; `E3b` (`155f`, stitched upper-air diag) `Dev AP 0.7974` (`+0.0089` vs `E0_CB`); `Ens_V381+UpperAir_E3b` `0.7989` (`+0.0103` vs `E0_CB`, `q=0.022`; `+0.0053` vs `V3.8.1`, `q=0.178`); vintage swap drop `−0.0051`; **`0/21` ozone-dominant & `3–4/71` sudden-onset HR caught** | Not promoted (stitched upper-air diagnostic only) |
| **Error Correction & Ranking (`final_error_correction_ranking`)** | 7-fold expanding chronological OOF (`2017–2023`, `49,794` rows), FN rescue (`E1`), FP veto (`E2`), cascade (`E3`), `CatBoostRanker` (`E4`), OOF hard-example mining (`E5`), residual-logit (`E6`), hybrid (`E7`) | `E1` neg AP `0.4333` vs `V3.8.1` `0.4480`; `E2` veto AP `0.4014` vs `0.4172`; `E4c_YetiRank` `−0.0670` (`q=0.000`); `E6_ResLogit` `Dev AP 0.7959` (`+0.0024`, `q=0.708`, net `−6 TP`); `E7` best `ECE 0.00195` (`−3` TP); **`NO_SIGNIFICANT_IMPROVEMENT`** | Not promoted |

### Honest Empirical Interpretation *(Not a Proven Mathematical Ceiling)*
Across all evaluated datasets, feature sets, post-processing error-correction layers, and model families on the repeatedly inspected `2025–2026` development benchmark, **reaching `80–85%` General High-Risk Recall at `≥85%` Precision has not been achieved empirically** (observed operating point remains `~61%–63.5%` recall at `~85%` precision, paired with `93.6%–94.2%` Sensitive Recall). These results represent **empirical findings under the currently evaluated pre-`23:00 IST` inputs and model architectures — not a proven mathematical ceiling on atmospheric predictability**.

---

## 7. Documented Future Research Extensions *(Suspended Pending Approval)*

Additional ML experimentation, threshold tuning, and historical downloads are **suspended**. Future research, if later approved, should focus on genuinely new information rather than re-tuning the same `2025–2026` development benchmark:

1. **Tier 2 Atmospheric Chemistry Forecast Vintages:** Selective Copernicus ADS `00Z` CAMS reactive-gas & aerosol-speciation forecast vintages (`O₃, NO, NO₂, CO, SO₂, HCHO, PAN, dust, OM, BC, sulphate`) targeting the observed `0/21` ozone-dominant and sudden-onset misses (`AREA=[33,71,7.5,94]`, multi-hour/day MARS queue).
2. **Prospective Live Verification First:** Resolve `com.airseva.collector`'s macOS TCC path restriction ([`COLLECTOR_RELIABILITY_RUNBOOK.md`](COLLECTOR_RELIABILITY_RUNBOOK.md)) and accumulate `≥30–90` genuinely new verified `≥16h` live shadow days (`V3.8.1` vs `V3.12`) alongside prospective `SILAM v6.1` and `previous_day1` NWP feeds.
3. **Conditional Uncertainty & Backup Resilience:** Operationalize the archived `op_reliability_research` findings (decay-blended outage fallback + regime-conditional conformal intervals for `>200` AQI) only after separate approval.
4. **Independent Prospective Evaluation:** Treat all future model comparisons as valid promotion evidence only on **previously unseen prospective observations**, not the repeatedly examined `2025–2026` development benchmark.
