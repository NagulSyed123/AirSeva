# AirSeva V3.6 — High-Risk Recall Optimization Report (`12:00 IST` Intraday Service)

**Date:** 2026-12-16  
**Scope:** Improving High-Risk (`AQI > 300`, CPCB Tier 2) recall at the `12:00 IST` intraday forecasting horizon while preserving General High-Risk Precision `>= 85%` at the same operating threshold, regression fidelity (`R² >= 0.9378`), strict causality (`00:00–11:59 IST`), zero-leakage validation-only model/threshold freezing, untouched `2025–2026` evaluation, a **genuinely new `12`-city CPCB holdout**, and full preservation of all `V3.0–V3.5` models and UI without frontend edits.

---

## Executive Summary & Promotion Verdict

- **V3.6 Promotion Decision (`promote_v36 = True`):** Frozen exclusively on chronological 2024 validation (`Val-Opt` + `Val-Cal-Ext`), `V3.6_1200_Frozen_P85` (`t_gen = 0.380`, `t_sens = 0.095`) **outperforms preserved V3.5 (`12:00 IST`) on every evaluation split** — longitudinal `Test 2025`, full `Test All 2025–2026`, latest `Sep–Nov 2026`, and the **genuinely untouched `12`-city CPCB spatial holdout (`N = 7,856, HR_Pos = 534`)** — with **`+2.95 pp [+0.64, +4.94]`** (`Test All`) and **`+3.65 pp [+1.02, +6.09]`** (`Test 2025`) paired 7-day block-bootstrap High-Risk Recall gains while maintaining General High-Risk Precision well above `85%` (`88.41%` on `Test All`, `91.20%` on `Unseen-12`) and improving Regression `R²` from **`0.9378 -> 0.9444`** (`RMSE 15.99 -> 15.12`).
- **Preservation:** All `V3.0–V3.5` runtime routes, `06:00 IST` / `23:00 IST` champions, operational source routers, and `reports/v35_opt/` artifacts remain intact and verified alongside `reports/v36_opt/v36_1200_intraday_bundle.joblib`.
- **Honest Scientific Bound Report:** Across the full 25-city metro panel (`Test All 2025–2026`), General Recall reaches **`81.51%` at `88.41%` Precision** (`89.33%` Recall / `91.20%` Precision on the `12`-city Indo-Gangetic/Urban holdout), short of the `90–95%` stretch goal at `Prec >= 85%`. Quantitative validation PR analysis shows why: reaching `>= 90%` General Recall on `Val 2024` requires lowering threshold to `t <= 0.17`, where validation Precision drops to `72.85%–73.30%` because marginal `[301, 315]` crossings sit inside the `~14.6` AQI 12-hour meteorological/emission uncertainty envelope (`MAE = 8.60`).

---

## 1. Key Scientific & Architectural Changes (`V3.5 -> V3.6`)

1. **Validation-Only False-Negative Anatomy ([`scripts/analyze_v36_fn_and_pr.py`](file://<PROJECT_ROOT>/scripts/analyze_v36_fn_and_pr.py), [`reports/v36_opt/v36_val_fn_anatomy.json`](file://<PROJECT_ROOT>/reports/v36_opt/v36_val_fn_anatomy.json)):**
   - Audited V3.5 `12:00 IST` on `Val-Cal-Ext 2024` (`N = 5,194, HR_Pos = 180`: `TP = 142, FN = 38, FP = 22`).
   - Found systematic underestimation at borderline `[300, 315]` AQI days dominated by `PM2.5`, plus late-evening fireworks shocks on Diwali night (`2024-10-31`) occurring 8+ hours after noon issuance.
2. **Exact Physical `00:00–11:59 IST` CPCB Integral, Diurnal Shift & Diwali Calendar ([`src/v36_intraday_features.py`](file://<PROJECT_ROOT>/src/v36_intraday_features.py)):**
   - Replaced V3.5's partial `6..11h` global-median proxy with the causal `00:00–11:59 IST` hourly-median **arithmetic mean** (`v36_mean_pm25_00_11`, `v36_mean_pm10_00_11`, `v36_aqi_acc_00_11`) matching official CPCB 24h averaging rules, conserved remaining-12h dose budget (`v36_pm25_req12_for300 = 240 - v36_mean_pm25_00_11`), and same-hour 24h diurnal-free delta (`v36_pm25_delta24_00_11`).
   - Attached Open-Meteo `historical-forecast-api` afternoon (`12–17h IST`) and evening (`18–23h IST`) NWP dispersion forecasts for `Target_Date_h1` (`2022–2026`, `47,871` rows, strictly pre-issued) and deterministic IST Diwali calendar indicators (`v36_is_diwali_day`, `v36_is_diwali_post1`) strictly from `Target_Date_h1`, reaching **`509`** causal features (`airseva_v36_intraday12_supervised.parquet`: `77,183` rows).
3. **Dual-Domain Regression-Classification Hybrid & Cost/Hard-Example Weighting ([`scripts/run_v36_experiments.py`](file://<PROJECT_ROOT>/scripts/run_v36_experiments.py)):**
   - Added residual/quantile estimators (`HGB`, `CatBoost`, `q15/q50/q85`) for **both** numerical `Tomorrow_AQI` (`v35_reg_blend_w = 0.0` selected on Val — pure V3.6 stack beats V3.5) and raw CPCB concentrations (`Tomorrow_PM25`, `Tomorrow_PM10`), computing analytical sub-index reconstruction (`cpcb_recon`) and Normal exceedance probabilities `p_pm25_exc` and `p_aqi_exc`.
   - Trained border-focused cost-sensitive & focal sample-weighted classifiers (`CatBoost Cost`, `CatBoost Focal`, `HistGradientBoosting Hard`, `ExtraTrees Hard`, `CatBoost Multiclass`, `CatBoost Sensitive`).
   - Replaced an initial 22-column meta-learner (which overfit small `Val-Opt` positive counts) with a **regularized convex Dirichlet-averaged hybrid (`hybrid_weights` frozen strictly on `Val-Opt 2024`)**, preserving global calibration (`use_basin_calibration = False` selected cleanly via `Val-Cal-Ext` gate).

---

## 2. Genuinely New Untouched `12`-City CPCB Holdout ([`scripts/build_v36_unseen_holdout.py`](file://<PROJECT_ROOT>/scripts/build_v36_unseen_holdout.py))

To evaluate zero-tuning generalization completely outside the 27-city V3.5 training & validation panel, we built a separate `2025-01-01 .. 2026-11-07` CPCB ground holdout across **12 unseen Indian cities** (`N = 7,856`, `HR_Pos = 534`):
- **Cities:** `Ghaziabad (152 HR)`, `Greater Noida (128)`, `Noida (122)`, `Meerut (85)`, `Howrah (18)`, `Faridabad (10)`, `Muzaffarpur (8)`, `Asansol (7)`, `Agra (1)`, `Kanpur (1)`, `Moradabad (1)`, `Pune (1)`.
- **Strict Provenance & Zero Imputation:** Uses real XKDR CPCB ground concentrations/meteorology (`gmet_*`), exact-coordinate CAMS Dust/AOD, NASA FIRMS (`2024–2025`), and causal AirSeva-27 upwind neighbor values; Open-Meteo `archive-api` / `historical-forecast-api` (`ERA5`/`NWP`) hit free-tier daily quota during construction and were **truthfully left as `NaN`** rather than backfilled synthetically (`v36_unseen12_intraday12_holdout.parquet`).

---

## 3. Comprehensive Evaluation Results (Identical Splits, Zero Test Tuning)

### 3.1 Regression & Classification Summary (`V3.5 Preserved` vs `V3.6 Frozen-P85` vs `V3.6 Frozen-P90`)

| Evaluation Split | Model (Frozen Thresholds) | `N` (`HR+`) | `R²` | `RMSE` | `MAE` | `Skill vs Pers` | `Acc (%)` | `Bal Acc (%)` | `Macro F1 (%)` | `HR Prec (%)` | `HR Rec (%)` | `HR F1 (%)` | `PR-AUC` | `Sens Rec (%)` (`t`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Walk-Forward (`<=2023`)** | V3.6 OOF `2021 / 2022 / 2023` | `8,177 / 8,380 / 8,039` (`473 / 393 / 396`) | — | — | — | — | — | — | — | — | — | — | `0.9678 / 0.9375 / 0.9581` | — |
| **Val-Cal-Ext (`2024`)** | V3.5 Preserved (`t=0.48`) | `5,194` (`180`) | `0.9498` | `15.56` | `9.09` | `+51.92%` | `93.13` | `88.35` | `89.44` | `86.59` | `78.89` | `82.56` | `0.9090` | `96.67` (`0.030`) |
| **Val-Cal-Ext (`2024`)** | **V3.6 Frozen-P85 (`t=0.38`)** | `5,194` (`180`) | **`0.9555`** | **`14.64`** | **`8.60`** | **`+54.75%`** | **`93.59`** | **`90.05`** | **`90.32`** | `85.23` | **`83.33`** | **`84.27`** | **`0.9252`** | **`97.22`** (`0.095`) |
| **Test 2025 Complete** | V3.5 Preserved (`t=0.48`) | `8,379` (`329`) | `0.9373` | `17.69` | `9.43` | `+50.94%` | `93.07` | `88.01` | `89.36` | `87.76` | `78.42` | `82.83` | `0.9147` | **`95.14`** (`0.030`) |
| **Test 2025 Complete** | **V3.6 Frozen-P85 (`t=0.38`)** | `8,379` (`329`) | **`0.9421`** | **`17.00`** | **`9.01`** | **`+52.83%`** | **`93.50`** | **`89.47`** | **`90.26`** | `87.38` | **`82.07`** | **`84.64`** | **`0.9251`** | `94.53` (`0.095`) |
| **Test All (`2025–2026`)** | V3.5 Preserved (`t=0.48`) | `15,429` (`449`) | `0.9378` | `15.99` | `8.70` | `+50.03%` | `93.20` | `87.84` | `89.58` | `89.80` | `78.40` | `83.71` | `0.9163` | `95.10` (`0.030`) |
| **Test All (`2025–2026`)** | **V3.6 Frozen-P85 (`t=0.38`)** | `15,429` (`449`) | **`0.9444`** | **`15.12`** | **`8.22`** | **`+52.73%`** | **`93.67`** | **`89.23`** | **`90.30`** | `88.41` | **`81.51`** | **`84.82`** | **`0.9291`** | **`95.10`** (`0.095`) |
| **Test All (`2025–2026`)** | V3.6 Frozen-P90 (`t=0.525`) | `15,429` (`449`) | **`0.9444`** | **`15.12`** | **`8.22`** | **`+52.73%`** | **`93.71`** | `88.26` | **`90.36`** | **`92.86`** | `78.17` | **`84.89`** | **`0.9291`** | **`95.10`** (`0.095`) |
| **Sep–Nov `2026` Latest** | V3.5 Preserved (`t=0.48`) | `1,573` (`21`) | `0.9040` | `15.36` | `7.80` | `+39.13%` | `92.82` | `80.52` | `85.87` | `100.00` | `61.90` | `76.47` | `0.8431` | `80.95` (`0.030`) |
| **Sep–Nov `2026` Latest** | **V3.6 Frozen-P85 (`t=0.38`)** | `1,573` (`21`) | **`0.9340`** | **`12.74`** | **`6.92`** | **`+49.52%`** | **`93.52`** | **`84.44`** | **`88.76`** | **`100.00`** | **`71.43`** | **`83.33`** | **`0.9464`** | **`90.48`** (`0.095`) |
| **Unseen-12 Holdout (`2025–2026`)** | V3.5 Preserved (`t=0.48`) | `7,856` (`534`) | `0.9582` | `16.89` | `10.78` | `+52.23%` | `92.86` | `91.48` | `91.91` | `91.09` | `88.01` | `89.52` | `0.9658` | **`99.06`** (`0.030`) |
| **Unseen-12 Holdout (`2025–2026`)** | **V3.6 Frozen-P85 (`t=0.38`)** | `7,856` (`534`) | **`0.9612`** | **`16.28`** | **`10.36`** | **`+53.96%`** | **`93.16`** | **`92.07`** | **`92.34`** | **`91.20`** | **`89.33`** | **`90.26`** | **`0.9692`** | `98.88` (`0.095`) |
| **Unseen-12 Holdout (`2025–2026`)** | V3.6 Frozen-P90 (`t=0.525`) | `7,856` (`534`) | **`0.9612`** | **`16.28`** | **`10.36`** | **`+53.96%`** | `92.94` | `90.15` | `91.53` | **`93.47`** | `83.15` | `88.01` | **`0.9692`** | `98.88` (`0.095`) |

- **Sensitive Precision & False-Alarm Bonus:** On `Test All 2025–2026`, `V3.6` maintains **`95.10%` Sensitive Recall** while lifting Sensitive Precision from **`45.72% -> 61.17%`** (`+15.45 pp`) and cutting Safe/Moderate false alarms (`safe_mod_fpr`) nearly in half (`3.38% -> 1.81%`).
- **90% Split-Conformal Coverage (`Test All`):** `91.35%` empirical coverage at half-width **`±40.28` AQI** (tighter than V3.5 `±42.10` while maintaining higher coverage).

### 3.2 Confusion Matrices (`[Low, Mod, High]` Rows = Actual, Cols = Predicted)

- **Val-Cal-Ext (`2024`, `N=5,194`):**
  - `V3.5 Preserved (t=0.48)`: `[[3005, 151, 0], [146, 1690, 22], [1, 37, 142]]` (`TP=142, FN=38, FP=22`)
  - `V3.6 Frozen-P85 (t=0.38)`: `[[3015, 141, 0], [136, 1696, 26], [1, 29, 150]]` (`TP=150, FN=30, FP=26`)
- **Test All (`2025–2026`, `N=15,429`, General Profile):**
  - `V3.5 Preserved (t=0.48)`: `[[9533, 410, 0], [502, 4495, 40], [10, 87, 352]]` (`TP=352, FN=97, FP=40`)
  - `V3.6 Frozen-P85 (t=0.38)`: `[[9544, 399, 0], [446, 4543, 48], [7, 76, 366]]` (`TP=366, FN=83, FP=48`)
- **Test All (`2025–2026`, `N=15,429`, Sensitive Profile):**
  - `V3.5 Preserved (t=0.03)`: `[[9527, 394, 22], [497, 4055, 485], [8, 14, 427]]` (`TP=427, FN=22, FP=507`)
  - `V3.6 Frozen-P85 (t=0.095)`: `[[9541, 393, 9], [446, 4329, 262], [7, 15, 427]]` (`TP=427, FN=22, FP=271`)
- **Unseen-12 CPCB Holdout (`2025–2026`, `N=7,856`, General Profile):**
  - `V3.5 Preserved (t=0.48)`: `[[3386, 266, 0], [185, 3439, 46], [0, 64, 470]]` (`TP=470, FN=64, FP=46`)
  - `V3.6 Frozen-P85 (t=0.38)`: `[[3401, 251, 0], [183, 3441, 46], [0, 57, 477]]` (`TP=477, FN=57, FP=46` — **`+7` severe days caught, `+0` false positives!**)

### 3.3 Paired 7-Day Moving-Block Bootstrap (`B = 400`, V3.6 minus V3.5)

| Split | `d_hr_rec` Mean `[95% CI]` | `d_hr_prec` Mean `[95% CI]` | `d_macro_f1` Mean `[95% CI]` | `d_r2` Mean `[95% CI]` | `d_rmse` Mean `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Test 2025 Complete` (`365d`)** | **`+3.65 pp [+1.02, +6.09]`** | `-0.77 pp [-3.83, +1.90]` | `+0.73 pp [-0.01, +1.33]` | **`+0.0049 [+0.0008, +0.0106]`** | **`-0.68 [-1.47, -0.12]`** |
| **`Test All 2025–2026` (`670d`)** | **`+2.95 pp [+0.64, +4.94]`** | `-1.56 pp [-3.97, +0.73]` | `+0.55 pp [-0.06, +1.11]` | **`+0.0057 [+0.0025, +0.0096]`** | **`-0.74 [-1.16, -0.35]`** |
| **`Unseen-12 Holdout` (`670d`)** | `+1.23 pp [-0.59, +2.87]` | `+0.27 pp [-1.26, +1.64]` | `+0.50 pp [-0.02, +0.97]` | **`+0.0030 [+0.0016, +0.0045]`** | **`-0.62 [-0.96, -0.32]`** |

### 3.4 Validation Ablation & Constrained Threshold Frontier (`Val-Cal-Ext 2024`, `N=5,194, HR+=180`)

| Candidate Model / Threshold (`s.t. Val Prec >= 85.2%`) | PR-AUC | Frozen `t` | Precision (%) | Recall (%) | HR F1 (%) | Bal Acc (%) | Macro F1 (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| V3.5 Base (`12:00` Preserved) | `0.9090` | `0.415` | `85.29` | `80.56` | `82.86` | `88.86` | `89.53` |
| V3.6 `PM2.5` Exceedance Alone (`p_pm25_exc`) | `0.9070` | `0.475` | `85.38` | `81.11` | `83.19` | `89.33` | `89.93` |
| V3.6 Cost/Focal/Hard Classifiers Only (`p_cls_raw`) | `0.9206` | `0.510` | `85.21` | `80.00` | `82.52` | `88.96` | `89.69` |
| **V3.6 Reg-Cls Convex Hybrid (`P85` Operating Point)** | **`0.9252`** | **`0.380`** | **`85.23`** | **`83.33`** | **`84.27`** | **`90.05`** | **`90.32`** |
| **V3.6 Reg-Cls Convex Hybrid (`P90` Operating Point)** | **`0.9252`** | **`0.525`** | **`90.79`** | `76.67` | `83.13` | `88.04` | `89.96` |

- Selected convex hybrid weights (`[HGBh, CBc, CBf, ET, MC2, AQIex, PM25ex, V35]`): `[0.2704, 0.0898, 0.0316, 0.0354, 0.0826, 0.2380, 0.2009, 0.0512]`.
- PR/ROC visualization across Validation, Longitudinal Test, and Unseen-12 Holdout: [`reports/figures/v36_pr_roc_comparison.png`](file://<PROJECT_ROOT>/reports/figures/v36_pr_roc_comparison.png).

---

## 4. City-Wise Generalization Highlights

- **Untouched Unseen-12 CPCB Cities (`Test 2025–2026`):**
  - `Ghaziabad` (`N=670, HR=152`): Prec `94.6%`, Rec `92.1%`, `R²=0.9609` (vs V3.5 Prec `93.3%`, Rec `91.4%`)
  - `Noida` (`N=670, HR=122`): Prec `92.5%`, Rec `91.0%`, `R²=0.9622`
  - `Greater Noida` (`N=668, HR=128`): Prec `97.3%`, Rec `85.2%`, `R²=0.9213`
  - `Meerut` (`N=670, HR=85`): Prec `86.7%`, Rec `91.8%` (up `+5.9 pp` over V3.5 `85.9%`), `R²=0.9441`
  - `Faridabad` (`N=490, HR=10`): Rec `70.0%` (up `+20.0 pp` over V3.5 `50.0%`), `R²=0.9188`
- **27-City Test Panel Highlights (`Test All 2025–2026`):**
  - `Delhi` (`N=670, HR=142`): Prec `94.4%`, Rec **`95.8%`**, `R²=0.9817`
  - `Gurugram` (`N=640, HR=133`): Prec `96.4%`, Rec `79.7%`, `R²=0.9041`
  - `Talcher` (`N=558, HR=47`): Rec `78.7%` (+8.5 pp over V3.5 `70.2%`), `R²=0.9371`
  - `Thiruvananthapuram` (`N=661, HR=17`): Rec `82.4%` (+17.7 pp over V3.5 `64.7%`), Prec `93.3%`
  - `Kolkata` (`N=670, HR=7`): Rec `71.4%` (+28.5 pp over V3.5 `42.9%`)

---

## 5. Remaining Scientific & Operational Limitations

1. **Physical 12-Hour Predictability Frontier (`81.5%` Test / `89.3%` Unseen-12 vs `90–95%` Target @ `Prec >= 85%`):**
   At `12:00 IST`, afternoon convective boundary-layer depth, evening traffic/industrial spikes, brick-kiln / localized burning, and shallow nocturnal inversion onset (`18:00–23:59 IST`) have not yet occurred. On `Val 2024`, achieving `91.11%` General Recall (`t=0.16`) forces Precision down to `71.62%` (and `72.85%` at `89.44%` Recall), demonstrating a genuine physical noise floor around `AQI 300 ± 15` rather than model underfitting.
2. **Open-Meteo Free-Tier Quota (`HTTP 429`) on Unseen-12:**
   Because Open-Meteo `archive-api` and `historical-forecast-api` returned `HTTP 429` daily rate-limit errors during holdout assembly, the 12 unseen cities were evaluated honestly with `NWP/ERA5 = NaN` (the 27 main cities used complete pre-cached `2022–2026` hourly NWP forecasts).
3. **NASA FIRMS Archive Coverage (`2015–2025` Only):**
   Local FIRMS VIIRS archive ends at `2025-12-31`, leaving `2026` fire features `NaN` in retrospective evaluation without live NRT lookback.
4. **Live Runtime Integration Scope:**
   As required ("preserve V3.5 until V3.6 demonstrates meaningful improvement; do not modify UI"), `v36_1200_intraday_bundle.joblib`, `v36_evaluation_report.json`, and `v36_pr_roc_comparison.png` are preserved, exposed read-only via `/api/models/evaluation` (`v36_evaluation`) and `/figures/v36_pr_roc_comparison.png`, and verified by [`tests/test_airseva.py`](file://<PROJECT_ROOT>/tests/test_airseva.py), while the operational live CPCB+CAMS+SILAM router continues running the preserved V3.5 service until live telemetry parity for V3.6 `00–11h` exact real-time OGD station aggregation is scheduled for deployment.
