# AirSeva — `V3.8.2_Live_Adaptive` Teacher–Student Knowledge Distillation Feasibility Audit

**Date:** 2026-12-29 IST  
**Mode:** Strictly read-only feasibility audit (zero model training, zero threshold edits, zero dataset downloads, zero production DB/API/code changes)  
**Verdict:**
- **As a way to reach `80–85%` General High-Risk Recall at `≥85%` Precision:** **NO-GO** (impossible via distillation from `V3.8.1_2300_Clean`, whose own recall ceiling on `Test All 2025–2026` is `62.58%` at `84.64%` precision).
- **As a genuinely novel historical research pilot to narrow the `V3.9_RT → V3.8.1` operational gap:** **CONDITIONAL GO (approval required)** — teacher–student KD / Learning Using Privileged Information (LUPI) has **never been tested** in AirSeva and targets a concrete `+0.0375 R²` / `+0.0524 PR-AUC` / `+18.04 pp HR Recall` / `+6.44 pp BalAcc` / `+5.38 pp Macro F1` gap, using *only* operationally feasible student inputs.
- **As live operational validation:** **HOLD** — zero complete `≥16h` live OGD city-days exist today; reconstructed historical inputs must be labeled strictly as historical research, not live validation.

---

## 1. Prior-Work Audit: Was Teacher–Student KD / LUPI Ever Investigated?

A filtered full-text search across `AirSeva/{src,scripts,docs}` and all **17 experiment directories** in `AirSeva_Private_Research_Archive/experiments/` (excluding venvs, caches, binaries, and notebooks) for `distill | teacher | student | lupi | privileged | soft_label | soft_target | v3.8.2 | v382` returned **zero genuine matches** (only unrelated hits for `student_commuter` in health profiles and `Student-t` copulas in `neural_quantile_correction_v2`).

Existing experiments covered:
- `option_c_hourly_hr`, `hourly_hr_specialist`, `ablation_window_opt`, `tier1_expansion_and_pruning`: dataset recovery, feature pruning, windowing, boosting/specialist sweeps.
- `final_regional_adaptive_hr`: regional partial-pooling / residual-logit adaptation (note: heavy regional splitting `R2` *hurt* Non-Delhi `AP` from `0.6913 → 0.6690`).
- `final_error_correction_ranking`: cross-fitted FN-rescue (`E1`), FP-veto (`E2`), pairwise ranking (`E4`), and meta-error residual-logit (`E6`) — verdict `NO_SIGNIFICANT_IMPROVEMENT` (`E6` lost net TP despite `+0.0024` AP).
- `final_92acc_investigation`, `final_consolidation_reg_3class`: ordinal/3-class calibration and consolidation.
- `hybrid_neural_atmospheric_intelligence`, `neural_quantile_correction_v2`, `station_level_trajectory_ssl`, `gfs_2023_2024_option1`, `gefs_aerosols_2023_2024`, `noaa_gfs_chemistry_pilot`, `final_predictive_information_discovery`: neural/graph/SSL/GFS/GEFS pilots.
- `op_reliability_research`: fallback/backup reliability and age-gated persistence blending.

**Conclusion:** **Teacher–student KD / LUPI from privileged `V3.8.1_2300_Clean` into a strictly live-compatible student is genuinely unexplored** in this repository and does not repeat previously failed rescue/veto, uniform-ensemble, ranking, or regional-splitting experiments.

---

## 2. Teacher Ceiling vs. Operational Student Baseline (Items 2, 7, 8)

Identical evaluation split: **`Test All 2025–2026` (`N = 15,429`, `HR_Pos = 449`)** from `AirSeva/reports/v38_opt/v38_model_comparison.csv` and `AirSeva/reports/v39_opt/v39_model_comparison.csv` (and `v39_rt_operational_comparison.csv`).

| Metric | Teacher: `V3.8.1_2300_Clean` (`P85`, `252` feats) | Current Ops Student: `V3.9_RT_Snapshot_Hybrid` (`143` feats) | Gap (`V3.8.1 − V3.9_RT`) | Realistic KD Target? |
|---|---:|---:|---:|---|
| **`R²`** | **`0.8425`** | `0.8050` | **`+0.0375`** | **Yes** — realistic partial recovery (~`0.818–0.830` target to beat `S0`) |
| **`RMSE`** | **`25.44`** | `28.30` | **`−2.86`** | **Yes** — primary regression regularization payoff |
| **`MAE`** | **`14.44`** | `16.52` | **`−2.08`** | **Yes** — smoother tails & fewer extreme errors |
| **`Accuracy` (3-class)** | **`89.77%`** | `88.01%` | **`+1.76 pp`** | **Yes** — category-boundary stabilization |
| **`Balanced Accuracy`** | **`80.24%`** | `73.80%` | **`+6.44 pp`** | **Yes** — soft teacher logits carry boundary density |
| **`Macro F1`** | **`83.20%`** | `77.82%` | **`+5.38 pp`** | **Yes** — minority Very Poor/Severe separation |
| **`HR Precision`** | `84.64%` | **`87.34%`** | `−2.70 pp` | Maintain `≥85%` constraint strictly |
| **`HR Recall`** | **`62.58%`** | `44.54%` | **`+18.04 pp`** | **Partial only** — *cannot* exceed teacher ceiling! |
| **`PR-AUC`** | **`0.7985`** | `0.7461` | **`+0.0524`** | **Yes** — ranking variance reduction via soft targets |
| **`Sensitive Recall`** | **`94.21%`** | `93.10%` | `+1.11 pp` | Preserve / maintain `≥93%` |
| `FP / FN` (`V3.9_RT`) | — | `29 / 249` (`TP = 200`) | — | — |

Additional teacher slices (`v38_model_comparison.csv`):
- **`V3.8.1` `P90` operating point (`t_general_p90 = 0.745`):** `HR Prec = 91.60%`, `HR Rec = 48.55%`, `BalAcc = 75.77%`, `Macro F1 = 80.31%`.
- **`Unseen-12B` (`N = 7,993, HR = 194`):** `R² = 0.8301`, `RMSE = 24.88`, `Acc = 88.56%`, `HR Prec = 77.27%`, `HR Rec = 52.58%`, `PR-AUC = 0.7414`.
- **`Sep–Nov 2026` (`N = 1,550, HR = 21`):** `V3.8.1` `R² = 0.8543, RMSE = 19.02, PR-AUC = 0.8792` vs `V3.9_RT` `R² = 0.8220, RMSE = 21.02, PR-AUC = 0.8461`.

> **Critical Scientific Constraint on Item 7 (`80–85%` Recall @ `≥85%` Precision):**  
> Distillation transfers the conditional distribution learned by the teacher; it **does not create new atmospheric predictors** missing at inference time. Because `V3.8.1_2300_Clean` itself attains only **`62.58%` recall at `84.64%` precision** (`PR-AUC = 0.7985`), and even the 13-model union across prior research failed to hit `80–85%` at `≥85%` precision, **a student distilled from `V3.8.1` cannot scientifically be expected to achieve `80–85%` recall at `≥85%` precision**. Setting that as the acceptance criterion would almost guarantee another false-negative disappointment. The scientifically defensible objective for `V3.8.2_Live_Adaptive` is **closing a meaningful, statistically significant fraction of the `V3.9_RT → V3.8.1` gap** (on `R²`, `RMSE`, `MAE`, `PR-AUC`, `BalAcc`, `Macro F1`, `Acc`, and `HR Recall @ P ≥ 85%`) *over an identical hard-label student `S0`*.

---

## 3. Feature Schema Audit & Student Inference Contract (Item 3)

Direct inspection of the frozen production joblib bundles verified:

| Model Bundle | Feature Count | Frozen Thresholds / Uncertainty |
|---|---:|---|
| `AirSeva/reports/v38_opt/v38_2300_bundle.joblib` (`v3.8.1_2300_clean`) | **`252`** | `t_general = 0.57`, `t_general_p90 = 0.745`, `t_sensitive = 0.025`, `conformal_q80_width = 23.14`, `conformal_q90_width = 37.36`, `platt_calibrators = list` |
| `AirSeva/reports/v39_opt/v39_rt_hybrid_bundle.joblib` (`v3.9_rt_snapshot_hybrid`) | **`143`** | `t_general = 0.705`, `t_sensitive = 0.045`, `platt_calibrators = None`, `SplitConformalIntervalCalibrator` |
| `AirSeva/reports/v38_opt/v38_ops_live_bundle.joblib` (`v3.8.1_ops_clean`) | **`99`** | `t_general = 0.33`, `t_sensitive = 0.12` |

- **Exact schema overlaps:**
  - `V3.8.1 ∩ V3.9_RT = 30` shared columns (`city_id`, `elevation_m`, `latitude`, `longitude`, `v38_basin_id`, `doy/month sin/cos`, `v38_is_diwali_window`, `fc_t1_*` NWP variables, `v38_fc_{rh,temp,ws}_eve_*`, and `fire_*` FIRMS counts/FRP).
  - `V3.9_RT ∩ V3.8.1_Ops = 99` (`V3.9_RT` is a **strict superset** of `V3.8.1_Ops`, adding `44` `rt_*` real-time CPCB snapshot features).
- **222 privileged teacher-only features** unavailable reliably at live inference today: hourly CAAQM kinetics `00–22 IST`, per-station `≥11h` IQR, ground CAAQM meteorology (`v38_gmet_*` — recall Open-Meteo `WS mean` has `+4.21 km/h, r = +0.060` non-equivalent bias), lagged ERA5 BLH (`v38_era5_blh_eve_lag5`), historical spatial peer lags (`sp_*`), `AQI/PM/gas` multi-day lags, and `cls_*` flags.
- **Strictly live-feasible student input contract for `V3.8.2_Live_Adaptive`:**
  1. `rt_*` CPCB snapshot features (subject to documented `OGD` provisional sub-index caveat and `79.6 min` median publication lag).
  2. Verified `fc_t1_*` Open-Meteo NWP + `v38_fc_*_eve_*` diurnal-collapse terms (`100%` historical coverage `2022–2026`).
  3. Pruned `cams_*` / `cm_*` atmospheric features (note `CAMS AQI` carries `+71.00` bias and `CAMS PM10` `r = +0.351`; keep only features surviving train-only collinearity/missingness pruning — see §6).
  4. `fire_*` **masked/flagged for live availability** (note `fire_upwind_frp` is **`0.0%` in `2026`** inside `optc_full_27c.parquet` — verify live FIRMS feed reliability before hard-requiring it!).
  5. Calendar / geo priors (`city_id`, `v38_basin_id`, `elevation_m`, `doy/month sin/cos`, `v38_is_diwali_window`).
  6. Explicit **missingness & snapshot-age indicators** (`age_hours`, `is_stale`, feature-group masks).
  7. **No** Open-Meteo weather proxies relabeled as CAAQM `v38_gmet_*`, **no** delayed ERA5 BLH, and **no** `h=23` leakage.

*(Future synergy — **Delayed-Teacher LUPI**: once `≥60–365` days of live Zstd OGD + `bg292` Parquet accumulate via `com.airseva.collector`, `XKDR`'s ~35-day-delayed raw hourly concentrations + 8 ground met variables can act **offline as the privileged teacher** for a truly live-native OGD student, eliminating the OGD-vs-CAAQM train/serve mismatch!)*

---

## 4. Leakage-Free Chronological OOF Teacher Predictions (Item 4)

- **What already exists on disk:** `AirSeva_Private_Research_Archive/experiments/final_error_correction_ranking/data/oof_baseline_2017_2023.parquet` (`49,794 × 19`, `2.5 MB`, Zstd) stores **strict expanding-window chronological OOF predictions (`2017–2023`, 7 folds)** generated with the exact `252`-feature `V3.8.1` schema (`p_cb`, `p_hgb`, `p_pm25_gt120`, `r_pred`, `q15`, `q85`, `sig_r`, `p_exc_r`, `p_base`).
- **What is missing:** It does **not** include `OOF-2024`, `q50`, 3-class soft probabilities (`Good/Mod`, `Poor/VP`, `Severe`), or `PM2.5/PM10` residual targets. Moreover, the frozen `v38_2300_bundle.joblib` itself must **never** be used to score its own training years (`≤2023`) as teacher labels (that would inject severe in-sample overfitting bias into the student!).
- **Required clean teacher-generation protocol (if approved):**
  1. Fit an isolated expanding-window `252f` teacher replica strictly using `year < k` for each target fold `k ∈ {2022, 2023, 2024}` (leaving frozen `v38_2300_bundle.joblib` completely untouched).
  2. Emit soft regression (`r_pred_oof`, `q15/q50/q85_oof`, `sig_r_oof`), binary HR probability (`p_hr_oof`, logit), 3-class soft probabilities, and auxiliary `p_pm25_gt120_oof`.
  3. Keep `Dev 2025–2026` strictly held out from both teacher OOF fitting and student training (acknowledging prior multi-phase inspection of `Dev 2025–2026`, so prospective evaluation remains mandatory before any promotion).
  4. Verify zero temporal overlap between `teacher_train_years` and `student_fold_year` and run an exact-timestamp leakage assertion.

---

## 5. Controlled Fair Comparison Matrix (Item 5)

To isolate whether distillation *itself* adds value (rather than feature engineering, architecture changes, or extra capacity), every student must share **identical live-feasible features, identical training/validation/test rows, identical hyperparameter budget, and identical validation-selected thresholds**:

| Arm | Description | Supervision | Role |
|---|---|---|---|
| **`V3.9_RT` (frozen)** | Existing production operational model (`143f`) | Hard labels (original) | Production reference |
| **`S0_Direct` (control)** | Same compact student architecture & features as `S1–S3` | **Hard labels only** (`α = 0`) | **Mandatory fair baseline** |
| **`S1_Reg_KD`** | Identical student | Hard `Tomorrow_AQI` + teacher OOF `r_pred` & residual/uncertainty (`α ∈ {0.25, 0.5}`, tuned on `Val-Opt` only) | Tests regression variance reduction |
| **`S2_Cls_KD`** | Identical student | Hard `y_hr` / 3-class + temperature-scaled soft teacher logits (`T ∈ {1.5, 2, 4}`, `α` tuned on `Val-Opt` only) | Tests boundary & PR-AUC ranking gain |
| **`S3_MultiTask_KD`** | Identical student | Combined regression + 3-class + HR soft targets + `SplitConformal` intervals (`q80/q90`) | Full `V3.8.2_Live_Adaptive` candidate |
| **`V3.8.1_2300` (frozen)** | Privileged `252f` teacher | Hard labels (frozen) | Upper reference ceiling (never modified) |

**Statistical gating:** Paired day-block bootstrap `95% CIs` of **`(S_k − S0_Direct)`** on identical `2025–2026` rows (and separately on `Unseen-12B` and `Sep–Nov 2026`). A candidate only succeeds if its gain over `S0_Direct` is statistically credible without degrading `HR Precision ≥ 85%`, `Sensitive Recall`, or `ECE/Brier`.

---

## 6. Feature Selection, Regional Adaptation, Kinetics & Missing-Data Robustness (Item 6)

- **Feature selection:** Prune collinear/redundant `cams_*` / `cm_*` lags strictly inside training folds (e.g., `|ρ| > 0.95` cluster representatives + permutation importance on validation). Test `fire_*`-off vs `fire_*`-masked given `0.0%` coverage in `2026`.
- **Regional adaptation (avoid repeating failures):** Do **not** repeat `final_regional_adaptive_hr`'s `R2` regional-splitting/upweighting (which significantly hurt Non-Delhi `AP`: `-0.0224`). Instead, limit adaptation strictly to lightweight global-backbone covariates (`v38_basin_id`, `city_id`, city climatology prior, or empirical-Bayes Platt shrinkage `κ` tested only if `S3` beats `S0`).
- **Pollution kinetics:** Include *only* kinetics computable at live inference from `rt_*` snapshot lags and forecast trajectories (`v38_fc_{rh,temp,ws}_eve_*`, `cams_AQI_diff*` if live-reliable); exclude `v38_*_00_22` ground hourly curvature/IQR/trapping kinetics unless a delayed-teacher LUPI phase uses them strictly as *training-time teacher* features.
- **Missing-data robustness:**
  - Include explicit feature-group missingness indicators and `obs_age_hours`.
  - Apply structured **feature-group dropout** during student training (randomly masking `rt_*`, `cams_*`, or `fire_*` groups) so the student degrades gracefully during real API outages rather than relying blindly on one brittle source.
  - Pair with the `op_reliability_research` age-gated persistence regression blend **only as a separate backup-path regression benchmark** (keeping classification probabilities calibrated independently).

---

## 7. Historical Data Coverage Audit & Research vs. Live Labeling (Items 9, 10, 11)

Verified directly from `AirSeva_Private_Research_Archive/experiments/option_c_hourly_hr/data/optc_full_27c.parquet` (`79,250 × 488`):

| Year | Rows (`N`) | `HR` (`>300`) | `v38_aqi_00_22` | `v38_gmet_ws_00_22` | `fire_upwind_frp` | `v38_era5_blh_eve_lag5` | `AQI_lag_1` | `fc_t1_wind_mean` | `v38_cams_aqi_t0` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2015 | 2,145 | 374 | 97.4% | 99.1% | 100.0% | 99.6% | 96.2% | **0.0%** | **0.0%** |
| 2016 | 3,083 | 563 | 95.3% | 94.2% | 100.0% | 100.0% | 93.4% | **0.0%** | **0.0%** |
| 2017 | 3,316 | 548 | 96.3% | 90.7% | 100.0% | 100.0% | 94.8% | **0.0%** | **0.0%** |
| 2018 | 5,526 | 772 | 96.7% | 93.2% | 100.0% | 100.0% | 94.6% | **0.0%** | **0.0%** |
| 2019 | 6,865 | 619 | 97.1% | 94.9% | 100.0% | 100.0% | 95.8% | **0.0%** | **0.0%** |
| 2020 | 8,634 | 459 | 97.4% | 91.7% | 100.0% | 100.0% | 96.2% | **0.0%** | **0.0%** |
| 2021 | 8,419 | 473 | 97.2% | 88.2% | 100.0% | 100.0% | 96.2% | **0.3%** | **0.0%** |
| **2022** | **8,592** | **398** | 97.6% | 92.5% | 100.0% | 100.0% | 96.8% | **100.0%** | **40.3%** |
| **2023** | **8,442** | **432** | 97.4% | 93.8% | 100.0% | 100.0% | 96.4% | **100.0%** | **100.0%** |
| **2024** | **8,513** | **387** | 98.3% | 98.1% | 100.0% | **50.1%** | 97.8% | **100.0%** | **100.0%** |
| 2025 | 8,481 | 332 | 98.8% | 94.6% | 100.0% | 100.0% | 98.2% | 100.0% | 100.0% |
| 2026 | 7,234 | 122 | 97.5% | 90.7% | **0.0%** | 100.0% | 96.5% | 100.0% | 100.0% |

**Sample-size verdict for student training:**
- **NWP-aligned historical window (`2022–2024`):** **`25,547` rows (`1,217` HR)** — sufficient for a compact regularized GBDT/CatBoost KD pilot!
- **Full `NWP + CAMS` aligned window (`2023–2024`):** **`16,955` rows (`819` HR)** — tighter, only 2 seasons; high risk of overfitting to 2023–2024 regimes if evaluated alone.
- **Note on `2024` `v38_era5_blh_eve_lag5`:** `50.1%` coverage (affects teacher feature fold `2024` only; student does not use ERA5 BLH).
- **Note on `2026` `fire_upwind_frp`:** `0.0%` coverage — must be audited/masked so student doesn't degrade on `2026`.
- **Mandatory Historical vs. Live Labeling (Item 10):**
  - Genuine live archived operational OGD data as of `2026-12-29 IST`: **`0` complete `≥16h` live city-days** (collector restored `2026-12-29`, `1` `bg292` Zstd Parquet hour, `3` live forecast-vintage dates).
  - `optc_full_27c.parquet` operational columns are **reconstructed historical research inputs**, *not* genuine live `data.gov.in` OGD snapshots (whose `avg_value` semantics remain provisional pending cross-check against non-stale `XKDR` data).
  - Therefore, **any `V3.8.2_Live_Adaptive` pilot executed now must be labeled strictly as `HISTORICAL_RESEARCH_ONLY` — NOT live validation.** Live-native validation remains blocked until the `≥60`-day pilot / `≥365`-day full collection gates in [LIVE_NATIVE_TRAINING_PLAN.md](file://<PROJECT_ROOT>/docs/LIVE_NATIVE_TRAINING_PLAN.md) are met.

*(Item 11: Zero missing observations fabricated, zero datasets downloaded, zero failed experiments repeated.)*

---

## 8. Production Protection Verification (Item 12)

Re-verified directly during this audit (`2026-12-29 IST`):
- `assert_baseline_checksums_with_db_forensics(...)` against `final_hr_opt/production_baseline_checksums.json`: **`PASSED` (`23/23` immutable model/bundle/report/metadata files exact + `database/airseva.db` SHA-256 `91f6377d3b28efbb4294167a7eec28d09b32d2c09e4029861d9aa2f9473b9c97` matches forensically documented Dec-25 invariant table counts)**.
- `launchctl list | grep -i airseva`: **`- 0 com.airseva.collector`** (healthy, running hourly `:05` + `22:55 IST`).
- Only this read-only audit document (`docs/V382_KD_FEASIBILITY_AUDIT.md`) was added; zero code, model, threshold, DB, or collector files were modified.

---

## 9. Proposed Next Step (Requires Explicit Approval)

If you approve an isolated **historical research pilot** inside `AirSeva_Private_Research_Archive/experiments/v382_kd_pilot/` (zero edits to `AirSeva/` production):
1. Generate clean expanding-window `252f` teacher OOF predictions for `2022–2024` (reusing `oof_baseline_2017_2023.parquet` verification checks, adding `q50`, 3-class probs, and `OOF-2024` without touching `v38_2300_bundle.joblib`).
2. Run the controlled 4-arm comparison (`S0_Direct`, `S1_Reg_KD`, `S2_Cls_KD`, `S3_MultiTask_KD`) on identical live-feasible `2022–2024` student inputs with `fire_*` dropout robustness and train-only `cams_*` pruning.
3. Evaluate strictly on held-out `2025–2026` (`Test All`, `Unseen-12B`, `Sep–Nov 2026`) with paired day-block bootstrap CIs against `S0_Direct`, plus frozen `V3.9_RT` and `V3.8.1_2300` references — explicitly labeled **`HISTORICAL_RESEARCH_ONLY`**.
4. **Revised realistic go/no-go gate:** Promote *only to future shadow logging* (never auto-promote to production) if `S_k` beats `S0_Direct` significantly on `R²` / `RMSE` / `PR-AUC` / `Macro F1` / `BalAcc` while preserving `HR Precision ≥ 85%` and `Sensitive Recall ≥ 93%`. Keep `80–85%` recall strictly off the promotion gate for KD.
