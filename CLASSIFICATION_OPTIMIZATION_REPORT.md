# AirSeva V3 — High-Risk Classification Optimization & Feasibility Report

**Date:** December 15, 2026  
**Scope:** High-Risk Pollution Tier Classification (`Tier 0: AQI <= 100`, `Tier 1: 101–300`, `Tier 2 High-Risk: AQI > 300`) across 25 active XKDR CPCB cities (`2015–2026`).  
**Regression Preservation Guarantee:** The active V3 Regression Ensemble (`v3_regressor_bundle.joblib`, `R² = 0.8386`, `RMSE = 25.76`, `MAE = 14.61`) was preserved untouched throughout all experiments.

---

## Executive Summary & Final Verdict

1. **Are `>= 85%` Precision and `>= 85%` Recall simultaneously achievable on pooled `2025–2026` data?**
   **No.** Across **`91` candidate thresholds (`0.05..0.95` step `0.01`)** on both **V3.0 Baseline** and **V3.1 Optimized** classifiers, **`0` thresholds satisfy both targets simultaneously** on either `2024 Validation` (`N = 5,194`) or `2025–2026 Independent Test` (`N = 15,429`).
   * At **`2.91%` High-Risk test prevalence** (`449 / 15,429`), achieving `Recall >= 85%` (`TP >= 382`) AND `Precision >= 85%` mathematically caps total false positives across `14,980` non-high-risk days at **`FP <= 67` (`FPR <= 0.45%`)**.
   * On `V3.0 Baseline`, the highest Precision at `Recall >= 85%` on Test is **`54.18%`** (`t = 0.09`, `R = 85.08%`), and the highest Recall at `Precision >= 85%` is **`58.13%`** (`t = 0.66`). On `V3.1 Optimized`, those ceiling points are **`52.62%` Precision** at `R = 85.08%` (`t = 0.07`) and **`58.35%` Recall** at `P = 85.34%` (`t = 0.57`).
   * **Regime contrast:** In dense multi-station cities like **Delhi** (`58` stations), V3.0 General ALREADY exceeds the targets (**`87.7%` Precision, `95.8%` Recall**, `136 TP, 19 FP, 6 FN`), whereas smaller/noisier cities (`Gurugram`, `Talcher`, `Thiruvananthapuram`, `Amritsar`, `Chandigarh`) experience unpredictable single-day jumps (`+89..+169 AQI`) and missing 2020–2025 BLH/NWP forecast coverage.
2. **Champion Selection Decision (`champion_promoted = False`):**
   * Feature engineering (`+25` causal weather-dispersion, PM trend, and evening kinetic features) + recency/boundary weighting (`HGB_BoundaryW`) + Logit-Platt calibration + frozen regression exceedance improved **`2024 Val-Cal-Ext` PR-AUC from `0.8041 -> 0.8125`** and **General Best HR-F1 from `73.08% -> 76.11%`** (`+3.03` pts).
   * On **Untouched `2025–2026` Test (`N = 15,429`)**, **`V31_Gen_LogitPlatt` (`t=0.50`)** improved **Precision (`73.56% -> 77.35%`, `+3.79%`)**, **Accuracy (`89.28% -> 89.44%`)**, **Macro F1 (`82.97% -> 83.04%`)**, **`PR-AUC` (`0.8015 -> 0.8020`)**, and reduced **FAR (`0.77% -> 0.59%`, `0.00%` Safe-day false alarms)**, with **`73.95%` P / `73.33%` R** (`0.8316` PR-AUC) on **Fresh 2026 (`N = 7,050`)**. However, Recall shifted `71.27% -> 67.71%`, bootstrap `95%` PR-AUC CIs overlap completely (`[0.7681, 0.8332]` vs `[0.7691, 0.8339]`), and the **Sensitive** candidate dropped Precision (`42.51% -> 39.65%`) due to floor-clipping at `t = 0.05`.
   * Therefore, **the existing V3.0 Champion is preserved cleanly in `artifacts/v3_champion/`**, while V3.1 artifacts (`v31_classifier_bundle.joblib`) and full benchmark tables are saved reproducibly in `reports/classification_opt/`.

---

## 1. Chronological Partitions & Class Distribution Audit

Every partition enforces temporal causality (`no future leakage`) and zero observation overlap:

| Chronological Split | Date Window | Samples (`N`) | Low (`0–100`) | Moderate (`101–300`) | High-Risk (`>300`) | High-Risk Rate | Role |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Train** | `2015-01-01 .. 2023-12-23` | `53,207` | `27,567` (51.81%) | `21,176` (39.80%) | `4,464` | **8.39%** | Model fitting (internal `2023` fold for HPO & early stopping) |
| **Val-Opt** | `2024` odd months `d <= 23` | `3,149` | `1,898` (60.27%) | `1,046` (33.22%) | `205` | **6.51%** | Feature selection, weights & Platt calibration fit |
| **Val-Cal-Ext** | `2024 \ Val-Opt` (`<= 2024-12-30`) | `5,194` | `3,157` (60.78%) | `1,857` (35.75%) | `180` | **3.47%** | Threshold selection `0.05..0.95` & calibration check |
| **Untouched Test (All)** | `2025-01-01 .. 2026-11-07` | `15,429` | `9,943` (64.44%) | `5,037` (32.65%) | `449` | **2.91%** | One-shot independent evaluation |
| ↳ *Test-2025* | `2025-01-01 .. 2025-12-31` | `8,379` | `5,227` (62.38%) | `2,823` (33.69%) | `329` | **3.93%** | Independent year 1 breakdown |
| ↳ *Test-2026 (Fresh)* | `2026-01-01 .. 2026-11-07` | `7,050` | `4,716` (66.89%) | `2,214` (31.40%) | `120` | **1.70%** | Fresh temporal sub-holdout |

Notice the **prior shift** across eras: High-Risk prevalence fell nearly 3x from **`8.39%` (2015–2023)** to **`2.91%` (2025–2026)**.

---

## 2. Task 1 — Baseline Diagnostic Audit & Error Anatomy (`N = 15,429`)

### Verified Metric Denominators & Confusion Matrices (Baseline V3.0)
* **Exact Denominators:** `Positive = Tier 2 (449)`, `Negative = Tier 0 + Tier 1 (9,943 + 5,037 = 14,980)`.
  * **High-Risk Precision** = `TP / (TP + FP_from_Safe + FP_from_Moderate)`
  * **High-Risk Recall** = `TP / 449`
  * **Safe/Moderate False Alarm Rate (`high_risk_fpr_safe_mod`)** = `(FP_from_Safe + FP_from_Moderate) / 14,980`

| Baseline Model | CM `[Low, Mod, High]` Rows=True | TP | FP (Safe + Mod) | FN (Low + Mod) | PR-AUC | ROC-AUC (Bin / Macro) | Safe-Only FAR | Mod-Only FAR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **V3.0 General (`t=0.35`)** | `[[9275,667,1], [743,4180,114], [22,107,320]]` | `320` | `115` (`1 + 114`) | `129` (`22 + 107`) | **0.8015** | `0.9792 / 0.9680` | `0.01%` | `2.26%` |
| **V3.0 Sensitive CB (`t=0.15`)** | `[[9079,840,24], [610,3902,525], [16,27,406]]` | `406` | `549` (`24 + 525`) | `43` (`16 + 27`) | **0.7988** | `0.9804 / 0.9655` | `0.24%` | `10.42%` |

### Error Anatomy Insights
* **General False Positives (`115`):** Today's median AQI is **`306.1`** while tomorrow drops sharply to **`252.7`** (`delta median = -56.1`, mean `-62.1`). Top cities: `Gurugram (38)`, `Talcher (22)`, `Delhi (19)`. **`79.1%` (`91/115`) occur in Winter.**
* **General False Negatives (`129`):** **`75.2%` sit within `±25` of `300` (`tomorrow median = 310.3`)** surging from `today median = 225.7` (`delta median = +89.0`, `60.5%` from `<250` today). Top misses: `Gurugram (30)`, `Talcher (20)`, `Thiruvananthapuram (12)`, `Chandigarh (11)`, `Amritsar (8)`, `Visakhapatnam (8)`.
* **Seasonal Split (`V3.0 General` Precision / Recall):** `Post-Monsoon`: `86.3% / 80.7%`; `Winter`: `70.3% / 77.9%`; `Summer`: `69.6% / 34.0%`; `Monsoon`: `25.0% / 5.9%`.
* **City Contrast:** `Delhi` (`N=670, Pos=142`) achieves **`87.7%` P / `95.8%` R**, whereas `Gurugram` (`Pos=133`) gets `73.0% / 77.4%` (`125` Sensitive FPs) and `Talcher` (`Pos=47`) gets `55.1% / 57.4%`.

Diagnostic Plots: [cls_baseline_pr_roc_curves.png](reports/figures/cls_baseline_pr_roc_curves.png), [cls_baseline_confusion_error_anatomy.png](reports/figures/cls_baseline_confusion_error_anatomy.png)

---

## 3. Task 2 — Threshold Feasibility Sweep (`0.05..0.95`, step `0.01`)

Full sweep CSVs: [baseline_threshold_sweep_005_095.csv](reports/classification_opt/baseline_threshold_sweep_005_095.csv) & [task4_val_cal_ext_threshold_sweep.csv](reports/classification_opt/task4_val_cal_ext_threshold_sweep.csv).

| Split & Baseline Model | Feasible (`P>=85% & R>=85%`) | Best HR-F1 Point | Best Precision at `Recall >= 85%` | Best Recall at `Precision >= 85%` |
| :--- | :---: | :--- | :--- | :--- |
| **Val-Opt (`N=3,149`) — Gen** | `0 / 91` | `77.60` (`P=73.68, R=81.95 @ t=0.33`) | `P=68.09%, R=85.37% @ t=0.22` | `R=61.46%, P=85.71% @ t=0.64` |
| **Val-Cal (`N=2,885`) — Gen** | `0 / 91` | `71.82` (`P=72.22, R=71.43 @ t=0.38`) | *None achieved* (`max R=84.6%`) | `R=57.14%, P=85.25% @ t=0.62` |
| **Val-2024 All (`N=8,365`) — Gen** | `0 / 91` | `75.87` (`P=75.77, R=75.97 @ t=0.38`) | `P=61.15%, R=85.01% @ t=0.17` | `R=61.50%, P=85.61% @ t=0.62` |
| **Val-2024 All — Sen CB** | `0 / 91` | `74.90` (`P=77.93, R=72.09 @ t=0.80`) | `P=64.45%, R=85.27% @ t=0.54` | `R=58.66%, P=86.31% @ t=0.89` |
| **Test-All (`N=15,429`) — Gen** | `0 / 91` | `72.88` (`P=77.44, R=68.82 @ t=0.42`) | `P=54.18%, R=85.08% @ t=0.09` | `R=58.13%, P=85.86% @ t=0.66` |

---

## 4. Task 3 — Causal Feature Engineering & Validation Ablation

Implemented in [`src/v3_cls_features.py`](src/v3_cls_features.py) with exact single-row online/replay parity. Evaluated using identical HistGB + CatBoost base models (`Train-2023` early stopping, zero test contact). Full CSV: [feature_ablation_results.csv](reports/classification_opt/feature_ablation_results.csv).

| Feature Configuration | Features | Val-Opt PR-AUC | Val-Cal-Ext PR-AUC | Val-2024 PR-AUC | Val-2024 MF1 (@0.35) | Val-2024 HR-F1 (@0.35) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Features** | `225` | `0.8659` | `0.8031` | `0.8378` | `83.95%` | `74.87%` |
| `+ mom_lags` (48h diff, accel, z-scores) | `232` | `0.8650` | `0.8038` | `0.8378` | `84.04%` | `75.44%` |
| **`+ pm_trends`** (PM2.5/PM10 trends, spatial CV) | `232` | **`0.8672`** | `0.8040` | `0.8388` | `84.06%` | `75.41%` |
| **`+ eve_kinetics`** (22–23h build-up ratios) | `232` | `0.8667` | `0.8030` | `0.8382` | **`84.13%`** | `75.38%` |
| `+ thresh_streaks` (dist to 300, consec >300) | `235` | `0.8653` | `0.8024` | `0.8370` | `83.83%` | `74.81%` |
| **`+ wx_seasons`** (stagnation, RHxPM2.5, Train priors) | `236` | `0.8670` | **`0.8055`** | **`0.8399`** | `83.95%` | `75.10%` |
| `All New` (all 5 families) | `267` | `0.8626` | `0.8035` | `0.8364` | `83.93%` | `75.00%` |
| **`All minus thresh_streaks`** | `257` | `0.8663` | `0.8047` | `0.8394` | `84.12%` | **`75.80%`** |

*Ablation Conclusion:* Hard threshold-distance & streak counts (`thresh_streaks`) slightly overfit `2015–2023` higher-prevalence cutoff rules (`8.39%` vs `3.47%–4.63%`), degrading generalization. **`wx_seasons` + `pm_trends` + `eve_kinetics` (`250` features)** delivered consistent positive gains across `Val-Opt` and `Val-Cal-Ext`.

---

## 5. Task 4 & Task 5 — Validation Model Search, Independent Evaluation & Bootstrap 95% CIs

### Task 4 Validation Model Leaderboard (`Val-Opt N=3,149` + `Val-Cal-Ext N=5,194`)
Full table: [task4_model_comparison_val2024.csv](reports/classification_opt/task4_model_comparison_val2024.csv).
* Best Optuna 2023-CV single models: Binary HistGB (`0.8764`), Binary XGBoost (`0.8741`, loaded via sklearn's `libomp` for benchmarking), Binary CatBoost (`0.8716`).
* Recency + Boundary Weighted HGB (`HGB_Binary_BoundaryW`) lifted `Val-2024 Best HR-F1` to **`77.00%`** (`Val-Cal-Ext PR-AUC = 0.8125`).
* Combining `HGB_BoundaryW (0.35) + CB_Binary_Opt (0.15) + Multiclass (0.15) + Frozen V3 Regressor Gaussian Exceedance P(>300) (0.35)` (**`Portable_RegHybrid_Blend`**) reached the highest **`Val-2024 PR-AUC = 0.8443`** (outperforming XGBoost hybrid `0.8420`, without needing Homebrew `libomp` at runtime).

### Task 5 Independent Evaluation on Untouched `2025–2026` Test (`N = 15,429, Pos = 449`)
Full table: [task5_model_comparison_test.csv](reports/classification_opt/task5_model_comparison_test.csv).

| Model (Threshold Selected Strictly on `Val-Cal-Ext`) | Thr | Acc % [95% CI] | Macro F1 % [95% CI] | HR Prec % [95% CI] | HR Recall % [95% CI] | HR F1 % | PR-AUC [95% CI] | FAR (Safe+Mod) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline V3.0 General** | `0.35` | `89.28` [88.8–89.8] | `82.97` [81.7–84.1] | `73.56` [69.5–77.7] | `71.27` [67.1–75.4] | `72.40` | `0.8015` [.768–.833] | `0.77%` (`0.01%` Safe) |
| **V3.1 HGB BoundaryW** (`250` feats) | `0.35` | `89.41` | **`83.13`** | `74.59` | `70.60` | **`72.54`** | `0.7942` | `0.72%` (`0.03%` Safe) |
| **V3.1 Gen Raw Hybrid** | `0.38` | `89.42` [88.9–89.9] | `82.94` [81.7–84.1] | `76.77` [72.7–80.8] | `67.71` [63.3–72.1] | `71.95` | `0.8020` [.769–.834] | `0.61%` (`0.00%` Safe) |
| **V3.1 Gen Logit-Platt** | `0.50` | **`89.44`** [88.9–89.9] | `83.04` [81.8–84.2] | **`77.35`** [73.4–81.3] | `67.71` [63.3–72.1] | `72.21` | `0.8020` [.769–.834] | **`0.59%`** (`0.00%` Safe) |
| **Baseline V3.0 Sensitive CB** | `0.15` | `86.77` [86.2–87.3] | `76.61` [75.4–77.7] | **`42.51`** [39.5–45.6] | `90.42` [87.7–93.2] | `57.83` | `0.7988` [.767–.831] | `3.66%` (`0.24%` Safe) |
| **V3.1 Sensitive CostBlend** | `0.05` | `86.79` [86.3–87.3] | `75.66` [74.5–76.8] | `39.65` [36.8–42.7] | **`90.87`** [88.2–93.4] | `55.21` | **`0.8033`** [.771–.835] | `4.15%` (`0.25%` Safe) |

### Fresh 2026 Sub-Holdout (`2026-01-01 .. 2026-11-07`, `N = 7,050`, `Pos = 120`)
* **Baseline V3.0 General (`t=0.35`):** `Acc = 89.82%`, `MF1 = 83.41%`, `P = 69.92%`, `R = 77.50%`, `HR-F1 = 73.52%`, `PR-AUC = 0.8292`, `FAR = 0.58%`.
* **V3.1 Gen Logit-Platt (`t=0.50`):** **`Acc = 89.83%`**, **`MF1 = 83.49%`**, **`P = 73.95%`** (`+4.03%`), `R = 73.33%`, **`HR-F1 = 73.64%`**, **`PR-AUC = 0.8316`**, **`FAR = 0.45%`** (`0` Safe-day FPs).
* **Baseline V3.0 Sensitive (`t=0.15`):** `Acc = 87.79%`, `P = 39.13%`, `R = 90.00%`, `FAR = 2.42%`.
* **V3.1 Sensitive CostBlend (`t=0.05`):** `Acc = 87.77%`, `P = 35.78%`, **`R = 93.33%`**, **`PR-AUC = 0.8308`**, `FAR = 2.90%`.

Plots: [cls_v3_vs_v31_pr_roc_curves.png](reports/figures/cls_v3_vs_v31_pr_roc_curves.png), [cls_v31_confusion_matrices.png](reports/figures/cls_v31_confusion_matrices.png), [cls_ablation_and_tradeoff.png](reports/figures/cls_ablation_and_tradeoff.png).

---

## 6. Recommended Configuration & Reproducibility Artifacts

* **Recommended Deployed Configuration (Active V3.0 Champion Preserved):** Keep `artifacts/v3_champion/v3_classifier_bundle.joblib` (`t_general = 0.35`, `t_sensitive_cost = 0.15`) as the production champion. It retains higher Sensitive Precision (`42.51%` at `90.42%` Recall) and higher General Recall (`71.27%`) within an identical bootstrap uncertainty band (`PR-AUC = 0.8015` vs `0.8020`).
* **Optional Precision-First General Mode (`V31_Gen_LogitPlatt`, `t=0.50`):** Saved at [`reports/classification_opt/v31_classifier_bundle.joblib`](reports/classification_opt/v31_classifier_bundle.joblib) — recommended if an operator prioritizes `77.35%` Precision and `0.59%` FAR (`0` Safe-day false alarms).
* **Reproducibility Scripts & Artifacts:**
  * [`scripts/analyze_v3_classification_baseline.py`](scripts/analyze_v3_classification_baseline.py)
  * [`src/v3_cls_features.py`](src/v3_cls_features.py)
  * [`scripts/run_v3_classification_experiments.py`](scripts/run_v3_classification_experiments.py)
  * [`scripts/run_v3_final_cls_eval.py`](scripts/run_v3_final_cls_eval.py)
  * [`reports/classification_opt/task5_task6_final_evaluation.json`](reports/classification_opt/task5_task6_final_evaluation.json)
