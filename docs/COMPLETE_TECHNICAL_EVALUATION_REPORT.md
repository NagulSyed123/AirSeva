# AirSeva V3.12 — Complete Technical Evaluation Report

**Document Type:** Full Transparent Research & Production Evaluation Record  
**Publication Date:** 2026-12-27 IST  
**Active Deployed Champion:** `V3.8.1_2300_Clean` (`champion_replaced = false`)  
**Frozen Shadow Challenger:** `V3.12_Residual_Challenger` *(prospective logging only)*  
**Production SHA-256 Verification:** **`19/19` matched (`all_match = true`)**  
**Research Archive Index:** `AirSeva_Private_Research_Archive/ARCHIVE_INDEX.md`

> **Notice on Public vs. Complete Technical Reporting:**  
> The main **Model Insights (`/evaluation`)** page and GitHub **`README.md`** focus on overall forecasting accuracy, Macro F1, Balanced Accuracy, Precision, `R²`, MAE, RMSE, and ROC-AUC. This **Complete Technical Evaluation Report** publishes **all** individual metrics without omission — including binary, sensitive-profile, and class-wise **recall values**, full confusion matrices (counts and row percentages), calibration scores, regional/seasonal error audits, **unsuccessful experiments**, and scientific limitations.

---

## 1. Executive Summary & Revised Objective Scorecard

After extensive high-risk recall optimization across `16` archived research suites, the `80–85%` General High-Risk Recall target phase was formally closed and replaced with a consolidated objective: build the strongest overall AQI regression and 3-class risk-tier forecasting system while protecting high-risk and sensitive-profile safety heads.

> **Important interpretation notice:**
> - **`R²` is NOT classification accuracy** — `R² = 0.84` measures the share of AQI variance explained relative to the mean.
> - **High-risk pollution events (`>300 AQI`) can be missed**, particularly near the `300 AQI` boundary, during sudden overnight onset episodes, outside Delhi, in summer/monsoon, and for peak ozone events.
> - **`2025–2026` is a repeatedly inspected historical development benchmark**, NOT live prospective performance (`0` verified `≥16h` non-backtest live pairs accumulated yet).

| Revised Target (`23:00 IST → Day +1`) | Best Achieved (`Dev 2025–2026`) | Population | Target Status |
|---|---|---|---|
| **3-Class Accuracy ≥ `92%`** | **`89.81%`** (`C3_Protected_V381T2_Opt01` & `C3_CB384_MultiClass`) | `N=15,715` *(vs `89.28%` baseline, `+0.53 pp, p=0.004`)* | **Not achieved** (`−2.19 pp` gap; `06:00` `91.65%`, `12:00` `93.69%` are shorter same-day horizons) |
| **AQI Regression `R² ≥ 0.90`** | **`0.8411`** (`R_Ens_Simplex_RMSE`, recovered) / **`0.8457`** (`V3.12`, frozen) | `N=15,715` / `N=15,429` | **Not achieved** at `23:00 IST` *(same-day `06:00`: `0.9023`; `12:00`: `0.9443`)* |
| **Macro F1 ≥ `85%`** | **`83.22%`** (`C3_Stack_ValCal_MacroF1`) / **`83.49%`** (`V3.12`, frozen) | `N=15,715` / `N=15,429` | **Not achieved** (`−1.51` to `−1.78 pp` gap) |
| **Balanced Accuracy ≥ `85%`** | **`86.02%`** (`C3_Stack_BalancedCW`) — *HR Prec collapsed to `56.15%`* / **`83.48%`** (`ValCal_MacroF1`, Prec `71.19%`) | `N=15,715` | Only reached with severe precision loss |
| **High-Risk Precision ≥ `85%`** | **`85.19%`** (`V3.8.1` & `Protected_V381T2_Opt01`), **`85.33%`** (`V3.12` frozen), **`89.74%`** (`RBest_RegMapped`) | `N=15,715` / `N=15,429` | **Met** |
| **Lower MAE & RMSE vs Champion** | `R_Ens_Simplex_RMSE`: **`RMSE 25.53` (`−0.35`), `MAE 14.16` (`−0.53`)**; `R_Ens_Simplex_MAE`: **`MAE 14.07` (`−0.62`)** | `N=15,715` | **Met (statistically significant, `p=0.004–0.012`)** |
| **Protect Sensitive-Profile Recall** | **`93.61%`** (`p_sen ≥ 0.025`, recovered `N=15,715`); **`94.21%`** (`V3.8.1`, frozen `N=15,429`) | Both | **Preserved** |

---

## 2. Population Separation (NEVER Mix These Benchmarks!)

| Benchmark Snapshot | Samples (`N`) | HR (`>300 AQI`) | Prevalence | Cities | Role |
|---|---:|---:|---:|---:|---|
| **Frozen Dev Benchmark (`V3.8.1/V3.9/V3.12`)** | `15,429` | `449` | `2.91%` | `25` | Original production artifact reports (`v38_evaluation_report.json`, `v312_res_summary.json`, `v39_task6_morning_intraday_audit.json`) |
| **Frozen `Unseen-12B` (`V3.8.1/V3.12`)** | `7,993` | `194` | `2.43%` | `12` | Disjoint city holdout in frozen reports |
| **Recovered Dev Benchmark (`Option C` → Final Consolidation)** | `15,715` | `454` | `2.89%` | `25` | Recovered `182.28M` hourly panel (`Tier 0 ≤100`: `10,165` / `64.68%`; `Tier 1 101–300`: `5,096` / `32.43%`; `Tier 2 >300`: `454` / `2.89%`) |
| **Recovered `Unseen-12B`** | `8,036` | — | — | `12` | Recovered holdout companion |
| **Strict-`t-1` Daily Panel (`ablation_window_opt`, `final_hr_opt`)** | `15,321` | `451` | `2.94%` | `26` | Pre-recovery daily-only research panel (`164/252` hourly features absent) |
| **Live Prospective Verification (`is_backtest=0`)** | **`0` verified** (`25` pending) | — | — | `25` | Separate live shadow ledger requiring `≥16` distinct observed IST hours/day |

---

## 3. Frozen Production Model Baseline (`N = 15,429`, `HR = 449`)

| Model / Role | Horizon | Features | R² | RMSE | MAE | Skill vs Persist | Acc % | Bal Acc % | Macro F1 % | HR Prec % | HR Rec % | Sens Rec % | PR-AUC | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`V3.8.1_2300_Clean`** (Active Champion) | `23:00 → Day +1` | `252` | `0.8425` | `25.44` | `14.44` | `+20.49%` | `89.77%` | `80.24%` | `83.20%` | `84.64%` | **`62.58%`** | **`94.21%`** | `0.7985` | `0.9787` |
| **`V3.12_Residual_Challenger`** (Shadow) | `23:00 → Day +1` | `252+126 Δ` | `0.8457` | `25.18` | `14.22` | N/R | `89.80%` | `80.55%` | `83.49%` | `85.33%` | **`63.47%`** | **`93.10%`** | `0.8040` | `0.9789` |
| **`V3.9_0600_Clean`** (Morning)* | `06:00 → Same Day` | `377` | `0.9023` | `20.04` | `11.20` | `+37.37%` | `91.65%` | `84.66%` | `86.79%` | `86.83%` | **`71.94%`** | **`92.65%`** | `0.8730` | N/R |
| **`V3.9_1200_Clean`** (Midday)* | `12:00 → Same Day` | `465` | `0.9443` | `15.13` | `8.19` | `+52.71%` | `93.69%` | `88.99%` | `90.34%` | `89.60%` | **`80.62%`** | **`93.10%`** | `0.9280` | N/R |

*\*Same-day `06:00` and `12:00 IST` models observe overnight/morning readings unavailable at `23:00 IST` and cannot be equated with next-day forecasting. Persistence Day +1 RMSE = `31.99` (`R²=0.7509`).*

---

## 4. Final Consolidation — Regression Leaderboard (`Dev 2025–2026`, `N = 15,715`)

All `CB384_*` models trained strictly on **`Train ≤ 2023-12-30` (`N=54,999`, `384` causal features + `City`)** with early stopping on odd `2024` months (`Val-Opt`). Ensemble weights & empirical-Bayes `(Region, Season)` residual bias correction fitted **strictly on `Val-Opt` (odd `2024`)**.

| Model | Val-24 R² | Dev R² | Dev RMSE | Dev MAE | Dev Bias | MAE `0–100` | MAE `301–500` | Bias `301–500` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`R_Ens_Simplex_RMSE`** | `0.8890` | **`0.8411`** | **`25.53`** | `14.16` | `-0.40` | `8.98` | `55.07` | `-48.55` |
| **`R_Ens_RMSE_RegBias`** *(Val-Opt selected)* | **`0.8894`** | `0.8408` | `25.56` | `14.26` | `+0.44` | `9.16` | `54.59` | `-47.81` |
| **`R_Ens_Simplex_MAE`** | `0.8886` | `0.8402` | `25.60` | **`14.07`** | `-0.82` | `8.82` | `54.72` | `-48.29` |
| `R_Ens_Ridge_TailAware` | `0.8878` | `0.8400` | `25.62` | `14.43` | `+0.68` | `9.49` | `53.69` | `-49.47` |
| `CB384_RMSE_lin` | `0.8850` | `0.8372` | `25.84` | `14.74` | `+0.38` | `9.68` | `54.83` | `-47.09` |
| **`V3.8.1` (Deployed Baseline)** | `0.8849` | `0.8368` | `25.88` | `14.69` | `+1.44` | `9.65` | `53.46` | `-44.69` |
| `CB384_MAE_lin` | `0.8832` | `0.8346` | `26.05` | `14.23` | `-1.71` | `8.73` | `54.94` | `-47.63` |
| `CB384_RMSE_log1p` | `0.8833` | `0.8342` | `26.08` | `14.27` | `-2.07` | **`8.63`** | `61.09` | `-52.21` |
| `R_PureNeural_Ens` *(0% GBDT)* | `0.8817` | `0.8289` | `26.49` | `14.93` | `-1.59` | `9.49` | `55.59` | `-48.94` |
| `M4_q50` | `0.8763` | `0.8236` | `26.90` | `15.27` | `-2.76` | `9.58` | `61.44` | `-54.81` |
| `M3_q50` | `0.8793` | `0.8234` | `26.92` | `15.03` | `-3.70` | `9.29` | `60.36` | `-54.16` |
| `M1_q50` | `0.8787` | `0.8216` | `27.06` | `15.18` | `-1.56` | `9.60` | `59.29` | `-54.15` |
| `M3_CPCB_q50` | `0.8687` | `0.8157` | `27.50` | `15.38` | `-5.02` | `9.88` | `51.95` | `-45.88` |
| `M4_CPCB_q50` | `0.8660` | `0.8138` | `27.64` | `15.46` | `-4.85` | `9.94` | `54.40` | `-50.16` |
| `T1_Traj_q50` *(8×3h Transformer)* | `0.8644` | `0.8077` | `28.09` | `16.19` | `+0.31` | `10.87` | `48.48` | `-37.71` |
| `T2_Traj_q50` *(8×3h TCN)* | `0.8606` | `0.8046` | `28.31` | `16.50` | `+2.69` | `11.37` | **`46.02`** | **`-34.72`** |
| `StnAgg_Rel` | `0.8580` | `0.7998` | `28.66` | `16.30` | `-0.24` | `10.81` | `56.22` | `-47.36` |
| `Persistence_00_22` | `0.8034` | `0.7385` | `32.79` | `17.62` | `-0.56` | `11.47` | `55.40` | `-42.00` |
| `CB384_Huber25` *(underfit, δ=25)* | `0.6512` | `0.6523` | `37.77` | `20.74` | `-0.46` | `13.21` | `60.27` | `-45.62` |

- **`R_Ens_Simplex_RMSE` weights (`Val-Opt`):** `V3.8.1: 0.4344`, `M1_q50: 0.1363`, `M3_q50: 0.1337`, `CB384_RMSE_log1p: 0.1217`, `CB384_RMSE_lin: 0.0978`, `CB384_MAE_lin: 0.0601`, `CB384_Huber25: 0.0128`.
- **`R_Ens_Simplex_MAE` weights (`Val-Opt`):** `CB384_MAE_lin: 0.3706`, `V3.8.1: 0.3432`, `M1_q50: 0.1317`, `M3_q50: 0.1274`, `StnAgg_Rel: 0.0204`, `CB384_Huber25: 0.0067`.

---

## 5. Final Consolidation — Complete 3-Class Leaderboard (ALL Recall & Class-Wise Metrics Included!)

**Exact AirSeva Risk Tiers (`src/preprocessing.py` `map_risk_tier`):** `0: ≤100` (`10,165`), `1: 101–300` (`5,096`), `2: >300` (`454`). Error decomposition on `V3.8.1`: **`1,459/1,693` (`86.2%`)** of total 3-class errors occur on the **`Tier 0 ↔ Tier 1` (`AQI=100`) boundary**.

| Model | Acc | Macro F1 | Bal Acc | HR Prec | **HR Rec** | **Sens Rec** | **Rec T0** | **Rec T1** | F1 T0 | F1 T1 | F1 T2 | ROC OvR | ROC HR | PR-AUC | Brier | FAR HR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`C3_CB384_MultiClass`** | **`89.81%`** | `83.07%` | `80.22%` | `83.33%` | `62.78%` | `93.61%` | `93.97%` | `83.91%` | `0.9316` | `0.8444` | `0.7161` | **`0.9682`** | `0.9788` | `0.7983` | `0.01141` | `0.374%` |
| **`C3_Protected_V381T2_Opt01`** | **`89.81%`** | `82.87%` | `79.67%` | **`85.19%`** | `60.79%` | `93.61%` | `93.80%` | `84.42%` | `0.9316` | `0.8451` | `0.7095` | `0.9679` | `0.9784` | `0.7935` | `0.01142` | **`0.315%`** |
| **`C3_Protected_E1T2_Opt01`** | `89.80%` | `83.09%` | `80.40%` | `82.71%` | `63.22%` | `93.61%` | `93.80%` | `84.18%` | `0.9316` | `0.8447` | `0.7166` | `0.9681` | `0.9786` | **`0.8050`** | **`0.01107`** | `0.393%` |
| `C3_Stack_ValOpt_Argmax` | `89.72%` | `83.09%` | `81.00%` | `79.62%` | `65.42%` | `93.61%` | `93.77%` | `83.81%` | `0.9311` | `0.8433` | `0.7183` | `0.9674` | `0.9769` | `0.8007` | `0.01131` | `0.498%` |
| `C3_Stack_ValCal_MacroF1` | `89.60%` | **`83.22%`** | `83.48%` | `71.19%` | `74.01%` | `93.61%` | `93.77%` | `82.65%` | `0.9312` | `0.8398` | **`0.7257`** | `0.9674` | `0.9769` | `0.8007` | `0.01131` | `0.891%` |
| `C3_RBest_Plus_V381_t57` | `89.60%` | `82.75%` | `79.65%` | `85.19%` | `60.79%` | `93.61%` | `93.23%` | `84.93%` | `0.9298` | `0.8431` | `0.7095` | `0.9679` | `0.9784` | `0.7935` | `0.01142` | `0.315%` |
| `C3_RBest_RegMapped` | `89.53%` | `81.55%` | `77.51%` | **`89.74%`** | `53.96%` | `93.61%` | `93.23%` | `85.32%` | `0.9298` | `0.8428` | `0.6740` | N/A | N/A | N/A | N/A | `0.183%` |
| `C3_CB384_Ordinal` | `89.49%` | `82.47%` | `80.10%` | `80.06%` | `62.78%` | `93.61%` | `93.37%` | `84.14%` | `0.9296` | `0.8407` | `0.7037` | `0.9679` | `0.9779` | `0.7961` | `0.01155` | `0.465%` |
| **`C3_V381_ChampRef_t57`** *(Base)* | `89.28%` | `82.53%` | `79.56%` | `85.19%` | `60.79%` | `93.61%` | `92.50%` | `85.38%` | `0.9270` | `0.8395` | `0.7095` | `0.9679` | `0.9784` | `0.7935` | `0.01142` | `0.315%` |
| `C3_V381_RegMapped` | `89.23%` | `81.59%` | `77.77%` | `89.29%` | `55.07%` | `93.61%` | `92.50%` | `85.73%` | `0.9270` | `0.8394` | `0.6812` | N/A | N/A | N/A | N/A | `0.197%` |
| `C3_Stack_BalancedCW` | `88.29%` | `80.71%` | **`86.02%`** | `56.15%` | **`83.48%`** | `93.61%` | `90.70%` | `83.89%` | `0.9247` | `0.8253` | `0.6714` | `0.9658` | **`0.9804`** | `0.7941` | `0.01706` | `1.940%` |

### Key 3-Class Confusion Matrices (`Actual \ Predicted`: `[≤100, 101–300, >300]`)
- **`C3_V381_ChampRef_t57` (Baseline):** `[[9403, 762, 0], [697, 4351, 48], [21, 157, 276]]`
- **`C3_Protected_V381T2_Opt01`:** `[[9535, 630, 0], [746, 4302, 48], [25, 153, 276]]` *(reduced `0→1` false escalations by `132` while locking exact `276/48` Tier-2 TP/FP!)*
- **`C3_Protected_E1T2_Opt01`:** `[[9535, 630, 0], [746, 4290, 60], [25, 142, 287]]`
- **`C3_CB384_MultiClass`:** `[[9552, 613, 0], [763, 4276, 57], [26, 143, 285]]`
- **`C3_Stack_ValCal_MacroF1`:** `[[9532, 629, 4], [752, 4212, 132], [24, 94, 336]]`
- **`C3_Stack_BalancedCW`:** `[[9220, 936, 9], [534, 4275, 287], [22, 53, 379]]` *(note `287` false Tier-2 alarms!)*

### Paired 7-Day Block Bootstrap 95% CIs (`B = 1,000`, Candidate − `V3.8.1`)

| Comparison | ΔR² [95% CI] | ΔRMSE [95% CI] | ΔAcc pp [95% CI] | ΔMacro F1 pp [95% CI] | ΔBal Acc pp [95% CI] |
|---|---|---|---|---|---|
| **`R_Ens_RMSE_RegBias` + `Protected_V381T2`** | `+0.0041 [+0.0015, +0.0063]` (`p=0.004`) | `-0.32 [-0.51, -0.12]` (`p=0.004`) | **`+0.53 [+0.25, +0.80]`** (`p=0.004`) | **`+0.34 [+0.13, +0.55]`** (`p=0.006`) | `+0.12 [-0.09, +0.32]` (`p=0.246`) |
| **`R_Ens_RMSE_RegBias` + `Protected_E1T2`** | `+0.0041 [+0.0015, +0.0063]` (`p=0.004`) | `-0.32 [-0.51, -0.12]` (`p=0.004`) | **`+0.52 [+0.25, +0.81]`** (`p=0.004`) | **`+0.57 [+0.04, +1.08]`** (`p=0.038`) | **`+0.84 [+0.16, +1.45]`** (`p=0.022`) |
| `R_Ens_RMSE_RegBias` + `Stack_Argmax` | `+0.0041 [+0.0015, +0.0063]` (`p=0.004`) | `-0.32 [-0.51, -0.12]` (`p=0.004`) | `+0.45 [+0.15, +0.73]` (`p=0.008`) | `+0.58 [-0.09, +1.18]` (`p=0.076`) | `+1.46 [+0.64, +2.33]` (`p=0.002`) |
| `R_Ens_RMSE_RegBias` + `Stack_MacroF1` | `+0.0041 [+0.0015, +0.0063]` (`p=0.004`) | `-0.32 [-0.51, -0.12]` (`p=0.004`) | `+0.33 [+0.01, +0.65]` (`p=0.052`) | `+0.77 [-0.10, +1.83]` (`p=0.102`) | `+3.98 [+2.94, +5.10]` (`p=0.002`) |
| `R_Ens_Simplex_MAE` vs `V3.8.1` | `+0.0035 [+0.0008, +0.0059]` (`p=0.012`) | `-0.28 [-0.50, -0.06]` (`p=0.012`) | — | — | — |

---

## 6. Systematic Error Audit of `V3.8.1` (`Val 2024`, `N = 8,491`)

| Group | `n` | R² | RMSE | MAE | Bias | MAE `0–100` | MAE `301–500` | Bias `301–500` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Region: `NCR_Core` | `730` | `0.8792` | `36.46` | `25.90` | `-0.42` | `12.53` | `32.09` | `-19.04` |
| Region: `IGP_Alluvial` | `1,449` | `0.8605` | `30.79` | `21.04` | `+1.89` | `12.21` | `35.71` | `-28.09` |
| Region: `South_Coastal_NE` | `4,168` | `0.8310` | `18.31` | `10.74` | `+0.31` | `8.28` | `58.02` | `-55.36` |
| Region: `West_Arid_Central` | `1,094` | `0.8084` | `25.58` | `16.08` | `+2.05` | `10.03` | `67.46` | `-67.46` |
| Region: `East_Industrial` | `1,050` | `0.8024` | `30.86` | `19.74` | `-0.85` | `11.56` | `53.60` | `-50.70` |
| Season: `Post-Monsoon` | `1,437` | `0.8921` | `29.74` | `18.99` | `+0.41` | `10.71` | `38.16` | `-28.07` |
| Season: `Winter` | `2,148` | `0.8804` | `31.04` | `20.73` | `+3.34` | `11.09` | `32.43` | `-23.17` |
| Season: `Summer` | `2,135` | `0.8041` | `24.26` | `15.07` | `-0.78` | `9.63` | `73.33` | `-72.05` |
| Season: `Monsoon` | `2,771` | `0.7549` | `17.61` | `10.28` | `-0.38` | `8.11` | `198.35` | `-198.35` |

---

## 7. Complete Summary of All 16 Archived Research Experiments (Including Unsuccessful Approaches)

| Suite | Verdict | Key Empirical Finding |
|---|---|---|
| `final_consolidation_reg_3class` | **Consolidated (Not Deployed)** | Significant regression (`+0.0041 R², −0.32 RMSE, −0.62 MAE`) and 3-class (`+0.53 pp Acc, +0.34–0.57 pp Macro F1`) improvements over `V3.8.1`; `92%` Acc / `0.90` `R²` not met at `23:00 IST`. |
| `gefs_aerosols_2023_2024` | **Not Promoted** | `731/731` dates (`2.587 GB`): `CityCal_2023` lifted 2024 `PM2.5 R²` `−0.4332 → +0.4373`; small lift (`V3.8.1` `61.82%→64.16%`, `E1` `65.19%→67.27%` R@P85), all AP CIs cross `0` (`q=0.53–0.94`). `1` late date (`2023-01-20`). |
| `gfs_2023_2024_option1` | **Rejected / Closed** | `731/731` dates (`4.604 GB`): **disproved `11`-date pilot (winner's curse)** — `gfs_shear` flipped sign (`+0.130 → −0.0341`), `CB23_GFS_ALL` `0.8166 < 0.8190`. Highlands sit above `925 hPa`. |
| `noaa_gfs_chemistry_pilot` | **Pilot Only** | Bounded `11`-date `Val 2024` pilot (`~238 MB`); identified GEFS-Aerosols & GEOS-CF `D-1 H12` causal vintage. |
| `station_level_trajectory_ssl` | **Research Challengers** | Delhi `59`-stn aggregation `0.9557 > V3.8.1 0.9518`; `T2_TCN168 TrajCPCB` `AP=0.7971` (`0%` GBDT); `S3_SSL_HybridMT` `0.7845` vs scratch `0.7780`. `129/178` FNs never caught by union of 13 prior models. |
| `neural_quantile_correction_v2` | **Research Challenger (`E1`)** | Fixed `N8a` quantile-head offset/compression defect on Apple M5 MPS; `E1_GrandHybrid_Fixed_Causal` `AP=0.8050`, `M3_GaussCopula` `0.8005`, `O₃>208` `AP=0.4197`. |
| `hybrid_neural_atmospheric_intelligence` | **Superseded by `v2`** | Built `.dl_venv` (`PyTorch 2.8.0` MPS) & neural suite (`ANN/TCN/GRU/Trans/GNN`); diagnosed quantile compression bug fixed in `v2`. |
| `final_predictive_information_discovery` | **Research Ref (`P5a/P7a`)** | Day-A vs Day-B single-feature effect `|d|=0.13–0.29`; pollutant-level copula `P5a` (`0.7998`) & causal ensemble `P7a` (`0.8036, q=0.000`). Live CAMS ADS verified (`84.8s`). |
| `final_error_correction_ranking` | **Unsuccessful** | 7-fold OOF (`49,794` rows): FN rescue (`E1`), FP veto (`E2`), `YetiRank` (`E4c −0.0670 AP`), `E6` residual-logit (`+0.0024, q=0.708`). `NO_SIGNIFICANT_IMPROVEMENT`. |
| `tier1_expansion_and_pruning` | **Not Promoted** | `401` `bg291` stations + stitched upper-air diagnostic; `0/21` `O₃`-dominant HR caught; vintage swap dropped `−0.0051`. |
| `final_regional_adaptive_hr` | **Unsuccessful** | Delhi `89.44% R` vs Non-Delhi `47.76% R`; `R2` transfer hurt ND (`−0.0224`); `0` BH-FDR sig gains vs `V3.8.1`. |
| `option_c_hourly_hr` | **Not Promoted** | Recovered `182.28M` hourly rows + `5.46M` FIRMS fires; `S8c` `AP=0.7994`; max oracle `P@R≥80% = 62.01%`. |
| `op_reliability_research` | **Zero-Retrain Proposals** | Age-gated persistence fallback (`−4.43` RMSE at `k=0`); heteroscedastic/Mondrian conformal (`−18.8` width, `+14–21 pp` HR coverage); diagnosed macOS TCC `launchd` blocker. |
| `ablation_window_opt` | **Unsuccessful** | `187` strict-`t-1` daily runs; proved `79%–93%` HR prevalence drop is pure temporal shift; `2022-08+` CAMS-only models collapsed to `0.00%` recall under simulated CAMS outage. |
| `hourly_hr_specialist` | **Superseded** | Cleanly halted pre-recovery when hourly parquets were absent. |
| `final_hr_opt` | **Unsuccessful** | Stages A–G daily experiments; proved `V3.9_2300_Clean` overfit `Val 2024` (`0.9671 → 0.7955`). |

---

## 8. Final Model Recommendation & Deployment Readiness

1. **Retain `V3.8.1_2300_Clean` as Active Production Champion (`champion_replaced = false`).**
   - Although `R_Ens_Simplex_RMSE` (`+0.0043 R²`), `R_Ens_RMSE_RegBias` (`+0.0041 R²`, `p=0.004`), `C3_Protected_V381T2_Opt01` (`+0.53 pp Acc`, `p=0.004`), and `C3_Protected_E1T2_Opt01` (`+0.52 pp Acc, +0.57 pp Macro F1`) deliver genuine, statistically significant improvements on the repeatedly inspected `2025–2026` development benchmark, **none should auto-replace the frozen champion without prospective live validation (`≥16h` completeness gate, `is_backtest=0`)**.
   - Operational deployment of the consolidated ensemble would also bundle multiple CatBoost + PyTorch MPS checkpoints (`>250 MB` RAM increase vs single `V3.8.1`), whereas production hosting targets `≥2 GB` RAM (`WEB_CONCURRENCY=1`).
2. **Keep `V3.12_Residual_Challenger`, `V3.9 RT-Hybrid`, `V3.9_0600_Clean`, and `V3.9_1200_Clean` unchanged** in their existing verified roles.
3. **Deployment Readiness Checklist:**
   - Security: Strict CSP (`style-src 'self'`), zero external CDNs, CSRF/admin token guards, allowlisted downloads, zero credentials in repo (`GITHUB_RELEASE_READINESS.md`).
   - Operational Gap: **`0` verified live shadow pairs** due to macOS TCC blocking `com.airseva.collector` inside `~/Desktop`. Relocate runtime out of `~/Desktop` or deploy collector worker on Linux (`COLLECTOR_RELIABILITY_RUNBOOK.md`).
   - Clinical & Linguistic Review: `26` Health 360° KB entries and `HI`/`TE` copy remain educational/non-clinical pending expert clinical and native-speaker review.
   - Integrity: **`19/19` SHA-256 checksums exact** (`AirSeva_Private_Research_Archive/experiments/final_consolidation_reg_3class/reports/production_checksum_verification.json`).


---

## 9. Closed `V3.8.2` Research Branches (`2026-12-29`, `HISTORICAL_RESEARCH_ONLY`)

Two isolated experiments inside `AirSeva_Private_Research_Archive/experiments/` tested whether the operational `V3.9_RT_Snapshot_Hybrid` (`143f`) → `V3.8.1_2300_Clean` (`252f`) gap could be narrowed **without** adding missing inference-time observations. Both were evaluated on identical recovered `Dev 2025–2026` rows (`N = 15,436, HR = 450`; zero auto-promotion; `24/24` production checksums exact).

| Experiment / Arm | `R²` | `RMSE` | `MAE` | `Acc%` | `BalAcc%` | `Macro F1%` | `HR P%` | `HR R%` | `PR-AUC` | `ROC-AUC` | `SensR%` | `TP / FP / FN` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `V3.9_RT_Frozen` (ops ref) | 0.8059 | 28.25 | 16.46 | 87.96 | 73.05 | 77.13 | 87.56 | 42.22 | 0.7434 | 0.9727 | 92.22 | 190 / 27 / 260 | **Retained** |
| `V3.8.1_2300_Teacher` (ceiling) | 0.8419 | 25.50 | 14.45 | 89.74 | 79.90 | 83.02 | 85.23 | 61.56 | 0.7975 | 0.9789 | 94.00 | 277 / 48 / 173 | **Frozen Champion** |
| `S0_Direct` (non-KD control) | 0.8105 | 27.91 | 16.07 | 88.33 | 73.79 | 77.92 | 86.58 | 44.44 | 0.7430 | 0.9660 | 88.89 | 200 / 31 / 250 | Control (`0.000000` repro) |
| `S1_Reg_KD` (`α_r=0.2`) | 0.8102 | 27.93 | 16.06 | 88.31 | 73.63 | 77.75 | 86.09 | 44.00 | 0.7414 | 0.9657 | 88.89 | 198 / 32 / 252 | Closed (no gain vs `S0`) |
| `S2_Cls_KD` (`α_c=0.2, T=1`) | 0.8105 | 27.91 | 16.07 | 88.36 | 73.55 | 77.65 | 85.96 | 43.56 | 0.7412 | 0.9649 | 90.44 | 196 / 32 / 254 | Closed (no gain vs `S0`) |
| `S3_MultiTask_KD` | 0.8102 | 27.93 | 16.06 | 88.37 | 73.63 | 77.76 | 86.40 | 43.78 | 0.7401 | 0.9646 | 90.44 | 197 / 31 / 253 | Closed (no gain vs `S0`) |
| `S3_DropRobust_KD` | 0.8105 | 27.91 | 16.02 | 88.34 | 73.53 | 77.64 | 85.96 | 43.56 | 0.7425 | 0.9655 | 89.56 | 196 / 32 / 254 | Closed (KD not driver) |
| `S0_DropRobust` (non-KD, `fire=0.18, cams=0.10`) | 0.8111 | 27.87 | 16.01 | 88.45 | 74.44 | 78.41 | 85.25 | 46.22 | 0.7409 | 0.9665 | 90.44 | 208 / 36 / 242 | **Closed** (`ROC −0.0062, p=0.006`; `FPR +0.060 pp, p=0.033`) |

- **Key scientific takeaway:** The `V3.8.1 → V3.9_RT` gap is primarily an **inference-time observability gap** (222 missing hourly CAAQM/ground-met/ERA5/peer-lag features), not a label-supervision gap. Structured feature-group dropout (`S0_DropRobust`) strongly stabilized outage-threshold recall under `no_cams` (`+7.33 pp, p < 0.001`) and `no_fire_and_cams` (`+14.89 pp, p < 0.001`), making it a useful engineering recipe for the future Live-Native OGD + `XKDR` model, **but** it did not improve `PR-AUC`, worsened `ROC-AUC` and `FPR` vs `V3.9_RT`, and reduced `no_fire_and_cams` `PR-AUC` (`−0.0086, p = 0.003`).
- Full details: `AirSeva_Private_Research_Archive/experiments/v382_kd_pilot/FINAL_V382_KD_PILOT_REPORT.md` and `AirSeva_Private_Research_Archive/experiments/v382_s0_droprobust_ablation/FINAL_S0_DROPROBUST_REPORT.md`.
