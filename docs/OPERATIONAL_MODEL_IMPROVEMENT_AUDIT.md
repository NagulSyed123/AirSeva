# AirSeva — Targeted Operational Model Performance Audit (`V3.9_RT_Snapshot_Hybrid` & `V3.8.1_Ops_Clean`)

**Date:** 2026-12-29  
**Mode:** Strictly **read-only** audit of existing saved artifacts and frozen models. Zero retraining, zero threshold modifications, zero downloads, zero API/UI/DB changes.

---

## 1. Verified Baseline Performance (Reconstructed Historical Reference — NOT Live Performance)

From `reports/v39_opt/v39_rt_operational_comparison.csv` & `reports/v38_opt/v38_operational_reliability_summary.json` (`Test All 2025–2026`, `N = 15,429`, `HR_Pos = 449`):

| Model | `R²` | `RMSE` | `MAE` | `Acc` | `BalAcc` | `Macro F1` | `HR Prec` | `HR Rec` | `PR-AUC` | `SensR` | `t_gen` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `V3.8.1_Ops_Clean` *(99f, CAMS+NWP)* | `0.5958` | `40.75` | `26.09` | `82.16%` | `75.25%` | `72.02%` | `47.06%` | `62.36%` | `0.5685` | `86.86%` | `0.330` |
| `V3.9_RT_CPCB_Snapshot+NWP` *(0 CAMS)* | `0.8026` | `28.48` | `16.54` | `87.89%` | `73.27%` | `77.32%` | `87.00%` | `43.21%` | `0.7429` | `92.43%` | — |
| **`V3.9_RT_Snapshot_Hybrid`** *(143f)* | **`0.8050`** | **`28.30`** | **`16.52`** | **`88.01%`** | **`73.80%`** | **`77.82%`** | **`87.34%`** | **`44.54%`** | **`0.7461`** | **`93.10%`** | `0.705` |

*Note on `2024` training cutoff:* `src/v39_rt_hybrid_model.py` trains final models through `2024-12-23` (strictly zero `2025–2026` leakage) and selects `t_general = 0.705` using two-fold out-of-fold calibration inside `2024`. Evaluating the *refit* `core_final` bundle back on `2024` therefore shows optimistic in-sample numbers (`R² = 0.9153`, `PR-AUC = 0.9478`, `P = 99.16%`, `FP = 2`) — explaining why `2024` threshold sweeps must be interpreted carefully against true `Dev 2025–2026`.

---

## 2. Root-Cause Analysis of Missed High-Risk Events (`V3.9_RT_Snapshot_Hybrid`)

Frozen read-only replay (`141/143` features; `cams_dust_diff1` and `cams_aod_diff1` absent in `optc_full_27c`) reproduced saved performance to `99.7%` (`N=15,436, HR_Pos=450, R²=0.8040, RMSE=28.39, MAE=16.51, PR-AUC=0.7437, TP=190, FP=28, FN=260, P=87.16%, R=42.22%, FAR=0.187%`; saved `143/143` artifact has `FN=249, R=44.54%`).

| Dimension | Finding | Diagnosis |
| :--- | :--- | :--- |
| **Region** | **Delhi:** `110/142` (`R=77.5%`, `P=92.4%`, FN bias `-60.9`) · **Non-Delhi:** `80/308` (**`R=26.0%`**, `P=80.8%`, FN bias **`-95.2`**) | **`87.7%` of all FN (`228/260`) are Non-Delhi.** Worst: `Gurugram (78 FN, 41.4% R)`, `Talcher (34, 27.7%)`, `Visakhapatnam (20, 4.8%)`, `Thiruvananthapuram (17, 0.0%)`, `Chandigarh (15, 21.1%)`, `Guwahati (11, 21.4%)`, `Patna (10, 23.1%)`. |
| **Onset vs Persistence** | `rt <= 200` (shock): **`0/61` (`0.0%`, `23.5%` of FN)** · `rt 201–250`: `1/39` (`2.6%`) · `rt 251–280`: `2/32` (`6.2%`) · `rt 281–300`: `6/26` (`23.1%`) · `rt > 300`: `180/288` (`62.5%`) | Model strongly relies on persistence (`rt_sub_idx_pm25`, `rt_aqi`); **cannot anticipate sudden pollution onset** from snapshot + coarse NWP/CAMS alone. |
| **Season** | `Winter`: `127/276` (`46.0%`) · `Post-Monsoon`: `62/109` (`56.9%`) · **`Summer`: `1/47` (`2.1%`)** · **`Monsoon`: `0/18` (`0.0%`)** | Severe seasonal blind spot on non-winter extreme episodes (dust/O₃/local spikes). |
| **Target Severity** | **`t+1 301–325`: `58/243` (`23.9%`, `71.2%` of FN)** · `326–350`: `42/85` (`49.4%`) · `351–400`: `63/77` (`81.8%`) · `>400`: `21/35` (`60.0%`) | Dominant boundary compression right above `AQI 300`. |
| **Regression Bias** | FN mean `(pred − actual)` = **`-91.0 AQI`** (`median -57.4`) vs TP `-12.3 AQI` | Severe systematic underprediction on true `>300` events that start below `300`. |
| **`p_gen` Distribution** | FN quantiles `[10,25,50,75,90]` = **`[0.010, 0.081, 0.271, 0.483, 0.603]`**; `[0.50, 0.705)` = `62` (`23.8%`), **`<0.15` = `86` (`33.1%`)** | Threshold accounts for at most `~20%` of FN; **one-third are complete low-probability blind spots.** |
| **Missing Features** | Avg missingness: **FN `3.27%` vs TP `2.92%`** | **NOT caused by feature missingness.** |

---

## 3. Precision-Recall Frontier (Can `V3.9_RT_Snapshot_Hybrid` Reach `80–85%` R at `>=85%` P?)

**NO — mathematically unreachable on frozen `V3.9_RT_Snapshot_Hybrid` (`PR-AUC = 0.7461` saved / `0.7437` replay).**

| Threshold Source | `thr` | `Dev Prec` | `Dev Rec` | `FAR` | `TP / FP / FN` |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Deployed `t_general` *(saved OOF-2024)* | `0.705` | `87.34%` | `44.54%` | `~0.19%` | `200 / 29 / 249` *(saved `143f`)* |
| Saved Pareto (`v39_pr_pareto_curve.csv`) | `0.650` | **`85.55%`** | **`48.78%`** | — | Diagnostic max near `P>=85%` |
| *Diagnostic Dev-only* (`P>=85%`, replay `141f`) | `0.655` | `85.06%` | `45.56%` | `0.240%` | `205 / 36 / 245` |
| Saved Pareto (`~80%` recall) | `0.175` | **`55.71%`** | `80.40%` | — | **`~29 pp` below `85%` precision floor** |
| Saved Pareto (`~82%` recall) | `0.150` | **`53.39%`** | `82.41%` | — | **`~32 pp` below `85%` precision floor** |
| *In-sample Val-2024 `P>=85%`* *(overfit refit warning)* | `0.350` | `70.00%` | `65.33%` | `0.841%` | `294 / 126 / 156` (`4.5×` more FP) |

**Conclusion:** Poor recall is driven primarily by **insufficient predictive signal for Non-Delhi, summer/monsoon, and sudden-onset `AQI 301–325` events** (plus conservative `t=0.705` contributing only `~3–4 pp` at `P>=85%`).

---

## 4. Causes of Low `Balanced Accuracy` (`73.80%`) & 3-Class Boundary Errors

On `Dev 2025–2026` (`N=15,436`, `1,903` total 3-class errors = `12.33%`, `reg>100 + yh` rule):
- **Confusion matrix** (rows = true `[<=100, 101–300, >300]`): `[[9041, 906, 0], [709, 4302, 28], [20, 240, 190]]`.
- **`AQI 90–110` boundary:** **`822 / 1,903` (`43.2%` of all errors)** fall within `±10 AQI` of the `100` threshold (`MAE = 16.51`).
- **`>300` downgrades:** **`260 / 1,903` (`13.6%`)** — `240` downgraded to `101–300` and `20` shock days to `<=100` — directly depressing class-2 recall (`42.2%`) and dragging **`BalAcc` down to `72.83%`**.
- **Rule comparison (same frozen probabilities — honest trade-off!):**
  - `reg>100 + yh(t=0.705)`: `Acc=87.67%`, `BalAcc=72.83%`, `Macro F1=76.88%`, `HR Prec=87.16%`, `HR Rec=42.22%`, `FP=28`.
  - `argmax(probs_gen)`: `Acc=88.05%` (`+0.38 pp`), `BalAcc=77.30%` (`+4.47 pp`), `Macro F1=79.82%` (`+2.94 pp`), `HR Rec=56.00%` (`+13.8 pp`), **BUT `HR Prec=77.78%` (`-9.38 pp`, `FP=72`, `FAR=0.480%`)**. Do **not** swap silently — violates the `P>=85%` constraint.

---

## 5. Backup Model (`V3.8.1_Ops_Clean`) Age-Gated Persistence Blend Review

From `op_reliability_research/reports/gated_pers_ops99f_diagnostic.json` (`w = exp(-age / 3.0)`, fixed a-priori, `Dev 2025–2026`, `N=15,321, HR=451`):

- **Regression benefit (strong, zero long-outage regression):**
  - `k=0 (1d)`: `R² 0.6150 → 0.6960`, `RMSE 39.86 → 35.42` (**`-4.43 [-5.39, -3.50]`**), `MAE 25.42 → 20.62`, `PR-AUC 0.5509 → 0.6602` (`+0.1090`).
  - `k=1 (2d)`: `RMSE -4.07 [-4.79, -3.40]`, `PR-AUC +0.0936`.
  - `k=3 (4d)`: `RMSE -3.25 [-3.60, -2.92]`, `PR-AUC +0.0532`.
  - `k=7 (8d)`: `RMSE -1.10 [-1.19, -1.01]`, `PR-AUC +0.0157`.
  - `k=30 / inf`: exact `B1` (`0.00` regression).
- **Classification caveat (uncalibrated probability blend):** Blending raw `last_valid_aqi / 500` into `p_gen` raises recall (`55.65% → 84.04%` at `k=0`) **but degrades `HR Precision` (`47.63% → 36.58%`) and inflates `FAR` (`1.86% → 4.42%`) at `t=0.33`**. Deploy the **regression blend separately** from classification until a Val-calibrated probability combiner (Platt/logistic/isotonic) is validated.
- **Additional zero-retraining reliability win (`src/uncertainty.py`):** Existing `C1_LocallyWeighted` / `C2_Mondrian_PredRegime_4band` conformal intervals shrink mean width by **`15–19 AQI`** while lifting `301–500` High-Risk coverage by **`+14 to +21 pp`** vs current constant half-widths.

---

## 6. Feature Redundancy & Operational Availability Audit

**`V3.9_RT_Snapshot_Hybrid` (`143f`) source-group CatBoost importance share (`cls_cb_clean` / `reg_cb`):**

| Source Group | Features | `cls_cb_clean` Share | `reg_cb` Share | Assessment |
| :--- | ---: | ---: | ---: | :--- |
| `rt_cpcb_snapshot` | `38` | **`49.45%`** | **`70.32%`** | Core signal (anchor) |
| `open_meteo_nwp` | `24` | `12.49%` | `5.23%` | Strong dispersion signal |
| `open_meteo_cams` | **`51`** | **`10.71%`** | **`5.11%`** | **Heavily redundant** (`0-CAMS` loses only `0.0024 R²` & `0.0032 PR-AUC`!) |
| `calendar_geo_other` | `13` | `9.91%` | `3.78%` | Compact & live-ready |
| `city_month_priors` | `2` | **`9.22%`** | **`10.46%`** | High leverage (`cm_ground_p75`, `cm_ground_median`) |
| `rt_spatial_peer` | `6` | `4.60%` | `2.83%` | High expansion upside via `bg292` Zstd archive |
| `firms_fire` | `9` | `3.62%` | `2.29%` | Live-ready; `rt_fire_x_aqi` ranks #12 |

- **Bottom redundant CAMS cols:** `cams_AQI`, `cams_AQI_roll_max_7`, `cams_plus_bias_aqi`, `cams_AQI_roll7`, `cams_CO`, `cams_PM10`, `cams_AQI_diff1/7`, `cams_AQI_ema3/7`, plus `cams_dust_diff1` and `cams_aod_diff1` (`0%` coverage in replay).
- **`V3.8.1_Ops_Clean` (`99f`):** `9/99` missing in live replay (`8` FIRMS cols + `cams_fire_x_cal`, which ranks #7 at `3.02%` importance!). Wiring live FIRMS NRT into `V3.8.1_Ops_Clean` fixes a genuine live-feature gap with **zero retraining**.
- **Genuine archived training inputs status:** Still **`0` complete `>=16h` live OGD city-days** and `3` live forecast-vintage issue dates (`2026-12-19` → `2026-12-29`); `bg292` Zstd archive began `2026-12-29 05:00 IST`.

---

## 7. Ranked Optimization Strategy *(Awaiting Approval — Zero Training Executed)*

| Rank | Action | Retraining? | Expected Impact & Trade-Off | Prerequisite |
| :---: | :--- | :---: | :--- | :--- |
| **1** | **Adopt age-gated persistence blend *regression-only* in `V3.8.1_Ops_Clean` backup** (`w=exp(-age/3.0)`, keep `p_gen` untouched) | No | **`-4.43` to `-1.10` AQI RMSE** (`k=0..7d`), **`R² 0.615 → 0.696`** (`k=0`), `0` long-outage regression, **`0` precision/FAR harm** | Approval to modify `src/v38_operational_model.py` routing |
| **2** | **Switch constant conformal widths to existing `C1_LocallyWeighted` / `C2_Mondrian_PredRegime_4band`** (`src/uncertainty.py`) | No | **`-15` to `-19 AQI` narrower mean width**, **`+14` to `+21 pp` HR coverage** | Approval to update `v312_prospective_eval.py` / router |
| **3** | **Wire live FIRMS NRT (`9` cols incl. `cams_fire_x_cal`) into `V3.8.1_Ops_Clean`** | No | Restores `90/99 → 99/99` live parity (recovers #7 feature at `3.02%` importance) | Approval + smoke test |
| **4** | **Verify `V3.9_RT_Snapshot_Hybrid` nightly prospective pairs + `bg292` Zstd archive** (`>=60d` pilot / `>=365d` full) | No | Builds first genuine live OGD + `542`-station `bg292` + `NWP`/`CAMS`/`SILAM` dataset | Ongoing `launchd` (`- 0`) |
| **5** | **Future Live-Native lean model (`~65–80f`, pruning redundant `51` CAMS cols → keeping top `5–8`, adding `542`-station `bg292` upwind peers + `SILAM 00Z` + upper-air NWP + calibrated age-gated fallback)** | Yes *(future)* | Targets better Non-Delhi & boundary generalization **without** train-serve skew *(stretch goals `Acc >90%`, `R 80–85% @ P>=85%` remain empirically hard)* | `>=60d` pilot / `>=365d` full genuine archive + closed OGD `avg_value` audit + user approval |
| **6** | **Do *NOT* lower `V3.9 RT` `t_general` below `0.65` or swap silently to `argmax`** | No | `t=0.65` gains only `~3–4 pp` recall (`P≈85.5%`); `t=0.175` collapses `P` to `55.7%`; `argmax` drops `P` to `77.8%` | Rejected under `P>=85%` constraint |

---

## 8. Preservation Verification

- All frozen models, bundles, thresholds (`V3.9 RT t_gen=0.705`, `V3.8.1 Ops t_gen=0.33`, `V3.8.1 2300 t_gen=0.57`), APIs, UI, datasets, and `production_baseline_checksums.json` remain **100% untouched**.
- `launchd` `com.airseva.collector`: running cleanly (`- 0`, `bg292` Zstd archival active hourly, no pruning).
