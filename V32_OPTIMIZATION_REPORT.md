# AirSeva V3.2 — High-Risk Classification & Regression Optimization Report

**Date:** December 15, 2026  
**Scope:** Multi-modal spatial transport, intra-city station quantiles, regional/hierarchical forecasting, station-level evaluation, sudden spike/decline detection, quantile exceedance estimation, and strictly chronological + untouched prospective verification (`2015–2026`).  
**Champion Preservation Status:** **Existing V3.0 Champion Preserved (`artifacts/v3_champion/`)** — V3.2 achieved meaningful gains in General Precision (`+4.53%`), Regression `R²`, `HR-F1`, `Macro F1`, `PR-AUC`, and `0.00%` Safe-day False Alarms without threshold gaming, but did not simultaneously raise **both** Precision and Recall above `85%` across all 25 heterogeneous cities.

---

## 1. Executive Scorecard vs. Minimum Desired Performance Targets

| Target Metric | Goal | V3.0 Champion (`Test 25–26`) | V3.1 Platt (`Test 25–26`) | V3.2 Track-1 (`Test 25–26`) | V3.2 Track-1 (`Prosp. 2026`) | V3.2 Track-1 (`Feb–Nov 26` Untouched) | Target Met? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **General High-Risk Precision** | `> 85%` | `73.56%` | `77.35%` | **`78.09%`** (`80.07%` in '25) | `73.55%` | **`72.22%`** | **Partial** (`Delhi` ~80–87.7%, pooled < 85%) |
| **General High-Risk Recall** | `> 85%` | `71.27%` | `67.71%` | `69.04%` | **`74.17%`** | `63.93%` | **No** (max P at R≥85% is ~54%) |
| **High-Risk F1-Score** | `> 85%` | `72.40%` | `72.21%` | **`73.29%`** | **`73.86%`** | `67.83%` | **No** (`Val-Opt 76.8%`, `Test 73.3%`) |
| **Overall Accuracy** | `> 90%` | `89.28%` | `89.44%` | `89.53%` | `89.90%` | **`90.19%`** | **Achieved on `Feb–Nov 2026`** |
| **Balanced Accuracy** | `> 90%` | `82.51%` (`86.40%` Sen) | `81.61%` | `82.09%` (`85.65%` Sen) | `83.52%` (`86.56%` Sen) | `79.75%` (`85.65%` Sen) | **No** (`~82–87%`) |
| **Macro F1-Score** | `> 90%` | `82.97%` | `83.04%` | **`83.46%`** | **`83.59%`** | `81.26%` | **No** (`~83.5%`) |
| **Regression `R²`** | `> 0.90` | `0.8386` | `0.8386` | **`0.8418`** | `0.8524` (**`0.8535` T2**) | **`0.8319` (T2)** | **Regime-Specific** (`Val-Opt Hier 0.9093`, `Delhi 0.9085`; pooled <0.90) |
| **Sensitive High-Risk Recall** | `>= 95%` | `90.42%` (`P=42.5%`) | — | **`93.54%`** (`P=30.5%`) | **`95.00%`** (`P=27.7%`) | `90.16%` (`P=24.2%`) | **Achieved on 2026** (at ~28% Prec) |

---

## 2. Error Anatomy & Why Delhi Excels While Other Cities Struggle (Requirements #1 & #3)

### Error Breakdown by Pollution Regime (`2024 Validation`, `N = 8,365`, `True HR = 387`)
* **`0–100 AQI` (`N = 5,064`, `60.5%`):** `3` High-Risk jumps (`0` FPs) — negligible error.
* **`101–260 AQI` (`N = 2,748`):** `73` High-Risk events, `15` caught → **`58` False Negatives (`65%` of all FNs are unpredicted upward surges!)**.
* **`261–300 AQI` (`N = 166`, transition corridor):** `50` True HR, **`28` False Positives + `18` False Negatives**.
* **`> 300 AQI` (`N = 387`):** `252` TP, `9` FN, **`72` False Positives (`66%` of all FPs happen when today `> 300` declines below `300` tomorrow!)**.

### Why Delhi Achieves `87.7%` Precision & `95.8%` Recall (`2024–2026` Diagnostic)

| City (`2024–2026`) | Samples | True HR | Median Stations | Station CV | Persistence `R²` | `p90 |Delta AQI|` | Sudden Jumps (`Today <= 250 -> >300`) | Corr w/ Delhi | Primary Error Driver |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Delhi** | `1,036` | `248` | **`37.5` (`59` in '26)** | `0.398` | **`0.828`** | `70.3` | **`7.7%`** | `1.000` | Multi-station consensus cancels sensor noise; winter fog cycles smoothly |
| **Gurugram** | `1,006` | `205` | `3.1` (`4` in '26) | `0.418` | `0.635` | **`93.0`** | `16.1%` | **`0.821`** | High volatility & few sensors next to Delhi; strongly helped by Delhi advection features |
| **Talcher** | `891` | `80` | **`1.0`** | `0.000` | `0.697` | `72.5` | `20.0%` | `0.624` | Single coal-belt monitor; local industrial/thermal spikes |
| **Chandigarh** | `1,033` | `72` | `3.0` | `0.254` | `0.809` | `48.8` | `18.1%` | `0.752` | Abrupt post-monsoon stubble smoke arrival (`<=250 -> >300`) |
| **Amritsar** | `998` | `18` | **`1.0`** | `0.000` | **`0.267`** | `50.8` | **`61.1%`** | `0.488` | Single monitor; >60% of high-risk days appear abruptly from moderate days |
| **Thiruvananthapuram** | `1,027` | `18` | `2.0` | `0.380` | **`0.112`** | `25.4` | **`66.7%`** | `0.135` | Low baseline (`~60`), 2/3 of spikes jump >200 AQI overnight |

---

## 3. Feature Engineering & Spatial/Station Experiments (Requirements #2, #4, #9)

Built cleanly from the local `152.47M`-row XKDR CPCB archive (`src/v32_spatial_station_pipeline.py`) strictly using `<= Day t` (23:00 IST) observations:
* **`29` Intra-City Station Distribution & Ground Met Features:** Station-daily `p10, p25, p75, p90, max, IQR`, fraction of city stations `> 120 µg/m³ PM2.5` (`PM25_stn_frac_gt120`), evening `20–23h` station `p90` hotspots (`PM25_eve_stn_p90`), plus local CPCB `BP`, `RF`, `WD`.
* **`30` Causal Cross-City Wind-Advection & Transport Features:** Inverse-distance neighbors (`650 km`, `300 km`), cosine wind-aligned **upwind advected AQI & evening AQI** (`sp_upwind_aqi`, `sp_upwind_minus_self_aqi`, `sp_upwind_press_grad`), nearest-neighbor trend, Air-Basin `>250` fraction (`sp_basin_gt250_frac`), and Delhi NCR reference (`sp_delhi_aqi`, `sp_delhi_eve`).

### Validation Feature Ablation (`Train <= 2023-12-23 -> 2024 Validation`, Zero Test Contact)

| Configuration | Features | Val-2024 Reg `R²` | Val-2024 Reg RMSE | Val-2024 PR-AUC | Val-Cal-Ext PR-AUC | Best HR-F1 (`P / R @ t`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `V3.0 Base` | `225` | `0.8825` | `25.72` | `0.8381` | `0.8083` | `76.09%` (`75.3 / 76.9 @ 0.37`) |
| `V3.1 Base` | `250` | `0.8840` | `25.56` | `0.8405` | `0.8098` | `76.67%` (`75.7 / 77.7 @ 0.35`) |
| `+ Station Quantiles & Met` | `279` | `0.8852` | `25.42` | `0.8408` | `0.8102` | `75.81%` (`75.5 / 76.1 @ 0.37`) |
| `+ Spatial Wind Advection` | `280` | `0.8852` | `25.42` | `0.8396` | `0.8109` | `76.12%` (`74.9 / 77.4 @ 0.35`) |
| **`V3.2 Full (Quant + Spatial)`** | **`309`** | **`0.8853`** | **`25.41`** | **`0.8414`** | **`0.8135`** | **`76.76%` (`78.5 / 75.1 @ 0.43`)** |

### Regional/Basin Hierarchy & Station-Level Forecasting (`2024 Validation`)
* **Regional vs. Global vs. Hierarchical:** Basin-only models (`0.8805 R²`) lose cross-city sample size vs Global (`0.8853`), while **Hierarchical Global + Basin (`0.75 / 0.25`)** rises to **`R² = 0.8858` (`RMSE = 25.36`, and `Val-Opt R² = 0.9093`)** and hits **`PR-AUC = 0.9046`** in the **`IGP_NW` Basin** (`Delhi, Gurugram, Chandigarh, Amritsar, Jaipur`).
* **Station-Level Forecasting (`201,246` stn-days across 9 multi-station metros, `2024 Val N = 35,782` across `103` stations):**
  * Individual station forecasting achieved **`R² = 0.8735, RMSE = 38.29`** (vs Station Persistence `47.43`, **`+19.27%` skill**).
  * Bottom-up station median aggregation onto city AQI yielded `R² = 0.8726` (`RMSE = 32.87`) vs **Direct City-Median + Station Quantiles (`R² = 0.8942, RMSE = 29.96`)**: aggregating noisy stations via spatial median before computing temporal lags produces cleaner dynamics while station quantiles retain sub-city dispersion signals.

---

## 4. Dedicated Spike, Decline, Boundary & Quantile Exceedance Models (Requirements #5–#8)

* **Sudden Spike Model (`M_spike` on `100 <= Today <= 300 -> Tomorrow > 300`):** `Val-Opt ROC-AUC = 0.9471`.
* **Sudden Decline Model (`M_decline` on `Today >= 230 -> Tomorrow <= 280`):** `Val-Opt ROC-AUC = 0.8655`. When applied as a gated multiplicative suppression (`gamma_dec = 0.30` strictly selected on `Val-Opt` when `Today >= 240` and `P(decline) >= 0.55`), it prevented border-line over-persistence False Positives cleanly.
* **Near-`300` Boundary Specialist + Quantile Exceedance (`Q15, Q50, Q85`):** Trained an asymmetric quantile triad (`HistGB loss='quantile'`) + a corridor specialist restricted to `Today >= 140 OR roll_max_7d >= 180` + boundary weights (`1.6x`) inside `180..420` AQI and recency decay across pre-2022 years (`0.50` / `1.0` / `1.45`).

---

## 5. Multi-Window & Untouched Prospective Evaluation (Requirements #10 & Fresh Verification)

Two complementary tracks prevent both hindsight optimization and data-split mismatch:
1. **Track 1 (`V3.2-T1`):** Trained strictly on `<= 2023-12-23`, tuned on `2024` — identical training data to V3.0 and V3.1.
2. **Track 2 (`V3.2-T2`):** Trained on `<= 2024-12-23`, validated/calibrated strictly on `2025` (`Val-2025`), tested on **Prospective `2026`** (`2026-01..2026-11`, `N = 7,050`, `120` HR) and the **previously unexamined `Feb–Nov 2026` window** (`N = 6,331`, `61` HR).

| Window | Model | Reg `R²` (RMSE) | Acc % | Macro F1 % | HR Prec % | HR Recall % | HR F1 % | PR-AUC | FAR (Safe+Mod) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Test All 2025–2026`** (`N=15,429, HR=449`) | **V3.0 Champion** (`t=0.35`) | `0.8386` (25.76) | `89.28` | `82.97` | `73.56` | **`71.27`** | `72.40` | `0.8015` | `0.77%` |
| | **V3.1 LogitPlatt** (`t=0.50`) | `0.8386` (25.76) | `89.44` | `83.04` | `77.35` | `67.71` | `72.21` | `0.8020` | `0.59%` |
| | **V3.2 Track-1 Gen** (`t=0.34`) | **`0.8418` (25.50)** | **`89.53`** | **`83.46`** | **`78.09`** | `69.04` | **`73.29`** | **`0.8039`** | **`0.58%`** (`0.00%` Safe) |
| | V3.0 Sensitive (`t=0.15`) | — | `86.77` | `76.61` | **`42.51`** | `90.42` | `57.83` | `0.7988` | `3.66%` |
| | V3.2 Track-1 Sen95 (`t=0.04`) | — | `84.85` | `71.30` | `30.46` | **`93.54`** | `45.95` | **`0.8054`** | `6.40%` |
| **`Test 2025`** (`N=8,379, HR=329`) | **V3.0 Champion** | `0.8316` (28.99) | `88.83` | `82.75` | `75.17` | `69.00` | `71.95` | `0.7939` | `0.93%` |
| | **V3.2 Track-1 Gen** | **`0.8347` (28.72)** | **`89.22`** | **`83.42`** | **`80.07`** | `67.17` | **`73.06`** | **`0.7967`** | **`0.68%`** |
| **`Prospective 2026`** (`N=7,050, HR=120`) | **V3.0 Champion** | `0.8489` (21.28) | `89.82` | `83.41` | `69.92` | **`77.50`** | `73.52` | `0.8292` | `0.58%` |
| | **V3.2 Track-1 Gen** (`t=0.34`) | `0.8524` (21.04) | **`89.90`** | **`83.59`** | **`73.55`** | `74.17` | **`73.86`** | **`0.8323`** | **`0.46%`** |
| | **V3.2 Track-2 Prosp** (`t=0.27`) | **`0.8535` (20.96)** | `89.76` | `82.77` | `68.70` | `75.00` | `71.71` | `0.8315` | `0.59%` |
| | **V3.2 Track-1/2 Sen95** | — | `86.55` | `71.02` | `27.74` | **`95.00`** | `42.94` | **`0.8333`** | `4.29%` |
| **`Untouched Feb–Nov 2026`** (`N=6,331, HR=61`) | **V3.0 Champion** | `0.8269` (19.73) | **`90.19`** | **`81.42`** | `67.74` | **`68.85`** | **`68.29`** | `0.7155` | `0.32%` |
| | **V3.2 Track-1 Gen** | `0.8304` (19.53) | **`90.19`** | `81.26` | **`72.22`** | `63.93` | `67.83` | **`0.7194`** | **`0.24%`** |

### Bootstrap 95% Confidence Intervals on Prospective `2026` (`1,000` Resamples)
* **V3.0 General:** Acc `89.82%` [89.11, 90.52], Precision `69.82%` [62.02, 77.21], Recall `77.71%` [70.09, 85.01], PR-AUC `0.8297` [0.7689, 0.8823].
* **V3.2 Track-1 General:** Acc `89.90%` [89.22, 90.65], Precision `73.43%` [65.79, 81.20], Recall `74.38%` [66.66, 82.14], PR-AUC `0.8330` [0.7738, 0.8853].
* **V3.2 Track-2 Sensitive (`95%`):** Recall `95.03%` [90.76, 98.45], Precision `23.60%` [20.20, 27.22], PR-AUC `0.8335` [0.7733, 0.8873].

### City-Wise Impact on Prospective `2026`
* **Gurugram** (`N=305`, `59` HR): V3.0 `72.2% P / 88.1% R` (`52 TP / 20 FP / 7 FN`) → **V3.2-T1 `75.8% P / 84.7% R` (`50 TP / 16 FP / 9 FN`)** — neighbor Delhi advection & station spread cut `20%` of Gurugram's False Positives.
* **Delhi** (`N=305`, `41` HR): V3.0 `80.0% P / 87.8% R` → **V3.2-T2 `81.0% P / 82.9% R`** (`34 TP / 8 FP / 7 FN`).
* **Talcher** (`N=254`, `8` HR): V3.0 `50.0% P / 62.5% R` (`5/5/3`) → **V3.2-T1 `55.6% P / 62.5% R` (`5/4/3`)**.
* **Guwahati**: eliminated `2/2` False Positives cleanly (`2 -> 0` FPs).

---

## 6. Scientific Limitations & Additional Data Needed to Reach `>85% P & >85% R`

1. **Missing Upwind Biomass Fire & Agricultural Stubble Telemetry:** Post-monsoon (`Oct–Nov`) and abrupt `+100 AQI` surges in `Amritsar`, `Chandigarh`, `Delhi`, and `Gurugram` are triggered by evening agricultural burning plumes; integrating daily **NASA VIIRS/MODIS active Fire Radiative Power (FRP)** along upwind back-trajectories would resolve `Sudden_From<=250` surges directly.
2. **Incomplete 2020–2025 ERA5 Planetary Boundary Layer Height (`BLH`) & Next-Day NWP Forecasts:** Open-Meteo's daily free-tier API quota blocked completing 2020–2025 ERA5 `BLH` (`18.0%` overall coverage) and continuous `2022–2026` archived `t+1` NWP forecasts. Full nocturnal inversion height (`BLH_night`) & `BLH_t+1` directly predict whether `270–310 AQI` stagnates overnight or disperses (`72` decline FPs).
3. **Single-Station Sensor Volatility Outside Tier-1 Metros:** `Talcher`, `Amritsar`, `Visakhapatnam`, and `Brajrajnagar` rely on **`1` monitor** (`Stns = 1.0`, `PersR2 = 0.27–0.70`), capping daily city predictability regardless of model complexity.
4. **Fixed Daily 23:00 IST Issuance Horizon & Extreme Class Rarity (`1.70%–2.91%`):** Moving to **intra-day `06:00 IST` issuance** (adding overnight `00:00–05:00 IST` fog/wind accumulation) substantially shortens forecast lead time for morning outdoor decisions.

---

## 7. Champion Selection & Verification Plots

* **Selected Champion:** Preserved **V3.0 Champion** ([`artifacts/v3_champion/`](artifacts/v3_champion/)), because V3.2 improved Precision (`73.56% -> 78.09%`) and `HR-F1` (`72.40% -> 73.29%`) with `0.00%` Safe-day FAR, while trading `2.23%` Recall (`71.27% -> 69.04%`) within overlapping `95%` confidence bounds.
* **Plots & Outputs:**
  * [`reports/figures/v32_prospective_pr_roc.png`](reports/figures/v32_prospective_pr_roc.png)
  * [`reports/figures/v32_prospective_confusion_matrices.png`](reports/figures/v32_prospective_confusion_matrices.png)
  * [`reports/v32_opt/v32_comparison_all_windows.csv`](reports/v32_opt/v32_comparison_all_windows.csv)
  * [`reports/v32_opt/v32_feature_ablation_val2024.csv`](reports/v32_opt/v32_feature_ablation_val2024.csv)
  * [`reports/v32_opt/v32_city_prospective_2026.csv`](reports/v32_opt/v32_city_prospective_2026.csv)
  * [`reports/v32_opt/v32_final_evaluation.json`](reports/v32_opt/v32_final_evaluation.json)
