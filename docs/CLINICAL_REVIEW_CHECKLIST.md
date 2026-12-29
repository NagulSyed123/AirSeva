# AirSeva V3.12 — Clinical, Public-Health & Translation Expert Review Document

**Knowledge Base Version:** `2026.12.2` / Extended Condition KB `2026.12.2`  
**Audit Date:** `2026-12-25`  
**Automated Schema Validation Errors:** `0`  
**Clinical Validation Status:** **NOT clinically validated** — ALL entries below are educational drafts requiring review and sign-off by a qualified pulmonologist, cardiologist, environmental epidemiologist, or public-health specialist.

---

## 1. Automated Scientific Integrity Checks
- Total reviewed condition entries: **26** (`11` core profiles + `15` extended medical conditions)
- Ambiguous-term disambiguation rules: **19**
- Curated pollutant entries: **8** (`PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `O3`, `NH3`, `Pb`)
- All citations use `https://` official/agency links: **Verified (`0` schema errors)**
- Fabricated disease probabilities (`% chance of asthma/cancer/lung damage`): **0 detected**
- Layer 1 AQI forecast accuracy vs Layer 2 advisory validity: **Strictly separated** (high-risk ML probability = `AQI >= 301`, never illness probability)

---

## 2. Condition-by-Condition Audit Table (All 26 Entries)

| # | ID | Condition | Evidence | Sensitivity | Pollutants Linked | Citations | Review Status | Notes / Limitations Flagged |
|---|---|---|---|---:|---|---|---|---|
| 1 | `healthy_adult` | General adult | `strong` | 0 | PM2.5, PM10, O3 | WHO (2021) (2021); CPCB India (2014) | `draft_pending_expert_review` | General population guidance; individual sensitivity varies. |
| 2 | `children` | Child or adolescent | `strong` | 1 | PM2.5, PM10, NO2, O3, Pb | WHO (2021) (2021); US EPA (2019) | `draft_pending_expert_review` | Infants and young children with lung/heart disease require individualized pediatric guidance. |
| 3 | `elderly` | Older adult (65+) | `strong` | 1 | PM2.5, PM10, CO | WHO (2021) (2021) | `draft_pending_expert_review` | Co-existing cardiac, lung, or metabolic conditions may raise sensitivity further. |
| 4 | `asthma` | Person with asthma | `strong` | 2 | PM2.5, PM10, NO2, SO2, O3 | WHO (2021) (2021); US EPA (2024) | `draft_pending_expert_review` | Individual asthma triggers vary widely (pollen, cold air, infection, smoke). |
| 5 | `copd_chronic_lung` | COPD or chronic lung disease | `strong` | 2 | PM2.5, PM10, NO2, SO2, O3 | WHO (2021) (2021); US EPA (2019) | `draft_pending_expert_review` | Severity depends on COPD stage and baseline oxygen reserve. |
| 6 | `cardiovascular` | Cardiovascular disease | `strong` | 2 | PM2.5, CO, Pb | WHO (2021) (2021); US EPA (2024) | `draft_pending_expert_review` | Specific cardiac subtypes (CAD, heart failure, arrhythmia) may carry additional clinician-guided limits. |
| 7 | `respiratory_allergies` | Respiratory allergies | `moderate` | 1 | PM10, PM2.5, NO2, O3 | CPCB India (2014) | `draft_pending_expert_review` | Pollen counts are NOT monitored by AirSeva; symptoms can flare even at low AQI. |
| 8 | `pregnant` | Pregnant person | `strong` | 2 | PM2.5, CO, Pb | WHO (2021) (2021); US EPA (2019) | `draft_pending_expert_review` | A single poor-AQI day does not determine pregnancy outcomes; associations reflect chronic/sustained exposure. |
| 9 | `outdoor_worker` | Outdoor worker | `strong` | 1 | PM2.5, PM10, O3, NH3 | WHO (2021) (2021) | `draft_pending_expert_review` | Individual workplace exposure depends on micro-environment proximity not resolved by city models. |
| 10 | `athlete` | Athlete | `strong` | 1 | PM2.5, O3, CO | US EPA (2024) | `draft_pending_expert_review` | No validated personal dose percentage is estimated without wearable/flow data. |
| 11 | `student_commuter` | Student or daily commuter | `moderate` | 1 | NO2, PM2.5, PM10 | US EPA (2024) | `draft_pending_expert_review` | Roadside concentrations frequently exceed city-average monitoring station readings. |
| 12 | `hypertension` | Hypertension (High Blood Pressure) | `moderate` | 1 | PM2.5, Pb | US EPA (2019); WHO (2021) (2021) | `draft_pending_expert_review` | Single-day pollution changes rarely explain acute BP swings alone; diet, stress, salt, and medications dominate individual control. |
| 13 | `diabetes` | Diabetes Mellitus | `moderate` | 1 | PM2.5 | US EPA (2019) | `draft_pending_expert_review` | Evidence reflects population-level cardiovascular co-vulnerability, NOT a claim that short-term pollution spikes directly cause diabetes. |
| 14 | `cerebrovascular_disease` | Cerebrovascular Disease / Stroke History | `strong` | 2 | PM2.5, CO | WHO (2021) (2021) | `draft_pending_expert_review` | Does not predict individual stroke probability. |
| 15 | `coronary_artery_disease` | Coronary Artery Disease / Angina / Post-MI | `strong` | 2 | PM2.5, CO | US EPA (2024) | `draft_pending_expert_review` | Follow cardiologist-specific activity limits regardless of AQI. |
| 16 | `heart_failure` | Heart Failure (CHF) | `strong` | 2 | PM2.5, CO | US EPA (2019) | `draft_pending_expert_review` | Individual thresholds depend on NYHA class and cardiologist advice. |
| 17 | `arrhythmia` | Heart Rhythm Disorder (Arrhythmia / AFib) | `moderate` | 2 | PM2.5, CO | US EPA (2019) | `draft_pending_expert_review` | Many arrhythmia triggers (electrolytes, thyroid, caffeine, sleep) are unrelated to air pollution. |
| 18 | `interstitial_lung_disease` | Interstitial Lung Disease / Pulmonary Fibrosis | `moderate` | 2 | PM2.5, PM10, NO2, O3 | WHO (2021) (2021) | `draft_pending_expert_review` | Evidence for specific ILD subtypes is smaller than for asthma/COPD. |
| 19 | `bronchiectasis` | Bronchiectasis | `moderate` | 2 | PM2.5, PM10, NO2, SO2 | WHO (2021) (2021) | `draft_pending_expert_review` | Smaller condition-specific evidence base than COPD; extrapolates partially from chronic airway biology. |
| 20 | `cystic_fibrosis` | Cystic Fibrosis | `moderate` | 2 | PM2.5, PM10, O3 | US EPA (2019) | `draft_pending_expert_review` | Specialist pulmonology advice supersedes general public-health thresholds. |
| 21 | `sleep_apnea` | Obstructive Sleep Apnea | `limited` | 1 | PM2.5, NO2 | WHO (2021) (2021) | `draft_pending_expert_review` | Air pollution is only one minor potential contributor compared to anatomical/sleep factors. |
| 22 | `sinusitis_chronic` | Chronic Sinusitis / Rhinosinusitis | `moderate` | 1 | PM10, PM2.5, NO2, SO2 | CPCB India (2014) | `draft_pending_expert_review` | Infections, anatomy, and allergens frequently dominate sinus flare-ups. |
| 23 | `ocular_surface_sensitivity` | Dry Eye / Allergic Conjunctivitis | `moderate` | 1 | PM10, O3, SO2, NH3 | CPCB India (2014) | `draft_pending_expert_review` | Screen time, low humidity, and allergens also cause dry eye independently of AQI. |
| 24 | `migraine` | Migraine | `limited` | 1 | PM2.5, NO2, O3 | WHO (2021) (2021) | `draft_pending_expert_review` | Evidence is limited and inconsistent — pollution is NOT an established universal cause of migraine attacks. |
| 25 | `skin_barrier_sensitivity` | Eczema / Atopic Dermatitis | `limited` | 0 | PM2.5, NO2 | WHO (2021) (2021) | `draft_pending_expert_review` | Limited dermatological evidence; weather, detergents, and humidity often dominate flares. |
| 26 | `anemia` | Anemia (Low Haemoglobin) | `limited` | 1 | CO | US EPA (2024) | `draft_pending_expert_review` | Typical ambient city CO is much lower than acute indoor combustion sources; consult a clinician for anemia evaluation. |

## 3. Conditions Flagged with Limited / Mixed Evidence (Priority Expert Review)
- **`sleep_apnea` (Obstructive Sleep Apnea)**: `limited` evidence — Air pollution is only one minor potential contributor compared to anatomical/sleep factors.
- **`migraine` (Migraine)**: `limited` evidence — Evidence is limited and inconsistent — pollution is NOT an established universal cause of migraine attacks.
- **`skin_barrier_sensitivity` (Eczema / Atopic Dermatitis)**: `limited` evidence — Limited dermatological evidence; weather, detergents, and humidity often dominate flares.
- **`anemia` (Anemia (Low Haemoglobin))**: `limited` evidence — Typical ambient city CO is much lower than acute indoor combustion sources; consult a clinician for anemia evaluation.

## 4. Pollutant Knowledge Base Audit (8 Pollutants)

| Pollutant | Live Model Support | Evidence Strength | Primary References |
|---|---|---|---|
| `PM2.5` (PM₂.₅) | Yes | Strong (causal for cardiopulmonary mortality/morbidity; IARC Group 1 for chronic outdoor PM) | WHO (2021) (2021); IARC (2013) (2013); CPCB India (2014); US EPA (2019) |
| `PM10` (PM₁₀) | Yes | Strong (short-term respiratory & irritation; overlaps with fine fraction PM2.5) | WHO (2021) (2021); CPCB India (2014) |
| `NO2` (NO₂) | Yes | Strong (short-term asthma/respiratory morbidity); Moderate-to-Strong (long-term childhood asthma associations) | US EPA (2024); WHO (2021) (2021) |
| `SO2` (SO₂) | Yes | Strong (short-term respiratory/bronchoconstriction in asthma) | US EPA (2024); CPCB India (2014) |
| `CO` (CO) | Yes | Strong (acute carboxyhaemoglobin mechanism & cardiovascular ischaemia stress) | US EPA (2024); WHO (2021) (2021) |
| `O3` (O₃) | Yes | Strong (short-term lung function decrement & respiratory symptoms) | US EPA (2024); WHO (2021) (2021) |
| `NH3` (NH₃) | No (flagged unavailable) | Limited (for typical ambient urban concentrations; stronger indirect role via PM2.5 formation) | CPCB India (2014) |
| `Pb` (Pb) | No (flagged unavailable) | Strong (chronic multi-pathway toxicological evidence; ambient live Indian readings unavailable here) | US EPA (2024); CPCB India (2014) |

## 5. Translation Certification Status (`EN` / `HI` / `TE`)

| Language | Code | Status | Emergency Numbers Verified (`112`/`108`) | Action Required |
|---|---|---|---|---|
| English | `en` | `source_english_draft_pending_clinical_review` | Yes | Human public-health/medical translator sign-off required |
| हिन्दी (Hindi — Draft) | `hi` | `draft_awaiting_qualified_public_health_review` | Yes | Human public-health/medical translator sign-off required |
| తెలుగు (Telugu — Draft) | `te` | `draft_awaiting_qualified_public_health_review` | Yes | Human public-health/medical translator sign-off required |

## 6. Expert Sign-Off Checklist (For Qualified Reviewer)
- [ ] Verify wording of IARC Group 1 chronic outdoor PM2.5 phrasing (must never imply single-day poor AQI causes cancer).
- [ ] Review `limited`-evidence conditions (`migraine`, `skin_barrier_sensitivity`, `sleep_apnea`, `anemia`) for appropriate phrasing.
- [ ] Review pregnancy (`pregnant`), child-lung (`children`), asthma (`asthma`), COPD (`copd_chronic_lung`), and cardiac (`cardiovascular`, `coronary_artery_disease`, `heart_failure`, `arrhythmia`, `cerebrovascular_disease`) thresholds against current MoHFW / CPCB / WHO guidance.
- [ ] Audit IMD heat-wave (`>=40 °C` / `>=45 °C`) and cold-stress (`<=5 °C`) weather hazard thresholds in `evaluate_weather_hazards()` for regional suitability across coastal vs plains vs hill cities.
- [ ] Review and certify Hindi (`hi`) and Telugu (`te`) drafts including emergency messaging (`112`, `108`, `102`).
- [ ] Confirm state-specific ambulance availability phrasing (`108`/`102`) for target states.
- [ ] Reviewer Name / Credentials / Date / Signature: ___________________________
