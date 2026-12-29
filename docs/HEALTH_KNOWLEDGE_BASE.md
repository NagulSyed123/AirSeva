# AirSeva Health Knowledge Base & Scientific References (`v2026.12.1`)

**Review Status:** Evidence-based educational draft — requires review by qualified public-health / clinical specialists before being represented as clinically validated.  
**Last Reviewed:** 2026-12-25  
**AQI Scale Standard:** **Indian CPCB National Air Quality Index (0–500)** — Good `0–50`, Satisfactory `51–100`, Moderate `101–200`, Poor `201–300`, Very Poor `301–400`, Severe `401–500`. *(US AQI breakpoints are intentionally NOT substituted even when citing US EPA pollutant health reviews.)*

## Claim Registry

| Claim ID | Pollutant | Health Endpoint | Class | Affected Population | Evidence Strength | Primary Source | Pub / Review | Limitations |
|---|---|---|---|---|---|---|---|---|
| `CLM-PM25-01` | `PM2.5` | Airway irritation, asthma/COPD flares, CVD/stroke, lung cancer (chronic cumulative only), pregnancy outcome associations | Short-term & Long-term | All; elevated in children, older adults, asthma/COPD, CVD, pregnant people, outdoor workers | Strong (IARC Group 1 for chronic outdoor PM) | [WHO 2021](https://www.who.int/publications/i/item/9789240034228), [IARC Vol. 109](https://publications.iarc.fr/538), [US EPA PM](https://www.epa.gov/pm-pollution/health-and-environmental-effects-particulate-matter-pm), [CPCB](https://cpcb.nic.in/) | 2013–2021 / 2026-12-25 | Not a single-day disease predictor; co-varies with indoor smoke. |
| `CLM-PM10-01` | `PM10` | Upper-airway/nose/throat/eye irritation, bronchitis & allergy aggravation | Short-term & Long-term | Allergies, asthma/COPD, children, construction workers | Strong (irritation/upper airway) | [WHO 2021](https://www.who.int/publications/i/item/9789240034228), [CPCB](https://cpcb.nic.in/) | 2014–2021 / 2026-12-25 | Overlaps with fine fraction `PM2.5`. |
| `CLM-NO2-01` | `NO₂` | Bronchial irritation, asthma reactivity, childhood lung-development associations | Short-term & Long-term | Asthma, children, COPD, traffic commuters | Strong (short-term) / Moderate-Strong (long-term) | [US EPA NO₂](https://www.epa.gov/no2-pollution/basic-information-about-no2), [WHO 2021](https://www.who.int/publications/i/item/9789240034228) | 2021–2024 / 2026-12-25 | Co-varies strongly with traffic `PM2.5`. |
| `CLM-SO2-01` | `SO₂` | Rapid bronchoconstriction discomfort, eye/throat stinging, asthma triggers | Short-term & Long-term | Asthma, industrial workers, children, older adults | Strong (short-term bronchoconstriction) | [US EPA SO₂](https://www.epa.gov/so2-pollution/sulfur-dioxide-basics), [CPCB](https://cpcb.nic.in/) | 2014–2024 / 2026-12-25 | Short-duration plumes masked by 24h means. |
| `CLM-CO-01` | `CO` | Reduced oxygen delivery, angina/ischaemia stress, maternal/foetal concern | Short-term & Long-term | CVD, pregnant people, athletes near traffic | Strong (carboxyhaemoglobin mechanism) | [US EPA CO](https://www.epa.gov/co-pollution/basic-information-about-carbon-monoxide-co-outdoor-air-pollution), [WHO 2021](https://www.who.int/publications/i/item/9789240034228) | 2021–2024 / 2026-12-25 | Ambient outdoor levels lower than acute indoor combustion hazards. |
| `CLM-O3-01` | `O₃` | Dry cough, lung-function decrement, afternoon exertion discomfort | Short-term & Long-term | Athletes, children, asthma/COPD, outdoor workers | Strong (short-term lung function) | [US EPA O₃](https://www.epa.gov/ground-level-ozone-pollution/health-effects-ozone-pollution), [WHO 2021](https://www.who.int/publications/i/item/9789240034228) | 2021–2024 / 2026-12-25 | AirSeva physical `O₃` misses summer afternoon spikes (`0/19`). |
| `CLM-NH3-01` | `NH₃` | Upper-airway/eye irritation at high plumes; indirect `PM2.5` precursor | Short-term & indirect | Workers near ag/industrial sources | Limited (ambient urban) | [CPCB](https://cpcb.nic.in/) | 2014 / 2026-12-25 | Not forecasted independently by AirSeva V3.12. |
| `CLM-PB-01` | `Pb` | Multi-pathway neurodevelopmental harm (children), hypertension, pregnancy concern | Long-term cumulative | Children, pregnant people, smelting workers | Strong (multi-pathway toxicology) | [US EPA Lead](https://www.epa.gov/lead-air-pollution/basic-information-about-lead-air-pollution), [CPCB](https://cpcb.nic.in/) | 2014–2024 / 2026-12-25 | Periodic lab sampling only — **unavailable** in live automated feeds. |

## Verified Indian Government Emergency Helplines

Verified `2026-12-25` via official Indian government references (`mha.gov.in`, `nimsme.gov.in`, `vikaspedia.in`):
- **`112`** — Pan-India National Emergency Helpline (ERSS: Police, Fire & Rescue, Medical/Ambulance).
- **`108`** — Emergency Medical Service / Free Ambulance across participating states.
- **`102`** — Maternal & Newborn Ambulance Helpline under government health schemes.

## Expert Review Required Before Clinical Claims

1. Clinical/pulmonology review of 5-tier thresholds across all 11 self-reported profiles and multi-characteristic combinations.
2. Public-health review of Hindi (`HI`) and Telugu (`TE`) advisory translations before removing `draft` status.
3. Occupational-health review of unavoidable outdoor construction/industrial worker guidance.
4. Any future disease-risk prediction would require authorized clinical health-outcome datasets, external validation, ethics approval, and regulatory clearance.

---

## 6. Extensible Multi-Condition Knowledge Base (`v2026.12.2`)

- **Machine-Readable Catalog:** [`data/health_kb/conditions_kb.json`](../data/health_kb/conditions_kb.json) (`schema_version: "1.0"`, `26` scientifically reviewed entries: `11` core profiles + `15` extended medical conditions reachable via searchable **"Other Health Condition"**, plus `19` ambiguous-term disambiguation rules).
- **Special Options:** `no_known_condition` (mutually exclusive baseline) and `not_sure` (cautious precautionary baseline without assuming any diagnosis).
- **Normalizer & Schema Validator:** [`src/condition_kb.py`](../src/condition_kb.py) — mtime-cached JSON loader so future scientifically reviewed conditions require **zero Python code changes**.
  - **Exact synonyms & abbreviations** (e.g., `Reactive Airway Disease` → `asthma`, `HTN`/`high BP` → `hypertension`, `T2DM`/`DM` → `diabetes`, `CAD`/`post-MI`/`angina` → `coronary_artery_disease`, `ILD`/`IPF` → `interstitial_lung_disease`) resolve deterministically.
  - **Ambiguous terms** (`CF`, `BP`, `HD`, `MS`, `RA`, `AS`, `allergy`, `heart problem`, `lung problem`, `breathing problem`, `sugar`, `sinus`) and **fuzzy spelling variations** (e.g., `asthama`) ALWAYS return `status: "needs_confirmation"` so the user explicitly confirms or rejects before condition-specific guidance is applied.
  - **Unsupported or insufficient-evidence entries** return `status: "unsupported_insufficient_evidence"`, apply general CPCB environmental guidance, and explicitly state that AirSeva does NOT fabricate pollutant associations.
  - **Urgent red-flag symptom terms** (e.g., `chest pain`, `cannot breathe`, `blue lips`, `fainting`) trigger an immediate `112 / 108 / 102` alert regardless of AQI.
- **How to Add a Future Scientifically Reviewed Condition:**
  1. Add a JSON object to `conditions` in `data/health_kb/conditions_kb.json` with:
     - `id`, `label`, `category`, `is_primary_profile` (`false` for searchable "Other" catalog), `sensitivity_level` (`0`, `1`, or `2`), `body_systems` (subset of `lungs`, `heart`, `nose_throat`, `eyes`, `child_lungs`, `pregnancy`), `synonyms`, `abbreviations`, `note`, `pollutant_evidence` (keys restricted to `PM2.5`, `PM10`, `NO2`, `SO2`, `CO`, `O3`, `NH3`, `Pb`), `precautions`, `limitations`, `evidence_status` (`strong` | `moderate` | `limited`), `reviewer_status`, `review_date`, and `references` (`https://` URLs only).
  2. Run `python -c "from src.condition_kb import load_conditions_kb; print(len(load_conditions_kb()['conditions']))"` to validate schema, citations, allowed symbols, and absence of fabricated probability phrasing.
  3. Have a qualified public-health/clinical reviewer sign off before changing `reviewer_status`.
