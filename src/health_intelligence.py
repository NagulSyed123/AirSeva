"""
AirSeva Phase 11 — Evidence-Based Environmental Health Intelligence 360° Engine (Layer 2).

STRICT ARCHITECTURAL & SCIENTIFIC SEPARATION:
- Layer 1 (existing frozen ML pipeline): predicts environmental AQI events (0–500 CPCB NAQI).
- Layer 2 (this module): deterministic, transparent, rule-based public-health guidance.

Prohibited invariants:
- ZERO disease prediction probabilities (e.g., never outputs "X% chance of asthma/cancer").
- ZERO AQI summation into cumulative toxicity, organ damage, or lost life expectancy.
- ZERO medical diagnosis, medication prescribing, or dose adjustments.
- ZERO server-side persistence or logging of personal health profiles or symptoms.
- Uses Indian CPCB NAQI categories consistently (never substitutes US AQI cutoffs).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from src.condition_kb import (
    get_conditions_catalog_summary,
    get_conditions_map,
    load_conditions_kb,
    normalize_and_resolve_conditions,
)
from src.environmental_intelligence import build_provenance_record, evaluate_weather_hazards
from src.preprocessing import get_cpcb_category
from src.station_playback import _load_playback_df

KB_VERSION = "2026.12.2"
KB_REVIEW_DATE = "2026-12-25"
KB_REVIEW_STATUS = (
    "Evidence-based educational draft — requires review by qualified public-health / clinical "
    "specialists before being represented as clinically validated."
)

EMERGENCY_ESCALATION: Dict[str, Any] = {
    "applies_regardless_of_aqi": True,
    "headline": "Emergency Warning Signs — Seek Urgent Medical Care Immediately (Regardless of AQI)",
    "warning_signs": [
        "Severe difficulty breathing, gasping, or inability to speak full sentences",
        "Chest pain, pressure, or tightness",
        "Bluish lips, face, or fingertips",
        "Sudden severe wheezing not relieved by your physician-prescribed plan",
        "Confusion, fainting, extreme dizziness, or severe allergic swelling",
    ],
    "india_helplines": [
        {
            "number": "112",
            "label": "Pan-India National Emergency Helpline (ERSS)",
            "scope": "Police, Fire & Rescue, and Medical/Ambulance (press phone power button 3× or use 112 India app)",
            "source_url": "https://www.mha.gov.in/",
        },
        {
            "number": "108",
            "label": "Emergency Medical Service / Free Ambulance",
            "scope": "State-integrated emergency ambulance services across participating Indian states",
            "source_url": "https://vikaspedia.in/",
        },
        {
            "number": "102",
            "label": "Maternal & Newborn Ambulance Helpline",
            "scope": "Dedicated government ambulance service for pregnant women and newborns (112 also reachable)",
            "source_url": "https://vikaspedia.in/",
        },
    ],
    "medical_boundary_note": (
        "AirSeva does not diagnose conditions, prescribe medications, recommend changing medication doses, "
        "or suggest postponing urgent or routine medical care."
    ),
}

POLLUTANT_HEALTH_KB: Dict[str, Dict[str, Any]] = {
    "PM2.5": {
        "claim_id": "CLM-PM25-01",
        "symbol": "PM2.5",
        "formula": "PM₂.₅",
        "name": "Fine Particulate Matter (≤2.5 µm)",
        "unit": "µg/m³",
        "averaging_rule": "24-hour mean (≥16/24 valid hourly readings for CPCB NAQI)",
        "supported_for_city_model": True,
        "description": "Tiny inhalable particles able to penetrate deep into lung alveoli and cross into systemic circulation.",
        "sources": [
            "Vehicular tailpipe exhaust & diesel soot",
            "Crop-residue, biomass & residential solid-fuel burning",
            "Coal power plants, brick kilns & industrial combustion",
            "Secondary aerosols formed chemically from NOₓ, SO₂, and NH₃",
        ],
        "target_body_systems": ["lungs", "heart", "nose_throat", "child_lungs", "pregnancy"],
        "short_term_effects": [
            "Coughing, wheezing, and airway irritation",
            "Worsening of existing asthma symptoms and COPD flare-ups",
            "Aggravation of existing cardiovascular conditions during high episodes",
            "Mild eye or throat irritation in dusty haze",
        ],
        "long_term_associations": [
            "Chronic respiratory disease and reduced lung function growth in children",
            "Population-level associations with cardiovascular disease and stroke",
            "Outdoor particulate matter is classified as carcinogenic to humans (IARC Group 1) under chronic cumulative exposure — NOT from a single day of poor AQI",
            "Epidemiological associations with adverse pregnancy outcomes under prolonged elevated exposure",
        ],
        "sensitive_populations": ["Children", "Older adults", "Asthma / COPD", "Cardiovascular disease", "Pregnant people", "Outdoor workers"],
        "exposure_reduction": [
            "Reduce vigorous outdoor exertion during Poor/Very Poor/Severe episodes",
            "Use well-fitted particulate respirators (N95/FFP2) for unavoidable outdoor travel",
            "Keep windows closed during peak outdoor plumes when indoor cooking smoke is controlled; run HEPA filtration if available",
        ],
        "evidence_strength": "Strong (causal for cardiopulmonary mortality/morbidity; IARC Group 1 for chronic outdoor PM)",
        "references": [
            {"org": "WHO (2021)", "title": "Global Air Quality Guidelines", "url": "https://www.who.int/publications/i/item/9789240034228", "year": "2021"},
            {"org": "IARC (2013)", "title": "Monographs Vol. 109 — Outdoor Air Pollution & PM", "url": "https://publications.iarc.fr/538", "year": "2013"},
            {"org": "CPCB India", "title": "National Air Quality Index (NAQI) Report", "url": "https://cpcb.nic.in/", "year": "2014"},
            {"org": "US EPA", "title": "PM Integrated Science Assessment", "url": "https://www.epa.gov/pm-pollution/health-and-environmental-effects-particulate-matter-pm", "year": "2019"},
        ],
        "review_date": KB_REVIEW_DATE,
        "limitations": "Individual effects depend on dose, duration, baseline health, genetics, and indoor co-exposures. Not a clinical predictor.",
    },
    "PM10": {
        "claim_id": "CLM-PM10-01",
        "symbol": "PM10",
        "formula": "PM₁₀",
        "name": "Coarse Particulate Matter (≤10 µm)",
        "unit": "µg/m³",
        "averaging_rule": "24-hour mean (≥16/24 valid hourly readings for CPCB NAQI)",
        "supported_for_city_model": True,
        "description": "Coarser inhalable dust particles deposited primarily in the nose, throat, and upper bronchial airways.",
        "sources": [
            "Resuspended road dust & unpaved surfaces",
            "Construction, demolition & material handling",
            "Regional windblown soil/desert dust plumes",
            "Brake/tyre wear & quarrying",
        ],
        "target_body_systems": ["nose_throat", "lungs", "eyes", "child_lungs"],
        "short_term_effects": [
            "Nasal, throat, and eye irritation",
            "Sneezing, coughing, and upper-airway discomfort",
            "Aggravation of allergic rhinitis, asthma, or bronchitis symptoms",
        ],
        "long_term_associations": [
            "Chronic upper- and lower-airway irritation under sustained elevated exposure",
            "Reduced respiratory comfort and population-level associations with chronic bronchitis",
        ],
        "sensitive_populations": ["Respiratory allergies", "Asthma / COPD", "Children", "Construction & outdoor workers"],
        "exposure_reduction": [
            "Avoid unpaved dusty corridors during windy periods",
            "Use protective eyewear and fitted particulate masks near active dust/construction sites",
        ],
        "evidence_strength": "Strong (short-term respiratory & irritation; overlaps with fine fraction PM2.5)",
        "references": [
            {"org": "WHO (2021)", "title": "Global Air Quality Guidelines — PM10", "url": "https://www.who.int/publications/i/item/9789240034228", "year": "2021"},
            {"org": "CPCB India", "title": "National Air Quality Index (NAQI) Report", "url": "https://cpcb.nic.in/", "year": "2014"},
        ],
        "review_date": KB_REVIEW_DATE,
        "limitations": "PM10 mass includes PM2.5; health attribution reflects overlapping fractions.",
    },
    "NO2": {
        "claim_id": "CLM-NO2-01",
        "symbol": "NO2",
        "formula": "NO₂",
        "name": "Nitrogen Dioxide",
        "unit": "µg/m³",
        "averaging_rule": "24-hour mean (≥16/24 valid hourly readings for CPCB NAQI)",
        "supported_for_city_model": True,
        "description": "Reactive reddish-brown gas produced primarily by urban traffic and high-temperature fuel combustion.",
        "sources": [
            "On-road petrol/diesel traffic congestion",
            "Thermal power plants & industrial boilers",
            "Backup diesel generators & construction engines",
        ],
        "target_body_systems": ["lungs", "nose_throat", "child_lungs"],
        "short_term_effects": [
            "Airway lining irritation near busy traffic corridors",
            "Increased bronchial reactivity and worsening of asthma symptoms",
            "Mild coughing or throat discomfort during rush-hour commutes",
        ],
        "long_term_associations": [
            "Epidemiological associations with reduced lung function growth and asthma development in children",
            "Chronic respiratory inflammation under sustained multi-year urban traffic exposure",
        ],
        "sensitive_populations": ["Asthma", "Children", "COPD", "Daily traffic commuters"],
        "exposure_reduction": [
            "Route walks, cycling, or waiting away from dense arterial traffic lanes",
            "Standard particulate respirators (N95) do NOT filter gaseous NO₂ effectively — distance and ventilation management remain essential",
        ],
        "evidence_strength": "Strong (short-term asthma/respiratory morbidity); Moderate-to-Strong (long-term childhood asthma associations)",
        "references": [
            {"org": "US EPA", "title": "NO₂ Health Effects", "url": "https://www.epa.gov/no2-pollution/basic-information-about-no2", "year": "2024"},
            {"org": "WHO (2021)", "title": "Global Air Quality Guidelines — NO₂", "url": "https://www.who.int/publications/i/item/9789240034228", "year": "2021"},
        ],
        "review_date": KB_REVIEW_DATE,
        "limitations": "NO₂ strongly co-varies with traffic PM2.5; isolating NO₂-only effects in observational studies is difficult.",
    },
    "SO2": {
        "claim_id": "CLM-SO2-01",
        "symbol": "SO2",
        "formula": "SO₂",
        "name": "Sulfur Dioxide",
        "unit": "µg/m³",
        "averaging_rule": "24-hour mean (≥16/24 valid hourly readings for CPCB NAQI)",
        "supported_for_city_model": True,
        "description": "Pungent gas emitted from sulfur-containing coal/oil combustion and smelting; precursor to sulfate PM2.5.",
        "sources": [
            "Coal- and oil-fired power generation",
            "Industrial smelting, refining & brick kilns",
            "High-sulfur bunker fuels near port zones",
        ],
        "target_body_systems": ["lungs", "nose_throat", "eyes"],
        "short_term_effects": [
            "Rapid upper-airway irritation and bronchoconstriction discomfort in sensitive airways",
            "Throat/eye stinging and asthma triggers near industrial stacks",
        ],
        "long_term_associations": [
            "Chronic airway irritation in heavily industrialized communities",
            "Contributes indirectly to chronic cardiopulmonary burden via secondary sulfate PM2.5",
        ],
        "sensitive_populations": ["Asthma", "Outdoor industrial workers", "Children", "Older adults"],
        "exposure_reduction": [
            "Limit vigorous outdoor activity downwind of industrial plumes",
            "Note that standard N95 particulate masks do not block gaseous SO₂",
        ],
        "evidence_strength": "Strong (short-term respiratory/bronchoconstriction in asthma)",
        "references": [
            {"org": "US EPA", "title": "SO₂ Health Effects", "url": "https://www.epa.gov/so2-pollution/sulfur-dioxide-basics", "year": "2024"},
            {"org": "CPCB India", "title": "NAQI Breakpoints", "url": "https://cpcb.nic.in/", "year": "2014"},
        ],
        "review_date": KB_REVIEW_DATE,
        "limitations": "Peak effects often occur over brief minutes-long plumes not resolved by 24h city means.",
    },
    "CO": {
        "claim_id": "CLM-CO-01",
        "symbol": "CO",
        "formula": "CO",
        "name": "Carbon Monoxide",
        "unit": "mg/m³",
        "averaging_rule": "Max 8-hour rolling mean (≥6/8 valid hours for CPCB NAQI)",
        "supported_for_city_model": True,
        "description": "Colorless, odorless gas from incomplete combustion that binds to haemoglobin and lowers oxygen delivery.",
        "sources": [
            "Incomplete combustion in idling traffic and older engines",
            "Backup generator sets in poorly ventilated spaces",
            "Indoor biomass/charcoal cooking & open waste burning",
        ],
        "target_body_systems": ["heart", "pregnancy"],
        "short_term_effects": [
            "Reduced exercise tolerance, fatigue, or headache near heavy enclosed combustion",
            "Increased cardiac oxygen-demand stress in individuals with ischaemic heart disease",
        ],
        "long_term_associations": [
            "Epidemiological concern for maternal/foetal oxygen delivery under sustained elevated exposure",
            "Not a primary driver of outdoor chronic respiratory disease at typical urban ambient levels compared to PM2.5",
        ],
        "sensitive_populations": ["Cardiovascular disease", "Pregnant people", "Athletes exercising near traffic"],
        "exposure_reduction": [
            "Avoid idling garages, enclosed tunnels, and poorly ventilated combustion sources",
            "Particulate masks (N95) do NOT block CO gas — ensure proper ventilation & CO-alarm safety indoors",
        ],
        "evidence_strength": "Strong (acute carboxyhaemoglobin mechanism & cardiovascular ischaemia stress)",
        "references": [
            {"org": "US EPA", "title": "CO Health Effects", "url": "https://www.epa.gov/co-pollution/basic-information-about-carbon-monoxide-co-outdoor-air-pollution", "year": "2024"},
            {"org": "WHO (2021)", "title": "Global Air Quality Guidelines — CO", "url": "https://www.who.int/publications/i/item/9789240034228", "year": "2021"},
        ],
        "review_date": KB_REVIEW_DATE,
        "limitations": "Acute indoor CO poisoning is far higher-risk than typical ambient city-level outdoor CO.",
    },
    "O3": {
        "claim_id": "CLM-O3-01",
        "symbol": "O3",
        "formula": "O₃",
        "name": "Ground-Level Ozone",
        "unit": "µg/m³",
        "averaging_rule": "Max 8-hour rolling mean (≥6/8 valid hours for CPCB NAQI)",
        "supported_for_city_model": True,
        "description": "Photochemical oxidant gas formed when NOₓ and VOCs react in strong sunlight; peaks on warm afternoons.",
        "sources": [
            "Photochemical reaction of traffic/industrial NOₓ + VOCs under sunlight",
            "Warm stagnant afternoons downwind of metropolitan cores",
            "Solvent evaporation & biogenic VOCs",
        ],
        "target_body_systems": ["lungs", "nose_throat", "eyes", "child_lungs"],
        "short_term_effects": [
            "Dry cough, throat tightness, and reduced lung function during deep outdoor breathing",
            "Eye irritation and heightened asthma discomfort during sunny afternoon exertion",
        ],
        "long_term_associations": [
            "Repeated warm-season exposure is associated with chronic airway inflammation and reduced lung function in population studies",
        ],
        "sensitive_populations": ["Athletes & runners", "Children playing outdoors", "Asthma / COPD", "Outdoor workers"],
        "exposure_reduction": [
            "Shift vigorous outdoor workouts away from peak sunny afternoon ozone hours when possible",
            "N95 particulate masks do NOT block gaseous ozone",
        ],
        "evidence_strength": "Strong (short-term lung function decrement & respiratory symptoms)",
        "references": [
            {"org": "US EPA", "title": "Ground-level Ozone Health Effects", "url": "https://www.epa.gov/ground-level-ozone-pollution/health-effects-ozone-pollution", "year": "2024"},
            {"org": "WHO (2021)", "title": "Global Air Quality Guidelines — O₃", "url": "https://www.who.int/publications/i/item/9789240034228", "year": "2021"},
        ],
        "review_date": KB_REVIEW_DATE,
        "limitations": "AirSeva's physical O₃ model misses sharp summer afternoon tail spikes (0/19 events in 2025–2026).",
    },
    "NH3": {
        "claim_id": "CLM-NH3-01",
        "symbol": "NH3",
        "formula": "NH₃",
        "name": "Ammonia (Where Available)",
        "unit": "µg/m³",
        "averaging_rule": "24-hour mean (CPCB NAQI includes NH₃ where monitored)",
        "supported_for_city_model": False,
        "description": "Alkaline gas mainly from agriculture, waste, and industrial processes; key chemical precursor forming secondary PM2.5.",
        "sources": [
            "Agricultural fertilizers & livestock emissions",
            "Waste decomposition & sewage treatment",
            "Industrial fertilizer/refrigeration leaks",
        ],
        "target_body_systems": ["nose_throat", "eyes"],
        "short_term_effects": [
            "Eye, nose, and throat irritation mainly at high localized industrial/agricultural concentrations",
        ],
        "long_term_associations": [
            "Indirect population health impact primarily via chemical conversion into secondary ammonium sulfate/nitrate PM2.5",
        ],
        "sensitive_populations": ["Outdoor workers near agricultural/industrial sites", "Asthma / airway sensitivity"],
        "exposure_reduction": [
            "Avoid lingering near strong pungent agricultural or chemical plumes; monitor PM2.5 alongside NH₃",
        ],
        "evidence_strength": "Limited (for typical ambient urban concentrations; stronger indirect role via PM2.5 formation)",
        "references": [
            {"org": "CPCB India", "title": "NAQI Technical Report (NH₃ 24h Breakpoints)", "url": "https://cpcb.nic.in/", "year": "2014"},
        ],
        "review_date": KB_REVIEW_DATE,
        "limitations": "Not independently forecasted by AirSeva V3.12; included only when monitoring stations report NH₃.",
    },
    "Pb": {
        "claim_id": "CLM-PB-01",
        "symbol": "Pb",
        "formula": "Pb",
        "name": "Lead (Airborne — Not in Live Feed)",
        "unit": "µg/m³",
        "averaging_rule": "24-hour / annual gravimetric lab sampling (NOT hourly CAAQM)",
        "supported_for_city_model": False,
        "description": "Heavy metal particle regulated under CPCB NAQI via periodic manual lab filter analysis — unavailable in live automated feeds.",
        "sources": [
            "Battery recycling, metal smelting & industrial emissions",
            "Legacy contaminated soil/paint dust resuspension",
        ],
        "target_body_systems": ["child_lungs", "heart", "pregnancy"],
        "short_term_effects": [
            "Typical ambient urban air rarely produces acute symptoms; acute toxicity usually stems from occupational or ingestion exposures",
        ],
        "long_term_associations": [
            "Cumulative chronic exposure (multi-pathway: dust, water, air) is linked to neurodevelopmental harm in children, hypertension, and adverse pregnancy outcomes",
        ],
        "sensitive_populations": ["Children", "Pregnant people", "Smelting/battery-recycling workers"],
        "exposure_reduction": [
            "Prevent track-in dust indoors near industrial zones and follow occupational hygiene guidelines",
        ],
        "evidence_strength": "Strong (chronic multi-pathway toxicological evidence; ambient live Indian readings unavailable here)",
        "references": [
            {"org": "US EPA", "title": "Lead Air Pollution & Health", "url": "https://www.epa.gov/lead-air-pollution/basic-information-about-lead-air-pollution", "year": "2024"},
            {"org": "CPCB India", "title": "NAQI Technical Report (Pb Breakpoints)", "url": "https://cpcb.nic.in/", "year": "2014"},
        ],
        "review_date": KB_REVIEW_DATE,
        "limitations": "AirSeva NEVER fabricates or forecasts airborne Lead; live/daily automated CPCB feeds do not supply real-time Pb.",
    },
}

BODY_SYSTEMS: Dict[str, Dict[str, Any]] = {
    "lungs": {
        "id": "lungs",
        "label": "Lungs & Respiratory Airways",
        "supported_pollutants": ["PM2.5", "PM10", "NO2", "SO2", "O3"],
        "how_affected": "Inhaled gases and fine particles irritate bronchial linings and deep alveoli, triggering local inflammation and bronchoconstriction discomfort.",
        "short_term": ["Coughing", "Wheezing", "Airway irritation", "Breathing discomfort", "Worsening of existing asthma or COPD"],
        "long_term": ["Chronic respiratory disease", "Reduced lung function", "COPD progression", "Lung cancer association under long-term cumulative PM2.5 exposure (NOT one poor-AQI day)"],
        "vulnerable": ["People with asthma", "COPD / chronic lung disease", "Children", "Older adults", "Outdoor workers & athletes"],
        "prevention": ["Ease vigorous outdoor exertion on high-AQI days", "Wear fitted N95/FFP2 masks for unavoidable particulate exposure (less effective against gases like O₃/NO₂/SO₂)", "Follow existing clinician-prescribed care plans"],
        "refs": ["WHO (2021)", "IARC Vol. 109 (2013)", "CPCB NAQI"],
    },
    "heart": {
        "id": "heart",
        "label": "Heart & Cardiovascular System",
        "supported_pollutants": ["PM2.5", "CO", "Pb"],
        "how_affected": "Very fine particles provoke systemic inflammation and vascular stress; carbon monoxide reduces oxygen-carrying capacity of haemoglobin.",
        "short_term": ["Aggravation of existing cardiovascular conditions", "Reduced stamina or chest discomfort during heavy pollution exertion"],
        "long_term": ["Population-level associations with cardiovascular disease and stroke under cumulative multi-year exposure"],
        "vulnerable": ["Cardiovascular disease", "Older adults", "Pregnant people (for CO oxygen demand)"],
        "prevention": ["Avoid strenuous exertion near dense traffic or Poor+ AQI", "Seek urgent medical care (112/108) immediately for chest pain regardless of AQI"],
        "refs": ["WHO (2021)", "US EPA PM & CO Assessments"],
    },
    "nose_throat": {
        "id": "nose_throat",
        "label": "Nose & Throat (Upper Airways)",
        "supported_pollutants": ["PM10", "PM2.5", "NO2", "SO2", "O3", "NH3"],
        "how_affected": "Coarse dust and irritant gases deposit directly on nasal and pharyngeal mucosa.",
        "short_term": ["Nasal irritation or congestion", "Dry throat, soreness, sneezing, or coughing"],
        "long_term": ["Persistent mucosal irritation under chronic dusty or traffic-heavy exposure"],
        "vulnerable": ["Respiratory allergies", "Asthma", "Daily commuters", "Construction & road workers"],
        "prevention": ["Prefer lower-traffic routes", "Use fitted particulate masks near road dust and construction"],
        "refs": ["CPCB NAQI", "US EPA PM10/NO₂/SO₂"],
    },
    "eyes": {
        "id": "eyes",
        "label": "Eyes (Ocular Surface)",
        "supported_pollutants": ["PM10", "O3", "SO2", "NH3"],
        "how_affected": "Airborne dust and oxidative/irritant gases disturb the tear film and conjunctiva.",
        "short_term": ["Eye stinging, redness, watering, or gritty discomfort"],
        "long_term": ["Dry-eye irritation symptoms in persistently dusty or high-ozone environments"],
        "vulnerable": ["Outdoor workers", "Cyclists & two-wheeler commuters", "People with allergic conjunctivitis"],
        "prevention": ["Wear wrap-around sunglasses/protective eyewear outdoors during dusty or smoky conditions"],
        "refs": ["CPCB NAQI", "WHO (2021)"],
    },
    "child_lungs": {
        "id": "child_lungs",
        "label": "Child Respiratory Development",
        "supported_pollutants": ["PM2.5", "PM10", "NO2", "O3", "Pb"],
        "how_affected": "Children breathe more air per kilogram of body weight and spend more active time outdoors while lungs are still developing.",
        "short_term": ["Coughing, wheezing, or reduced outdoor play stamina", "School-day asthma symptom flare-ups"],
        "long_term": ["Population-level associations with slower lung-function development under prolonged multi-year exposure; multi-pathway lead affects neurodevelopment"],
        "vulnerable": ["Children & adolescents", "Students commuting or playing outdoor sports"],
        "prevention": ["Shift vigorous school sports indoors during Poor/Very Poor/Severe AQI", "Keep asthma action plans accessible with school caregivers"],
        "refs": ["WHO (2021)", "US EPA PM/NO₂/Lead"],
    },
    "pregnancy": {
        "id": "pregnancy",
        "label": "Pregnancy-Related Exposure Concerns",
        "supported_pollutants": ["PM2.5", "CO", "Pb"],
        "how_affected": "Elevated fine particulate exposure induces systemic inflammation/cardiopulmonary stress, while CO competes with oxygen transport.",
        "short_term": ["Fatigue, shortness of breath, or upper-airway irritation"],
        "long_term": ["Epidemiological population-level associations with adverse pregnancy outcomes under prolonged elevated exposure (NOT from a single poor-AQI day)"],
        "vulnerable": ["Pregnant individuals (especially with co-existing asthma or cardiac conditions)"],
        "prevention": ["Reduce prolonged traffic/smoke exposure and keep indoor cooking spaces well-ventilated away from smoke", "Discuss individual prenatal precautions with an obstetric clinician; call 112 / 102 for urgent symptoms"],
        "refs": ["WHO (2021)", "US EPA PM & CO Guidance"],
    },
}

PROFILES_360: Dict[str, Dict[str, Any]] = {
    "healthy_adult": {"label": "General adult", "sensitivity": 0, "body_focus": ["lungs", "nose_throat"], "note": "Standard adult tolerance; heavy exertion at Poor+ AQI still causes irritation."},
    "children": {"label": "Child or adolescent", "sensitivity": 1, "body_focus": ["child_lungs", "lungs"], "note": "Developing lungs inhale higher air volume per kg body weight during play."},
    "elderly": {"label": "Older adult (65+)", "sensitivity": 1, "body_focus": ["lungs", "heart"], "note": "Reduced cardiopulmonary reserve elevates sensitivity to particulates."},
    "asthma": {"label": "Person with asthma", "sensitivity": 2, "body_focus": ["lungs", "nose_throat"], "note": "PM2.5, NO₂, SO₂, and O₃ can trigger bronchoconstriction even at Moderate AQI."},
    "copd_chronic_lung": {"label": "COPD or chronic lung disease", "sensitivity": 2, "body_focus": ["lungs"], "note": "Elevated particulate or gas exposure risks breathlessness and flare-ups."},
    "cardiovascular": {"label": "Cardiovascular disease", "sensitivity": 2, "body_focus": ["heart", "lungs"], "note": "Fine particles and CO add cardiopulmonary stress during elevated AQI."},
    "respiratory_allergies": {"label": "Respiratory allergies", "sensitivity": 1, "body_focus": ["nose_throat", "eyes", "lungs"], "note": "Dust (PM10) and irritants worsen sneezing, congestion, and itchy eyes."},
    "pregnant": {"label": "Pregnant person", "sensitivity": 2, "body_focus": ["pregnancy", "heart", "lungs"], "note": "Public health agencies advise minimizing sustained PM2.5 and CO exposure."},
    "outdoor_worker": {"label": "Outdoor worker", "sensitivity": 1, "body_focus": ["lungs", "eyes", "nose_throat"], "note": "Long shift duration increases total ambient exposure — focus on practical mitigation."},
    "athlete": {"label": "Athlete", "sensitivity": 1, "body_focus": ["lungs", "heart"], "note": "Deep high-ventilation breathing increases inhaled pollutant volume."},
    "student_commuter": {"label": "Student or daily commuter", "sensitivity": 1, "body_focus": ["nose_throat", "lungs", "eyes"], "note": "Traffic-corridor NO₂, PM2.5, and dust peak during rush-hour transit."},
}

ACTIVITIES_360: Dict[str, Dict[str, Any]] = {
    "walking": {"label": "Walking", "load": 0, "essential": False, "outdoor": True},
    "jogging": {"label": "Running and jogging", "load": 2, "essential": False, "outdoor": True},
    "cycling": {"label": "Cycling", "load": 2, "essential": False, "outdoor": True},
    "outdoor_sports": {"label": "Outdoor sports", "load": 2, "essential": False, "outdoor": True},
    "school_attendance": {"label": "School attendance", "load": 0, "essential": True, "outdoor": True},
    "college_commuting": {"label": "College commuting", "load": 0, "essential": True, "outdoor": True},
    "office_commuting": {"label": "Office commuting", "load": 0, "essential": True, "outdoor": True},
    "outdoor_industrial_work": {"label": "Outdoor industrial work", "load": 2, "essential": True, "outdoor": True},
    "construction_work": {"label": "Construction work", "load": 2, "essential": True, "outdoor": True},
    "essential_shopping": {"label": "Essential shopping", "load": 0, "essential": True, "outdoor": True},
    "indoor_exercise": {"label": "Indoor exercise", "load": 0, "essential": False, "outdoor": False},
}

REC_LABELS_5 = {
    "reasonable": "Generally reasonable with normal precautions",
    "precautions": "Proceed with precautions",
    "reduce_postpone": "Reduce intensity or consider postponement",
    "prefer_indoor": "Prefer a cleaner indoor alternative",
    "insufficient": "Insufficient information to advise",
}

# Presentation-only user-friendly mapping of the exact same 5-tier advisory outputs.
# Never alters thresholds, scores, or the underlying evidence-based decision logic.
REC_FRIENDLY_LABELS: Dict[str, Dict[str, str]] = {
    "en": {
        "reasonable": "You can go outside — normal precautions recommended.",
        "precautions": "You can go outside, but be careful.",
        "reduce_postpone": "Limit outdoor activities.",
        "prefer_indoor": "Prefer staying indoors.",
        "insufficient": "Insufficient information to recommend.",
    },
    "hi": {
        "reasonable": "आप बाहर जा सकते हैं — सामान्य सावधानियां बरतें।",
        "precautions": "आप बाहर जा सकते हैं, लेकिन सावधानी रखें।",
        "reduce_postpone": "बाहरी गतिविधियां सीमित रखें।",
        "prefer_indoor": "घर के अंदर रहना बेहतर रहेगा।",
        "insufficient": "सलाह देने के लिए पर्याप्त जानकारी नहीं है।",
    },
    "te": {
        "reasonable": "మీరు బయటకు వెళ్ళవచ్చు — సాధారణ జాగ్రత్తలు పాటించండి.",
        "precautions": "మీరు బయటకు వెళ్ళవచ్చు, కానీ జాగ్రత్తగా ఉండండి.",
        "reduce_postpone": "బయటి కార్యకలాపాలను పరిమితం చేయండి.",
        "prefer_indoor": "ఇంటి లోపలే ఉండటం మంచిది.",
        "insufficient": "సూచన ఇవ్వడానికి తగిన సమాచారం లేదు.",
    },
}

_TONE_TO_CODE = {
    "green": "reasonable",
    "yellow": "precautions",
    "orange": "reduce_postpone",
    "red": "prefer_indoor",
    "grey": "insufficient",
    "gray": "insufficient",
}

SAFETY_BOUNDARY_NOTE = (
    "No outdoor exposure is guaranteed completely risk-free, and staying indoors reduces rather than eliminates pollution exposure."
)


def get_friendly_rec_label(code_or_tone: Optional[str], lang: str = "en") -> str:
    """Return user-friendly presentation message for an existing 5-tier code or color tone."""
    raw = str(code_or_tone or "").strip().lower()
    code = _TONE_TO_CODE.get(raw, raw)
    lang_map = REC_FRIENDLY_LABELS.get(lang, REC_FRIENDLY_LABELS["en"])
    return lang_map.get(code, lang_map["insufficient"])

TRANSLATIONS_DRAFT: Dict[str, Dict[str, str]] = {
    "en": {
        "lang": "English",
        "review_status": "source_english_draft_pending_clinical_review",
        "heading_360": "Environmental Health Intelligence 360°",
        "short_term_title": "Short-Term Exposure Awareness",
        "long_term_title": "Long-Term Exposure Awareness",
        "emergency_prefix": "Emergency signs (severe breathlessness / chest pain): call 112 or 108 immediately regardless of AQI.",
        "reasonable": REC_LABELS_5["reasonable"],
        "precautions": REC_LABELS_5["precautions"],
        "reduce_postpone": REC_LABELS_5["reduce_postpone"],
        "prefer_indoor": REC_LABELS_5["prefer_indoor"],
        "insufficient": REC_LABELS_5["insufficient"],
    },
    "hi": {
        "lang": "हिन्दी (Hindi — Draft)",
        "review_status": "draft_awaiting_qualified_public_health_review",
        "heading_360": "पर्यावरणीय स्वास्थ्य इंटेलिजेंस 360°",
        "short_term_title": "अल्पकालिक संपर्क जागरूकता",
        "long_term_title": "दीर्घकालिक संपर्क जागरूकता (एक दिन से नहीं)",
        "emergency_prefix": "आपातकालीन लक्षण (गंभीर सांस फूलना / सीने में दर्द): AQI की परवाह किए बिना तुरंत 112 या 108 पर कॉल करें।",
        "reasonable": "सामान्य सावधानियों के साथ उचित",
        "precautions": "उचित सावधानी के साथ आगे बढ़ें",
        "reduce_postpone": "तीव्रता कम करें या स्थगित करने पर विचार करें",
        "prefer_indoor": "स्वच्छ इनडोर विकल्प को प्राथमिकता दें",
        "insufficient": "सलाह देने के लिए पर्याप्त जानकारी नहीं है",
    },
    "te": {
        "lang": "తెలుగు (Telugu — Draft)",
        "review_status": "draft_awaiting_qualified_public_health_review",
        "heading_360": "పర్యావరణ ఆరోగ్య ఇంటెలిజెన్స్ 360°",
        "short_term_title": "స్వల్పకాలిక ఎక్స్‌పోజర్ అవగాహన",
        "long_term_title": "దీర్ఘకాలిక ఎక్స్‌పోజర్ అవగాహన (ఒక రోజుతో కాదు)",
        "emergency_prefix": "అత్యవసర లక్షణాలు (తీవ్ర శ్వాస ఆడకపోవడం / ఛాతీ నొప్పి): AQI తో సంబంధం లేకుండా వెంటనే 112 లేదా 108 కి కాల్ చేయండి.",
        "reasonable": "సాధారణ జాగ్రత్తలతో అనుకూలం",
        "precautions": "తగిన జాగ్రత్తలతో కొనసాగండి",
        "reduce_postpone": "తీవ్రతను తగ్గించండి లేదా వాయిదా వేయడాన్ని పరిశీలించండి",
        "prefer_indoor": "శుభ్రమైన ఇంటి లోపలి ప్రత్యామ్నాయాన్ని ఎంచుకోండి",
        "insufficient": "సలహా ఇవ్వడానికి తగిన సమాచారం లేదు",
    },
}

INDOOR_AIR_GUIDANCE: Dict[str, Any] = {
    "indoor_aqi": None,
    "indoor_sensor_connected": False,
    "indoor_status_label": "Indoor AQI unavailable — no indoor sensor connected.",
    "points": [
        "Outdoor pollutants (especially PM2.5 and gases) can infiltrate buildings through gaps and open windows.",
        "Indoor cooking fumes, biomass stoves, tobacco smoke, incense, candles, and harsh cleaners can elevate indoor pollution even when outdoor AQI is low.",
        "Ventilation vs. sealing depends on actual conditions: ventilate during cooking or lower-outdoor-AQI windows; minimize open windows during severe outdoor smoke/haze.",
        "Staying indoors does NOT automatically guarantee clean or safe air.",
        "Properly fitted particulate respirators (N95/FFP2) help reduce particle inhalation (PM2.5/PM10) but do NOT protect effectively against gaseous pollutants such as O₃, NO₂, SO₂, or CO.",
        "Consider shifting heavy workouts to lower-exposure ventilated/filtered indoor spaces.",
    ],
}

SYMPTOM_AWARENESS: Dict[str, Any] = {
    "disclaimer": (
        "Educational symptom awareness only — NOT an automated diagnosis tool. "
        "These symptoms can have many causes unrelated to air pollution (e.g., infections, allergies, cardiac or chronic conditions)."
    ),
    "possible_pollution_related": [
        "Coughing or dry throat",
        "Wheezing or chest tightness",
        "Nasal irritation, sneezing, or congestion",
        "Eye stinging, redness, or watering",
        "Breathing discomfort or reduced exertion stamina",
    ],
    "note": "If symptoms persist or worsen, consult a qualified healthcare professional rather than relying solely on AQI readings.",
}


def _classify_5_tier(
    aqi: Optional[float],
    interval_high: Optional[float],
    profiles: Sequence[str],
    activity_key: str,
    duration_minutes: int,
    reliability_status: str,
    effective_sensitivity: Optional[int] = None,
) -> Dict[str, Any]:
    rs = (reliability_status or "").lower()
    if aqi is None or rs.startswith("unavailable") or rs == "unsupported_location":
        return {"code": "insufficient", "label": REC_LABELS_5["insufficient"], "tone": "grey", "borderline": False}

    act = ACTIVITIES_360.get(activity_key, ACTIVITIES_360["walking"])
    if effective_sensitivity is not None:
        max_sens = max(0, min(2, int(effective_sensitivity)))
    else:
        max_sens = max((PROFILES_360[p]["sensitivity"] for p in profiles if p in PROFILES_360), default=0)
    is_dur_long = int(duration_minutes) >= 60
    val = float(aqi)
    hi = float(interval_high) if interval_high is not None else val
    crossed = [t for t in (100, 200, 300, 400) if val <= t < hi]

    if not act["outdoor"]:
        # Indoor exercise: never claim risk-free (indoor sources/infiltration still apply)
        code = "precautions" if val > 200 or max_sens >= 2 else "reasonable"
        return {"code": code, "label": REC_LABELS_5[code], "tone": "yellow" if code == "precautions" else "green", "borderline": bool(crossed)}

    strain = max_sens + act["load"] + (1 if is_dur_long else 0)
    if val > 300:
        code = "reduce_postpone" if act["essential"] and act["load"] == 0 else "prefer_indoor"
    elif val > 200:
        if max_sens >= 2 or (act["load"] >= 2 and not act["essential"]) or hi > 300:
            code = "prefer_indoor"
        else:
            code = "reduce_postpone"
    elif val > 100:
        if strain >= 3 or (hi > 200 and max_sens >= 1):
            code = "reduce_postpone"
        else:
            code = "precautions"
    elif val > 50:
        code = "precautions" if (max_sens >= 2 or hi > 100) else "reasonable"
    else:
        code = "precautions" if rs in ("stale", "degraded_partial", "uncertain_degraded") else "reasonable"

    tone_map = {"reasonable": "green", "precautions": "yellow", "reduce_postpone": "orange", "prefer_indoor": "red", "insufficient": "grey"}
    return {"code": code, "label": REC_LABELS_5[code], "tone": tone_map[code], "borderline": bool(crossed), "crossed_thresholds": crossed}


def get_knowledge_base_payload() -> Dict[str, Any]:
    ext_kb = load_conditions_kb()
    return {
        "kb_version": KB_VERSION,
        "kb_ext_version": ext_kb.get("kb_version"),
        "schema_version": ext_kb.get("schema_version"),
        "extensibility_schema_path": "data/health_kb/conditions_kb.json",
        "extensibility_guide": ext_kb.get("extensibility_guide"),
        "condition_count": len(ext_kb.get("conditions", [])),
        "review_date": KB_REVIEW_DATE,
        "review_status": KB_REVIEW_STATUS,
        "aqi_standard": "Indian CPCB National AQI (0–500; Good 0–50, Satisfactory 51–100, Moderate 101–200, Poor 201–300, Very Poor 301–400, Severe 401–500)",
        "pollutants": list(POLLUTANT_HEALTH_KB.values()),
        "body_systems": list(BODY_SYSTEMS.values()),
        "profiles": [{"key": k, **v} for k, v in PROFILES_360.items()],
        "special_options": ext_kb.get("special_options", []),
        "conditions_catalog": get_conditions_catalog_summary(),
        "activities": [{"key": k, **v} for k, v in ACTIVITIES_360.items()],
        "indoor_air": INDOOR_AIR_GUIDANCE,
        "symptom_awareness": SYMPTOM_AWARENESS,
        "emergency_escalation": EMERGENCY_ESCALATION,
        "translations": TRANSLATIONS_DRAFT,
    }


def compute_exposure_proxy_summary(city: str, days: int = 30) -> Dict[str, Any]:
    """
    Environmental exposure PROXY computed strictly from real xkdr_cpcb_daily_v3.parquet observations.
    Never sums AQI values into toxicity, organ damage, or life-expectancy claims.
    Missing dates remain unavailable (never treated as zero).
    """
    pair, _, _ = _load_playback_df()
    if pair is None:
        return {"available": False, "city": city, "note": "Historical archive unavailable."}
    df, _ = pair
    sub = df.loc[(df["City"] == city) & (df["AQI"].notna())].sort_values("Date_str")
    if sub.empty:
        return {"available": False, "city": city, "note": f"No historical archive records for {city}."}

    def _slice_stats(frame):
        vals = [float(v) for v in frame["AQI"].tolist() if v is not None and math.isfinite(float(v))]
        if not vals:
            return None
        poor_days = sum(1 for v in vals if v > 200)
        high_risk_days = sum(1 for v in vals if v > 300)
        max_streak = cur_streak = 0
        for v in vals:
            if v > 200:
                cur_streak += 1
                max_streak = max(max_streak, cur_streak)
            else:
                cur_streak = 0
        return {
            "observed_days": len(vals),
            "mean_aqi": round(sum(vals) / len(vals), 1),
            "max_aqi": round(max(vals), 1),
            "min_aqi": round(min(vals), 1),
            "poor_or_worse_days_gt200": poor_days,
            "high_risk_days_gt300": high_risk_days,
            "max_consecutive_poor_days": max_streak,
        }

    tail7 = sub.tail(7)
    tail30 = sub.tail(30)
    tail90 = sub.tail(90) if len(sub) >= 60 else None
    recent_rows = []
    for _, r in sub.tail(max(7, min(60, int(days or 30)))).iterrows():
        av = float(r["AQI"])
        recent_rows.append({
            "date": str(r["Date_str"]),
            "aqi": round(av, 1),
            "category": get_cpcb_category(av)["category"],
            "pm25": round(float(r["PM2.5"]), 1) if "PM2.5" in r and r["PM2.5"] == r["PM2.5"] else None,
            "pm10": round(float(r["PM10"]), 1) if "PM10" in r and r["PM10"] == r["PM10"] else None,
        })
    return {
        "available": True,
        "city": city,
        "label": "Environmental Exposure Proxy (NOT measured personal pollution dose)",
        "source": "xkdr_cpcb_daily_v3.parquet (actual daily ground observations only)",
        "archive_latest_date": str(sub["Date_str"].iloc[-1]),
        "window_7d": _slice_stats(tail7),
        "window_30d": _slice_stats(tail30),
        "window_90d": _slice_stats(tail90) if tail90 is not None else None,
        "recent_series": recent_rows,
        "disclaimer": (
            "Environmental exposure proxy only — NOT a measured personal pollution dose. "
            "AirSeva never sums AQI values to estimate organ damage, disease probability, or lost life expectancy. "
            "Missing records are excluded as unavailable, never treated as zero."
        ),
    }


def evaluate_health_intelligence(
    *,
    city: str,
    current_aqi: Optional[float],
    predicted_aqi: Optional[float],
    interval: Optional[Dict[str, Any]],
    current_dominant_pollutant: Optional[str],
    predicted_dominant_pollutant: Optional[str],
    observed_pollutants: Optional[Dict[str, Any]],
    profiles: Sequence[str],
    activity_key: str,
    duration_minutes: int,
    reliability_status: str,
    freshness_status: str,
    ml_high_risk_prob_pct: Optional[float] = None,
    lang: str = "en",
    include_exposure_proxy: bool = True,
    custom_conditions: Optional[Sequence[str]] = None,
    confirmed_condition_ids: Optional[Sequence[str]] = None,
    rejected_terms: Optional[Sequence[str]] = None,
    no_known_condition: bool = False,
    not_sure: bool = False,
    weather_data: Optional[Dict[str, Any]] = None,
    coordinates: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """
    Layer 2 deterministic, extensible multi-condition health intelligence assessment.
    Supports multi-select profiles, "No Known Condition", "Not Sure", searchable/free-text
    conditions with synonym/typo normalization, ambiguity confirmation prompts, and honest
    unsupported-evidence handling. Never fabricates associations or disease probabilities.
    """
    cmap = get_conditions_map()
    obs_map = observed_pollutants or {}

    raw_prof_list = [str(p).strip() for p in (profiles or []) if str(p).strip()]
    has_no_known = bool(no_known_condition) or ("no_known_condition" in raw_prof_list)
    has_not_sure = bool(not_sure) or ("not_sure" in raw_prof_list)

    selected_known_ids: List[str] = []
    for p in raw_prof_list:
        if p in ("no_known_condition", "not_sure"):
            continue
        if p in cmap and p not in selected_known_ids:
            selected_known_ids.append(p)
        elif p in PROFILES_360 and p not in selected_known_ids:
            selected_known_ids.append(p)
    for cid in (confirmed_condition_ids or []):
        cs = str(cid).strip()
        if cs in cmap and cs not in selected_known_ids:
            selected_known_ids.append(cs)

    # Mutual exclusivity only if user picked No Known Condition and zero specific conditions/custom entries
    special_selection: Optional[str] = None
    has_custom_raw = any(str(x or "").strip() for x in (custom_conditions or []))
    if has_no_known and not selected_known_ids and not has_custom_raw and not has_not_sure:
        special_selection = "no_known_condition"
        selected_known_ids = ["healthy_adult"]
    elif has_not_sure and not selected_known_ids and not has_custom_raw:
        special_selection = "not_sure"

    # Resolve free-text + selected conditions through extensible KB
    resolution = normalize_and_resolve_conditions(
        raw_entries=custom_conditions or [],
        confirmed_condition_ids=selected_known_ids,
        rejected_terms=rejected_terms or [],
    )
    resolution["special_selection"] = special_selection if not (resolution["confirmed_ids"] and special_selection is None) else None
    if has_not_sure and special_selection is None:
        resolution["not_sure_active"] = True
    else:
        resolution["not_sure_active"] = (special_selection == "not_sure")

    confirmed_ids = list(resolution["confirmed_ids"])
    if not confirmed_ids and not resolution["not_sure_active"]:
        # Default fallback strictly non-diagnostic baseline when nothing valid/confirmed was supplied
        if resolution["needs_confirmation"] or resolution["unsupported_or_insufficient"]:
            resolution["fallback_baseline"] = True
        else:
            confirmed_ids = ["healthy_adult"]
            resolution["confirmed"] = [{
                "id": "healthy_adult",
                "label": cmap["healthy_adult"]["label"],
                "matched_from": "default_baseline",
                "match_type": "default",
                "category": cmap["healthy_adult"]["category"],
                "sensitivity_level": 0,
                "evidence_status": cmap["healthy_adult"]["evidence_status"],
                "reviewer_status": cmap["healthy_adult"].get("reviewer_status", "draft_pending_expert_review"),
                "note": cmap["healthy_adult"].get("note", ""),
            }]

    # Effective conservative sensitivity (max across confirmed conditions; Not Sure / pending = cautious 1)
    if confirmed_ids:
        eff_sens = max(int(cmap[cid]["sensitivity_level"]) for cid in confirmed_ids if cid in cmap)
    else:
        eff_sens = 0
    if resolution["not_sure_active"] or resolution["needs_confirmation"]:
        eff_sens = max(eff_sens, 1)

    act_key = activity_key if activity_key in ACTIVITIES_360 else "walking"
    act_info = ACTIVITIES_360[act_key]
    dur = max(5, min(720, int(duration_minutes or 30)))
    iv = interval if isinstance(interval, dict) else {}
    lang_code = lang if lang in TRANSLATIONS_DRAFT else "en"
    tr = TRANSLATIONS_DRAFT[lang_code]

    # Assess against predicted AQI if available, else current AQI (transparently labeled!)
    eval_aqi = predicted_aqi if predicted_aqi is not None else current_aqi
    eval_basis = "tomorrow_predicted_aqi" if predicted_aqi is not None else ("current_observed_or_estimated_aqi" if current_aqi is not None else "unavailable")
    tier = _classify_5_tier(
        eval_aqi, iv.get("high"), confirmed_ids, act_key, dur, reliability_status, effective_sensitivity=eff_sens
    )
    poll_tier_code = tier["code"]

    # Unified Environmental & Health Advisory: integrate documented weather hazards (missing != favorable!)
    wx_eval = evaluate_weather_hazards(weather_data, activity_key=act_key)
    tier_rank = {"insufficient": -1, "reasonable": 0, "precautions": 1, "reduce_postpone": 2, "prefer_indoor": 3}
    tone_map = {"reasonable": "green", "precautions": "yellow", "reduce_postpone": "orange", "prefer_indoor": "red", "insufficient": "grey"}
    wx_floor = wx_eval.get("min_tier_code")
    wx_raised = False
    if wx_floor and poll_tier_code != "insufficient" and tier_rank.get(wx_floor, 0) > tier_rank.get(poll_tier_code, 0):
        tier = {**tier, "code": wx_floor, "label": REC_LABELS_5[wx_floor], "tone": tone_map[wx_floor]}
        wx_raised = True
    elif wx_floor and poll_tier_code == "insufficient" and wx_floor == "prefer_indoor":
        # Even if AQI is missing, an active severe weather hazard (thunderstorm/extreme heat/heavy rain) stays protective!
        tier = {**tier, "code": wx_floor, "label": REC_LABELS_5[wx_floor], "tone": tone_map[wx_floor]}
        wx_raised = True

    # Separate Decision Drivers (Pollution vs Weather vs Health Vulnerability)
    poll_reasons: List[str] = []
    if eval_aqi is not None:
        poll_reasons.append(f"AQI ({eval_basis}): {eval_aqi:.0f} ({get_cpcb_category(eval_aqi)['category']}, Indian CPCB NAQI) → pollution tier '{poll_tier_code}'.")
        if tier.get("borderline") and tier.get("crossed_thresholds"):
            poll_reasons.append(f"Forecast interval crosses CPCB threshold(s) {', '.join(str(t) for t in tier['crossed_thresholds'])}.")
    else:
        poll_reasons.append("AQI telemetry unavailable — cannot confirm air-quality tier.")
    vuln_reasons: List[str] = []
    if resolution["not_sure_active"]:
        vuln_reasons.append("Selection 'Not Sure' applies a cautious precautionary baseline without assuming any diagnosis.")
    for cid in confirmed_ids:
        if cid in cmap and int(cmap[cid]["sensitivity_level"]) >= 1:
            vuln_reasons.append(f"{cmap[cid]['label']} (sensitivity level {cmap[cid]['sensitivity_level']}): {cmap[cid].get('note', '')}")
    if not vuln_reasons:
        vuln_reasons.append("No elevated condition-specific vulnerability selected (standard adult baseline).")

    has_poll_concern = poll_tier_code in ("reduce_postpone", "prefer_indoor")
    has_wx_concern = bool(wx_eval.get("hazards"))
    has_vuln_concern = any(cid in cmap and int(cmap[cid]["sensitivity_level"]) >= 1 for cid in confirmed_ids) or resolution["not_sure_active"]
    if poll_tier_code == "insufficient" and not wx_raised:
        primary_driver = "insufficient_data"
    elif wx_raised and has_poll_concern:
        primary_driver = "combined"
    elif wx_raised:
        primary_driver = "weather"
    elif has_poll_concern and has_wx_concern:
        primary_driver = "combined"
    elif has_poll_concern and has_vuln_concern:
        primary_driver = "combined_pollution_health"
    elif has_poll_concern:
        primary_driver = "pollution"
    elif has_wx_concern:
        primary_driver = "weather"
    elif has_vuln_concern:
        primary_driver = "health_vulnerability"
    else:
        primary_driver = "none"

    # Identify contributing pollutants strictly from supported data
    contrib_set = []
    if current_dominant_pollutant and current_dominant_pollutant in POLLUTANT_HEALTH_KB:
        contrib_set.append(current_dominant_pollutant)
    if predicted_dominant_pollutant and predicted_dominant_pollutant in POLLUTANT_HEALTH_KB and predicted_dominant_pollutant not in contrib_set:
        contrib_set.append(predicted_dominant_pollutant)
    for sym, val in obs_map.items():
        if sym in POLLUTANT_HEALTH_KB and val is not None and sym not in contrib_set:
            contrib_set.append(sym)

    available_poll_set = set(contrib_set)
    body_ids: List[str] = []
    for cid in confirmed_ids:
        for b in (cmap.get(cid, {}).get("body_systems") or []):
            if b in BODY_SYSTEMS and b not in body_ids:
                body_ids.append(b)
    for sym in contrib_set[:3]:
        for b in POLLUTANT_HEALTH_KB[sym]["target_body_systems"]:
            if b not in body_ids:
                body_ids.append(b)

    # Build evidence-supported Condition × Pollutant matrix (marking unavailable pollutants honestly!)
    condition_pollutant_matrix: List[Dict[str, Any]] = []
    cond_precautions: List[str] = []
    cond_limitations: List[str] = []
    cond_short_term: List[str] = []
    cond_long_term: List[str] = []
    for cid in confirmed_ids:
        c = cmap.get(cid)
        if not c:
            continue
        pe = c.get("pollutant_evidence") or {}
        links = []
        for pol, detail in pe.items():
            if pol not in POLLUTANT_HEALTH_KB:
                continue
            links.append({
                "pollutant": pol,
                "formula": POLLUTANT_HEALTH_KB[pol]["formula"],
                "strength": detail.get("strength", "limited"),
                "mechanism": detail.get("mechanism", ""),
                "available_now": pol in available_poll_set,
                "observed_value": obs_map.get(pol),
                "unit": POLLUTANT_HEALTH_KB[pol]["unit"],
                "is_current_dominant": pol == current_dominant_pollutant,
                "is_predicted_dominant": pol == predicted_dominant_pollutant,
                "supported_in_city_model": bool(POLLUTANT_HEALTH_KB[pol]["supported_for_city_model"]),
            })
            if pol in available_poll_set:
                cond_short_term.extend(POLLUTANT_HEALTH_KB[pol]["short_term_effects"][:1])
                cond_long_term.extend(POLLUTANT_HEALTH_KB[pol]["long_term_associations"][:1])
        condition_pollutant_matrix.append({
            "condition_id": cid,
            "condition_label": c["label"],
            "category": c["category"],
            "evidence_status": c["evidence_status"],
            "reviewer_status": c.get("reviewer_status", "draft_pending_expert_review"),
            "pollutant_links": links,
            "condition_precautions": c.get("precautions", []),
            "limitations": c.get("limitations", ""),
            "references": c.get("references", []),
        })
        cond_precautions.extend(c.get("precautions", []))
        if c.get("limitations"):
            cond_limitations.append(f"{c['label']}: {c['limitations']}")

    short_term = list(dict.fromkeys(cond_short_term))
    long_term = list(dict.fromkeys(cond_long_term))
    if contrib_set:
        for sym in contrib_set[:3]:
            kb = POLLUTANT_HEALTH_KB[sym]
            short_term.extend(kb["short_term_effects"][:2])
            long_term.extend(kb["long_term_associations"][:2])
    else:
        short_term = ["General airway, eye, or throat discomfort may occur when pollutant levels rise (pollutant breakdown unavailable)."]
        long_term = ["Chronic population-level respiratory/cardiovascular associations depend on multi-year cumulative exposure — not a single day."]
    short_term = list(dict.fromkeys(short_term))
    long_term = list(dict.fromkeys(long_term))

    # Build transparent profile summary label (never fabricating diagnoses for Not Sure / unsupported)
    display_labels = [cmap[cid]["label"] for cid in confirmed_ids if cid in cmap]
    if resolution["not_sure_active"]:
        display_labels.append("Not Sure (cautious baseline)")
    if resolution["special_selection"] == "no_known_condition":
        display_labels = ["No Known Condition"]

    cat_lbl = get_cpcb_category(eval_aqi)["category"] if eval_aqi is not None else "Data Unavailable"
    why = (
        f"Layer 2 assessment for {city} evaluates {eval_aqi:.0f} AQI ({cat_lbl}, Indian CPCB NAQI) "
        f"using basis '{eval_basis}', duration {dur} min, activity '{act_info['label']}', "
        f"and self-reported selection(s): {', '.join(display_labels) or 'General cautious baseline'}."
        if eval_aqi is not None
        else f"Insufficient reliable AQI telemetry is currently available for {city} to issue an exposure recommendation."
    )
    if tier.get("borderline") and tier.get("crossed_thresholds"):
        why += f" Forecast interval crosses CPCB threshold(s) {', '.join(str(t) for t in tier['crossed_thresholds'])}; treat band as borderline."

    # Multi-condition compounding explanation (never multiplies arbitrary risk scores or illness %)
    non_baseline = [cid for cid in confirmed_ids if cid != "healthy_adult"]
    multi_condition_note = None
    if len(non_baseline) >= 2:
        multi_condition_note = (
            f"Multiple conditions selected ({len(non_baseline)} confirmed entries). AirSeva applies the most protective "
            "exposure tier across your selections and combines pollutant precautions and affected body systems. "
            "Because multi-morbidity interactions are individualized, AirSeva does NOT compute combined risk scores "
            "or disease probabilities — follow your clinicians' personalized care plan."
        )

    pending_confirmation_notice = None
    if resolution["needs_confirmation"]:
        pending_confirmation_notice = (
            f"{len(resolution['needs_confirmation'])} entered term(s) are ambiguous or possible spelling matches. "
            "Confirm or reject each suggestion before AirSeva applies condition-specific guidance; "
            "a cautious baseline is applied meanwhile."
        )

    unsupported_guidance = None
    if resolution["unsupported_or_insufficient"]:
        terms_txt = ", ".join(u["raw_input"] for u in resolution["unsupported_or_insufficient"])
        unsupported_guidance = (
            f"Unsupported / insufficient reviewed evidence for: {terms_txt}. AirSeva provides general CPCB "
            "environmental health guidance only for those entries and does NOT invent pollutant-disease links. "
            "Please consult a qualified healthcare professional for condition-specific air-quality advice."
        )

    urgent_symptom_alert = None
    if resolution["urgent_symptom_detected"]:
        urgent_symptom_alert = (
            "Urgent symptom wording detected in your input. Seek urgent medical care immediately regardless of AQI: "
            "call 112 (National Emergency ERSS), 108 (Ambulance), or 102 (Maternal/Newborn Ambulance)."
        )

    precautions = []
    if tier["code"] == "insufficient":
        precautions.append("Verify local official CPCB monitoring bulletins directly before prolonged outdoor exertion.")
    elif tier["code"] == "prefer_indoor":
        precautions.append("Move discretionary exercise indoors with filtered/clean air when possible.")
        precautions.append("For unavoidable travel, consider a well-fitted N95/FFP2 particulate respirator (helps against particles, less effective against gases).")
    elif tier["code"] == "reduce_postpone":
        precautions.append("Shorten outdoor duration or lower exertion intensity where feasible.")
        precautions.append("Prefer low-traffic paths away from dense arterial roadways.")
    elif tier["code"] == "precautions":
        precautions.append("Proceed thoughtfully and pause exertion if coughing, wheezing, or throat/eye discomfort starts.")
    else:
        precautions.append("Normal precautions apply; roadside micro-environments may still carry localized exhaust spikes.")
    for cp in cond_precautions:
        if cp not in precautions:
            precautions.append(cp)

    essential_guidance = []
    if act_info["essential"]:
        essential_guidance = [
            f"Because '{act_info['label']}' may be unavoidable, focus on practical exposure reduction rather than staying home unnecessarily.",
            "Take breaks in enclosed lower-dust spaces when available, stay hydrated, and step away from idling diesel/generator exhaust.",
            "Fitted N95/FFP2 masks reduce airborne particle inhalation (PM2.5/PM10); protective eyewear helps during windy dust.",
            "Follow existing personal clinician action plans if you manage asthma, COPD, or heart conditions.",
        ]

    # Add weather-hazard precautions explicitly without hiding missing weather
    for h_item in wx_eval.get("hazards", []):
        if h_item["message"] not in precautions:
            precautions.append(h_item["message"])

    prov_record = build_provenance_record(
        data_source=f"AirSeva Layer 2 Health KB v{KB_VERSION} + AQI ({eval_basis}) + Open-Meteo NWP",
        location=city,
        coordinates=coordinates,
        unit="5-tier recommendation; Indian CPCB NAQI (0–500); °C, km/h, mm, km",
        observation_timestamp=(weather_data or {}).get("observation_time_ist"),
        forecast_issuance_timestamp=((weather_data or {}).get("provenance") or {}).get("forecast_issuance_timestamp"),
        target_date=(weather_data or {}).get("target_date") or ((weather_data or {}).get("provenance") or {}).get("target_date"),
        freshness_status=freshness_status,
        record_status="unavailable" if eval_aqi is None else ("modeled" if "predicted" not in eval_basis else "forecast"),
        quality_status="valid" if (eval_aqi is not None and wx_eval["available"]) else "degraded_warnings",
        warnings=[] if wx_eval["available"] else ["weather_unavailable_not_assumed_favorable"],
        notes="Educational public-health guidance only — not clinical validation or disease probability.",
    )

    proxy = compute_exposure_proxy_summary(city, days=30) if include_exposure_proxy else None
    profiles_selected = [
        {"key": cid, "label": cmap[cid]["label"], "note": cmap[cid].get("note", "")}
        for cid in confirmed_ids
        if cid in cmap
    ]
    vulnerable_groups = list(dict.fromkeys(
        cmap[cid]["label"] for cid in confirmed_ids if cid in cmap and int(cmap[cid]["sensitivity_level"]) >= 1
    ))
    all_limitations = [
        "City-level environmental estimates only — NOT personal measured pollution dose or street-level accuracy.",
        "No indoor sensor connected; indoor AQI is unavailable.",
        "Non-clinical educational guidance; never substitutes for a physician's advice.",
    ] + cond_limitations[:4]

    return {
        "city": city,
        "kb_version": KB_VERSION,
        "review_status": KB_REVIEW_STATUS,
        "lang": lang_code,
        "translation_review_status": tr["review_status"],
        "layer_separation_notice": {
            "layer_1_ml": "Frozen ML model forecasts environmental AQI events (0–500). High-risk probability refers strictly to AQI >= 301 — NOT disease probability.",
            "layer_2_health": "Deterministic, extensible rule engine grounded in CPCB, WHO (2021), IARC, and US EPA guidance — NOT clinical diagnosis or disease prediction.",
            "ml_aqi_high_risk_event_prob_pct": ml_high_risk_prob_pct,
        },
        "recommendation": {
            "code": tier["code"],
            "label": tr.get(tier["code"], tier["label"]),
            "english_label": tier["label"],
            "friendly_label": get_friendly_rec_label(tier["code"], lang_code),
            "friendly_label_en": get_friendly_rec_label(tier["code"], "en"),
            "safety_boundary": SAFETY_BOUNDARY_NOTE,
            "tone": tier["tone"],
            "borderline_interval": tier["borderline"],
            "crossed_thresholds": tier.get("crossed_thresholds", []),
            "pollution_tier_code": poll_tier_code,
            "weather_elevated_tier": wx_raised,
        },
        "decision_drivers": {
            "primary_driver": primary_driver,
            "pollution_reasons": poll_reasons,
            "weather_reasons": wx_eval["reasons"],
            "health_vulnerability_reasons": vuln_reasons,
        },
        "weather_assessment": wx_eval,
        "provenance_record": prov_record,
        "profiles_selected": profiles_selected,
        "condition_resolution": resolution,
        "condition_pollutant_matrix": condition_pollutant_matrix,
        "multi_condition_note": multi_condition_note,
        "pending_confirmation_notice": pending_confirmation_notice,
        "unsupported_guidance": unsupported_guidance,
        "urgent_symptom_alert": urgent_symptom_alert,
        "activity": {"key": act_key, **act_info, "duration_minutes": dur},
        "why_concerning": why,
        "contributing_pollutants": [
            {
                "symbol": sym,
                "name": POLLUTANT_HEALTH_KB[sym]["name"],
                "observed_value": obs_map.get(sym),
                "unit": POLLUTANT_HEALTH_KB[sym]["unit"],
                "is_current_dominant": sym == current_dominant_pollutant,
                "is_predicted_dominant": sym == predicted_dominant_pollutant,
            }
            for sym in contrib_set
        ],
        "pollutant_forecast_caveat": (
            "Individual tomorrow pollutant concentrations are NOT independently predicted for every pollutant; "
            "today's dominant pollutant does NOT necessarily dominate tomorrow."
        ),
        "affected_body_systems": [BODY_SYSTEMS[b] for b in body_ids],
        "vulnerable_groups": vulnerable_groups,
        "short_term_awareness": short_term,
        "long_term_awareness": long_term,
        "long_term_qualification": (
            "A single day of poor AQI does NOT cause lung cancer or chronic disease. Long-term associations depend on "
            "cumulative multi-year exposure, baseline health, and indoor/occupational co-factors."
        ),
        "precautions": precautions,
        "essential_work_guidance": essential_guidance,
        "indoor_air_guidance": INDOOR_AIR_GUIDANCE,
        "symptom_awareness": SYMPTOM_AWARENESS,
        "emergency_escalation": EMERGENCY_ESCALATION,
        "exposure_proxy": proxy,
        "data_quality": {
            "evaluation_basis": eval_basis,
            "current_aqi": current_aqi,
            "predicted_aqi": predicted_aqi,
            "interval": iv or None,
            "freshness_status": freshness_status,
            "reliability_status": reliability_status,
        },
        "limitations": all_limitations,
    }


def evaluate_family_protection(
    *,
    city: str,
    aqi: Optional[float],
    interval_high: Optional[float],
    activity_key: str,
    duration_minutes: int,
    reliability_status: str,
    member_profiles: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Stateless household comparison (zero server storage, zero transmission of family data)."""
    defaults = [
        {"role": "Healthy Adult", "profiles": ["healthy_adult"], "activity": activity_key, "duration": duration_minutes},
        {"role": "Child", "profiles": ["children"], "activity": "school_attendance", "duration": duration_minutes},
        {"role": "Older Adult (65+)", "profiles": ["elderly"], "activity": "walking", "duration": min(duration_minutes, 30)},
        {"role": "Family Member with Asthma", "profiles": ["asthma"], "activity": activity_key, "duration": duration_minutes},
        {"role": "Family Member with Heart Disease", "profiles": ["cardiovascular"], "activity": "walking", "duration": min(duration_minutes, 30)},
    ]
    members = list(member_profiles)[:8] if member_profiles else defaults
    results = []
    for m in members:
        p_keys = [p for p in (m.get("profiles") or ["healthy_adult"]) if p in PROFILES_360] or ["healthy_adult"]
        ak = m.get("activity") if m.get("activity") in ACTIVITIES_360 else activity_key
        dur = max(5, min(720, int(m.get("duration") or duration_minutes or 30)))
        t = _classify_5_tier(aqi, interval_high, p_keys, ak, dur, reliability_status)
        results.append({
            "role": str(m.get("role") or PROFILES_360[p_keys[0]]["label"])[:48],
            "profiles": [PROFILES_360[p]["label"] for p in p_keys],
            "activity_label": ACTIVITIES_360.get(ak, ACTIVITIES_360["walking"])["label"],
            "duration_minutes": dur,
            "recommendation": t["label"],
            "code": t["code"],
            "tone": t["tone"],
            "borderline": t["borderline"],
            "explanation": f"Sensitivity: {', '.join(PROFILES_360[p]['note'] for p in p_keys)[:180]}",
        })
    return {
        "city": city,
        "aqi_evaluated": aqi,
        "privacy_notice": "Stateless calculation — AirSeva does NOT store, log, or transmit family member health profiles.",
        "members": results,
    }
