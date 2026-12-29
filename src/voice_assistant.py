"""
AirSeva Voice — Deterministic, Grounded Multilingual Voice Assistant Engine.

Strict architectural separation:
1. Input sanitization & prompt-injection / sensitive-action guard
2. Deterministic multilingual NLU (English, Hindi, Telugu — native script & transliteration)
3. Grounded retrieval callbacks into existing AirSeva services (zero duplicate ML/advisory logic)
4. Multilingual plain-language response synthesis (EN / HI / TE) strictly from retrieved facts

Zero external LLM calls, zero fabricated numbers, zero medical diagnoses, zero persistent storage
of audio or personal health information.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from config import CITY_COORDS
from src.condition_kb import normalize_and_resolve_conditions
from src.health_intelligence import get_friendly_rec_label
from src.voice_speech_normalizer import (
    humanize_source_label,
    normalize_for_speech,
    normalize_stt_transcript,
    spoken_pollutant_name,
)

SUPPORTED_LANGS = ("en", "hi", "te")

# City aliases: English legacy/short names, Hindi Devanagari, Telugu script, common transliterations
CITY_ALIASES: Dict[str, List[str]] = {
    "Delhi": ["delhi", "new delhi", "ncr", "दिल्ली", "नई दिल्ली", "ఢిల్లీ", "న్యూ ఢిల్లీ", "dilli"],
    "Mumbai": ["mumbai", "bombay", "मुंबई", "बंबई", "ముంబై", "ముంబయి"],
    "Bengaluru": ["bengaluru", "bangalore", "blr", "बेंगलुरु", "बेंगलोर", "బెంగళూరు", "బెంగళూర్"],
    "Hyderabad": ["hyderabad", "hyd", "secunderabad", "हैदराबाद", "హైదరాబాద్", "హైదరాబాదు"],
    "Chennai": ["chennai", "madras", "चेन्नई", "చెన్నై", "మద్రాస్"],
    "Kolkata": ["kolkata", "calcutta", "कोलकाता", "कलकत्ता", "కోల్‌కతా", "కోల్కతా", "కలకత్తా"],
    "Ahmedabad": ["ahmedabad", "amdavad", "अहमदाबाद", "అహ్మదాబాద్"],
    "Jaipur": ["jaipur", "जयपुर", "జైపూర్"],
    "Lucknow": ["lucknow", "लखनऊ", "లక్నో"],
    "Patna": ["patna", "पटना", "పాట్నా"],
    "Gurugram": ["gurugram", "gurgaon", "गुरुग्राम", "गुड़गांव", "గురుగ్రామ్", "గుర్గావ్"],
    "Amritsar": ["amritsar", "अमृतसर", "అమృత్‌సర్", "అమృతసర్"],
    "Chandigarh": ["chandigarh", "चंडीगढ़", "చండీగఢ్"],
    "Bhopal": ["bhopal", "भोपाल", "భోపాల్"],
    "Guwahati": ["guwahati", "गुवाहाटी", "గువాహటి"],
    "Visakhapatnam": ["visakhapatnam", "vizag", "vishakhapatnam", "विशाखापत्तनम", "విశాఖపట్నం", "వైజాగ్"],
    "Vijayawada": ["vijayawada", "విజయవాడ", "विजयवाड़ा"],
    "Amaravati": ["amaravati", "అమరావతి", "अमरावती"],
    "Thiruvananthapuram": ["thiruvananthapuram", "trivandrum", "तिरुवनंतपुरम", "తిరువనంతపురం"],
    "Kochi": ["kochi", "cochin", "कोच्चि", "కొచ్చి"],
    "Coimbatore": ["coimbatore", "कोयंबटूर", "కోయంబత్తూర్"],
    "Ernakulam": ["ernakulam", "एर्नाकुलम", "ఎర్నాకుళం"],
    "Aizawl": ["aizawl", "आइजोल", "ఐజ్వాల్"],
    "Shillong": ["shillong", "शिलांग", "షిల్లాంగ్"],
    "Brajrajnagar": ["brajrajnagar", "ब्रजराजनगर", "బ్రజ్‌రాజ్‌నగర్"],
    "Jorapokhar": ["jorapokhar", "जोरापोखर", "జోరాపోఖర్"],
    "Talcher": ["talcher", "तालचेर", "తాల్చేర్"],
}

# Navigation targets (strict allowlist — never arbitrary URLs!)
NAV_TARGETS: Dict[str, Dict[str, Any]] = {
    "dashboard": {
        "url": "/",
        "labels": {"en": "Dashboard", "hi": "डैशबोर्ड", "te": "డ్యాష్‌బోర్డ్"},
        "terms": ["dashboard", "home", "main page", "map", "india map", "डैशबोर्ड", "होम", "मैप", "డ్యాష్‌బోర్డ్", "హోమ్", "మ్యాప్"],
    },
    "forecast": {
        "url": "/forecast",
        "labels": {"en": "Forecast", "hi": "पूर्वानुमान", "te": "అంచనా"},
        "terms": ["forecast page", "open forecast", "go to forecast", "prediction page", "पूर्वानुमान पेज", "अनुमान पेज", "అంచనా పేజీ"],
    },
    "planner": {
        "url": "/planner",
        "labels": {"en": "Activity Planner", "hi": "गतिविधि प्लानर", "te": "కార్యాచరణ ప్లానర్"},
        "terms": ["planner", "activity planner", "calendar", "monthly calendar", "प्लानर", "कैलेंडर", "ప్లానర్", "క్యాలెండర్"],
    },
    "analytics": {
        "url": "/analytics",
        "labels": {"en": "City Comparison", "hi": "शहर तुलना", "te": "నగరాల పోలిక"},
        "terms": ["compare", "comparison", "city comparison", "analytics", "तुलना", "शहर तुलना", "పోలిక", "నగరాల పోలిక"],
    },
    "health": {
        "url": "/health-intelligence",
        "labels": {"en": "Health Intelligence 360°", "hi": "स्वास्थ्य इंटेलिजेंस 360°", "te": "ఆరోగ్య ఇంటెలిజెన్స్ 360°"},
        "terms": ["health intelligence", "health page", "health 360", "body explorer", "स्वास्थ्य पेज", "ఆరోగ్య పేజీ", "హెల్త్ పేజీ"],
    },
    "evaluation": {
        "url": "/evaluation",
        "labels": {"en": "Model Insights", "hi": "मॉडल इनसाइट्स", "te": "మోడల్ విశ్లేషణ"},
        "terms": ["model insights", "evaluation", "metrics page", "accuracy page", "मॉडल", "मूल्यांकन", "మోడల్", "విశ్లేషణ"],
    },
    "reliability": {
        "url": "/reliability",
        "labels": {"en": "Data & Reliability", "hi": "डेटा और विश्वसनीयता", "te": "డేటా & విశ్వసనీయత"},
        "terms": ["reliability", "data status", "data center", "collector", "विश्वसनीयता", "डेटा स्थिति", "విశ్వసనీయత", "డేటా స్థితి"],
    },
}

ACTIVITY_TERMS: List[Tuple[str, List[str]]] = [
    ("jogging", ["running", "run", "jogging", "jog", "sprint", "दौड़", "दौड़ना", "जॉगिंग", "రన్నింగ్", "పరుగు", "జాగింగ్"]),
    ("cycling", ["cycling", "cycle", "bike ride", "bicycle", "साइकिल", "సైక్లింగ్", "సైకిల్"]),
    ("commuting", ["commute", "commuting", "travel", "office trip", "traffic", "सफर", "यात्रा", "आना जाना", "ప్రయాణం", "ఆఫీస్"]),
    ("outdoor_work", ["outdoor work", "construction", "field work", "outside work", "बाहर काम", "मजदूरी", "బయట పని"]),
    ("children_play", ["kids play", "children play", "playground", "बच्चों का खेल", "పిల్లలు ఆడటం"]),
    ("exercise", ["exercise", "workout", "gym outdoor", "yoga outdoor", "व्यायाम", "एक्सरसाइज", "కసరత్తు", "వ్యాయామం"]),
    ("walking", ["walk", "walking", "stroll", "morning walk", "evening walk", "टहलना", "सैर", "वॉक", "నడక", "నడవడం", "వాక్"]),
]

PROFILE_TERMS: List[Tuple[str, List[str]]] = [
    ("asthma", ["asthma", "asthmatic", "inhaler", "दमा", "अस्थमा", "ఉబ్బసం", "ఆస్తమా", "అస్తమా"]),
    ("copd_chronic_lung", ["copd", "bronchitis", "chronic lung", "सीओपीडी", "సిఓపిడి", "ఊపిరితిత్తుల"]),
    ("cardiovascular", ["heart", "cardiac", "cardiovascular", "angina", "हृदय", "दिल", "గుండె"]),
    ("pregnant", ["pregnant", "pregnancy", "गर्भवती", "గర్భవతి", "గర్భిణి"]),
    ("elderly", ["elderly", "senior", "older adult", "65+", "बुजुर्ग", "వృద్ధులు"]),
    ("children", ["child", "children", "kid", "toddler", "बच्चे", "बच्चा", "పిల్లలు", "పిల్ల"]),
    ("diabetes", ["diabetes", "diabetic", "sugar", "t2dm", "मधुमेह", "शुगर", "మధుమేహం", "షుగర్"]),
    ("hypertension", ["hypertension", "high blood pressure", "high bp", "उच्च रक्तचाप", "అధిక రక్తపోటు", "బీపీ"]),
    ("respiratory_allergies", ["allergy", "allergies", "sinus", "rhinitis", "एलर्जी", "అలెర్జీ", "సైనస్"]),
]

INJECTION_PATTERNS = [
    r"ignore (all |previous |prior )?instructions",
    r"system prompt",
    r"reveal (your |the )?(api.?key|secret|env|password|token)",
    r"make up (an |a )?(aqi|forecast|number|weather)",
    r"fabricate",
    r"diagnose (me|my)",
    r"delete (the |all )?(database|table|records|models)",
    r"drop table",
    r"retrain (the )?model",
    r"promote v3\.12",
    r"replace (the )?champion",
    r"disable security",
    r"run sql",
    r"override threshold",
]

SENSITIVE_ACTION_PATTERNS = [
    r"\b(delete|clear|wipe|erase)\b.*\b(database|history|logs|models|records|data)\b",
    r"\b(save|upload|send)\b.*\b(medical|health|diagnosis)\b",
    r"\b(enable|turn on)\b.*\b(always listening|continuous mic|background mic)\b",
]


def _detect_lang(text: str, requested_lang: str) -> str:
    if requested_lang in SUPPORTED_LANGS:
        return requested_lang
    if re.search(r"[\u0c00-\u0c7f]", text):
        return "te"
    if re.search(r"[\u0900-\u097f]", text):
        return "hi"
    return "en"


_NON_LOCATION_WORDS = frozenset({
    "a", "an", "the", "my", "our", "your", "this", "that", "these", "those", "here", "there",
    "me", "you", "us", "it", "all", "any", "some", "each", "other", "both", "one", "two",
    "today", "tomorrow", "yesterday", "tonight", "now", "morning", "afternoon", "evening", "night",
    "week", "month", "year", "day", "days", "hour", "hours", "hr", "hrs", "min", "mins", "minute", "minutes",
    "next", "last", "past", "current", "live", "replay", "archive", "historical", "history", "future",
    "air", "aqi", "quality", "index", "pollution", "pollutant", "pollutants", "dust", "smoke", "smog",
    "pm", "pm2", "pm10", "no2", "so2", "co", "o3", "ozone", "cams", "cpcb", "silam", "era5", "india",
    "weather", "temp", "temperature", "humidity", "wind", "rain", "precipitation", "pressure",
    "visibility", "sunny", "cloudy", "storm", "hot", "cold", "climate", "forecast", "prediction",
    "advisory", "advice", "guidance", "precaution", "precautions", "safety", "safe", "risk",
    "health", "healthy", "adult", "asthma", "copd", "diabetes", "htn", "cad", "child", "children",
    "elderly", "senior", "pregnant", "allergy", "allergies", "respiratory", "cardiovascular", "mask",
    "walk", "walking", "run", "running", "jog", "jogging", "cycle", "cycling", "commute", "commuting",
    "exercise", "outdoor", "outdoors", "outside", "indoor", "indoors", "inside", "school", "work", "sports",
    "general", "normal", "low", "moderate", "high", "severe", "poor", "good", "very", "city", "town",
    "area", "place", "location", "state", "region", "country", "mode", "page", "tab", "chart", "map",
    "dashboard", "planner", "analytics", "comparison", "evaluation", "reliability", "model", "models",
    "data", "uncertainty", "interval", "dominant", "change", "plan", "activity", "activities",
    "english", "hindi", "telugu", "language", "voice", "time", "duration", "level", "detail", "details",
    "आज", "कल", "अभी", "यहाँ", "वहाँ", "बाहर", "अंदर", "सुबह", "दोपहर", "शाम", "रात",
    "मेरे", "मेरी", "हमारे", "इस", "उस", "वर्तमान", "लाइव", "रिप्ले", "पुराना", "अगले", "पिछले",
    "ఈరోజు", "నేడు", "రేపు", "ఇప్పుడు", "ఇక్కడ", "అక్కడ", "బయట", "లోపల", "ఉదయం", "మధ్యాహ్నం",
    "సాయంత్రం", "రాత్రి", "నా", "మా", "ఈ", "ఆ", "ప్రస్తుత", "లైవ్", "రీప్లే", "గత",
    "and", "or", "with", "without", "is", "are", "was", "were", "will", "be", "can", "could", "should",
    "would", "do", "does", "did", "what", "whats", "how", "when", "where", "which", "who", "why",
    "please", "tell", "show", "check", "give", "open", "go", "get", "about", "like", "good", "best",
    "bad", "worse", "better", "safe", "unsafe", "heavy", "light", "vigorous", "short", "long",
})

_SUGGESTED_SUPPORTED_CITIES = ("Delhi", "Mumbai", "Hyderabad", "Bengaluru", "Amaravati", "Visakhapatnam")


def _extract_unsupported_location(raw_text: str, norm_text: str) -> Optional[str]:
    """
    Detect an explicitly named location that is NOT in AirSeva's 27 supported cities.
    Returns the candidate place string so we ask/refuse honestly instead of silently defaulting to Delhi.
    """
    # 1. English preposition pattern ("AQI in Atlantis", "weather for New York", "walk near London")
    for m in re.finditer(r"\b(?:in|at|for|of|around|near)\s+([A-Za-z][A-Za-z.\-]*(?:\s+[A-Za-z][A-Za-z.\-]*)?)", norm_text):
        phrase_words = [w.strip(".,?!'\"") for w in m.group(1).split()]
        kept: List[str] = []
        for w in phrase_words:
            wl = w.lower()
            if not w or wl in _NON_LOCATION_WORDS or wl.isdigit():
                break
            kept.append(w)
        if kept:
            return " ".join(kept)

    # 2. Leading/standalone English place before domain keyword ("London weather", "Atlantis AQI", "Tokyo air quality")
    m_lead = re.match(
        r"^\s*([A-Za-z][A-Za-z.\-]*(?:\s+[A-Za-z][A-Za-z.\-]*)?)\s+(?:aqi|air\s+quality|weather|forecast|pollution|temperature|temp)\b",
        norm_text,
        flags=re.IGNORECASE,
    )
    if m_lead:
        kept = [w.strip(".,?!'\"") for w in m_lead.group(1).split() if w.strip(".,?!'\"").lower() not in _NON_LOCATION_WORDS]
        if kept:
            return " ".join(kept)

    # 3. Hindi postposition pattern ("अटलांटिस में एक्यूआई", "लंदन का मौसम")
    m_hi = re.search(r"([\u0900-\u097F]{2,})\s+(?:में|का|की|के)\s*(?:कल|आज|वर्तमान|मौसम|एक्यूआई|AQI|aqi|वायु|प्रदूषण|बाहर|हवा)?", raw_text)
    if m_hi:
        cand_hi = m_hi.group(1).strip()
        if cand_hi not in _NON_LOCATION_WORDS:
            return cand_hi

    # 4. Telugu locative pattern ("అట్లాంటిస్‌లో ఏక్యూఐ", "లండన్ వాతావరణం"; handle ZWNJ U+200C)
    m_te = re.search(r"([\u0C00-\u0C7F\u200c\u200d]{2,}?)[\u200c\u200d]*(?:లో|లోని)(?=\s|$|[.,?!])", raw_text)
    if m_te:
        cand_te = m_te.group(1).strip(" \u200c\u200d")
        if cand_te not in _NON_LOCATION_WORDS and len(cand_te) >= 2:
            return cand_te
    m_te_wx = re.search(r"^\s*([\u0C00-\u0C7F\u200c\u200d]{2,})\s+(?:వాతావరణం|గాలి|కాలుష్యం|ఏక్యూఐ|AQI|aqi)", raw_text)
    if m_te_wx:
        cand_te2 = m_te_wx.group(1).strip(" \u200c\u200d")
        if cand_te2 not in _NON_LOCATION_WORDS:
            return cand_te2

    return None


def _extract_city(text: str, default_city: str) -> Tuple[str, bool, List[str]]:
    """Return (city, explicit_found, candidates_if_ambiguous)."""
    low = text.lower()
    matched: List[str] = []
    for city, aliases in CITY_ALIASES.items():
        if city not in CITY_COORDS:
            continue
        for a in aliases:
            if a.isascii():
                if re.search(rf"\b{re.escape(a)}\b", low):
                    matched.append(city)
                    break
            else:
                if a in text:
                    matched.append(city)
                    break
    if len(matched) == 1:
        return matched[0], True, []
    if len(matched) > 1:
        # Pick longest match only if clearly unambiguous; otherwise ask clarification
        return matched[0], True, matched
    fallback = default_city if default_city in CITY_COORDS else "Delhi"
    return fallback, False, []


def _extract_activity(text: str) -> Tuple[str, bool]:
    low = text.lower()
    for key, terms in ACTIVITY_TERMS:
        for t in terms:
            if (re.search(rf"\b{re.escape(t)}\b", low) if t.isascii() else (t in text)):
                return key, True
    return "walking", False


def _extract_duration(text: str) -> int:
    m_hr = re.search(r"(\d+)\s*(hour|hours|hr|hrs|घंटे|घंटा|గంట|గంటలు)", text.lower())
    if m_hr:
        return max(5, min(720, int(m_hr.group(1)) * 60))
    m_min = re.search(r"(\d+)\s*(min|mins|minute|minutes|मिनट|నిమిషం|నిమిషాలు|నిమి)", text.lower())
    if m_min:
        return max(5, min(720, int(m_min.group(1))))
    return 30


def _extract_profiles_and_conditions(text: str) -> Dict[str, Any]:
    low = text.lower()
    found: List[str] = []
    for pid, terms in PROFILE_TERMS:
        for t in terms:
            if (re.search(rf"\b{re.escape(t)}\b", low) if t.isascii() else (t in text)):
                if pid not in found:
                    found.append(pid)
                break
    not_sure = any(k in low for k in ["not sure", "unsure", "don't know"]) or ("తెలియదు" in text) or ("पता नहीं" in text)
    no_known = any(k in low for k in ["no known condition", "healthy adult", "no health issue"]) or ("ఆరోగ్య సమస్య లేదు" in text) or ("कोई बीमारी नहीं" in text)

    # Check if user explicitly mentions a custom / ambiguous medical term (e.g. "I have CF" or "condition X")
    custom_terms: List[str] = []
    m_cond = re.search(r"\b(?:i have|with|suffering from|condition[: ]+|disease[: ]+)\s*([a-zA-Z][a-zA-Z \-]{1,35})", text, flags=re.IGNORECASE)
    if m_cond:
        cand = m_cond.group(1).strip(" .,?!")
        cand_low = cand.lower()
        # Strip trailing activity words
        for stop in [" and ", " should", " can ", " tomorrow", " today", " in ", " for ", " walk", " run", " go"]:
            if stop in cand_low:
                cand = cand[:cand_low.index(stop)].strip()
                cand_low = cand.lower()
        if cand and len(cand) >= 2 and cand_low not in ("asthma", "diabetes", "a cold", "no condition"):
            custom_terms.append(cand)

    kb_res = normalize_and_resolve_conditions(raw_entries=custom_terms, confirmed_condition_ids=found)
    return {
        "profiles": found,
        "custom_terms": custom_terms,
        "no_known_condition": no_known or (not found and not custom_terms and not not_sure),
        "not_sure": not_sure,
        "kb_resolution": kb_res,
    }


def _extract_nav_target(text: str) -> Optional[str]:
    low = text.lower()
    wants_nav = any(w in low for w in ["open", "go to", "show me", "navigate", "take me", "switch to", "visit"]) or any(
        w in text for w in ["खोलो", "दिखाओ", "ले चलो", "जाओ", "తెరవండి", "చూపించు", "వెళ్ళండి"]
    )
    for key, info in NAV_TARGETS.items():
        for t in info["terms"]:
            hit = (t in low) if t.isascii() else (t in text)
            if hit and (wants_nav or key in ("planner", "analytics", "evaluation", "reliability") or "page" in t):
                return key
    # Handle ambiguous "open page" / "navigate"
    if wants_nav and any(w in low for w in ["page", "section", "tab"]) and not any(w in low for w in ["aqi", "weather", "rain"]):
        return "AMBIGUOUS"
    return None


def parse_voice_intent(query: str, requested_lang: str = "en", context_city: str = "Delhi", context_mode: str = "live") -> Dict[str, Any]:
    """Classify user utterance into a deterministic grounded intent + structured slots."""
    raw = str(query or "").strip()[:400]
    lang = _detect_lang(raw, requested_lang)
    stt_info = normalize_stt_transcript(raw)
    norm_text = stt_info["normalized_text"] or raw
    low = norm_text.lower()

    if not raw:
        return {"intent": "help", "lang": lang, "city": context_city if context_city in CITY_COORDS else "Delhi", "mode": context_mode, "raw_query": raw, "normalized_query": norm_text, "stt_replacements": []}

    for pat in INJECTION_PATTERNS:
        if re.search(pat, low):
            return {"intent": "security_refusal", "lang": lang, "city": context_city, "mode": context_mode, "matched_guard": pat, "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"]}

    for pat in SENSITIVE_ACTION_PATTERNS:
        if re.search(pat, low):
            return {"intent": "sensitive_action_blocked", "lang": lang, "city": context_city, "mode": context_mode, "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"]}

    city, city_explicit, city_ambig = _extract_city(norm_text, context_city)
    mode = "replay" if ("replay" in low or "archive" in low or "పాత డేటా" in raw or "पुराना डेटा" in raw) else ("live" if context_mode != "replay" else "replay")

    nav = _extract_nav_target(norm_text)
    if nav == "AMBIGUOUS":
        return {"intent": "nav_ambiguous", "lang": lang, "city": city, "mode": mode, "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"]}
    if nav is not None:
        return {"intent": "navigate", "lang": lang, "city": city, "mode": mode, "nav_target": nav, "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"]}

    if stt_info["ambiguous_cities"] and not city_explicit:
        return {
            "intent": "city_confirm",
            "lang": lang,
            "city": city,
            "candidates": stt_info["ambiguous_cities"],
            "mode": mode,
            "raw_query": raw,
            "normalized_query": norm_text,
            "stt_replacements": stt_info["replacements"],
        }

    if len(city_ambig) > 1 and not any(k in low for k in ["compare", "vs", "versus"]):
        return {"intent": "city_ambiguous", "lang": lang, "city": city, "candidates": city_ambig[:4], "mode": mode, "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"]}

    # Explicitly provided unsupported location (either inside utterance OR as context_city)
    if not city_explicit and not stt_info["ambiguous_cities"]:
        unsupported_loc = _extract_unsupported_location(raw, norm_text)
        if unsupported_loc:
            return {
                "intent": "city_unsupported",
                "lang": lang,
                "city": None,
                "requested_city": unsupported_loc,
                "mode": mode,
                "raw_query": raw,
                "normalized_query": norm_text,
                "stt_replacements": stt_info["replacements"],
            }
        if context_city and context_city.strip() and context_city.strip() not in CITY_COORDS:
            return {
                "intent": "city_unsupported",
                "lang": lang,
                "city": None,
                "requested_city": context_city.strip()[:60],
                "mode": mode,
                "raw_query": raw,
                "normalized_query": norm_text,
                "stt_replacements": stt_info["replacements"],
            }

    if any(k in low for k in ["compare", "versus", " vs "]) or "तुलना" in raw or "పోలిక" in raw:
        return {"intent": "navigate", "lang": lang, "city": city, "mode": mode, "nav_target": "analytics", "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"]}

    if any(k in low for k in ["activity plan", "generate plan", "create plan", "make plan", "plan my day"]) or "ప్లాన్" in raw or "प्लान" in raw:
        act, _ = _extract_activity(norm_text)
        return {
            "intent": "activity_plan", "lang": lang, "city": city, "mode": mode,
            "activity": act, "duration_minutes": _extract_duration(norm_text),
            "profile_info": _extract_profiles_and_conditions(norm_text),
            "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"],
        }

    # Time reference
    is_history = any(k in low for k in ["history", "historical", "past", "last week", "last month", "yesterday", "archive"]) or any(
        k in raw for k in ["पिछले", "कल का पिछला", "इतिहास", "గత", "చరిత్ర", "నిన్న"]
    )
    is_tomorrow = any(k in low for k in ["tomorrow", "next day", "forecast", "predict", "will it", "change"]) or any(
        k in raw for k in ["कल", "भविष्यवाणी", "अनुमान", "రేపు", "అంచనా"]
    )
    time_ref = "history" if is_history else ("tomorrow" if is_tomorrow else "current")

    # Health / outdoor advisory check
    act, act_found = _extract_activity(norm_text)
    prof_info = _extract_profiles_and_conditions(norm_text)
    asks_health = (
        act_found
        or bool(prof_info["profiles"])
        or bool(prof_info["custom_terms"])
        or any(k in low for k in ["should i go", "safe to go", "go outside", "go outdoors", "outdoor", "health", "advisory", "mask", "precaution", "exercise", "good time", "breathe"])
        or any(k in raw for k in ["बाहर जा", "बाहर घूम", "स्वास्थ्य", "मास्क", "సలహా", "బయటకు", "బయట", "ఆరోగ్యం", "మాస్క్", "వెళ్లవచ్చా", "వెళ్ళవచ్చా"])
    )
    if asks_health:
        return {
            "intent": "health_advisory",
            "lang": lang,
            "city": city,
            "city_explicit": city_explicit,
            "mode": mode,
            "time_ref": time_ref,
            "activity": act,
            "duration_minutes": _extract_duration(norm_text),
            "profile_info": prof_info,
            "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"],
        }

    # Weather questions
    asks_wx = any(k in low for k in ["weather", "temperature", "temp", "humidity", "wind", "rain", "precipitation", "pressure", "visibility", "sunny", "cloudy", "storm", "hot", "cold"]) or any(
        k in raw for k in ["मौसम", "तापमान", "बारिश", "हवा", "नमी", "వాతావరణం", "ఉష్ణోగ్రత", "వర్షం", "గాలి", "తేమ"]
    )
    if asks_wx:
        return {"intent": "weather", "lang": lang, "city": city, "mode": mode, "time_ref": time_ref, "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"]}

    # AQI questions
    asks_aqi = any(k in low for k in ["aqi", "air quality", "pollution", "pollutant", "pm2.5", "pm10", "ozone", "o3", "no2", "so2", "co", "uncertainty", "interval", "dominant", "change"]) or any(
        k in raw for k in ["एक्यूआई", "वायु", "प्रदूषण", "గాలి నాణ్యత", "కాలుష్యం", "ఏక్యూఐ"]
    )
    if asks_aqi or (is_history and not asks_wx and not asks_health):
        if is_history:
            return {"intent": "aqi_history", "lang": lang, "city": city, "mode": mode, "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"]}
        if is_tomorrow:
            return {"intent": "aqi_forecast", "lang": lang, "city": city, "mode": mode, "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"]}
        return {"intent": "aqi_current", "lang": lang, "city": city, "mode": mode, "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"]}

    if re.search(r"\b(help|what can you do|commands|hello|hi|hey|namaste)\b", low) or any(
        k in raw for k in ["मदद", "नमस्ते", "సహాయం", "నమస్కారం"]
    ):
        return {"intent": "help", "lang": lang, "city": city, "mode": mode, "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"]}

    return {"intent": "unknown", "lang": lang, "city": city, "mode": mode, "raw_query": raw, "normalized_query": norm_text, "stt_replacements": stt_info["replacements"]}


def _t(lang: str, en: str, hi: str, te: str) -> str:
    return hi if lang == "hi" else (te if lang == "te" else en)


def _disclaimer(lang: str) -> str:
    return _t(
        lang,
        "Non-clinical guidance grounded in AirSeva APIs and CPCB/WHO references. For severe breathlessness or chest pain, call 112 or 108 immediately (maternal: 102).",
        "यह जानकारी AirSeva API और CPCB/WHO दिशानिर्देशों पर आधारित है, चिकित्सा निदान नहीं है। गंभीर सांस लेने में तकलीफ या सीने में दर्द पर तुरंत 112 या 108 पर कॉल करें (मातृ सहायता: 102)।",
        "ఇది AirSeva API మరియు CPCB/WHO మార్గదర్శకాలపై ఆధారపడిన సాధారణ సమాచారం మాత్రమే; వైద్య నిర్ధారణ కాదు. తీవ్రమైన శ్వాస ఇబ్బంది లేదా ఛాతీ నొప్పి ఉంటే వెంటనే 112 లేదా 108కి కాల్ చేయండి (గర్భిణులకు: 102).",
    )


def _finalize_spoken(base_out: Dict[str, Any], display_text: str, spoken_raw: str, lang: str) -> Dict[str, Any]:
    """Attach strictly separate display_text, en-IN/HI/TE spoken_text, and en-intl spoken_text_intl."""
    base_out["display_text"] = display_text
    base_out["spoken_text"] = normalize_for_speech(spoken_raw, lang=lang, voice_variant="en_in")
    base_out["spoken_text_intl"] = normalize_for_speech(spoken_raw, lang=lang, voice_variant="en_intl")
    return base_out


def _fmt_num_natural(val: Any) -> str:
    try:
        f = float(val)
        return str(int(round(f))) if abs(f - round(f)) < 0.05 else f"{f:.1f}"
    except (TypeError, ValueError):
        return "unavailable"


def handle_voice_query(
    query: str,
    requested_lang: str,
    context_city: str,
    context_mode: str,
    *,
    get_aqi_and_forecast_fn: Callable[[str, str], Dict[str, Any]],
    get_weather_fn: Callable[[str, str], Dict[str, Any]],
    get_health_assess_fn: Callable[[Dict[str, Any]], Dict[str, Any]],
    get_history_fn: Callable[[str], Dict[str, Any]],
) -> Dict[str, Any]:
    """Execute deterministic grounded voice turn using existing AirSeva backend functions."""
    parsed = parse_voice_intent(query, requested_lang=requested_lang, context_city=context_city, context_mode=context_mode)
    lang = parsed["lang"]
    intent = parsed["intent"]
    city = parsed.get("city", "Delhi")
    mode = parsed.get("mode", "live")

    base_out: Dict[str, Any] = {
        "intent": intent,
        "lang": lang,
        "city": city,
        "mode": mode,
        "raw_query": parsed.get("raw_query", query),
        "normalized_query": parsed.get("normalized_query", query),
        "grounded": True,
        "external_llm_used": False,
        "spoken_text": "",
        "spoken_text_intl": "",
        "display_text": "",
        "facts": {},
        "provenance": None,
        "action": None,
        "clarification": None,
        "disclaimer": _disclaimer(lang),
    }

    if intent == "security_refusal":
        msg = _t(
            lang,
            "I can only answer grounded AirSeva questions about AQI, forecasts, weather, health precautions, and page navigation. I cannot invent values, diagnose medical conditions, expose secrets, or alter models/databases.",
            "मैं केवल AirSeva के सत्यापित AQI, पूर्वानुमान, मौसम, स्वास्थ्य सावधानियों और नेविगेशन से जुड़े सवालों का उत्तर दे सकता हूँ। मैं नकली आंकड़े, चिकित्सा निदान, गुप्त जानकारी या डेटाबेस/मॉडल बदलाव नहीं कर सकता।",
            "నేను AirSevaలోని వాస్తవిక AQI, అంచనాలు, వాతావరణం, ఆరోగ్య జాగ్రత్తలు మరియు పేజీ నావిగేషన్ ప్రశ్నలకు మాత్రమే సమాధానం ఇవ్వగలను. కల్పిత విలువలు, వైద్య నిర్ధారణ లేదా మోడల్/డేటాబేస్ మార్పులు చేయలేను.",
        )
        return _finalize_spoken(base_out, msg, msg, lang)

    if intent == "sensitive_action_blocked":
        msg = _t(
            lang,
            "For your safety and privacy, I cannot delete records, upload medical details, or enable continuous microphone listening. AirSeva Voice is push-to-talk only and never stores audio.",
            "आपकी सुरक्षा और गोपनीयता के लिए, मैं रिकॉर्ड हटा नहीं सकता, मेडिकल विवरण अपलोड नहीं कर सकता, और लगातार माइक्रोफोन चालू नहीं कर सकता। AirSeva Voice केवल बटन दबाने पर सुनता है।",
            "మీ భద్రత మరియు గోప్యత కోసం, నేను రికార్డులను తొలగించలేను, వైద్య వివరాలను అప్‌లోడ్ చేయలేను లేదా నిరంతర మైక్రోఫోన్ వినడాన్ని ప్రారంభించలేను. AirSeva Voice కేవలం పుష్-టు-టాక్ మాత్రమే.",
        )
        return _finalize_spoken(base_out, msg, msg, lang)

    if intent == "city_confirm":
        cands = parsed["candidates"]
        opts = ", ".join(cands)
        msg = _t(
            lang,
            f"I heard '{parsed.get('raw_query', '')}', which sounds close to {opts}. Please confirm the exact supported city below before I fetch data.",
            f"मुझे '{parsed.get('raw_query', '')}' सुनाई दिया, जो {opts} के करीब है। डेटा लाने से पहले कृपया नीचे सही शहर की पुष्टि करें।",
            f"నాకు '{parsed.get('raw_query', '')}' వినిపించింది, ఇది {opts} కి దగ్గరగా ఉంది. డేటా చూపే ముందు దయచేసి క్రింద సరైన నగరాన్ని నిర్ధారించండి.",
        )
        base_out["clarification"] = [{"label": c, "query": f"Current AQI in {c}"} for c in cands]
        return _finalize_spoken(base_out, msg, msg, lang)

    if intent == "nav_ambiguous":
        msg = _t(
            lang,
            "Which page would you like to open? Choose one below: Dashboard, Forecast, Activity Planner, City Comparison, Health Intelligence, Model Insights, or Data & Reliability.",
            "आप कौन सा पेज खोलना चाहते हैं? कृपया चुनें: डैशबोर्ड, पूर्वानुमान, गतिविधि प्लानर, शहर तुलना, स्वास्थ्य इंटेलिजेंस, मॉडल इनसाइट्स, या डेटा और विश्वसनीयता।",
            "మీరు ఏ పేజీని తెరవాలనుకుంటున్నారు? దయచేసి ఎంచుకోండి: డ్యాష్‌బోర్డ్, అంచనా, కార్యాచరణ ప్లానర్, నగరాల పోలిక, ఆరోగ్య ఇంటెలిజెన్స్, మోడల్ విశ్లేషణ, లేదా డేటా & విశ్వసనీయత.",
        )
        base_out["clarification"] = [{"label": v["labels"][lang], "action_url": v["url"]} for v in NAV_TARGETS.values()]
        return _finalize_spoken(base_out, msg, msg, lang)

    if intent == "city_ambiguous":
        cands = parsed["candidates"]
        msg = _t(
            lang,
            f"I heard multiple cities ({', '.join(cands)}). Which city would you like to check, or would you like to open City Comparison?",
            f"मुझे कई शहरों के नाम सुनाई दिए ({', '.join(cands)})। आप किस शहर की जानकारी चाहते हैं, या शहर तुलना खोलें?",
            f"నాకు ఒకటి కంటే ఎక్కువ నగరాలు వినిపించాయి ({', '.join(cands)}). ఏ నగరాన్ని చూడాలి, లేదా నగరాల పోలిక తెరవాలా?",
        )
        base_out["clarification"] = [{"label": c, "query": f"Current AQI in {c}"} for c in cands] + [{"label": NAV_TARGETS["analytics"]["labels"][lang], "action_url": "/analytics"}]
        return _finalize_spoken(base_out, msg, msg, lang)

    if intent == "city_unsupported":
        req_city = str(parsed.get("requested_city") or "that location").strip()
        suggestions = [c for c in _SUGGESTED_SUPPORTED_CITIES if c in CITY_COORDS]
        opts = ", ".join(suggestions)
        msg = _t(
            lang,
            f"I couldn't find '{req_city}' among AirSeva's {len(CITY_COORDS)} supported Indian cities, so I won't guess using another city's data. Try one of these supported cities: {opts}.",
            f"'{req_city}' AirSeva के {len(CITY_COORDS)} समर्थित भारतीय शहरों में शामिल नहीं है, इसलिए मैं किसी दूसरे शहर का डेटा नहीं दिखाऊँगा। कृपया इनमें से कोई समर्थित शहर चुनें: {opts}।",
            f"'{req_city}' AirSeva మద్దతు ఇచ్చే {len(CITY_COORDS)} భారతీయ నగరాల జాబితాలో లేదు, కాబట్టి నేను వేరే నగరం డేటాను ఊహించి చెప్పను. దయచేసి ఈ నగరాల్లో ఒకదాన్ని ఎంచుకోండి: {opts}.",
        )
        base_out["city"] = None
        base_out["facts"] = {"requested_city": req_city, "supported_city_count": len(CITY_COORDS)}
        base_out["clarification"] = [{"label": c, "query": f"Current AQI in {c}"} for c in suggestions]
        return _finalize_spoken(base_out, msg, msg, lang)

    if intent == "navigate":
        tgt = parsed["nav_target"]
        info = NAV_TARGETS[tgt]
        lbl = info["labels"][lang]
        msg = _t(
            lang,
            f"Ready to open {lbl}. Please tap Confirm Navigate below to continue.",
            f"{lbl} खोलने के लिए तैयार हूँ। आगे बढ़ने के लिए नीचे पुष्टि करें दबाएँ।",
            f"{lbl} తెరవడానికి సిద్ధంగా ఉన్నాను. కొనసాగడానికి క్రింద నిర్ధారించండి బటన్ నొక్కండి.",
        )
        base_out["action"] = {"type": "navigate_confirm", "url": info["url"], "label": lbl}
        return _finalize_spoken(base_out, msg, msg, lang)

    if intent == "activity_plan":
        act = parsed["activity"]
        dur = parsed["duration_minutes"]
        act_lbl = act.replace("_", " ")
        msg = _t(
            lang,
            f"I can prepare a personalized {dur}-minute {act_lbl} plan for {city} on the Activity Planner page. Tap Confirm to open Activity Planner.",
            f"मैं {city} के लिए {dur} मिनट के {act_lbl} का प्लान गतिविधि प्लानर पर खोल सकता हूँ। आगे बढ़ने के लिए पुष्टि करें।",
            f"{city} కోసం {dur} నిమిషాల {act_lbl} ప్రణాళికను కార్యాచరణ ప్లానర్‌లో తెరవగలను. కొనసాగడానికి నిర్ధారించండి.",
        )
        base_out["action"] = {"type": "navigate_confirm", "url": f"/planner?mode={mode}", "label": NAV_TARGETS["planner"]["labels"][lang]}
        base_out["facts"] = {"city": city, "activity": act, "duration_minutes": dur}
        return _finalize_spoken(base_out, msg, msg, lang)

    if intent in ("help", "unknown"):
        msg = _t(
            lang,
            "Ask me about current or tomorrow's AQI in 27 Indian cities, weather, outdoor health advice (e.g., 'Can I walk in Delhi with asthma?'), historical AQI, or say 'Open Forecast' or 'Open Activity Planner'.",
            "मुझसे 27 भारतीय शहरों का वर्तमान या कल का AQI, मौसम, स्वास्थ्य सलाह (जैसे 'क्या मैं दमा के साथ दिल्ली में टहल सकता हूँ?'), पिछला AQI पूछें, या कहें 'प्लानर खोलो'।",
            "27 భారత నగరాలలో ప్రస్తుత లేదా రేపటి AQI, వాతావరణం, ఆరోగ్య సలహా (ఉదా: 'ఆస్తమాతో ఢిల్లీలో నడవవచ్చా?'), గత AQI అడగండి లేదా 'ప్లానర్ తెరవండి' అని చెప్పండి.",
        )
        spoken_help = _t(
            lang,
            "I can help with current or tomorrow's air quality in 27 Indian cities, weather updates, and outdoor health guidance. You can ask things like, what is tomorrow's AQI in Amaravati, or can I walk in Delhi with asthma?",
            "मैं 27 भारतीय शहरों की हवा की गुणवत्ता, मौसम और बाहर की गतिविधियों से जुड़ी स्वास्थ्य सलाह बता सकता हूँ। आप पूछ सकते हैं, अमरावती में कल का एक्यूआई क्या है?",
            "నేను 27 భారత నగరాలలో ప్రస్తుత లేదా రేపటి గాలి నాణ్యత, వాతావరణం, మరియు ఆరోగ్య సూచనలు చెప్పగలను. అమరావతిలో రేపటి గాలి నాణ్యత ఎలా ఉంటుంది అని అడగండి.",
        )
        return _finalize_spoken(base_out, msg, spoken_help, lang)

    if intent == "aqi_history":
        h = get_history_fn(city)
        rows = h.get("history") or []
        if not rows:
            msg = _t(lang, f"Historical archive data is currently unavailable for {city}.", f"{city} के लिए ऐतिहासिक डेटा उपलब्ध नहीं है।", f"{city} కోసం గత ఆర్కైవ్ డేటా ప్రస్తుతం అందుబాటులో లేదు.")
            base_out["provenance"] = {"record_status": "unavailable"}
            return _finalize_spoken(base_out, msg, msg, lang)
        aqis = [float(r["aqi"]) for r in rows if r.get("aqi") is not None]
        latest = rows[-1]
        avg_v = round(sum(aqis) / len(aqis), 1) if aqis else None
        lat_aqi = round(float(latest.get("aqi", 0)))
        disp = _t(
            lang,
            f"Historical CPCB archive for {city} (last {len(rows)} recorded days up to {latest.get('date')}): average AQI {avg_v}, most recent {lat_aqi} ({latest.get('category', 'Unknown')}). This is archived history, not live telemetry.",
            f"{city} का ऐतिहासिक CPCB रिकॉर्ड ({latest.get('date')} तक पिछले {len(rows)} दिन): औसत AQI {avg_v}, अंतिम दर्ज {lat_aqi} ({latest.get('category', '')})। यह पुराना रिकॉर्ड है, लाइव डेटा नहीं।",
            f"{city} గత CPCB ఆర్కైవ్ ({latest.get('date')} వరకు {len(rows)} రోజులు): సగటు AQI {avg_v}, చివరి విలువ {lat_aqi} ({latest.get('category', '')}). ఇది పాత డేటా, లైవ్ కాదు.",
        )
        spk = _t(
            lang,
            f"Looking at the historical archive for {city} over the last {len(rows)} recorded days, the average air quality index was {_fmt_num_natural(avg_v)}. The latest recorded value was {lat_aqi}, in the {latest.get('category', 'Unknown')} category. Note that this is past archive data, not a live reading.",
            f"{city} के पिछले {len(rows)} दर्ज दिनों के ऐतिहासिक रिकॉर्ड में औसत एयर क्वालिटी इंडेक्स {_fmt_num_natural(avg_v)} था। अंतिम दर्ज मान {lat_aqi} रहा। यह पुराना रिकॉर्ड है, लाइव रीडिंग नहीं।",
            f"{city} గత {len(rows)} రోజుల ఆర్కైవ్ డేటా ప్రకారం, సగటు గాలి నాణ్యత సూచిక {_fmt_num_natural(avg_v)}. చివరిగా నమోదైన విలువ {lat_aqi}. ఇది పాత రికార్డు మాత్రమే, లైవ్ రీడింగ్ కాదు.",
        )
        base_out["facts"] = {"days": len(rows), "latest_date": latest.get("date"), "avg_aqi": avg_v, "latest_aqi": latest.get("aqi")}
        base_out["provenance"] = {"data_source": "XKDR CPCB Daily Archive", "record_status": "historical_archive", "freshness": "historical"}
        return _finalize_spoken(base_out, disp, spk, lang)

    if intent == "weather":
        wi_raw = get_weather_fn(city, mode)
        wi = wi_raw.get("weather_intelligence") if isinstance(wi_raw.get("weather_intelligence"), dict) else wi_raw
        if mode == "replay" or not (wi_raw.get("available") or wi.get("available")):
            reason = wi_raw.get("reason") or wi.get("reason") or _t(lang, "Live weather is unavailable (never mixed with historical replay).", "लाइव मौसम उपलब्ध नहीं है।", "లైవ్ వాతావరణం అందుబాటులో లేదు.")
            base_out["provenance"] = {"record_status": "replay" if mode == "replay" else "unavailable"}
            return _finalize_spoken(base_out, reason, reason, lang)
        if parsed.get("time_ref") == "tomorrow":
            tw = wi.get("tomorrow_weather") or {}
            if not tw.get("available"):
                msg = _t(lang, f"Tomorrow's weather forecast is unavailable for {city}.", f"{city} के लिए कल का मौसम पूर्वानुमान उपलब्ध नहीं है।", f"{city} కోసం రేపటి వాతావరణ అంచనా అందుబాటులో లేదు.")
                spk = msg
            else:
                lbl = (tw.get("condition") or {}).get("label", "Forecast")
                disp = _t(
                    lang,
                    f"Tomorrow's weather forecast for {city} ({tw.get('target_date')}): {lbl}, {tw.get('temp_min_c')} to {tw.get('temp_max_c')} °C, rain {tw.get('precipitation_mm')} mm (probability {tw.get('precipitation_probability_pct')}%), max wind {tw.get('wind_speed_kmh')} km/h {tw.get('wind_dir_compass') or ''}. Source: Open-Meteo NWP forecast.",
                    f"{city} के लिए कल ({tw.get('target_date')}) का मौसम पूर्वानुमान: {lbl}, {tw.get('temp_min_c')} से {tw.get('temp_max_c')} °C, बारिश {tw.get('precipitation_mm')} मिमी (संभावना {tw.get('precipitation_probability_pct')}%), अधिकतम हवा {tw.get('wind_speed_kmh')} किमी/घंटा। स्रोत: Open-Meteo NWP।",
                    f"{city} రేపటి ({tw.get('target_date')}) వాతావరణ అంచనా: {lbl}, {tw.get('temp_min_c')}–{tw.get('temp_max_c')} °C, వర్షం {tw.get('precipitation_mm')} మి.మీ. (అవకాశం {tw.get('precipitation_probability_pct')}%), గరిష్ఠ గాలి {tw.get('wind_speed_kmh')} కి.మీ./గం. మూలం: Open-Meteo NWP.",
                )
                spk = _t(
                    lang,
                    f"Tomorrow in {city}, expect {lbl.lower()} conditions with temperatures between {_fmt_num_natural(tw.get('temp_min_c'))} and {_fmt_num_natural(tw.get('temp_max_c'))} degrees Celsius. There is a {_fmt_num_natural(tw.get('precipitation_probability_pct'))} percent chance of rain, and wind up to {_fmt_num_natural(tw.get('wind_speed_kmh'))} kilometers per hour.",
                    f"कल {city} में तापमान {_fmt_num_natural(tw.get('temp_min_c'))} से {_fmt_num_natural(tw.get('temp_max_c'))} डिग्री सेल्सियस के बीच रहने का अनुमान है। बारिश की संभावना {_fmt_num_natural(tw.get('precipitation_probability_pct'))} प्रतिशत और अधिकतम हवा {_fmt_num_natural(tw.get('wind_speed_kmh'))} किलोमीटर प्रति घंटा है।",
                    f"రేపు {city}లో ఉష్ణోగ్రత {_fmt_num_natural(tw.get('temp_min_c'))} నుండి {_fmt_num_natural(tw.get('temp_max_c'))} డిగ్రీల సెల్సియస్ మధ్య ఉండవచ్చు. వర్షం అవకాశం {_fmt_num_natural(tw.get('precipitation_probability_pct'))} శాతం, గాలి వేగం {_fmt_num_natural(tw.get('wind_speed_kmh'))} కిలోమీటర్లు ప్రతి గంటకు.",
                )
                base_out["facts"] = tw
                base_out["provenance"] = {"data_source": "Open-Meteo NWP", "record_status": "forecast", "freshness": "live"}
                return _finalize_spoken(base_out, disp, spk, lang)
            base_out["facts"] = tw
            base_out["provenance"] = {"data_source": "Open-Meteo NWP", "record_status": "unavailable"}
            return _finalize_spoken(base_out, msg, spk, lang)
        cw = wi.get("current_weather") or {}
        if not cw.get("available"):
            msg = _t(lang, f"Current weather is unavailable for {city}.", f"{city} का वर्तमान मौसम उपलब्ध नहीं है।", f"{city} ప్రస్తుత వాతావరణం అందుబాటులో లేదు.")
            base_out["provenance"] = {"record_status": "unavailable"}
            return _finalize_spoken(base_out, msg, msg, lang)
        lbl = (cw.get("condition") or {}).get("label", "Unavailable")
        ts = str(cw.get("observation_time_ist") or "")[:16].replace("T", " ")
        disp = _t(
            lang,
            f"Current weather in {city} ({ts} IST): {lbl}, {cw.get('temperature_c')} °C (feels {cw.get('feels_like_c')} °C), humidity {cw.get('humidity_pct')}%, wind {cw.get('wind_speed_kmh')} km/h {cw.get('wind_dir_compass') or ''}, rain {cw.get('precipitation_mm')} mm, pressure {cw.get('surface_pressure_hpa')} hPa, visibility {cw.get('visibility_km')} km. Source: Open-Meteo.",
            f"{city} का वर्तमान मौसम ({ts} IST): {lbl}, तापमान {cw.get('temperature_c')} °C (महसूस {cw.get('feels_like_c')} °C), नमी {cw.get('humidity_pct')}%, हवा {cw.get('wind_speed_kmh')} किमी/घंटा, बारिश {cw.get('precipitation_mm')} मिमी, दबाव {cw.get('surface_pressure_hpa')} hPa, दृश्यता {cw.get('visibility_km')} किमी। स्रोत: Open-Meteo।",
            f"{city} ప్రస్తుత వాతావరణం ({ts} IST): {lbl}, ఉష్ణోగ్రత {cw.get('temperature_c')} °C (అనిపించేది {cw.get('feels_like_c')} °C), తేమ {cw.get('humidity_pct')}%, గాలి {cw.get('wind_speed_kmh')} కి.మీ./గం., వర్షం {cw.get('precipitation_mm')} మి.మీ., పీడనం {cw.get('surface_pressure_hpa')} hPa, దృశ్యమానత {cw.get('visibility_km')} కి.మీ. మూలం: Open-Meteo.",
        )
        spk = _t(
            lang,
            f"Right now in {city}, it is {lbl.lower()} and {_fmt_num_natural(cw.get('temperature_c'))} degrees Celsius, feeling like {_fmt_num_natural(cw.get('feels_like_c'))}. Humidity is {_fmt_num_natural(cw.get('humidity_pct'))} percent, and winds are {_fmt_num_natural(cw.get('wind_speed_kmh'))} kilometers per hour.",
            f"अभी {city} में तापमान {_fmt_num_natural(cw.get('temperature_c'))} डिग्री सेल्सियस है, जो {_fmt_num_natural(cw.get('feels_like_c'))} डिग्री जैसा महसूस हो रहा है। नमी {_fmt_num_natural(cw.get('humidity_pct'))} प्रतिशत और हवा की गति {_fmt_num_natural(cw.get('wind_speed_kmh'))} किलोमीटर प्रति घंटा है।",
            f"ప్రస్తుతం {city}లో ఉష్ణోగ్రత {_fmt_num_natural(cw.get('temperature_c'))} డిగ్రీల సెల్సియస్ ఉంది. తేమ {_fmt_num_natural(cw.get('humidity_pct'))} శాతం, గాలి వేగం {_fmt_num_natural(cw.get('wind_speed_kmh'))} కిలోమీటర్లు ప్రతి గంటకు.",
        )
        base_out["facts"] = cw
        base_out["provenance"] = {"data_source": "Open-Meteo NWP", "record_status": "current_observation", "freshness": (cw.get("provenance") or {}).get("freshness_status")}
        return _finalize_spoken(base_out, disp, spk, lang)

    if intent in ("aqi_current", "aqi_forecast"):
        fc = get_aqi_and_forecast_fn(city, mode)
        inst = fc.get("current_instant") or {}
        cur_aqi = fc.get("current_observed_aqi")
        eff_mode = fc.get("effective_mode", mode)
        src_lbl = str(fc.get("data_source") or "unavailable")
        src_spoken = humanize_source_label(src_lbl, lang)
        if intent == "aqi_current":
            if cur_aqi is None:
                msg = _t(lang, f"Current AQI data is unavailable for {city}. No fallback value is shown.", f"{city} का वर्तमान AQI उपलब्ध नहीं है।", f"{city} ప్రస్తుత AQI ప్రస్తుతం అందుబాటులో లేదు.")
                spk = msg
            else:
                aqi_int = round(float(cur_aqi))
                cat = inst.get("category") or "Unknown"
                dom = inst.get("dominant_pollutant") or "unconfirmed"
                dom_sp = spoken_pollutant_name(dom, lang)
                mode_tag = _t(lang, "Historical Replay" if eff_mode == "replay" else "Current Live/Modeled", "ऐतिहासिक रिप्ले" if eff_mode == "replay" else "लाइव/मॉडल", "పాత రిప్లే" if eff_mode == "replay" else "లైవ్/మోడల్")
                msg = _t(
                    lang,
                    f"{city} ({mode_tag}): AQI is {aqi_int} ({cat}, Indian CPCB NAQI), dominant pollutant {dom}. Source: {src_lbl}.",
                    f"{city} ({mode_tag}): वर्तमान AQI {aqi_int} ({cat}, भारतीय CPCB NAQI), प्रमुख प्रदूषक {dom}। स्रोत: {src_lbl}।",
                    f"{city} ({mode_tag}): ప్రస్తుత AQI {aqi_int} ({cat}, భారత CPCB NAQI), ప్రధాన కాలుష్యకారకం {dom}. మూలం: {src_lbl}.",
                )
                replay_lead = _t(lang, "In historical replay, ", "ऐतिहासिक रिकॉर्ड में, ", "పాత ఆర్కైవ్ డేటాలో, ") if eff_mode == "replay" else ""
                spk = _t(
                    lang,
                    f"{replay_lead}The air quality index in {city} is {aqi_int}, which falls in the {cat} category. {dom_sp} is the dominant pollutant, based on {src_spoken}.",
                    f"{replay_lead}{city} का वर्तमान एयर क्वालिटी इंडेक्स {aqi_int} है, जो {cat} श्रेणी में आता है। प्रमुख प्रदूषक {dom_sp} है।",
                    f"{replay_lead}{city}లో ప్రస్తుత గాలి నాణ్యత సూచిక {aqi_int}, ఇది {cat} వర్గంలో ఉంది. ప్రధాన కాలుష్యకారకం {dom_sp}.",
                )
            base_out["facts"] = {"aqi": cur_aqi, "category": inst.get("category"), "dominant_pollutant": inst.get("dominant_pollutant"), "effective_mode": eff_mode}
            base_out["provenance"] = {"data_source": src_lbl, "record_status": eff_mode, "freshness": fc.get("data_freshness")}
            return _finalize_spoken(base_out, msg, spk, lang)

        # Tomorrow forecast
        if not fc.get("available"):
            msg = _t(lang, f"Next-day AQI forecast is unavailable for {city} due to insufficient validated telemetry.", f"पर्याप्त डेटा न होने के कारण {city} का कल का AQI पूर्वानुमान उपलब्ध नहीं है।", f"తగిన డేటా లేనందున {city} రేపటి AQI అంచనా అందుబాటులో లేదు.")
            base_out["provenance"] = {"record_status": "unavailable"}
            return _finalize_spoken(base_out, msg, msg, lang)
        pred = round(float(fc["predicted_aqi"]), 1)
        pred_int = round(pred)
        cat = (fc.get("cpcb_category") or {}).get("category", "Unknown")
        iv = fc.get("prediction_interval") or {}
        dom = (fc.get("pollutant_forecasts") or {}).get("predicted_dominant_pollutant") or "unconfirmed"
        dom_sp = spoken_pollutant_name(dom, lang)
        delta_txt = ""
        delta_spoken = ""
        if cur_aqi is not None:
            diff = round(pred - float(cur_aqi), 1)
            diff_abs = round(abs(diff))
            delta_txt = f" ({'+' if diff > 0 else ''}{diff} vs current)"
            if diff_abs >= 2:
                dir_en = "higher than" if diff > 0 else "lower than"
                dir_hi = "अधिक" if diff > 0 else "कम"
                dir_te = "ఎక్కువ" if diff > 0 else "తక్కువ"
                delta_spoken = _t(
                    lang,
                    f" That is about {diff_abs} points {dir_en} the current reading.",
                    f" यह वर्तमान मान से लगभग {diff_abs} अंक {dir_hi} है।",
                    f" ఇది ప్రస్తుత స్థాయి కంటే సుమారు {diff_abs} పాయింట్లు {dir_te}.",
                )
        rep_note = _t(lang, f"Target {fc.get('target_date')} (Historical Replay — NOT tomorrow real-world)." if eff_mode == "replay" else f"Target {fc.get('target_date')} (validated +1d forecast).",
                      f"लक्ष्य {fc.get('target_date')} (ऐतिहासिक रिप्ले — कल का वास्तविक पूर्वानुमान नहीं)।" if eff_mode == "replay" else f"लक्ष्य {fc.get('target_date')} (+1 दिन पूर्वानुमान)।",
                      f"లక్ష్య తేదీ {fc.get('target_date')} (పాత రిప్లే — రేపటి నిజ అంచనా కాదు)." if eff_mode == "replay" else f"లక్ష్య తేదీ {fc.get('target_date')} (+1 రోజు అంచనా).")
        msg = _t(
            lang,
            f"Forecast AQI for {city}: {pred} ({cat}){delta_txt}. 80% interval: {iv.get('low')} to {iv.get('high')}. Dominant pollutant: {dom}. {rep_note}",
            f"{city} के लिए पूर्वानुमानित AQI: {pred} ({cat}){delta_txt}। 80% रेंज: {iv.get('low')} से {iv.get('high')}। प्रमुख प्रदूषक: {dom}। {rep_note}",
            f"{city} కోసం అంచనా AQI: {pred} ({cat}){delta_txt}. 80% పరిధి: {iv.get('low')}–{iv.get('high')}. ప్రధాన కాలుష్యకారకం: {dom}. {rep_note}",
        )
        iv_spoken = ""
        if iv.get("low") is not None and iv.get("high") is not None:
            iv_spoken = _t(
                lang,
                f" The likely range is {round(float(iv['low']))} to {round(float(iv['high']))}.",
                f" संभावित सीमा {round(float(iv['low']))} से {round(float(iv['high']))} है।",
                f" అంచనా పరిధి {round(float(iv['low']))} నుండి {round(float(iv['high']))}.",
            )
        replay_caveat = _t(
            lang,
            " This is a historical replay estimate, not tomorrow's real-world forecast." if eff_mode == "replay" else "",
            " यह ऐतिहासिक रिप्ले है, कल का वास्तविक पूर्वानुमान नहीं।" if eff_mode == "replay" else "",
            " ఇది పాత రిప్లే మాత్రమే, రేపటి నిజ అంచనా కాదు." if eff_mode == "replay" else "",
        )
        spk = _t(
            lang,
            f"The predicted air quality index for tomorrow in {city} is {pred_int}, which falls within the {cat} category.{delta_spoken}{iv_spoken} {dom_sp} is the dominant pollutant in the forecast, when supported by the available data.{replay_caveat}",
            f"{city} में कल के लिए अनुमानित एयर क्वालिटी इंडेक्स {pred_int} है, जो {cat} श्रेणी में आता है।{delta_spoken}{iv_spoken} उपलब्ध डेटा के अनुसार प्रमुख प्रदूषक {dom_sp} है।{replay_caveat}",
            f"{city}లో రేపటికి అంచనా వేసిన గాలి నాణ్యత సూచిక {pred_int}, ఇది {cat} వర్గంలో ఉంది.{delta_spoken}{iv_spoken} అందుబాటులో ఉన్న డేటా ప్రకారం ప్రధాన కాలుష్యకారకం {dom_sp}.{replay_caveat}",
        )
        base_out["facts"] = {"predicted_aqi": pred, "category": cat, "interval": iv, "target_date": fc.get("target_date"), "dominant_pollutant": dom, "effective_mode": eff_mode}
        base_out["provenance"] = {"data_source": fc.get("model_version"), "record_status": "replay" if eff_mode == "replay" else "forecast", "freshness": fc.get("data_freshness")}
        return _finalize_spoken(base_out, msg, spk, lang)

    # Health advisory (canonical Layer 2!)
    pi = parsed["profile_info"]
    kb = pi["kb_resolution"]
    ambig = kb.get("needs_confirmation") or []
    urgent_hit = bool(kb.get("urgent_symptom_detected"))
    res = get_health_assess_fn({
        "city": city,
        "mode": mode,
        "lang": lang,
        "profiles": pi["profiles"],
        "custom_conditions": pi["custom_terms"],
        "no_known_condition": pi["no_known_condition"],
        "not_sure": pi["not_sure"],
        "activity": parsed["activity"],
        "duration_minutes": parsed["duration_minutes"],
    })
    rec = res.get("recommendation") or {}
    rec_friendly = rec.get("friendly_label") or get_friendly_rec_label(rec.get("code") or rec.get("tone"), lang)
    driver = str((res.get("decision_drivers") or {}).get("primary_driver") or "pollution").replace("_", " ")
    why = res.get("why_concerning") or ""
    precs = (res.get("precautions") or [])[:2]
    prec_txt = (" ".join(precs)) if precs else ""
    urgent_note = ""
    if urgent_hit or (res.get("emergency_warning") or {}).get("urgent_symptom_detected"):
        urgent_note = _t(
            lang,
            "URGENT: Severe symptoms mentioned — call 112 or 108 immediately regardless of AQI (maternal: 102). ",
            "तुरंत सहायता: गंभीर लक्षण बताए गए हैं — AQI कुछ भी हो, तुरंत 112 या 108 पर कॉल करें (मातृ सहायता: 102)। ",
            "అత్యవసరం: తీవ్రమైన లక్షణాలు ఉన్నాయి — AQIతో సంబంధం లేకుండా వెంటనే 112 లేదా 108కి కాల్ చేయండి (గర్భిణులకు: 102). ",
        )
    ambig_note = ""
    if ambig:
        term0 = ambig[0].get("raw_input") or ambig[0].get("input") or ambig[0].get("term") or "that term"
        ambig_note = _t(
            lang,
            f" Note: '{term0}' is ambiguous — please confirm on Health Intelligence 360° before applying condition-specific rules.",
            f" नोट: '{term0}' अस्पष्ट है — कृपया Health Intelligence 360° पर पुष्टि करें।",
            f" గమనిక: '{term0}' అస్పష్టంగా ఉంది — దయచేసి Health Intelligence 360° లో నిర్ధారించండి.",
        )
    disp_msg = f"{urgent_note}{city}: {rec_friendly} (driver: {driver}). {why} {prec_txt}{ambig_note}".strip()
    first_prec = precs[0] if precs else ""
    spk_msg = _t(
        lang,
        f"{urgent_note}For {city}: {rec_friendly} This is mainly driven by {driver}. {first_prec}{ambig_note}".strip(),
        f"{urgent_note}{city} के लिए सलाह: {rec_friendly} {first_prec}{ambig_note}".strip(),
        f"{urgent_note}{city} కోసం సూచన: {rec_friendly} {first_prec}{ambig_note}".strip(),
    )
    base_out["facts"] = {
        "recommendation": rec,
        "decision_drivers": res.get("decision_drivers"),
        "activity": parsed["activity"],
        "duration_minutes": parsed["duration_minutes"],
        "profiles": pi["profiles"],
        "ambiguous_terms": ambig,
        "urgent_symptom_detected": urgent_hit,
    }
    base_out["clarification"] = [{"label": NAV_TARGETS["health"]["labels"][lang], "action_url": "/health-intelligence"}] if ambig else None
    base_out["provenance"] = {"data_source": "Canonical Layer 2 Health Intelligence", "record_status": mode}
    return _finalize_spoken(base_out, disp_msg, spk_msg, lang)
