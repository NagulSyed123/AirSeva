"""
AirSeva Voice — Dedicated Speech Normalization, Pronunciation & STT Vocabulary Layer.

Keeps display text (scientific notation like PM2.5, NO₂, SO₂, O₃, R², RMSE, MAE, µg/m³)
strictly separate from spoken text so TTS voices pronounce terminology, numbers, units,
and Indian city/state names naturally without ever modifying underlying backend values.

Zero external APIs or LLMs; pure deterministic linguistic & phonetic normalization
supporting English (en-IN & non-IN fallback), Hindi (hi-IN), and Telugu (te-IN).
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Dict, List, Optional, Tuple

from config import CITY_COORDS

# ---------------------------------------------------------------------------
# 1. Indian Location Pronunciations (all 27 supported hubs + key states)
# ---------------------------------------------------------------------------
INDIAN_LOCATION_SPOKEN: Dict[str, Dict[str, str]] = {
    # Cities (all 27 supported AirSeva hubs)
    "Amaravati": {
        "en_in": "Amaravati",
        "en_intl": "Ah-mah-rah-vah-tee",
        "hi": "अमरावती",
        "te": "అమరావతి",
    },
    "Vijayawada": {
        "en_in": "Vijayawada",
        "en_intl": "Vih-jah-yah-wah-dah",
        "hi": "विजयवाड़ा",
        "te": "విజయవాడ",
    },
    "Visakhapatnam": {
        "en_in": "Visakhapatnam",
        "en_intl": "Vih-sah-khah-puht-nuhm",
        "hi": "विशाखापत्तनम",
        "te": "విశాఖపట్నం",
    },
    "Hyderabad": {
        "en_in": "Hyderabad",
        "en_intl": "Hy-duh-rah-bahd",
        "hi": "हैदराबाद",
        "te": "హైదరాబాద్",
    },
    "Bengaluru": {
        "en_in": "Bengaluru",
        "en_intl": "Ben-gah-loo-roo",
        "hi": "बेंगलुरु",
        "te": "బెంగళూరు",
    },
    "Thiruvananthapuram": {
        "en_in": "Thiruvananthapuram",
        "en_intl": "Thih-roo-vah-nuhn-thah-poo-ruhm",
        "hi": "तिरुवनंतपुरम",
        "te": "తిరువనంతపురం",
    },
    "Delhi": {"en_in": "Delhi", "en_intl": "Delhi", "hi": "दिल्ली", "te": "ఢిల్లీ"},
    "Mumbai": {"en_in": "Mumbai", "en_intl": "Moom-bye", "hi": "मुंबई", "te": "ముంబై"},
    "Chennai": {"en_in": "Chennai", "en_intl": "Chen-nye", "hi": "चेन्नई", "te": "చెన్నై"},
    "Kolkata": {"en_in": "Kolkata", "en_intl": "Kohl-kah-tah", "hi": "कोलकाता", "te": "కోల్‌కతా"},
    "Ahmedabad": {"en_in": "Ahmedabad", "en_intl": "Ah-med-ah-bahd", "hi": "अहमदाबाद", "te": "అహ్మదాబాద్"},
    "Jaipur": {"en_in": "Jaipur", "en_intl": "Jye-poor", "hi": "जयपुर", "te": "జైపూర్"},
    "Lucknow": {"en_in": "Lucknow", "en_intl": "Luck-now", "hi": "लखनऊ", "te": "లక్నో"},
    "Patna": {"en_in": "Patna", "en_intl": "Paht-nah", "hi": "पटना", "te": "పాట్నా"},
    "Gurugram": {"en_in": "Gurugram", "en_intl": "Goo-roo-grahm", "hi": "गुरुग्राम", "te": "గురుగ్రామ్"},
    "Amritsar": {"en_in": "Amritsar", "en_intl": "Uhm-riht-suhr", "hi": "अमृतसर", "te": "అమృత్‌సర్"},
    "Chandigarh": {"en_in": "Chandigarh", "en_intl": "Chuhn-dee-guhr", "hi": "चंडीगढ़", "te": "చండీగఢ్"},
    "Bhopal": {"en_in": "Bhopal", "en_intl": "Bhoh-pahl", "hi": "भोपाल", "te": "భోపాల్"},
    "Guwahati": {"en_in": "Guwahati", "en_intl": "Goo-wah-hah-tee", "hi": "गुवाहाटी", "te": "గువాహటి"},
    "Kochi": {"en_in": "Kochi", "en_intl": "Koh-chee", "hi": "कोच्चि", "te": "కొచ్చి"},
    "Coimbatore": {"en_in": "Coimbatore", "en_intl": "Koh-im-bah-tore", "hi": "कोयंबटूर", "te": "కోయంబత్తూర్"},
    "Ernakulam": {"en_in": "Ernakulam", "en_intl": "Er-nah-koo-luhm", "hi": "एर्नाकुलम", "te": "ఎర్నాకుళం"},
    "Aizawl": {"en_in": "Aizawl", "en_intl": "Eye-zohl", "hi": "आइजोल", "te": "ఐజ్వాల్"},
    "Shillong": {"en_in": "Shillong", "en_intl": "Shih-long", "hi": "शिलांग", "te": "షిల్లాంగ్"},
    "Brajrajnagar": {"en_in": "Brajrajnagar", "en_intl": "Brahj-rahj-nuh-guhr", "hi": "ब्रजराजनगर", "te": "బ్రజ్‌రాజ్‌నగర్"},
    "Jorapokhar": {"en_in": "Jorapokhar", "en_intl": "Joh-rah-poh-khuhr", "hi": "जोरापोखर", "te": "జోరాపోఖర్"},
    "Talcher": {"en_in": "Talcher", "en_intl": "Tahl-chehr", "hi": "तालचेर", "te": "తాల్చేర్"},
    # States / UTs
    "Andhra Pradesh": {
        "en_in": "Andhra Pradesh",
        "en_intl": "Ahn-dhrah Prah-desh",
        "hi": "आंध्र प्रदेश",
        "te": "ఆంధ్రప్రదేశ్",
    },
    "Telangana": {"en_in": "Telangana", "en_intl": "Teh-luhn-gah-nah", "hi": "तेलंगाना", "te": "తెలంగాణ"},
    "Karnataka": {"en_in": "Karnataka", "en_intl": "Kuhr-nah-tah-kah", "hi": "कर्नाटक", "te": "కర్ణాటక"},
    "Maharashtra": {"en_in": "Maharashtra", "en_intl": "Mah-hah-rahsh-trah", "hi": "महाराष्ट्र", "te": "మహారాష్ట్ర"},
    "Tamil Nadu": {"en_in": "Tamil Nadu", "en_intl": "Tah-mil Nah-doo", "hi": "तमिलनाडु", "te": "తమిళనాడు"},
    "Kerala": {"en_in": "Kerala", "en_intl": "Keh-rah-lah", "hi": "केरल", "te": "కేరళ"},
    "West Bengal": {"en_in": "West Bengal", "en_intl": "West Bengal", "hi": "पश्चिम बंगाल", "te": "పశ్చిమ బెంగాల్"},
    "Gujarat": {"en_in": "Gujarat", "en_intl": "Goo-jah-raht", "hi": "गुजरात", "te": "గుజరాత్"},
    "Rajasthan": {"en_in": "Rajasthan", "en_intl": "Rah-jahs-thahn", "hi": "राजस्थान", "te": "రాజస్థాన్"},
    "Uttar Pradesh": {"en_in": "Uttar Pradesh", "en_intl": "Oot-tuhr Prah-desh", "hi": "उत्तर प्रदेश", "te": "ఉత్తరప్రదేశ్"},
    "Bihar": {"en_in": "Bihar", "en_intl": "Bih-hahr", "hi": "बिहार", "te": "బీహార్"},
    "Haryana": {"en_in": "Haryana", "en_intl": "Huhr-yah-nah", "hi": "हरियाणा", "te": "హర్యానా"},
    "Punjab": {"en_in": "Punjab", "en_intl": "Puhn-jahb", "hi": "पंजाब", "te": "పంజాబ్"},
    "Chandigarh UT": {"en_in": "Chandigarh", "en_intl": "Chuhn-dee-guhr", "hi": "चंडीगढ़", "te": "చండీగఢ్"},
    "Madhya Pradesh": {"en_in": "Madhya Pradesh", "en_intl": "Muh-dhyah Prah-desh", "hi": "मध्य प्रदेश", "te": "మధ్యప్రదేశ్"},
    "Assam": {"en_in": "Assam", "en_intl": "Uh-suhm", "hi": "असम", "te": "అస్సాం"},
    "Mizoram": {"en_in": "Mizoram", "en_intl": "Mih-zoh-ruhm", "hi": "मिज़ोरम", "te": "మిజోరాం"},
    "Meghalaya": {"en_in": "Meghalaya", "en_intl": "Meh-ghah-lah-yah", "hi": "मेघालय", "te": "మేఘాలయ"},
    "Odisha": {"en_in": "Odisha", "en_intl": "Oh-dih-shah", "hi": "ओडिशा", "te": "ఒడిశా"},
    "Jharkhand": {"en_in": "Jharkhand", "en_intl": "Jhahr-khuhnd", "hi": "झारखंड", "te": "జార్ఖండ్"},
}

# ---------------------------------------------------------------------------
# 2. Controlled Technical Terminology & Unit Pronunciation Maps
# ---------------------------------------------------------------------------
POLLUTANT_SPOKEN: Dict[str, Dict[str, str]] = {
    "PM2.5": {"en": "P M two point five", "hi": "पी एम दो दशमलव पांच", "te": "పీ ఎం రెండు పాయింట్ ఐదు"},
    "PM10": {"en": "P M ten", "hi": "पी एम दस", "te": "పీ ఎం పది"},
    "NO2": {"en": "nitrogen dioxide", "hi": "नाइट्रोजन डाइऑक्साइड", "te": "నైట్రోజన్ డయాక్సైడ్"},
    "SO2": {"en": "sulfur dioxide", "hi": "सल्फर डाइऑक्साइड", "te": "సల్ఫర్ డయాక్సైడ్"},
    "O3": {"en": "ozone", "hi": "ओज़ोन", "te": "ఓజోన్"},
    "CO": {"en": "carbon monoxide", "hi": "कार्बन मोनोऑक्साइड", "te": "కార్బన్ మోనాక్సైడ్"},
    "NH3": {"en": "ammonia", "hi": "अमोनिया", "te": "అమ్మోనియా"},
}

# Ordered regex replacements (longest/most specific first)
_COMMON_TECH_EN: List[Tuple[str, str]] = [
    (r"\bPM\s*2\.5\b|PM₂\.₅", "P M two point five"),
    (r"\bPM\s*10\b|PM₁₀", "P M ten"),
    (r"\bNO₂\b|\bNO2\b", "nitrogen dioxide"),
    (r"\bSO₂\b|\bSO2\b", "sulfur dioxide"),
    (r"\bO₃\b|\bO3\b", "ozone"),
    (r"\bNH₃\b|\bNH3\b", "ammonia"),
    (r"\bCPCB\s+NAQI\b", "C P C B air quality index"),
    (r"\bNAQI\b", "National Air Quality Index"),
    (r"\bCPCB\b", "C P C B"),
    (r"\bAQI\b", "air quality index"),
    (r"\bCAMS\b", "C A M S"),
    (r"\bSILAM\b", "Sigh-lam"),
    (r"\bCOPD\b", "C O P D"),
    (r"\bR²\b|\bR\^2\b|\bR2\b", "R squared"),
    (r"\bRMSE\b", "root mean square error"),
    (r"\bMAE\b", "mean absolute error"),
    (r"\bPR-AUC\b|\bPR AUC\b", "precision recall area under the curve"),
    (r"\bROC-AUC\b|\bROC AUC\b", "R O C area under the curve"),
    (r"\bF1\b", "F one"),
    (r"\bBLH\b", "boundary layer height"),
    (r"\bNWP\b", "weather forecast model"),
    (r"\bIST\b", "India Standard Time"),
    (r"\bWHO\b", "World Health Organization"),
    (r"\bIARC\b", "I A R C"),
    (r"\bEPA\b", "E P A"),
    (r"\bIMD\b", "I M D"),
    (r"\bUV\b", "U V"),
    (r"\bCO\b", "carbon monoxide"),  # uppercase only — never touches "co."
    (r"\bHR\b", "high risk"),
    (r"µg/m³|ug/m3|ug/m³", "micrograms per cubic meter"),
    (r"mg/m³|mg/m3|mg/m³", "milligrams per cubic meter"),
    (r"°\s*C\b", " degrees Celsius"),
    (r"\bkm/h\b", "kilometers per hour"),
    (r"\bhPa\b", "hectopascals"),
    (r"\bmm\b", "millimeters"),
    (r"\bkm\b", "kilometers"),
    (r"\bmin\b", "minutes"),
    (r"\+1d\b", "next day"),
]

_COMMON_TECH_HI: List[Tuple[str, str]] = [
    (r"\bPM\s*2\.5\b|PM₂\.₅", "पी एम दो दशमलव पांच"),
    (r"\bPM\s*10\b|PM₁₀", "पी एम दस"),
    (r"\bNO₂\b|\bNO2\b", "नाइट्रोजन डाइऑक्साइड"),
    (r"\bSO₂\b|\bSO2\b", "सल्फर डाइऑक्साइड"),
    (r"\bO₃\b|\bO3\b", "ओज़ोन"),
    (r"\bNH₃\b|\bNH3\b", "अमोनिया"),
    (r"\bCPCB\s+NAQI\b", "सी पी सी बी एयर क्वालिटी इंडेक्स"),
    (r"\bNAQI\b", "नेशनल एयर क्वालिटी इंडेक्स"),
    (r"\bCPCB\b", "सी पी सी बी"),
    (r"\bAQI\b", "एयर क्वालिटी इंडेक्स"),
    (r"\bCAMS\b", "सी ए एम एस"),
    (r"\bCOPD\b", "सी ओ पी डी"),
    (r"\bR²\b|\bR\^2\b|\bR2\b", "आर स्क्वायर्ड"),
    (r"\bRMSE\b", "रूट मीन स्क्वायर एरर"),
    (r"\bMAE\b", "मीन एब्सोल्यूट एरर"),
    (r"\bIST\b", "भारतीय समय"),
    (r"\bWHO\b", "विश्व स्वास्थ्य संगठन"),
    (r"\bCO\b", "कार्बन मोनोऑक्साइड"),
    (r"µg/m³|ug/m3|ug/m³", "माइक्रोग्राम प्रति घन मीटर"),
    (r"mg/m³|mg/m3|mg/m³", "मिलीग्राम प्रति घन मीटर"),
    (r"°\s*C\b", " डिग्री सेल्सियस"),
    (r"\bkm/h\b|किमी/घंटा", "किलोमीटर प्रति घंटा"),
    (r"\bhPa\b", "हेक्टोपास्कल"),
    (r"मिमी|\bmm\b", "मिलीमीटर"),
    (r"किमी|\bkm\b", "किलोमीटर"),
]

_COMMON_TECH_TE: List[Tuple[str, str]] = [
    (r"\bPM\s*2\.5\b|PM₂\.₅", "పీ ఎం రెండు పాయింట్ ఐదు"),
    (r"\bPM\s*10\b|PM₁₀", "పీ ఎం పది"),
    (r"\bNO₂\b|\bNO2\b", "నైట్రోజన్ డయాక్సైడ్"),
    (r"\bSO₂\b|\bSO2\b", "సల్ఫర్ డయాక్సైడ్"),
    (r"\bO₃\b|\bO3\b", "ఓజోన్"),
    (r"\bNH₃\b|\bNH3\b", "అమ్మోనియా"),
    (r"\bCPCB\s+NAQI\b", "సీ పీ సీ బీ గాలి నాణ్యత సూచిక"),
    (r"\bNAQI\b", "జాతీయ గాలి నాణ్యత సూచిక"),
    (r"\bCPCB\b", "సీ పీ సీ బీ"),
    (r"\bAQI\b", "గాలి నాణ్యత సూచిక"),
    (r"\bCAMS\b", "సీ ఏ ఎం ఎస్"),
    (r"\bCOPD\b", "సీ ఓ పీ డీ"),
    (r"\bR²\b|\bR\^2\b|\bR2\b", "ఆర్ స్క్వేర్డ్"),
    (r"\bRMSE\b", "రూట్ మీన్ స్క్వేర్ ఎర్రర్"),
    (r"\bMAE\b", "మీన్ అబ్సల్యూట్ ఎర్రర్"),
    (r"\bIST\b", "భారత కాలమానం"),
    (r"\bWHO\b", "ప్రపంచ ఆరోగ్య సంస్థ"),
    (r"\bCO\b", "కార్బన్ మోనాక్సైడ్"),
    (r"µg/m³|ug/m3|ug/m³", "మైక్రోగ్రామ్‌లు ప్రతి క్యూబిక్ మీటర్"),
    (r"mg/m³|mg/m3|mg/m³", "మిల్లీగ్రామ్‌లు ప్రతి క్యూబిక్ మీటర్"),
    (r"°\s*C\b", " డిగ్రీల సెల్సియస్"),
    (r"\bkm/h\b|కి\.మీ\./గం\.", "కిలోమీటర్లు ప్రతి గంటకు"),
    (r"\bhPa\b", "హెక్టోపాస్కల్స్"),
    (r"మి\.మీ\.|\bmm\b", "మిల్లీమీటర్లు"),
    (r"కి\.మీ\.|\bkm\b", "కిలోమీటర్లు"),
]

# Known internal source codes mapped to natural human descriptions (never read underscores aloud!)
INTERNAL_SOURCE_PHRASES: Dict[str, Dict[str, str]] = {
    "open_meteo_cams_and_forecast": {
        "en": "live atmospheric model estimates",
        "hi": "लाइव वायुमंडलीय मॉडल अनुमान",
        "te": "లైవ్ వాతావరణ మోడల్ అంచనాలు",
    },
    "realtime_cpcb_plus_cams_ctm": {
        "en": "live C P C B ground stations combined with atmospheric forecasts",
        "hi": "लाइव सी पी सी बी ग्राउंड स्टेशन और वायुमंडलीय पूर्वानुमान",
        "te": "లైవ్ సీ పీ సీ బీ గ్రౌండ్ స్టేషన్లు మరియు వాతావరణ అంచనాలు",
    },
    "realtime_cpcb_plus_cams": {
        "en": "live C P C B ground stations combined with atmospheric estimates",
        "hi": "लाइव सी पी सी बी ग्राउंड स्टेशन और वायुमंडलीय अनुमान",
        "te": "లైవ్ సీ పీ సీ బీ గ్రౌండ్ స్టేషన్లు మరియు వాతావరణ అంచనాలు",
    },
    "cpcb_historical_replay": {
        "en": "historical C P C B archive records",
        "hi": "पुराने सी पी सी बी रिकॉर्ड",
        "te": "పాత సీ పీ సీ బీ ఆర్కైవ్ రికార్డులు",
    },
    "unavailable": {
        "en": "unavailable sources",
        "hi": "अनुपलब्ध स्रोत",
        "te": "అందుబాటులో లేని వనరులు",
    },
}


def humanize_source_label(raw_source: str, lang: str = "en") -> str:
    key = str(raw_source or "").strip().lower()
    if key in INTERNAL_SOURCE_PHRASES:
        return INTERNAL_SOURCE_PHRASES[key].get(lang, INTERNAL_SOURCE_PHRASES[key]["en"])
    if "v3.9" in key or "rt-cpcb" in key:
        return INTERNAL_SOURCE_PHRASES["realtime_cpcb_plus_cams"].get(lang, INTERNAL_SOURCE_PHRASES["realtime_cpcb_plus_cams"]["en"])
    if "v3.8.1" in key:
        return {"en": "our validated next-day model", "hi": "हमारे सत्यापित अगले दिन के मॉडल", "te": "మా ధృవీకరించిన రేపటి మోడల్"}.get(lang, "our validated next-day model")
    if "replay" in key or "archive" in key or "xkdr" in key:
        return INTERNAL_SOURCE_PHRASES["cpcb_historical_replay"].get(lang, INTERNAL_SOURCE_PHRASES["cpcb_historical_replay"]["en"])
    return re.sub(r"[_\-]+", " ", str(raw_source or "AirSeva data")).strip()


def spoken_pollutant_name(symbol: Optional[str], lang: str = "en") -> str:
    s = str(symbol or "").strip().upper().replace("₂", "2").replace("₃", "3").replace("₅", "5").replace("₁", "1").replace("₀", "0")
    s_clean = s.replace(" ", "")
    if s_clean in POLLUTANT_SPOKEN:
        return POLLUTANT_SPOKEN[s_clean].get(lang, POLLUTANT_SPOKEN[s_clean]["en"])
    if not s or s in ("UNCONFIRMED", "UNKNOWN", "NONE", "--"):
        return {"en": "no single confirmed pollutant", "hi": "कोई एक पुष्ट प्रदूषक नहीं", "te": "ఏ ఒక్క నిర్ధారిత కాలుష్యకారకం లేదు"}.get(lang, "no single confirmed pollutant")
    return re.sub(r"[_\-]+", " ", s)


def spoken_location(name: str, lang: str = "en", voice_variant: str = "en_in") -> str:
    entry = INDIAN_LOCATION_SPOKEN.get(name)
    if not entry:
        return name
    if lang == "hi":
        return entry["hi"]
    if lang == "te":
        return entry["te"]
    return entry.get(voice_variant, entry["en_in"])


def normalize_for_speech(text: str, lang: str = "en", voice_variant: str = "en_in") -> str:
    """
    Convert display text (with scientific formulas, symbols, units, acronyms, decimals,
    and Indian place names) into natural, TTS-friendly spoken text.
    Never modifies stored/returned factual numbers in `facts`.
    """
    out = str(text or "")
    if not out.strip():
        return ""

    # Strip raw JSON/markdown clutter if accidentally present
    out = re.sub(r"[{}\[\]`*#]+", " ", out)
    # Replace internal snake_case tokens safely
    out = re.sub(r"\b([a-z]+(?:_[a-z0-9]+)+)\b", lambda m: humanize_source_label(m.group(0), lang), out)

    # Replace numeric ranges like "264.7 – 374.1" or "18-26" cleanly
    to_word = {"en": " to ", "hi": " से ", "te": " నుండి "}.get(lang, " to ")
    out = re.sub(r"(\d+(?:\.\d+)?)\s*[–—-]\s*(\d+(?:\.\d+)?)", rf"\1{to_word}\2", out)

    # Expand technical terms & formulas in target language
    rules = _COMMON_TECH_HI if lang == "hi" else (_COMMON_TECH_TE if lang == "te" else _COMMON_TECH_EN)
    for pat, repl in rules:
        out = re.sub(pat, repl, out)

    # Percentages ("23.5%" -> "23.5 percent" / Hindi / Telugu)
    pct_word = {"en": " percent", "hi": " प्रतिशत", "te": " శాతం"}.get(lang, " percent")
    out = re.sub(r"(\d+(?:\.\d+)?)\s*%", rf"\1{pct_word}", out)

    # Comparators & arrows
    out = out.replace("≥", {"en": "at least ", "hi": "कम से कम ", "te": "కనీసం "}.get(lang, "at least "))
    out = out.replace("≤", {"en": "at most ", "hi": "अधिकतम ", "te": "గరిష్టంగా "}.get(lang, "at most "))
    out = out.replace("→", {"en": ", ", "hi": ", ", "te": ", "}.get(lang, ", "))
    out = out.replace("Δ", {"en": "change of ", "hi": "बदलाव ", "te": "మార్పు "}.get(lang, "change of "))
    out = out.replace("•", ". ").replace("·", ". ").replace("|", ", ")

    # Apply Indian location pronunciations (for HI/TE script or non-IN English phonetic hint)
    if lang in ("hi", "te") or voice_variant == "en_intl":
        for loc_name in sorted(INDIAN_LOCATION_SPOKEN.keys(), key=len, reverse=True):
            target = spoken_location(loc_name, lang=lang, voice_variant=voice_variant)
            if target != loc_name:
                out = re.sub(rf"\b{re.escape(loc_name)}\b", target, out)

    # Normalize underscores, excess spaces, and awkward punctuation pauses
    out = out.replace("_", " ")
    out = re.sub(r"\s*=\s*", {"en": " is ", "hi": " है ", "te": " "}.get(lang, " is "), out)
    out = re.sub(r"\s+([,.;:?!।])", r"\1", out)
    out = re.sub(r"\.{2,}", ".", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    return out


# ---------------------------------------------------------------------------
# 3. Controlled STT Vocabulary Normalization & Ambiguity Detection
# ---------------------------------------------------------------------------
STT_PHRASE_MAP: List[Tuple[str, str]] = [
    # AQI variations / common Web Speech mishearings
    (r"\b(a\s*\.?\s*q\s*\.?\s*i\.?|hey\s+q\s*i|hey\s+qi|aq\s+eye|a\s+queue\s+eye|eh\s+q\s+i)\b", "AQI"),
    (r"\b(air\s+quality\s+in\s+text|air\s+quality\s+in\s+dex|eye\s+quality\s+index)\b", "air quality index"),
    # Pollutants
    (r"\b(p\s*\.?\s*m\s*\.?\s*two\s+point\s+five|pm\s+two\s+five|p\s+m\s+2\.5|p\s+m\s+25|pm\s+25)\b", "PM2.5"),
    (r"\b(p\s*\.?\s*m\s*\.?\s*ten|p\s+m\s+10)\b", "PM10"),
    (r"\b(n\s*\.?\s*o\s*\.?\s*two|en\s+oh\s+two|nitrogen\s+di\s*oxide)\b", "NO2"),
    (r"\b(s\s*\.?\s*o\s*\.?\s*two|es\s+oh\s+two|sulphur\s+di\s*oxide|sulfur\s+di\s*oxide)\b", "SO2"),
    (r"\b(o\s*\.?\s*three|oh\s+three|o\s+zone)\b", "O3"),
    (r"\b(carbon\s+mono\s*oxide|c\s+o\s+level)\b", "CO"),
    # Medical / Technical acronyms
    (r"\b(c\s*\.?\s*o\s*\.?\s*p\s*\.?\s*d\.?|see\s+oh\s+pee\s+dee)\b", "COPD"),
    (r"\b(asthama|astma|azma|asma)\b", "asthma"),
    (r"\b(diabeties|diabities|diabetis)\b", "diabetes"),
    (r"\b(hyper\s+tension|high\s+b\s*\.?\s*p\.?)\b", "hypertension"),
    (r"\b(r\s+squared|r\s+square)\b", "R²"),
    (r"\b(c\s*\.?\s*p\s*\.?\s*c\s*\.?\s*b\.?)\b", "CPCB"),
    (r"\b(r\s*\.?\s*m\s*\.?\s*s\s*\.?\s*e\.?)\b", "RMSE"),
    (r"\b(m\s*\.?\s*a\s*\.?\s*e\.?)\b", "MAE"),
    # Weather mishearings
    (r"\b(tempature|temperatue|temparature)\b", "temperature"),
    (r"\b(humidty|humdity|humiditee)\b", "humidity"),
    (r"\b(precipation|precipitaton)\b", "precipitation"),
    # Common Indian city & state STT spelling variants (unambiguous only!)
    (r"\b(andra\s+pradesh|andhrapradesh|andhra\s+pardesh)\b", "Andhra Pradesh"),
    (r"\b(amaravathi|amaravti|amara\s+vati)\b", "Amaravati"),
    (r"\b(vijaywada|vijayawad|vijyawada|bezawada|vijaya\s+wada)\b", "Vijayawada"),
    (r"\b(vishakapatnam|visakapatnam|vishakhapatnam|vishaka\s+patnam|vizag)\b", "Visakhapatnam"),
    (r"\b(hyderbad|hydrabad|haiderabad|hydera\s+bad)\b", "Hyderabad"),
    (r"\b(banglore|bengalor|bangaluru|benguluru|bangalore)\b", "Bengaluru"),
    (r"\b(trivendrum|trivandram|thiruvananthpuram|thiruvananthapooram|thiru\s+vananthapuram)\b", "Thiruvananthapuram"),
    (r"\b(dilli|dehli|new\s+dehli)\b", "Delhi"),
    (r"\b(bombay|mumbay)\b", "Mumbai"),
    (r"\b(calcutta|kolkatta)\b", "Kolkata"),
    (r"\b(gurgaon|guru\s+gram)\b", "Gurugram"),
    (r"\b(ahmeda\s+bad|ahmadabad|amdavad)\b", "Ahmedabad"),
    (r"\b(cochin|kochi\s+city)\b", "Kochi"),
]

# Spoken terms that sound very close to a supported hub but could refer to a different real place!
AMBIGUOUS_CITY_SOUNDS: Dict[str, List[str]] = {
    "amravati": ["Amaravati"],  # Maharashtra Amravati vs AP Amaravati — NEVER silently guess!
    "amaravti": ["Amaravati"],
    "vijay": ["Vijayawada"],
    "viz": ["Visakhapatnam"],
    "pat": ["Patna"],
    "del": ["Delhi"],
}

_STOP_WORDS = {
    "weather", "tomorrow", "current", "forecast", "quality", "pollution", "outdoor", "outside",
    "should", "please", "compare", "archive", "history", "historical", "morning", "evening",
    "walking", "running", "cycling", "asthma", "diabetes", "humidity", "temperature", "pressure",
    "visibility", "precaution", "advisory", "planner", "dashboard", "analytics", "condition",
    "today", "about", "delhi", "mumbai", "chennai", "kolkata", "patna", "jaipur", "lucknow",
    "bhopal", "kochi", "amravati", "amaravati", "hyderabad", "bengaluru", "vijayawada",
    "visakhapatnam", "thiruvananthapuram", "andhra", "pradesh", "dominant", "pollutant",
    "minutes", "hours", "exercise", "commute", "breathing", "cardiac", "pregnant", "children",
    "elderly", "healthy", "adult", "without", "bronchitis", "hypertension", "allergies",
}


def normalize_stt_transcript(raw_text: str) -> Dict[str, Any]:
    """
    Normalize Web Speech STT transcript using controlled environmental/location vocabulary.
    Returns:
      - raw_text: original transcript untouched
      - normalized_text: normalized query for NLU
      - replacements: list of (from, to) applied
      - ambiguous_cities: list of candidate supported cities requiring user confirmation
    """
    raw = str(raw_text or "").strip()[:400]
    norm = raw
    replacements: List[Dict[str, str]] = []
    ambiguous_cities: List[str] = []

    if not raw:
        return {"raw_text": raw, "normalized_text": "", "replacements": [], "ambiguous_cities": []}

    # Detect explicit ambiguous real-world lookalike ("Amravati" in MH vs "Amaravati" in AP)
    low_raw = raw.lower()
    for term, cands in AMBIGUOUS_CITY_SOUNDS.items():
        if re.search(rf"\b{re.escape(term)}\b", low_raw):
            for c in cands:
                if c in CITY_COORDS and c not in ambiguous_cities:
                    ambiguous_cities.append(c)

    for pat, repl in STT_PHRASE_MAP:
        new_norm, n = re.subn(pat, repl, norm, flags=re.IGNORECASE)
        if n > 0:
            replacements.append({"pattern": pat, "to": repl})
            norm = new_norm

    # Conservative fuzzy check on unknown >=7-char ASCII words against supported city names
    # NEVER auto-replaces silently — flags for confirmation!
    if not ambiguous_cities:
        city_lower_map = {c.lower(): c for c in CITY_COORDS.keys()}
        tokens = re.findall(r"\b[a-zA-Z]{7,}\b", norm)
        for tok in tokens:
            tl = tok.lower()
            if tl in city_lower_map or tl in _STOP_WORDS:
                continue
            hits = difflib.get_close_matches(tl, list(city_lower_map.keys()), n=2, cutoff=0.78)
            for h in hits:
                cand = city_lower_map[h]
                if cand not in ambiguous_cities:
                    ambiguous_cities.append(cand)

    return {
        "raw_text": raw,
        "normalized_text": re.sub(r"\s{2,}", " ", norm).strip(),
        "replacements": replacements,
        "ambiguous_cities": ambiguous_cities[:3],
    }
