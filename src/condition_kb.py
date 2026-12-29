"""
Extensible, Schema-Validated Medical Condition Knowledge Base & Normalizer (Phase 11+).

Loads curated conditions, synonyms, abbreviations, ambiguity rules, and urgent symptom
indicators from `data/health_kb/conditions_kb.json` so future scientifically reviewed
conditions can be added as JSON records without modifying application code.

Strict scientific & privacy invariants:
- Never diagnoses the user or fabricates pollutant-disease links.
- Ambiguous abbreviations, broad symptom words, and fuzzy spelling matches ALWAYS return
  `status = "needs_confirmation"` for explicit user verification.
- Unsupported or insufficient-evidence entries return `status = "unsupported_insufficient_evidence"`.
- Zero logging, persistence, or network transmission of entered condition text.
"""

from __future__ import annotations

import difflib
import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_KB_PATH = os.path.join(BASE_DIR, "data", "health_kb", "conditions_kb.json")

ALLOWED_POLLUTANTS = frozenset({"PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3", "Pb"})
ALLOWED_BODY_SYSTEMS = frozenset({"lungs", "heart", "nose_throat", "eyes", "child_lungs", "pregnancy"})
ALLOWED_EVIDENCE_STATUS = frozenset({"strong", "moderate", "limited"})

_FORBIDDEN_PROB_RE = re.compile(
    r"\b\d+(?:\.\d+)?%\s*(?:chance|risk|probability|likelihood)\s+of\s+(?:asthma|cancer|lung\s+damage|copd|stroke|heart\s+attack|disease)",
    re.I,
)

_KB_CACHE: Dict[str, Any] = {"path": None, "mtime": None, "data": None}


def _norm_text(s: str) -> str:
    txt = re.sub(r"[^a-z0-9\s]+", " ", (s or "").lower())
    return re.sub(r"\s+", " ", txt).strip()


def validate_condition_kb(kb: Dict[str, Any]) -> List[str]:
    """Return a list of schema/integrity errors (empty list == valid KB)."""
    errors: List[str] = []
    for req in ("schema_version", "kb_version", "review_date", "conditions", "ambiguous_terms", "urgent_symptom_terms", "special_options"):
        if req not in kb:
            errors.append(f"Missing top-level field: {req}")
    conds = kb.get("conditions")
    if not isinstance(conds, list) or not conds:
        errors.append("'conditions' must be a non-empty list")
        return errors

    seen_ids = set()
    for c in conds:
        cid = c.get("id")
        if not cid or not isinstance(cid, str):
            errors.append("Condition missing string 'id'")
            continue
        if cid in seen_ids:
            errors.append(f"Duplicate condition id: {cid}")
        seen_ids.add(cid)
        if c.get("sensitivity_level") not in (0, 1, 2):
            errors.append(f"{cid}: sensitivity_level must be 0, 1, or 2")
        if c.get("evidence_status") not in ALLOWED_EVIDENCE_STATUS:
            errors.append(f"{cid}: invalid evidence_status {c.get('evidence_status')}")
        for bs in c.get("body_systems", []):
            if bs not in ALLOWED_BODY_SYSTEMS:
                errors.append(f"{cid}: unknown body_system {bs}")
        for pol in (c.get("pollutant_evidence") or {}):
            if pol not in ALLOWED_POLLUTANTS:
                errors.append(f"{cid}: unknown pollutant {pol}")
        refs = c.get("references") or []
        if not refs:
            errors.append(f"{cid}: must include at least one citation")
        for r in refs:
            if not str(r.get("url", "")).startswith("https://"):
                errors.append(f"{cid}: reference url must use https://")
        if _FORBIDDEN_PROB_RE.search(json.dumps(c)):
            errors.append(f"{cid}: contains forbidden fabricated disease probability wording")

    for amb in kb.get("ambiguous_terms", []):
        for cand in amb.get("candidates", []):
            if cand not in seen_ids:
                errors.append(f"ambiguous term '{amb.get('term')}' references unknown candidate '{cand}'")
    return errors


def load_conditions_kb(path: Optional[str] = None) -> Dict[str, Any]:
    """Load and mtime-cache `conditions_kb.json` so reviewed extensions take effect automatically."""
    p = path or DEFAULT_KB_PATH
    st_mtime = os.path.getmtime(p)
    if _KB_CACHE["path"] == p and _KB_CACHE["mtime"] == st_mtime and _KB_CACHE["data"] is not None:
        return _KB_CACHE["data"]
    with open(p, "r", encoding="utf-8") as f:
        data = json.load(f)
    errs = validate_condition_kb(data)
    if errs:
        raise ValueError(f"Invalid condition knowledge base ({p}): {'; '.join(errs[:5])}")
    _KB_CACHE["path"] = p
    _KB_CACHE["mtime"] = st_mtime
    _KB_CACHE["data"] = data
    return data


def get_conditions_map(path: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    kb = load_conditions_kb(path)
    return {c["id"]: c for c in kb["conditions"]}


def get_conditions_catalog_summary(path: Optional[str] = None) -> List[Dict[str, Any]]:
    kb = load_conditions_kb(path)
    out = []
    for c in kb["conditions"]:
        out.append({
            "id": c["id"],
            "label": c["label"],
            "category": c["category"],
            "is_primary_profile": bool(c.get("is_primary_profile")),
            "sensitivity_level": c["sensitivity_level"],
            "evidence_status": c["evidence_status"],
            "supported_pollutants": list((c.get("pollutant_evidence") or {}).keys()),
            "synonyms_preview": (c.get("abbreviations") or [])[:3] + (c.get("synonyms") or [])[:3],
            "note": c.get("note", ""),
        })
    return out


_GENERIC_SUFFIX_WORDS = frozenset({
    "disease", "disorder", "syndrome", "condition", "problem", "issue",
    "history", "chronic", "acute", "of", "the", "and", "or",
})


def _core_tokens(norm_s: str) -> str:
    toks = [w for w in norm_s.split() if w not in _GENERIC_SUFFIX_WORDS]
    return " ".join(toks)


def _fuzzy_score(nq: str, ft: str) -> float:
    """
    Prevent false fuzzy matches on shared generic suffixes like 'celiac disease'
    vs 'cardiac disease' by scoring core distinctive words separately.
    """
    cq = _core_tokens(nq)
    cf = _core_tokens(ft)
    if not cq or not cf or len(cq) < 4 or len(cf) < 4:
        return 0.0
    # Require same word count compatibility when comparing multi-word core phrases
    full_r = difflib.SequenceMatcher(None, nq, ft).ratio()
    core_r = difflib.SequenceMatcher(None, cq, cf).ratio()
    if " " in nq or " " in ft:
        # For multi-word phrases, core distinctive tokens MUST match strongly
        return core_r if (core_r >= 0.80 and full_r >= 0.72) else 0.0
    return core_r if core_r >= 0.78 else 0.0


def _build_index(kb: Dict[str, Any]) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, Any]], List[Tuple[str, str]]]:
    exact_map: Dict[str, List[str]] = {}
    amb_map: Dict[str, Dict[str, Any]] = {}
    fuzzy_terms: List[Tuple[str, str]] = []

    for amb in kb.get("ambiguous_terms", []):
        amb_map[_norm_text(amb["term"])] = amb

    for c in kb["conditions"]:
        cid = c["id"]
        terms = [c["label"], cid.replace("_", " ")] + list(c.get("synonyms") or []) + list(c.get("abbreviations") or [])
        for t in terms:
            nt = _norm_text(t)
            if not nt:
                continue
            exact_map.setdefault(nt, [])
            if cid not in exact_map[nt]:
                exact_map[nt].append(cid)
            if len(nt) >= 4:
                fuzzy_terms.append((nt, cid))
    return exact_map, amb_map, fuzzy_terms


def _has_urgent_symptom(norm_q: str, kb: Dict[str, Any]) -> bool:
    for term in kb.get("urgent_symptom_terms", []):
        nt = _norm_text(term)
        if nt and nt in norm_q:
            return True
    return False


def search_conditions(query: str, limit: int = 10, path: Optional[str] = None) -> Dict[str, Any]:
    """Searchable typeahead over conditions, synonyms, abbreviations, and typo variations."""
    kb = load_conditions_kb(path)
    cmap = {c["id"]: c for c in kb["conditions"]}
    exact_map, amb_map, fuzzy_terms = _build_index(kb)
    nq = _norm_text(query)
    lim = max(1, min(25, int(limit or 10)))

    if not nq:
        # Return curated extended conditions first so users discover "Other" options cleanly
        items = [
            {
                "id": c["id"],
                "label": c["label"],
                "category": c["category"],
                "evidence_status": c["evidence_status"],
                "match_type": "catalog",
                "requires_confirmation": False,
                "supported_pollutants": list((c.get("pollutant_evidence") or {}).keys()),
                "abbreviations": c.get("abbreviations") or [],
            }
            for c in sorted(kb["conditions"], key=lambda x: (x.get("is_primary_profile", False), x["label"]))[:lim]
        ]
        return {"query": query, "urgent_symptom_detected": False, "ambiguous": None, "results": items}

    urgent = _has_urgent_symptom(nq, kb)
    if nq in amb_map:
        amb = amb_map[nq]
        items = [
            {
                "id": cid,
                "label": cmap[cid]["label"],
                "category": cmap[cid]["category"],
                "evidence_status": cmap[cid]["evidence_status"],
                "match_type": "ambiguous_candidate",
                "requires_confirmation": True,
                "supported_pollutants": list((cmap[cid].get("pollutant_evidence") or {}).keys()),
                "abbreviations": cmap[cid].get("abbreviations") or [],
            }
            for cid in amb.get("candidates", [])
            if cid in cmap
        ]
        return {
            "query": query,
            "urgent_symptom_detected": urgent,
            "ambiguous": {"term": amb["term"], "reason": amb["reason"]},
            "results": items[:lim],
        }

    scored: Dict[str, Tuple[float, str]] = {}
    if nq in exact_map:
        for cid in exact_map[nq]:
            scored[cid] = (1.0, "exact")

    for term, cid in exact_map.items():
        if len(nq) >= 2 and (term.startswith(nq) or (len(nq) >= 3 and nq in term)):
            for target in cid:
                prev = scored.get(target, (0.0, ""))
                sc = 0.92 if term.startswith(nq) else 0.84
                if sc > prev[0]:
                    scored[target] = (sc, "substring")

    if len(nq) >= 4:
        seen_t = set()
        for ft, cid in fuzzy_terms:
            if (ft, cid) in seen_t:
                continue
            seen_t.add((ft, cid))
            ratio = _fuzzy_score(nq, ft)
            if ratio >= 0.78:
                prev = scored.get(cid, (0.0, ""))
                if ratio > prev[0]:
                    scored[cid] = (round(ratio, 3), "fuzzy_spelling")

    ranked = sorted(scored.items(), key=lambda kv: (-kv[1][0], cmap[kv[0]]["label"]))[:lim]
    items = [
        {
            "id": cid,
            "label": cmap[cid]["label"],
            "category": cmap[cid]["category"],
            "evidence_status": cmap[cid]["evidence_status"],
            "match_type": mtype,
            "similarity": round(score, 2),
            "requires_confirmation": mtype == "fuzzy_spelling",
            "supported_pollutants": list((cmap[cid].get("pollutant_evidence") or {}).keys()),
            "abbreviations": cmap[cid].get("abbreviations") or [],
        }
        for cid, (score, mtype) in ranked
    ]
    return {"query": query, "urgent_symptom_detected": urgent, "ambiguous": None, "results": items}


def normalize_and_resolve_conditions(
    raw_entries: Optional[Sequence[str]] = None,
    confirmed_condition_ids: Optional[Sequence[str]] = None,
    rejected_terms: Optional[Sequence[str]] = None,
    path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resolve arbitrary free-text entries + explicitly selected condition IDs into:
    - confirmed: exact KB matches or explicitly user-confirmed candidates
    - needs_confirmation: ambiguous abbreviations/terms or fuzzy spelling matches
    - unsupported_or_insufficient: unknown/unsupported/user-rejected entries
    - urgent_symptom_detected: True if text mentions emergency red-flag symptoms
    """
    kb = load_conditions_kb(path)
    cmap = {c["id"]: c for c in kb["conditions"]}
    exact_map, amb_map, fuzzy_terms = _build_index(kb)

    confirmed_ids: List[str] = []
    confirmed_meta: List[Dict[str, Any]] = []
    needs_confirmation: List[Dict[str, Any]] = []
    unsupported: List[Dict[str, Any]] = []
    urgent_detected = False
    rejected_norm = {_norm_text(r) for r in (rejected_terms or []) if _norm_text(r)}

    def _add_confirmed(cid: str, raw_label: str, match_type: str) -> None:
        if cid not in cmap or cid in confirmed_ids:
            return
        confirmed_ids.append(cid)
        c = cmap[cid]
        confirmed_meta.append({
            "id": cid,
            "label": c["label"],
            "matched_from": raw_label,
            "match_type": match_type,
            "category": c["category"],
            "sensitivity_level": c["sensitivity_level"],
            "evidence_status": c["evidence_status"],
            "reviewer_status": c.get("reviewer_status", "draft_pending_expert_review"),
            "note": c.get("note", ""),
        })

    # 1. Explicit pre-confirmed IDs (checkboxes or user-clicked confirmation chips)
    for cid in (confirmed_condition_ids or []):
        cid_s = str(cid).strip()
        if cid_s in cmap:
            _add_confirmed(cid_s, cid_s, "selected_or_confirmed")

    # 2. Free-text "Other Health Condition" entries (deduplicated, capped at 10)
    seen_raw = set()
    for raw in (raw_entries or [])[:10]:
        cleaned = str(raw or "").strip()[:80]
        if not cleaned:
            continue
        nq = _norm_text(cleaned)
        if not nq or nq in seen_raw:
            continue
        seen_raw.add(nq)

        if _has_urgent_symptom(nq, kb):
            urgent_detected = True

        # Direct ID match (e.g., user picked from combobox)
        if cleaned in cmap:
            _add_confirmed(cleaned, cleaned, "exact_id")
            continue

        # User explicitly rejected suggestions for this term
        if nq in rejected_norm:
            unsupported.append({
                "raw_input": cleaned,
                "status": "unsupported_insufficient_evidence",
                "reason": "Kept as unverified/unsupported per your choice; applying general environmental health guidance only.",
            })
            continue

        # Ambiguous term / abbreviation -> ALWAYS ask user confirmation
        if nq in amb_map:
            amb = amb_map[nq]
            cands = [
                {"id": cid, "label": cmap[cid]["label"], "evidence_status": cmap[cid]["evidence_status"]}
                for cid in amb.get("candidates", [])
                if cid in cmap
            ]
            # If user already confirmed one of the candidates explicitly via raw token, don't nag
            if not any(c["id"] in confirmed_ids for c in cands):
                needs_confirmation.append({
                    "raw_input": cleaned,
                    "status": "needs_confirmation",
                    "reason": amb["reason"],
                    "candidates": cands,
                })
            continue

        # Exact normalized synonym / abbreviation / label
        if nq in exact_map:
            matches = exact_map[nq]
            if len(matches) == 1:
                _add_confirmed(matches[0], cleaned, "exact_synonym_or_abbreviation")
            else:
                needs_confirmation.append({
                    "raw_input": cleaned,
                    "status": "needs_confirmation",
                    "reason": f"'{cleaned}' matches multiple knowledge-base entries — please confirm which applies.",
                    "candidates": [
                        {"id": cid, "label": cmap[cid]["label"], "evidence_status": cmap[cid]["evidence_status"]}
                        for cid in matches
                    ],
                })
            continue

        # Fuzzy spelling variation -> ALWAYS ask user confirmation (never silently map!)
        best_by_id: Dict[str, float] = {}
        if len(nq) >= 4:
            for ft, cid in fuzzy_terms:
                ratio = _fuzzy_score(nq, ft)
                if ratio >= 0.78:
                    if ratio > best_by_id.get(cid, 0.0):
                        best_by_id[cid] = ratio
        if best_by_id:
            top = sorted(best_by_id.items(), key=lambda kv: -kv[1])[:3]
            if not any(cid in confirmed_ids for cid, _ in top):
                needs_confirmation.append({
                    "raw_input": cleaned,
                    "status": "needs_confirmation",
                    "reason": f"Possible spelling or terminology match for '{cleaned}'. Please confirm before AirSeva applies condition-specific guidance.",
                    "candidates": [
                        {"id": cid, "label": cmap[cid]["label"], "evidence_status": cmap[cid]["evidence_status"], "similarity": round(sc, 2)}
                        for cid, sc in top
                    ],
                })
            continue

        # Otherwise: honestly unsupported / insufficient KB evidence
        unsupported.append({
            "raw_input": cleaned,
            "status": "unsupported_insufficient_evidence",
            "reason": (
                f"'{cleaned}' is not currently in AirSeva's scientifically reviewed air-pollution condition knowledge base "
                "(or evidence is insufficient). General environmental health guidance applies; AirSeva will NOT fabricate "
                "pollutant associations for this condition."
            ),
        })

    return {
        "confirmed_ids": confirmed_ids,
        "confirmed": confirmed_meta,
        "needs_confirmation": needs_confirmation,
        "unsupported_or_insufficient": unsupported,
        "urgent_symptom_detected": urgent_detected,
    }
