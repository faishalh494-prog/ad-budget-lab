"""Demand classification and priority triage scheduler."""
from __future__ import annotations

import re
from typing import Any

_ASK_VERB_RE = re.compile(
    r"\b(?:propose|draft|sketch|specify|recommend|design|write|outline|suggest|"
    r"(?<!\bthe\s)(?<!\ba\s)(?<!\bbudget\s)(?<!\brollout\s)plan|"
    r"give|build|describe|price|try)\b",
    re.IGNORECASE,
)
_ASK_NOUN_RE = re.compile(
    r"(?:\btest\w*|\bexperiment\w*|\ba/b\b|\bfollow-up\b|\bopening\w*|\bedit\w*|\bcuts?\b|\bbrief\w*|\bheadline\w*|\bcaption\w*|\bcomparison\w*|\bcreative\w*)",
    re.IGNORECASE,
)
_DIRECT_PHRASE_RE = re.compile(
    r"\b(?:what\s+to\s+test|next\s+test|new\s+creative|opening[- ]shot\s+test|copy\s+experiment|creative\s+brief)\b",
    re.IGNORECASE,
)

_CREATIVE_EDIT_RE = re.compile(
    r"\b(?:edit|cut|opening|headline|caption|copy|rewrit\w*|framing|shot|visual|clip|video|creative)\b",
    re.IGNORECASE,
)
_NEW_BRIEF_RE = re.compile(r"\b(?:new\s+creative|creative\s+brief|new\s+ad|concept|make\s+a\s+.*version)\b", re.IGNORECASE)
_TEST_PROP_RE = re.compile(r"\b(?:test\w*|experiment\w*|follow-up|a/b|two-arm|arm)\b", re.IGNORECASE)
_COMP_ANALYSIS_RE = re.compile(r"\b(?:compar\w*|contrasting|finished\s+test|ab[- ]test|difference|recover\s+the\s+observed)\b", re.IGNORECASE)


def detect_explicit_asks(question: str | None) -> dict[str, Any]:
    """Detect explicit creative edit, brief, test proposal, or comparison asks within 140-char proximity."""
    q = (question or "").strip()
    if not q:
        return {
            "explicit_ask": False,
            "strength": 0,
            "asks": {
                "creative_edit": False,
                "new_creative_brief": False,
                "test_proposal": False,
                "comparison_analysis": False,
            },
        }

    matched = bool(_DIRECT_PHRASE_RE.search(q))
    verb_spans = [m.span() for m in _ASK_VERB_RE.finditer(q)]
    noun_spans = [m.span() for m in _ASK_NOUN_RE.finditer(q)]

    proximity_hits = 0
    for vs, ve in verb_spans:
        for ns, ne in noun_spans:
            dist = min(abs(ns - ve), abs(vs - ne))
            if dist <= 140:
                matched = True
                proximity_hits += 1

    creative_edit = bool(matched and _CREATIVE_EDIT_RE.search(q))
    new_brief = bool(matched and _NEW_BRIEF_RE.search(q))
    test_proposal = bool(matched and _TEST_PROP_RE.search(q))
    comparison_analysis = bool(_COMP_ANALYSIS_RE.search(q) and (matched or "compar" in q.lower()))

    if matched and not (creative_edit or new_brief or test_proposal):
        test_proposal = True

    strength = proximity_hits + (2 if _DIRECT_PHRASE_RE.search(q) else 0)
    return {
        "explicit_ask": matched,
        "strength": strength,
        "asks": {
            "creative_edit": creative_edit,
            "new_creative_brief": new_brief,
            "test_proposal": test_proposal,
            "comparison_analysis": comparison_analysis,
        },
    }


def classify_case_tier(question: str | None, routing_flags: list[str]) -> dict[str, Any]:
    """Assign T1..T4 tier and explicit-ask metadata independently of legacy question_ask_present."""
    ask_info = detect_explicit_asks(question)
    fset = set(routing_flags)
    t2_flags = {
        "outcome_caveat_text",
        "value_terms_in_question_text",
        "no_supported_candidate",
        "primary_not_confirmed",
        "secondary_not_confirmed",
    }

    if ask_info["explicit_ask"]:
        tier = "T1"
    elif fset & t2_flags:
        tier = "T2"
    elif "completed_ab_present" in fset:
        tier = "T3"
    else:
        tier = "T4"

    return {
        "tier": tier,
        "explicit_ask": ask_info["explicit_ask"],
        "ask_strength": ask_info["strength"],
        "explicit_asks": ask_info["asks"],
    }


def triage_sort_key(case_id: str, triage_info: dict[str, Any]) -> tuple[int, int, str]:
    """Sort scheduler queue strictly by (tier rank T1..T4, stronger explicit ask first, case_id)."""
    rank_map = {"T1": 1, "T2": 2, "T3": 3, "T4": 4}
    return (rank_map.get(triage_info.get("tier", "T4"), 4), -int(triage_info.get("ask_strength", 0)), case_id)
