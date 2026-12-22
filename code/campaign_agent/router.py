"""Deterministic case router (zero LLM calls).

Flags which cases carry ambiguity, caveats, question-only economic terms, completed A/B
comparisons, or creative/test asks so later LLM phases run only where warranted.
"""
from __future__ import annotations

import re
from typing import Any

from .config import CONFIRMED

_ASK_RE = re.compile(
    r"\b(test|a/b|deadline|before|by\s+\w+\s+\d+|cost\s+of\s+testing|setup\s+fee|tolerance|reserve|order|creative|video|image|cut|open|hook)\b",
    re.IGNORECASE,
)


def compute_routing_flags(store, ctx: dict[str, Any]) -> list[str]:
    """Return sorted deterministic routing flags for a case."""
    req = ctx["req"]
    metrics = ctx["metrics"]
    flags: list[str] = []

    if any(m.primary_status != CONFIRMED for m in metrics):
        flags.append("primary_not_confirmed")
    if any(m.secondary_status != CONFIRMED for m in metrics):
        flags.append("secondary_not_confirmed")
    if any(m.caveats for m in metrics):
        flags.append("outcome_caveat_text")
    if any(lim.get("reason") for lim in ctx["limits"]):
        flags.append("limit_reason_present")
    if req["objective"] == "net_value" and req.get("outcome_value_usd") is None:
        flags.append("value_terms_in_question_text")

    client_metrics = ctx["client_metrics"]
    n_pass = sum(1 for m in client_metrics if m.primary_status == CONFIRMED and m.meets_limit is True)
    if n_pass == 0:
        flags.append("no_supported_candidate")

    if ctx["ab_rows"]:
        flags.append("completed_ab_present")
    if ctx["video_rows"] or any(a.get("media_files") for a in ctx["ads_by_id"].values()):
        flags.append("media_referenced")
    if _ASK_RE.search(req.get("question") or ""):
        flags.append("question_ask_present")

    return sorted(flags)
