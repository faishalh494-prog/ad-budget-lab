"""LLM Strategist + Python Constraint Snapper with parity & rationale reconciliation."""
from __future__ import annotations

import json
import re
from typing import Any

from .allocator import baseline_allocation, effective_ad_cap, latest_in_force_ad_limits
from .batching import run_batched_stage
from .comparisons import build_deterministic_analyzed_comparisons, build_proposed_test_entry
from .config import CONFIRMED, OUTPUT_COLUMNS
from .datastore import DataStore
from .llm_client import LLMClient, stage_llm_budget
from .metrics import AdScopeMetrics, clean_num
from .prompts import (
    STRATEGIST_SYSTEM_PROMPT,
    get_strategist_batch_messages,
    normalize_structure,
    normalize_text,
)
from .validator import validate_row_independently
from .writer import _build_rationale, compact_json

_AD_ID_RE = re.compile(r"\b(ad_\d+)\b")
_DOLLAR_RE = re.compile(r"(?:\$\s*([0-9]+(?:\.[0-9]+)?)|([0-9]+(?:\.[0-9]+)?)\s*USD)\b", re.IGNORECASE)


def build_strategist_batch_schema(*, include_analysis: bool = False) -> dict[str, Any]:
    """Strict batch schema (analyzed comparisons & evidence_refs omitted; built in Python)."""
    case_props: dict[str, Any] = {
        "case_id": {"type": "string"},
        "allocations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ad_variant_id": {"type": "string"},
                    "scope_id": {"type": "string"},
                    "allocation_usd": {"type": "number"},
                },
                "required": ["ad_variant_id", "scope_id", "allocation_usd"],
                "additionalProperties": False,
            },
        },
        "creative_recommendations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ad_variant_id": {"type": ["string", "null"]},
                    "element": {"type": "string"},
                    "proposed_change": {"type": "string"},
                    "reference": {"type": "string"},
                    "source_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["ad_variant_id", "element", "proposed_change", "reference", "source_ids"],
                "additionalProperties": False,
            },
        },
        "proposed_test": {
            "type": ["object", "null"],
            "properties": {
                "arms": {"type": "array", "items": {"type": "string"}},
                "varied": {"type": "array", "items": {"type": "string"}},
                "held_fixed": {"type": "array", "items": {"type": "string"}},
                "decision_rule": {"type": "string"},
            },
            "required": ["arms", "varied", "held_fixed", "decision_rule"],
            "additionalProperties": False,
        },
        "rationale": {"type": "string"},
        "asks_detected": {
            "type": "object",
            "properties": {
                "creative_edit": {"type": "boolean"},
                "new_creative_brief": {"type": "boolean"},
                "test_proposal": {"type": "boolean"},
                "comparison_analysis": {"type": "boolean"},
            },
            "required": ["creative_edit", "new_creative_brief", "test_proposal", "comparison_analysis"],
            "additionalProperties": False,
        },
    }
    required = [
        "case_id",
        "allocations",
        "creative_recommendations",
        "proposed_test",
        "rationale",
        "asks_detected",
    ]
    if include_analysis:
        case_props["analysis"] = {"type": "string"}
        required.insert(1, "analysis")
    return {
        "type": "object",
        "properties": {
            "cases": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": case_props,
                    "required": required,
                    "additionalProperties": False,
                },
            }
        },
        "required": ["cases"],
        "additionalProperties": False,
    }


# Legacy single-case schema preserved for unit test backward compatibility
_STRATEGIST_SCHEMA = {
    "type": "object",
    "properties": {
        "allocations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ad_variant_id": {"type": "string"},
                    "scope_id": {"type": "string"},
                    "allocation_usd": {"type": "number"},
                },
                "required": ["ad_variant_id", "scope_id", "allocation_usd"],
                "additionalProperties": False,
            },
        },
        "creative_recommendations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ad_variant_id": {"type": ["string", "null"]},
                    "element": {"type": "string"},
                    "proposed_change": {"type": "string"},
                    "reference": {"type": "string"},
                },
                "required": ["ad_variant_id", "element", "proposed_change", "reference"],
                "additionalProperties": False,
            },
        },
        "comparisons": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["analyzed", "proposed"]},
                    "comparison_id": {"type": ["string", "null"]},
                    "arms": {"type": "array", "items": {"type": "string"}},
                    "varied": {"type": "array", "items": {"type": "string"}},
                    "held_fixed": {"type": "array", "items": {"type": "string"}},
                    "finding": {"type": ["string", "null"]},
                    "decision_rule": {"type": ["string", "null"]},
                },
                "required": ["status", "comparison_id", "arms", "varied", "held_fixed", "finding", "decision_rule"],
                "additionalProperties": False,
            },
        },
        "evidence_refs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source_id": {"type": "string"},
                    "detail": {"type": "string"},
                },
                "required": ["source_id", "detail"],
                "additionalProperties": False,
            },
        },
        "rationale": {"type": "string"},
    },
    "required": ["allocations", "creative_recommendations", "comparisons", "evidence_refs", "rationale"],
    "additionalProperties": False,
}


def _rank_video_segments(video_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate and order relevant segments (CTA peak, opening, latest, then remaining)."""
    deduped: list[dict[str, Any]] = []
    seen_spans: set[tuple[str, int, int]] = set()
    for v in video_rows:
        span = (str(v.get("delivery_id")), int(v.get("segment_start_ms") or 0), int(v.get("segment_end_ms") or 0))
        if span not in seen_spans:
            seen_spans.add(span)
            deduped.append(v)
    if not deduped:
        return []
    peak = max(deduped, key=lambda v: (v.get("cta_clicks") or 0, -(int(v.get("segment_start_ms") or 0))))
    opening = min(deduped, key=lambda v: int(v.get("segment_start_ms") or 0))
    latest = max(deduped, key=lambda v: int(v.get("segment_end_ms") or 0))
    ordered: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    for seg in [peak, opening, latest] + sorted(deduped, key=lambda v: (-(v.get("cta_clicks") or 0), int(v.get("segment_start_ms") or 0))):
        if id(seg) not in seen_ids:
            seen_ids.add(id(seg))
            ordered.append(seg)
    return ordered


def build_evidence_ledger(
    req: dict[str, Any],
    brief: str | None,
    scopes: list[dict[str, Any]],
    limits: list[dict[str, Any]],
    client_metrics: list[AdScopeMetrics],
    ads_by_id: dict[str, dict[str, Any]],
    ab_summaries: list[dict[str, Any]],
    video_rows: list[dict[str, Any]],
    creative_notes: list[dict[str, Any]],
    case_spec: dict[str, Any],
    triage_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble compact complete evidence ledger (never includes baseline allocations)."""
    ranked_videos = _rank_video_segments(video_rows)
    ledger = {
        "case_id": req["case_id"],
        "as_of": req["as_of"],
        "decision_deadline": req.get("decision_deadline"),
        "budget_usd": req["budget_usd"],
        "objective": req["objective"],
        "secondary_rule": f"{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%",
        "question": normalize_text(req["question"]),
        "brief_excerpt": normalize_text(brief)[:2000],
        "case_spec": case_spec,
        "eligible_scopes": [
            {
                "scope_id": s["scope_id"],
                "region": s.get("region"),
                "country": s.get("country"),
                "platform": s.get("platform"),
                "channel": s.get("channel"),
                "language": s.get("language"),
                "max_spend_usd": s.get("max_spend_usd"),
            }
            for s in scopes
        ],
        "in_force_limits": [
            {
                "limit_id": l["limit_id"],
                "scope_id": l["scope_id"],
                "ad_id": l["ad_id"],
                "max_spend_usd": l["max_spend_usd"],
                "remaining_capacity": l.get("remaining_capacity"),
                "reason": normalize_text(l.get("reason")),
            }
            for l in limits
        ],
        "client_ad_scope_metrics": [
            {
                "ad_id": m.ad_id,
                "scope_id": m.scope_id,
                "spend_usd": m.spend_usd,
                "outcomes": m.outcomes,
                "primary": {"name": m.primary_name, "value": m.primary_value, "status": m.primary_status},
                "secondary": {
                    "name": m.secondary_name,
                    "value": m.secondary_value,
                    "status": m.secondary_status,
                    "meets_limit": m.meets_limit,
                },
                "report_ids": m.outcome_report_ids + m.secondary_report_ids,
                "delivery_ids": m.delivery_ids,
                "caveats": [normalize_text(c) for c in m.caveats],
            }
            for m in client_metrics
        ],
        "ads": [
            {
                "ad_id": a["ad_id"],
                "ad_source": a["ad_source"],
                "cta": a.get("cta"),
                "ad_copy": normalize_text(a.get("ad_copy")),
                "media_files": a.get("media_files", []),
            }
            for a in sorted(ads_by_id.values(), key=lambda x: x["ad_id"])
        ],
        "ab_comparisons": ab_summaries,
        "video_segments": [
            {
                "segment_report_id": v["segment_report_id"],
                "delivery_id": v["delivery_id"],
                "start_ms": v["segment_start_ms"],
                "end_ms": v["segment_end_ms"],
                "cta_clicks": v["cta_clicks"],
            }
            for v in ranked_videos
        ],
        "creative_inspections": creative_notes,
    }
    if triage_info is not None:
        ledger["triage"] = {
            "tier": triage_info.get("tier"),
            "explicit_asks": triage_info.get("explicit_asks"),
        }
    return ledger


def _reconcile_llm_rationale(
    llm_rationale: str,
    *,
    snapped_alloc: list[dict[str, Any]],
    unalloc: float | int,
    considered_ad_ids: set[str],
    budget_usd: float,
    known_historical_amounts: set[float],
) -> tuple[bool, str]:
    """Verify every ad_id and dollar allocation in LLM rationale reconciles with final snapped allocation."""
    rat = normalize_text(llm_rationale)
    if not rat:
        return False, "empty_rationale"

    funded_by_ad: dict[str, float] = {}
    for a in snapped_alloc:
        aid = a["ad_variant_id"]
        funded_by_ad[aid] = round(funded_by_ad.get(aid, 0.0) + float(a["allocation_usd"]), 2)
    per_placement_amts = {round(float(a["allocation_usd"]), 2) for a in snapped_alloc}
    allowed_amts = set(per_placement_amts) | set(funded_by_ad.values()) | {round(float(budget_usd), 2), round(float(unalloc), 2)} | known_historical_amounts

    mentioned_ads = set(_AD_ID_RE.findall(rat))
    unknown_ads = mentioned_ads - considered_ad_ids
    if unknown_ads:
        return False, f"unknown_ads:{sorted(unknown_ads)}"

    # Detect explicit funding claims naming an ad that is NOT funded
    for aid in mentioned_ads - set(funded_by_ad.keys()):
        if re.search(rf"\b(?:fund(?:ed|ing)?|allocat(?:e|ed|ing)|book(?:ed|ing)?)\b[^.]{{0,60}}\b{re.escape(aid)}\b", rat, re.IGNORECASE):
            if not re.search(rf"\b(?:exclude|not|reject|unconfirmed|pending|zero|omit|fail|skip)\b[^.]{{0,60}}\b{re.escape(aid)}\b", rat, re.IGNORECASE):
                return False, f"claims_dropped_ad_funded:{aid}"

    # Check sentence-level (ad_id, $amount) pairs for funding statements
    for sent in re.split(r"(?<=[.!?])\s+", rat):
        s_ads = _AD_ID_RE.findall(sent)
        if not s_ads:
            continue
        is_alloc_sent = bool(re.search(r"\b(?:fund(?:ed|ing)?|allocat(?:e|ed|ing)|book(?:ed|ing)?|assign(?:ed|ing)?)\b", sent, re.IGNORECASE))
        if not is_alloc_sent:
            continue
        for m in _DOLLAR_RE.finditer(sent):
            val = round(float(m.group(1) or m.group(2)), 2)
            if val not in allowed_amts:
                return False, f"mismatched_allocation_dollar:{val}"

    return True, "reconciled"


def evaluate_allocation_parity(
    *,
    objective: str,
    llm_alloc: list[dict[str, Any]],
    det_alloc: list[dict[str, Any]],
    by_key: dict[tuple[str, str], AdScopeMetrics],
    indivisible: bool,
) -> dict[str, Any]:
    """Compare LLM allocation vs deterministic reference under identical objective & constraints.

    Applies Additional Owner Instruction #3: never reject a valid LLM strategy merely because it
    differs; reject only on proven mathematical dominance under configured objective semantics.
    """
    llm_norm = {(a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2) for a in llm_alloc}
    det_norm = {(a["ad_variant_id"], a["scope"]["scope_id"]): round(float(a["allocation_usd"]), 2) for a in det_alloc}
    if llm_norm == det_norm:
        return {"dominated": False, "status": "equivalent"}
    if indivisible:
        return {"dominated": False, "status": "indivisible_deterministic"}

    def _stats(alloc_list: list[dict[str, Any]]) -> tuple[float, float, float]:
        tot_spend = 0.0
        tot_outcomes = 0.0
        tot_net = 0.0
        for a in alloc_list:
            amt = float(a["allocation_usd"])
            m = by_key[(a["ad_variant_id"], a["scope"]["scope_id"])]
            tot_spend += amt
            if m.spend_usd > 0 and m.outcomes:
                tot_outcomes += amt * (float(m.outcomes) / float(m.spend_usd))
            elif objective == "cost_per_outcome" and m.primary_value and m.primary_value > 0:
                tot_outcomes += amt / float(m.primary_value)
            if objective == "net_value" and m.primary_value is not None and m.spend_usd > 0:
                tot_net += amt * (float(m.primary_value) / float(m.spend_usd))
        return round(tot_spend, 4), round(tot_outcomes, 6), round(tot_net, 6)

    l_spend, l_out, l_net = _stats(llm_alloc)
    d_spend, d_out, d_net = _stats(det_alloc)

    if d_spend > 0 and l_spend + 1e-6 < d_spend and l_out + 1e-6 < d_out:
        return {
            "dominated": True,
            "status": f"deterministic_dominated(underfunded:{l_spend}<{d_spend},outcomes:{l_out:.2f}<{d_out:.2f})",
        }
    if objective == "net_value" and d_net > l_net + 1e-4:
        return {
            "dominated": True,
            "status": f"deterministic_dominated(net_value:{l_net:.2f}<{d_net:.2f})",
        }
    if objective == "cost_per_outcome" and l_out > 0 and d_out > 0:
        l_cpo = l_spend / l_out
        d_cpo = d_spend / d_out
        if l_cpo > d_cpo + 1e-4 and l_out + 1e-6 <= d_out:
            return {
                "dominated": True,
                "status": f"deterministic_dominated(weighted_cpo:{l_cpo:.4f}>{d_cpo:.4f})",
            }
    return {"dominated": False, "status": "accepted_llm"}


def snap_and_build_row(
    *,
    store: DataStore,
    req: dict[str, Any],
    scopes: list[dict[str, Any]],
    limits: list[dict[str, Any]],
    metrics: list[AdScopeMetrics],
    client_metrics: list[AdScopeMetrics],
    ads_by_id: dict[str, dict[str, Any]],
    ab_summaries: list[dict[str, Any]],
    case_spec: dict[str, Any],
    allowed_source_ids: set[str],
    caveat_labels: dict[str, str],
    proposal: dict[str, Any] | None,
    apply_parity_fallback: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Snap any strategist proposal to hard Python constraints; record granular origins."""
    scope_cap = {
        s["scope_id"]: (float(s["max_spend_usd"]) if s["max_spend_usd"] is not None else None)
        for s in scopes
    }
    ad_limits_map = latest_in_force_ad_limits(limits)
    by_key = {(m.ad_id, m.scope_id): m for m in client_metrics}
    min_outcomes = (case_spec or {}).get("min_confirmed_outcomes")
    indivisible = bool((case_spec or {}).get("indivisible_single_block"))

    det_alloc, det_unalloc, det_diag = baseline_allocation(
        req, metrics, scopes, limits, ads_by_id, case_spec=case_spec
    )

    snap_drops: list[str] = []
    snapped_alloc: list[dict[str, Any]] = []
    used_fallback_alloc = False
    allocation_origin = "deterministic"

    if proposal and isinstance(proposal.get("allocations"), list) and not indivisible:
        budget_left = float(req["budget_usd"])
        scope_spent: dict[str, float] = {}
        seen_keys: set[tuple[str, str]] = set()
        for item in proposal["allocations"]:
            ad_id = item.get("ad_variant_id")
            sc_id = item.get("scope_id")
            amt_raw = item.get("allocation_usd")
            key = (ad_id, sc_id)
            if key in seen_keys or sc_id not in scope_cap or not isinstance(amt_raw, (int, float)) or amt_raw <= 0:
                snap_drops.append(f"dropped({ad_id}@{sc_id}:invalid_or_ineligible)")
                continue
            if ads_by_id.get(ad_id, {}).get("ad_source") == "peer":
                snap_drops.append(f"dropped({ad_id}:peer_ad)")
                continue
            m = by_key.get(key)
            if not m or m.primary_status != CONFIRMED or m.primary_value is None or m.meets_limit is not True:
                snap_drops.append(f"dropped({ad_id}@{sc_id}:metric_or_limit_invalid)")
                continue
            if req["objective"] == "net_value" and float(m.primary_value) <= 0:
                snap_drops.append(f"dropped({ad_id}@{sc_id}:non_positive_net_value)")
                continue
            if min_outcomes is not None and (m.outcomes is None or float(m.outcomes) < int(min_outcomes)):
                snap_drops.append(f"dropped({ad_id}@{sc_id}:below_min_outcomes)")
                continue

            s_cap = scope_cap[sc_id]
            a_cap = effective_ad_cap(ad_limits_map.get((sc_id, ad_id)))
            rooms = [float(amt_raw), budget_left]
            if s_cap is not None:
                rooms.append(s_cap - scope_spent.get(sc_id, 0.0))
            if a_cap is not None:
                rooms.append(a_cap)
            amt = round(max(0.0, min(rooms)), 2)
            if amt <= 0:
                snap_drops.append(f"clamped_to_zero({ad_id}@{sc_id})")
                continue
            if abs(amt - float(amt_raw)) > 1e-6:
                snap_drops.append(f"clamped({ad_id}@{sc_id}:{amt_raw}->{amt})")
            seen_keys.add(key)
            snapped_alloc.append({"ad_variant_id": ad_id, "scope": {"scope_id": sc_id}, "allocation_usd": clean_num(amt)})
            budget_left = round(budget_left - amt, 2)
            scope_spent[sc_id] = round(scope_spent.get(sc_id, 0.0) + amt, 2)

        if not snapped_alloc and det_alloc:
            snapped_alloc, unalloc, used_fallback_alloc = det_alloc, det_unalloc, True
            allocation_origin = "deterministic_fallback"
        else:
            unalloc = clean_num(budget_left)
            allocation_origin = "llm"
    else:
        snapped_alloc, unalloc = det_alloc, det_unalloc
        used_fallback_alloc = proposal is None
        allocation_origin = "deterministic" if proposal is None else ("indivisible_deterministic" if indivisible else "deterministic_fallback")

    parity = evaluate_allocation_parity(
        objective=req["objective"],
        llm_alloc=snapped_alloc,
        det_alloc=det_alloc,
        by_key=by_key,
        indivisible=indivisible,
    )
    if apply_parity_fallback and parity["dominated"]:
        snapped_alloc, unalloc = det_alloc, det_unalloc
        used_fallback_alloc = True
        allocation_origin = "deterministic_after_parity"
        snap_drops.append(parity["status"])

    # Snap creative_recommendations_json
    creative_recs: list[dict[str, Any]] = []
    llm_cited_sources: set[str] = set()
    creative_origin = "none"
    if proposal and isinstance(proposal.get("creative_recommendations"), list):
        for cr in proposal["creative_recommendations"]:
            if isinstance(cr, dict) and all(k in cr for k in ("ad_variant_id", "element", "proposed_change", "reference")):
                ad_v = cr["ad_variant_id"]
                if ad_v is None or ad_v in ads_by_id:
                    creative_recs.append(
                        {
                            "ad_variant_id": ad_v,
                            "element": normalize_text(cr["element"]),
                            "proposed_change": normalize_text(cr["proposed_change"]),
                            "reference": normalize_text(cr["reference"]),
                        }
                    )
                    for sid in cr.get("source_ids") or []:
                        if isinstance(sid, str) and sid in allowed_source_ids:
                            llm_cited_sources.add(sid)
        if creative_recs:
            creative_origin = "llm"

    # Snap comparisons_json: analyzed comparisons in Python + proposed test (`proposed_test` or legacy `comparisons`)
    comp_entries = build_deterministic_analyzed_comparisons(ab_summaries, req)
    proposed_test_added = False
    test_origin = "none"

    prop_test_candidates: list[dict[str, Any]] = []
    if proposal and isinstance(proposal.get("proposed_test"), dict):
        prop_test_candidates.append(proposal["proposed_test"])
    if proposal and isinstance(proposal.get("comparisons"), list):
        for cp in proposal["comparisons"]:
            if isinstance(cp, dict) and cp.get("status") == "proposed":
                prop_test_candidates.append(cp)

    for cp in prop_test_candidates:
        if isinstance(cp.get("arms"), list) and isinstance(cp.get("varied"), list) and isinstance(cp.get("held_fixed"), list) and cp.get("decision_rule"):
            entry: dict[str, Any] = {
                "status": "proposed",
                "comparison_id": None,
                "arms": [normalize_text(x) for x in cp["arms"]],
                "varied": [normalize_text(x) for x in cp["varied"]],
                "held_fixed": [normalize_text(x) for x in cp["held_fixed"]],
                "decision_rule": normalize_text(cp["decision_rule"]),
            }
            pt_det = build_proposed_test_entry(req, case_spec, float(unalloc))
            if pt_det:
                for fk in ("estimated_cost_usd", "available_for_test_usd", "fits_budget", "fits_deadline"):
                    if fk in pt_det:
                        entry[fk] = pt_det[fk]
            comp_entries.append(entry)
            proposed_test_added = True
            test_origin = "llm"
            break

    if not proposed_test_added:
        pt_det = build_proposed_test_entry(req, case_spec, float(unalloc))
        if pt_det:
            comp_entries.append(pt_det)
            test_origin = "deterministic"

    # Snap evidence_refs_json strictly to retrieved allowed_source_ids
    refs: list[dict[str, str]] = []
    seen_refs: set[str] = set()

    def _add_ref(sid: str, detail: str) -> None:
        if sid in allowed_source_ids and sid not in seen_refs:
            seen_refs.add(sid)
            refs.append({"source_id": sid, "detail": normalize_text(detail)})

    if proposal and isinstance(proposal.get("evidence_refs"), list):
        for ref in proposal["evidence_refs"]:
            if isinstance(ref, dict) and isinstance(ref.get("source_id"), str) and isinstance(ref.get("detail"), str):
                _add_ref(ref["source_id"], ref["detail"])
    for sid in sorted(llm_cited_sources):
        _add_ref(sid, f"Cited evidence source {sid} supporting creative recommendation.")

    funded_keys = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in snapped_alloc}
    for m in client_metrics:
        if (m.ad_id, m.scope_id) in funded_keys or not snapped_alloc:
            for rid in m.outcome_report_ids:
                _add_ref(rid, f"{m.ad_id} in {m.scope_id}: outcome report ({m.primary_status}).")
            for rid in m.secondary_report_ids:
                _add_ref(rid, f"{m.ad_id} in {m.scope_id}: secondary report ({m.secondary_status}).")
    for a in snapped_alloc:
        lim = ad_limits_map.get((a["scope"]["scope_id"], a["ad_variant_id"]))
        if lim:
            _add_ref(lim["limit_id"], f"In-force ad limit for {a['ad_variant_id']} in {a['scope']['scope_id']}.")
    for comp in ab_summaries:
        _add_ref(comp["comparison_id"], f"A/B comparison {comp['comparison_id']} retrieved at {req['as_of']}.")

    hist_amounts = {round(float(m.spend_usd), 2) for m in metrics if m.spend_usd}
    pt_cost = ((case_spec or {}).get("proposed_test") or {}).get("estimated_cost_usd")
    if isinstance(pt_cost, (int, float)):
        hist_amounts.add(round(float(pt_cost), 2))
    for l in limits:
        if l.get("max_spend_usd") is not None:
            hist_amounts.add(round(float(l["max_spend_usd"]), 2))
    for s in scopes:
        if s.get("max_spend_usd") is not None:
            hist_amounts.add(round(float(s["max_spend_usd"]), 2))

    rationale_origin = "deterministic"
    if proposal and isinstance(proposal.get("rationale"), str) and proposal["rationale"].strip() and not used_fallback_alloc:
        rec_ok, rec_reason = _reconcile_llm_rationale(
            proposal["rationale"],
            snapped_alloc=snapped_alloc,
            unalloc=unalloc,
            considered_ad_ids=set(ads_by_id.keys()),
            budget_usd=float(req["budget_usd"]),
            known_historical_amounts=hist_amounts,
        )
        if rec_ok:
            rationale = normalize_text(proposal["rationale"])
            rationale_origin = "llm"
        else:
            rationale = _build_rationale(req, snapped_alloc, unalloc, client_metrics, det_diag)
            rationale_origin = "deterministic_after_reconcile"
            snap_drops.append(f"rationale_reconciled({rec_reason})")
    else:
        rationale = _build_rationale(req, snapped_alloc, unalloc, client_metrics, det_diag)

    dm = [m.to_decision_metric(req["secondary_operator"], float(req["secondary_limit_pct"])) for m in client_metrics]
    row = {
        "case_id": req["case_id"],
        "allocations_json": compact_json(snapped_alloc),
        "unallocated_budget_usd": unalloc,
        "decision_metrics_json": compact_json(dm),
        "creative_recommendations_json": compact_json(creative_recs),
        "comparisons_json": compact_json(comp_entries),
        "evidence_refs_json": compact_json(refs),
        "rationale": rationale,
    }
    assert list(row.keys()) == OUTPUT_COLUMNS

    problems = validate_row_independently(
        store,
        row,
        allowed_source_ids=allowed_source_ids,
        case_spec=case_spec,
        caveat_labels=caveat_labels,
    )
    return row, {
        "validator_problems": problems,
        "used_fallback_alloc": used_fallback_alloc,
        "allocation_origin": allocation_origin,
        "creative_origin": creative_origin,
        "test_origin": test_origin,
        "rationale_origin": rationale_origin,
        "parity": parity,
        "snap_changes": snap_drops,
        "asks_detected": (proposal or {}).get("asks_detected"),
    }


def run_strategist_batch(
    *,
    client: LLMClient,
    case_payloads: list[dict[str, Any]],
    batch_size: int = 4,
    is_revision: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run batch strategist (K=4 default) using strict JSON schema."""
    include_analysis = bool((getattr(client, "profile", None) or {}).get("include_analysis", False))
    schema = build_strategist_batch_schema(include_analysis=include_analysis)
    stage_name = "strategist_revision" if is_revision else "strategist"

    items = []
    for p in case_payloads:
        ledger = p["evidence_ledger"]
        entry = {"case_id": ledger["case_id"], "evidence_ledger": ledger}
        if p.get("prior_plan") is not None:
            entry["prior_plan"] = p["prior_plan"]
        if p.get("validator_or_critic_diff_to_fix"):
            entry["validator_or_critic_diff_to_fix"] = p["validator_or_critic_diff_to_fix"]
        items.append(entry)

    def _validate(cid: str, obj: dict[str, Any], raw_item: dict[str, Any]) -> tuple[bool, Any]:
        if str(obj.get("case_id")) != cid:
            return False, "case_id_mismatch"
        if not isinstance(obj.get("allocations"), list) or not isinstance(obj.get("rationale"), str):
            return False, "missing_required_fields"
        return True, obj

    return run_batched_stage(
        stage=stage_name,
        items=items,
        batch_size=batch_size,
        build_messages=lambda chunk: get_strategist_batch_messages(
            chunk, include_analysis=include_analysis, is_revision=is_revision
        ),
        json_schema=schema,
        schema_name="strategist_batch_plan",
        extract_items=lambda d: d.get("cases") if isinstance(d.get("cases"), list) else [],
        validate_item=_validate,
        client=client,
        id_key="case_id",
    )


def run_strategist_for_case(
    *,
    client: LLMClient,
    ledger: dict[str, Any],
    revision_diff: list[str] | None = None,
    prior_plan: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Invoke LLM strategist for a single case (preserving single-case compatibility for tests)."""
    stage_name = "strategist" if not revision_diff else "strategist_revision"
    sys_msg = (
        f"{STRATEGIST_SYSTEM_PROMPT} "
        "Note: cite ONLY source_ids that appear in the ledger; output strict JSON matching the schema."
    )
    user_payload: dict[str, Any] = {"evidence_ledger": ledger}
    if prior_plan is not None:
        user_payload["prior_plan"] = prior_plan
    if revision_diff:
        user_payload["validator_or_critic_diff_to_fix"] = revision_diff

    return client.chat_json(
        stage_name,
        [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": json.dumps(normalize_structure(user_payload), ensure_ascii=False)},
        ],
        json_schema=_STRATEGIST_SCHEMA,
        schema_name="strategist_plan",
        case_ids=[ledger["case_id"]],
        **stage_llm_budget(stage_name, getattr(client, "profile", None)),
    )
