"""Build validated output.csv row dictionaries from deterministic evidence."""
from __future__ import annotations

import json
from typing import Any

from .allocator import baseline_allocation, latest_in_force_ad_limits
from .config import CONFIRMED, OUTPUT_COLUMNS, PENDING, UNAVAILABLE
from .datastore import DataStore
from .metrics import AdScopeMetrics, clean_num, compute_case_metrics


def compact_json(obj: Any) -> str:
    """Serialize compact single-line UTF-8 JSON."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _build_rationale(
    req: dict[str, Any],
    allocations: list[dict[str, Any]],
    unallocated: int | float,
    client_metrics: list[AdScopeMetrics],
    diagnostics: dict[str, Any],
) -> str:
    """Construct factual rationale without M11 template contradictions."""
    op = req["secondary_operator"]
    lim = clean_num(float(req["secondary_limit_pct"]))
    sec_metric = req["secondary_metric"]
    obj = req["objective"]

    pending_opts = [f"{m.ad_id}@{m.scope_id}" for m in client_metrics if m.primary_status == PENDING or m.secondary_status == PENDING]
    unavail_opts = [f"{m.ad_id}@{m.scope_id}" for m in client_metrics if m.primary_status == UNAVAILABLE or m.secondary_status == UNAVAILABLE]
    failed_opts = [f"{m.ad_id}@{m.scope_id}" for m in client_metrics if m.meets_limit is False]
    neg_nv_opts = [
        f"{m.ad_id}@{m.scope_id}"
        for m in client_metrics
        if obj == "net_value" and m.primary_status == CONFIRMED and m.primary_value is not None and float(m.primary_value) <= 0
    ]

    if allocations:
        funded_desc = ", ".join(f"{a['ad_variant_id']}@{a['scope']['scope_id']}=${a['allocation_usd']}" for a in allocations)
        parts = [
            f"Funds {len(allocations)} eligible placement(s) ({funded_desc}) optimizing {obj} while meeting the {op}{lim}% {sec_metric} limit."
        ]
        if float(unallocated) <= 1e-9:
            parts.append("Full budget allocated within scope and ad caps.")
        else:
            reasons = []
            if diagnostics["capped_candidates"]:
                reasons.append("scope/ad caps reached on supported placements")
            else:
                reasons.append("no additional confirmed passing placements")
            if pending_opts:
                reasons.append(f"{len(pending_opts)} pending ({', '.join(pending_opts[:3])})")
            if failed_opts:
                reasons.append(f"{len(failed_opts)} failed limit ({', '.join(failed_opts[:3])})")
            if unavail_opts:
                reasons.append(f"{len(unavail_opts)} unavailable ({', '.join(unavail_opts[:3])})")
            parts.append(f"${unallocated} remains unallocated ({'; '.join(reasons)}).")
        return " ".join(parts)

    reasons = []
    if failed_opts:
        reasons.append(f"failed {sec_metric} limit ({', '.join(failed_opts[:3])})")
    if pending_opts:
        reasons.append(f"pending settlement ({', '.join(pending_opts[:3])})")
    if unavail_opts:
        reasons.append(f"unavailable primary/value data ({', '.join(unavail_opts[:3])})")
    if neg_nv_opts:
        reasons.append(f"non-positive net_value ({', '.join(neg_nv_opts[:3])})")
    if not reasons:
        reasons.append("no eligible historical deliveries")
    return (
        f"Allocates $0 and leaves the full ${unallocated} unallocated because no eligible placement has confirmed "
        f"positive support meeting the {op}{lim}% {sec_metric} limit ({'; '.join(reasons)})."
    )


def build_baseline_case(store: DataStore, case_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build one baseline output row and its full provenance context."""
    req = store.request(case_id)
    as_of = req["as_of"]
    scopes = store.scopes(case_id, eligible_only=True)
    scope_ids = [s["scope_id"] for s in scopes]
    metrics, metric_prov = compute_case_metrics(store, case_id)
    limits = store.ad_limits(scope_ids, as_of)
    ab_rows = store.ab_rows(metric_prov["delivery_ids"], as_of)
    video_rows = store.video_segments(metric_prov["delivery_ids"], as_of)

    ad_ids_needed = sorted({m.ad_id for m in metrics} | {a["ad_id"] for a in store.campaign_ads(req["campaign_id"])})
    ads_by_id = {a["ad_id"]: a for a in store.ads(ad_ids_needed)}

    allocations, unallocated, diagnostics = baseline_allocation(req, metrics, scopes, limits, ads_by_id)
    client_metrics = [m for m in metrics if ads_by_id.get(m.ad_id, {}).get("ad_source") != "peer"]
    decision_metrics = [
        m.to_decision_metric(req["secondary_operator"], float(req["secondary_limit_pct"]))
        for m in client_metrics
    ]

    funded_keys = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
    ad_limits_map = latest_in_force_ad_limits(limits)

    refs: list[dict[str, str]] = []
    seen_refs: set[str] = set()

    def _add_ref(source_id: str, detail: str) -> None:
        if source_id not in seen_refs:
            seen_refs.add(source_id)
            refs.append({"source_id": source_id, "detail": detail})

    for m in client_metrics:
        is_funded = (m.ad_id, m.scope_id) in funded_keys
        if is_funded or not allocations:
            for rid in m.outcome_report_ids:
                _add_ref(rid, f"{m.ad_id} in {m.scope_id}: outcome report ({m.primary_status}).")
            for rid in m.secondary_report_ids:
                _add_ref(rid, f"{m.ad_id} in {m.scope_id}: secondary report ({m.secondary_status}).")
            if not m.outcome_report_ids and not m.secondary_report_ids:
                for did in m.delivery_ids:
                    _add_ref(did, f"{m.ad_id} in {m.scope_id}: delivery record with missing reports at {as_of}.")

    for a in allocations:
        lim = ad_limits_map.get((a["scope"]["scope_id"], a["ad_variant_id"]))
        if lim:
            _add_ref(lim["limit_id"], f"In-force ad spend limit for {a['ad_variant_id']} in {a['scope']['scope_id']}.")

    rationale = _build_rationale(req, allocations, unallocated, client_metrics, diagnostics)
    row = {
        "case_id": case_id,
        "allocations_json": compact_json(allocations),
        "unallocated_budget_usd": unallocated,
        "decision_metrics_json": compact_json(decision_metrics),
        "creative_recommendations_json": "[]",
        "comparisons_json": "[]",
        "evidence_refs_json": compact_json(refs),
        "rationale": rationale,
    }
    assert list(row.keys()) == OUTPUT_COLUMNS

    all_retrieved_ids = (
        set(metric_prov["delivery_ids"])
        | set(metric_prov["outcome_report_ids"])
        | set(metric_prov["secondary_report_ids"])
        | {r["limit_id"] for r in limits}
        | {r["comparison_id"] for r in ab_rows}
        | {r["segment_report_id"] for r in video_rows}
        | set(ads_by_id.keys())
        | set(scope_ids)
    )
    ctx = {
        "req": req,
        "scopes": scopes,
        "limits": limits,
        "metrics": metrics,
        "client_metrics": client_metrics,
        "ads_by_id": ads_by_id,
        "ab_rows": ab_rows,
        "video_rows": video_rows,
        "allowed_source_ids": all_retrieved_ids,
        "diagnostics": diagnostics,
    }
    return row, ctx
