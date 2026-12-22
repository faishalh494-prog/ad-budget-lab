"""Independent deterministic row validator.

Crucially, this module re-derives eligibility, scope caps, in-force ad limits, metric statuses,
and secondary limit checks directly from raw SQLite tables via DataStore instead of sharing
helpers with allocator.py or metrics.py (avoiding common-mode failures).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from typing import Any

from .config import CONFIRMED, OUTPUT_COLUMNS, PARTIAL, PENDING, PROJECTED, UNAVAILABLE, VALID_STATUSES
from .datastore import DataStore


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _independent_recompute(
    store: DataStore,
    case_id: str,
    case_spec: dict[str, Any] | None = None,
    caveat_labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Independently re-derive raw facts and constraints from SQLite at as_of."""
    req = store.request(case_id)
    as_of = req["as_of"]

    eligible_scopes = {
        s["scope_id"]: (float(s["max_spend_usd"]) if s["max_spend_usd"] is not None else None)
        for s in store.scopes(case_id, eligible_only=True)
    }
    all_scope_ids = [s["scope_id"] for s in store.scopes(case_id, eligible_only=False)]
    deliveries = store.deliveries(list(eligible_scopes.keys()), as_of)
    all_deliveries = store.deliveries(all_scope_ids, as_of)
    d_ids = [d["delivery_id"] for d in deliveries]
    all_d_ids = [d["delivery_id"] for d in all_deliveries]

    out_rows = store.outcome_reports(d_ids, as_of)
    sec_rows = store.secondary_reports(d_ids, req["secondary_metric"], as_of)
    limit_rows = store.ad_limits(list(eligible_scopes.keys()), as_of)
    ab_rows = store.ab_rows(all_d_ids, as_of)
    vid_rows = store.video_segments(all_d_ids, as_of)
    ads_by_id = {
        a["ad_id"]: a
        for a in store.ads(sorted({d["ad_id"] for d in all_deliveries} | {a["ad_id"] for a in store.campaign_ads(req["campaign_id"])}))
    }

    # Independent latest limit per (scope_id, ad_id) using effective_on, reported_on, limit_id
    in_force_limits: dict[tuple[str, str], float | None] = {}
    for row in sorted(limit_rows, key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"])):
        if row.get("remaining_capacity") is not None and float(row["remaining_capacity"]) <= 0:
            in_force_limits[(row["scope_id"], row["ad_id"])] = 0.0
        elif row.get("max_spend_usd") is not None:
            in_force_limits[(row["scope_id"], row["ad_id"])] = float(row["max_spend_usd"])
        else:
            in_force_limits[(row["scope_id"], row["ad_id"])] = None

    # Independent latest outcome & secondary snapshot per delivery_id
    latest_out: dict[str, dict[str, Any]] = {}
    for row in sorted(out_rows, key=lambda r: (r["reported_on"], r["report_id"])):
        if row["stage"] == "outcome" and row["event"] == req["success_event"]:
            latest_out[row["delivery_id"]] = row

    latest_sec: dict[str, dict[str, Any]] = {}
    for row in sorted(sec_rows, key=lambda r: (r["reported_on"], r["report_id"])):
        latest_sec[row["delivery_id"]] = row

    per_ad_val = (case_spec or {}).get("per_ad_value_usd") or {}

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in deliveries:
        grouped[(d["ad_id"], d["scope_id"])].append(d)

    derived_pairs: dict[tuple[str, str], dict[str, Any]] = {}
    for (ad_id, scope_id), dlist in grouped.items():
        p_st_list, s_st_list = [], []
        sec_num, sec_den = 0, 0
        conf_outcomes = 0
        conf_spend = 0.0
        for d in dlist:
            did = d["delivery_id"]
            orow = latest_out.get(did)
            if orow is None:
                p_st_list.append(UNAVAILABLE)
            elif orow.get("count") is None or (orow.get("settles_on") and orow["settles_on"] > as_of):
                p_st_list.append(PENDING)
            else:
                caveat = orow.get("measurement_definition") or ""
                clbl = (caveat_labels or {}).get(caveat)
                if clbl in ("superseded", "contaminated"):
                    p_st_list.append(UNAVAILABLE)
                elif clbl in ("still_open", "placeholder", "provisional"):
                    p_st_list.append(PENDING)
                else:
                    p_st_list.append(CONFIRMED)
                    conf_outcomes += int(orow["count"])
                    conf_spend += float(d["spend_usd"])

            srow = latest_sec.get(did)
            if srow is None:
                s_st_list.append(UNAVAILABLE)
            elif srow.get("numerator") is None or (srow.get("settles_on") and srow["settles_on"] > as_of):
                s_st_list.append(PENDING)
            else:
                s_st_list.append(CONFIRMED)
                if srow.get("denominator") is not None:
                    sec_num += int(srow["numerator"])
                    sec_den += int(srow["denominator"])

        p_set = set(p_st_list)
        if p_set == {CONFIRMED}:
            p_status = CONFIRMED
        elif CONFIRMED in p_set:
            p_status = PARTIAL
        elif p_set == {UNAVAILABLE}:
            p_status = UNAVAILABLE
        else:
            p_status = PENDING

        if p_status in (CONFIRMED, PARTIAL) and req["objective"] == "cost_per_outcome" and conf_outcomes <= 0:
            p_status = UNAVAILABLE
        eff_val = req["outcome_value_usd"] if req["outcome_value_usd"] is not None else per_ad_val.get(ad_id)
        if p_status in (CONFIRMED, PARTIAL) and req["objective"] == "net_value" and eff_val is None:
            p_status = UNAVAILABLE

        s_set = set(s_st_list)
        if s_set == {CONFIRMED}:
            s_status = CONFIRMED
        elif CONFIRMED in s_set:
            s_status = PARTIAL
        elif s_set == {UNAVAILABLE}:
            s_status = UNAVAILABLE
        else:
            s_status = PENDING

        meets_limit: bool | None = None
        if s_status == CONFIRMED and sec_den > 0:
            rate = round(100.0 * sec_num / sec_den, 2)
            op = req["secondary_operator"]
            lim = float(req["secondary_limit_pct"])
            meets_limit = (rate <= lim) if op == "<=" else (rate >= lim)
        elif s_status in (CONFIRMED, PARTIAL) and sec_den <= 0:
            s_status = UNAVAILABLE

        net_val = None
        if req["objective"] == "net_value" and eff_val is not None and p_status == CONFIRMED:
            net_val = conf_outcomes * (float(eff_val) - float(req["incentive_cost_usd"] or 0.0)) - conf_spend

        derived_pairs[(ad_id, scope_id)] = {
            "primary_status": p_status,
            "secondary_status": s_status,
            "meets_limit": meets_limit,
            "net_value": net_val,
            "outcomes": conf_outcomes if p_status in (CONFIRMED, PARTIAL) else None,
        }

    # Build full case-retrieved source_id set
    all_out_any = store.outcome_reports(all_d_ids, as_of)
    all_sec_any = store.secondary_reports(all_d_ids, req["secondary_metric"], as_of)
    all_limits_any = store.ad_limits(all_scope_ids, as_of)
    retrieved_ids = (
        set(all_d_ids)
        | {r["report_id"] for r in all_out_any}
        | {r["report_id"] for r in all_sec_any}
        | {r["limit_id"] for r in all_limits_any}
        | {r["comparison_id"] for r in ab_rows}
        | {r["segment_report_id"] for r in vid_rows}
        | set(ads_by_id.keys())
        | set(all_scope_ids)
    )

    return {
        "req": req,
        "eligible_scopes": eligible_scopes,
        "in_force_limits": in_force_limits,
        "ads_by_id": ads_by_id,
        "derived_pairs": derived_pairs,
        "retrieved_ids": retrieved_ids,
    }


def _validate_creative_rec(item: Any, idx: int) -> list[str]:
    problems: list[str] = []
    if not isinstance(item, dict):
        return [f"creative_recommendations_json[{idx}] must be object"]
    for key in ("ad_variant_id", "element", "proposed_change", "reference"):
        if key not in item:
            problems.append(f"creative_recommendations_json[{idx}] missing {key}")
    return problems


def _validate_comparison(item: Any, idx: int) -> list[str]:
    problems: list[str] = []
    if not isinstance(item, dict):
        return [f"comparisons_json[{idx}] must be object"]
    status = item.get("status")
    if status not in ("analyzed", "proposed"):
        problems.append(f"comparisons_json[{idx}] invalid status {status!r}")
    for key in ("comparison_id", "arms", "varied", "held_fixed"):
        if key not in item:
            problems.append(f"comparisons_json[{idx}] missing {key}")
    for list_key in ("arms", "varied", "held_fixed"):
        if list_key in item and not (isinstance(item[list_key], list) and all(isinstance(x, str) for x in item[list_key])):
            problems.append(f"comparisons_json[{idx}].{list_key} must be list[str]")
    if status == "analyzed":
        if not item.get("comparison_id") or not item.get("finding"):
            problems.append(f"comparisons_json[{idx}] analyzed entry needs comparison_id and finding")
    elif status == "proposed":
        if item.get("comparison_id") is not None or not item.get("decision_rule"):
            problems.append(f"comparisons_json[{idx}] proposed entry needs null comparison_id and decision_rule")
        if "estimated_cost_usd" in item or "available_for_test_usd" in item or "fits_budget" in item:
            for k in ("estimated_cost_usd", "available_for_test_usd", "fits_budget"):
                if k not in item:
                    problems.append(f"comparisons_json[{idx}] incomplete test-cost fields (missing {k})")
    return problems


def validate_row_independently(
    store: DataStore,
    row: dict[str, Any],
    allowed_source_ids: set[str] | None = None,
    case_spec: dict[str, Any] | None = None,
    caveat_labels: dict[str, str] | None = None,
) -> list[str]:
    """Validate a single output row independently against raw SQLite evidence."""
    problems: list[str] = []
    if list(row.keys()) != OUTPUT_COLUMNS:
        problems.append("columns/order mismatch")

    case_id = row.get("case_id", "")
    truth = _independent_recompute(store, case_id, case_spec=case_spec, caveat_labels=caveat_labels)
    req = truth["req"]
    eligible_scopes = truth["eligible_scopes"]
    in_force_limits = truth["in_force_limits"]
    ads_by_id = truth["ads_by_id"]
    derived_pairs = truth["derived_pairs"]
    valid_source_ids = truth["retrieved_ids"] if allowed_source_ids is None else (truth["retrieved_ids"] & allowed_source_ids)

    try:
        allocs = json.loads(row["allocations_json"])
        dm_list = json.loads(row["decision_metrics_json"])
        creative_list = json.loads(row["creative_recommendations_json"])
        comp_list = json.loads(row["comparisons_json"])
        ev_list = json.loads(row["evidence_refs_json"])
    except (json.JSONDecodeError, TypeError) as exc:
        return problems + [f"invalid JSON: {exc}"]

    for name, parsed in (
        ("allocations_json", allocs),
        ("decision_metrics_json", dm_list),
        ("creative_recommendations_json", creative_list),
        ("comparisons_json", comp_list),
        ("evidence_refs_json", ev_list),
    ):
        if not isinstance(parsed, list):
            problems.append(f"{name} must be a JSON array")

    if problems:
        return problems

    alloc_ad_ids = sorted({a.get("ad_variant_id") for a in allocs if isinstance(a, dict) and a.get("ad_variant_id")})
    missing_ads = [aid for aid in alloc_ad_ids if aid not in ads_by_id]
    if missing_ads:
        for ad_row in store.ads(missing_ads):
            ads_by_id[ad_row["ad_id"]] = ad_row

    # Validate unallocated_budget_usd & allocations
    unalloc_raw = row.get("unallocated_budget_usd")
    if not _is_finite_number(unalloc_raw):
        problems.append("unallocated_budget_usd must be a finite number")
        unalloc_val = 0.0
    else:
        unalloc_val = float(unalloc_raw)

    total_alloc = 0.0
    per_scope: dict[str, float] = {}
    seen_placements: set[tuple[str, str]] = set()
    funded_placements: set[tuple[str, str]] = set()

    for idx, a in enumerate(allocs):
        if not isinstance(a, dict) or not isinstance(a.get("scope"), dict) or "scope_id" not in a["scope"]:
            problems.append(f"allocations_json[{idx}] malformed structure")
            continue
        ad_id = a.get("ad_variant_id")
        scope_id = a["scope"]["scope_id"]
        amt = a.get("allocation_usd")
        if not _is_finite_number(amt) or float(amt) <= 0:
            problems.append(f"allocations_json[{idx}] non-positive or non-numeric allocation_usd")
            continue
        amt_f = float(amt)
        key = (ad_id, scope_id)
        if key in seen_placements:
            problems.append(f"duplicate allocation for {ad_id}@{scope_id}")
        seen_placements.add(key)
        funded_placements.add(key)
        total_alloc += amt_f
        per_scope[scope_id] = per_scope.get(scope_id, 0.0) + amt_f

        if scope_id not in eligible_scopes:
            problems.append(f"{ad_id}@{scope_id}: ineligible scope")
        if ads_by_id.get(ad_id, {}).get("ad_source") == "peer":
            problems.append(f"{ad_id}: peer ad cannot be funded")
        ad_cap = in_force_limits.get((scope_id, ad_id))
        if ad_cap is not None and amt_f > ad_cap + 1e-6:
            problems.append(f"{ad_id}@{scope_id}: exceeds in-force ad limit ({amt_f} > {ad_cap})")

        pair_truth = derived_pairs.get(key)
        if pair_truth is None:
            problems.append(f"{ad_id}@{scope_id}: no historical delivery evidence at as_of")
        else:
            if pair_truth["primary_status"] != CONFIRMED:
                problems.append(f"{ad_id}@{scope_id}: funded without confirmed primary ({pair_truth['primary_status']})")
            if pair_truth["meets_limit"] is not True:
                problems.append(f"{ad_id}@{scope_id}: funded without meets_limit=true ({pair_truth['meets_limit']})")
            if req["objective"] == "net_value" and not (case_spec or {}).get("indivisible_single_block") and pair_truth["net_value"] is not None and pair_truth["net_value"] <= 0:
                problems.append(f"{ad_id}@{scope_id}: funded with non-positive net_value")
            min_out = (case_spec or {}).get("min_confirmed_outcomes")
            if min_out is not None and (pair_truth["outcomes"] is None or pair_truth["outcomes"] < int(min_out)):
                problems.append(f"{ad_id}@{scope_id}: below min_confirmed_outcomes ({pair_truth['outcomes']} < {min_out})")

    if (case_spec or {}).get("indivisible_single_block") and len(allocs) > 1:
        problems.append(f"indivisible_single_block allows at most 1 block, got {len(allocs)}")
    if (case_spec or {}).get("indivisible_single_block") and len(allocs) == 1:
        a0 = allocs[0]
        cap = in_force_limits.get((a0["scope"]["scope_id"], a0["ad_variant_id"]))
        if cap is not None and abs(float(a0["allocation_usd"]) - cap) > 1e-6:
            problems.append(f"indivisible block {a0['ad_variant_id']}@{a0['scope']['scope_id']} must use full quote {cap}, got {a0['allocation_usd']}")

    for scope_id, spent in per_scope.items():
        if scope_id in eligible_scopes and eligible_scopes[scope_id] is not None and spent > eligible_scopes[scope_id] + 1e-6:
            problems.append(f"{scope_id}: exceeds scope cap ({spent} > {eligible_scopes[scope_id]})")

    budget = float(req["budget_usd"])
    if total_alloc > budget + 1e-6:
        problems.append(f"allocations exceed budget ({total_alloc} > {budget})")
    if abs(unalloc_val - (budget - total_alloc)) > 0.005:
        problems.append(f"unallocated_budget_usd mismatch ({unalloc_val} != {budget - total_alloc})")

    # Validate decision_metrics_json
    dm_keys: set[tuple[str, str]] = set()
    for idx, d in enumerate(dm_list):
        if not isinstance(d, dict) or not isinstance(d.get("scope"), dict):
            problems.append(f"decision_metrics_json[{idx}] malformed")
            continue
        ad_id = d.get("ad_variant_id")
        scope_id = d["scope"].get("scope_id")
        dm_keys.add((ad_id, scope_id))

        p = d.get("primary") or {}
        s = d.get("secondary") or {}
        if p.get("name") != req["objective"]:
            problems.append(f"decision_metrics_json[{idx}].primary.name mismatch")
        p_status = p.get("status")
        if p_status not in VALID_STATUSES:
            problems.append(f"decision_metrics_json[{idx}].primary.status invalid: {p_status!r}")
        elif p_status in (PENDING, UNAVAILABLE) and p.get("value") is not None:
            problems.append(f"decision_metrics_json[{idx}].primary.{p_status} must have null value")
        elif p_status in (CONFIRMED, PARTIAL, PROJECTED) and not _is_finite_number(p.get("value")):
            problems.append(f"decision_metrics_json[{idx}].primary.{p_status} requires finite numeric value")

        if s.get("name") != req["secondary_metric"]:
            problems.append(f"decision_metrics_json[{idx}].secondary.name mismatch")
        if s.get("operator") != req["secondary_operator"]:
            problems.append(f"decision_metrics_json[{idx}].secondary.operator mismatch")
        if not _is_finite_number(s.get("limit")) or abs(float(s["limit"]) - float(req["secondary_limit_pct"])) > 1e-6:
            problems.append(f"decision_metrics_json[{idx}].secondary.limit mismatch")

        s_status = s.get("status")
        if s_status not in VALID_STATUSES:
            problems.append(f"decision_metrics_json[{idx}].secondary.status invalid: {s_status!r}")
        elif s_status in (PENDING, UNAVAILABLE):
            if s.get("value") is not None or s.get("meets_limit") is not None:
                problems.append(f"decision_metrics_json[{idx}].secondary.{s_status} must have null value and meets_limit")
        elif s_status == CONFIRMED:
            if not _is_finite_number(s.get("value")):
                problems.append(f"decision_metrics_json[{idx}].secondary.confirmed needs numeric value")
            else:
                expected_meets = (
                    float(s["value"]) <= float(s["limit"])
                    if s["operator"] == "<="
                    else float(s["value"]) >= float(s["limit"])
                )
                if s.get("meets_limit") is not expected_meets:
                    problems.append(f"decision_metrics_json[{idx}].secondary.meets_limit inconsistent with value/operator/limit")

    for placement in funded_placements:
        if placement not in dm_keys:
            problems.append(f"funded placement {placement[0]}@{placement[1]} missing from decision_metrics_json")

    # Validate creative recommendations, comparisons, evidence refs
    for idx, item in enumerate(creative_list):
        problems.extend(_validate_creative_rec(item, idx))
    for idx, item in enumerate(comp_list):
        problems.extend(_validate_comparison(item, idx))
    for idx, ref in enumerate(ev_list):
        if not isinstance(ref, dict) or not ref.get("source_id") or not isinstance(ref.get("detail"), str):
            problems.append(f"evidence_refs_json[{idx}] requires source_id and detail")
            continue
        if ref["source_id"] not in valid_source_ids:
            problems.append(f"evidence_refs_json[{idx}] unretrieved or post-cutoff source_id {ref['source_id']!r}")

    if not isinstance(row.get("rationale"), str) or not row["rationale"].strip():
        problems.append("rationale must be non-empty")

    return problems
