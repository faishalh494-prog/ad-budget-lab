"""Deterministic baseline allocator and constraint snap/diagnostics."""
from __future__ import annotations

import math
from typing import Any

from .config import CONFIRMED
from .metrics import AdScopeMetrics, clean_num


def latest_in_force_ad_limits(limit_rows: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Pick the latest in-force limit per (scope_id, ad_id) (expects rows ordered by effective_on, reported_on, limit_id)."""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for row in limit_rows:
        latest[(row["scope_id"], row["ad_id"])] = row
    return latest


def effective_ad_cap(limit_row: dict[str, Any] | None) -> float | None:
    """Resolve effective USD cap for an (ad, scope) limit row, guarding zero remaining_capacity (M7)."""
    if limit_row is None:
        return None
    if limit_row.get("remaining_capacity") is not None and float(limit_row["remaining_capacity"]) <= 0:
        return 0.0
    if limit_row.get("max_spend_usd") is None:
        return None
    return float(limit_row["max_spend_usd"])


def _rank_key(objective: str, m: AdScopeMetrics) -> tuple[float, str, str]:
    assert m.primary_value is not None
    if objective == "cost_per_outcome":
        return (float(m.primary_value), m.ad_id, m.scope_id)
    if objective == "net_value":
        roi = float(m.primary_value) / float(m.spend_usd) if m.spend_usd > 0 else 0.0
        return (-roi, m.ad_id, m.scope_id)
    # max_confirmed_outcomes: rank by outcomes per dollar spent
    eff = float(m.outcomes) / float(m.spend_usd) if (m.outcomes and m.spend_usd > 0) else 0.0
    return (-eff, m.ad_id, m.scope_id)


def baseline_allocation(
    req: dict[str, Any],
    metrics: list[AdScopeMetrics],
    scopes: list[dict[str, Any]],
    limits: list[dict[str, Any]],
    ads_by_id: dict[str, dict[str, Any]],
    case_spec: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], int | float, dict[str, Any]]:
    """Compute optimal feasible allocation within budget, scope caps, ad limits, and case_spec rules."""
    scope_cap: dict[str, float | None] = {
        s["scope_id"]: (float(s["max_spend_usd"]) if s["max_spend_usd"] is not None else None)
        for s in scopes
    }
    ad_limits = latest_in_force_ad_limits(limits)
    budget_left = float(req["budget_usd"])
    min_outcomes = (case_spec or {}).get("min_confirmed_outcomes")
    indivisible = bool((case_spec or {}).get("indivisible_single_block"))
    project_floor = bool((case_spec or {}).get("project_outcomes_floor"))
    per_ad_val = (case_spec or {}).get("per_ad_value_usd") or {}

    candidates = [
        m
        for m in metrics
        if ads_by_id.get(m.ad_id, {}).get("ad_source") != "peer"
        and m.scope_id in scope_cap
        and m.primary_status == CONFIRMED
        and m.primary_value is not None
        and m.meets_limit is True
        and (min_outcomes is None or (m.outcomes is not None and float(m.outcomes) >= int(min_outcomes)))
        and (req["objective"] != "net_value" or float(m.primary_value) > 0 or indivisible)
    ]

    if indivisible:
        return _allocate_indivisible_block(
            req=req,
            candidates=candidates,
            scope_cap=scope_cap,
            ad_limits=ad_limits,
            budget=budget_left,
            project_floor=project_floor,
            per_ad_val=per_ad_val,
        )

    scope_spent: dict[str, float] = {}
    allocations: list[dict[str, Any]] = []
    capped_candidates: list[str] = []

    for m in sorted(candidates, key=lambda x: _rank_key(req["objective"], x)):
        if budget_left <= 0:
            break
        s_cap = scope_cap[m.scope_id]
        a_cap = effective_ad_cap(ad_limits.get((m.scope_id, m.ad_id)))
        rooms = [budget_left]
        if s_cap is not None:
            rooms.append(s_cap - scope_spent.get(m.scope_id, 0.0))
        if a_cap is not None:
            rooms.append(a_cap)
        amount = round(max(0.0, min(rooms)), 2)
        if amount <= 0:
            capped_candidates.append(f"{m.ad_id}@{m.scope_id}")
            continue
        allocations.append(
            {
                "ad_variant_id": m.ad_id,
                "scope": {"scope_id": m.scope_id},
                "allocation_usd": clean_num(amount),
            }
        )
        budget_left = round(budget_left - amount, 2)
        scope_spent[m.scope_id] = round(scope_spent.get(m.scope_id, 0.0) + amount, 2)
        if (a_cap is not None and amount >= a_cap - 1e-9) or (
            s_cap is not None and scope_spent[m.scope_id] >= s_cap - 1e-9
        ):
            capped_candidates.append(f"{m.ad_id}@{m.scope_id}")

    diagnostics = {
        "candidate_count": len(candidates),
        "capped_candidates": capped_candidates,
        "budget_exhausted": budget_left <= 1e-9,
        "indivisible_block": False,
        "used_limit_ids": [
            ad_limits[(a["scope"]["scope_id"], a["ad_variant_id"])]["limit_id"]
            for a in allocations
            if (a["scope"]["scope_id"], a["ad_variant_id"]) in ad_limits
        ],
    }
    return allocations, clean_num(budget_left), diagnostics


def _allocate_indivisible_block(
    *,
    req: dict[str, Any],
    candidates: list[AdScopeMetrics],
    scope_cap: dict[str, float | None],
    ad_limits: dict[tuple[str, str], dict[str, Any]],
    budget: float,
    project_floor: bool,
    per_ad_val: dict[str, float],
) -> tuple[list[dict[str, Any]], int | float, dict[str, Any]]:
    """Select at most one full indivisible block/reservation maximizing the case objective."""
    best: tuple[float, str, str, AdScopeMetrics, float, int | None, float | None] | None = None
    projections: list[dict[str, Any]] = []
    inc = float(req.get("incentive_cost_usd") or 0.0)
    csv_val = req.get("outcome_value_usd")

    for m in candidates:
        lim_row = ad_limits.get((m.scope_id, m.ad_id))
        a_cap = effective_ad_cap(lim_row)
        s_cap = scope_cap[m.scope_id]
        block_price = a_cap if a_cap is not None else budget
        if block_price <= 0 or block_price > budget + 1e-9:
            continue
        if s_cap is not None and block_price > s_cap + 1e-9:
            continue

        proj_outcomes = (
            math.floor(block_price * float(m.outcomes) / float(m.spend_usd))
            if (m.outcomes is not None and m.spend_usd > 0)
            else 0
        )
        unit_val = float(csv_val) if csv_val is not None else per_ad_val.get(m.ad_id)
        proj_nv = None
        if req["objective"] == "net_value":
            if unit_val is None:
                continue
            proj_nv = round(proj_outcomes * (unit_val - inc) - block_price, 2)
            projections.append(
                {
                    "ad_id": m.ad_id,
                    "scope_id": m.scope_id,
                    "block_usd": clean_num(block_price),
                    "projected_outcomes": proj_outcomes,
                    "projected_net_value_usd": proj_nv,
                }
            )
            if proj_nv <= 0:
                continue
            score = proj_nv
        elif req["objective"] == "max_confirmed_outcomes":
            projections.append(
                {
                    "ad_id": m.ad_id,
                    "scope_id": m.scope_id,
                    "block_usd": clean_num(block_price),
                    "projected_outcomes": proj_outcomes,
                }
            )
            score = float(proj_outcomes if project_floor else (m.outcomes or 0))
        else:
            score = -float(m.primary_value) if m.primary_value is not None else -1e9

        cand_tuple = (score, m.ad_id, m.scope_id, m, block_price, proj_outcomes, proj_nv)
        if best is None or (cand_tuple[0], "", "") > (best[0], "", ""):
            # Break exact score ties deterministically by smallest (ad_id, scope_id)
            best = cand_tuple
        elif cand_tuple[0] == best[0] and (cand_tuple[1], cand_tuple[2]) < (best[1], best[2]):
            best = cand_tuple

    if best is None:
        return [], clean_num(budget), {
            "candidate_count": len(candidates),
            "capped_candidates": [],
            "budget_exhausted": False,
            "indivisible_block": True,
            "projections": projections,
            "used_limit_ids": [],
        }

    _, _, _, chosen_m, chosen_amt, _, _ = best
    allocations = [
        {
            "ad_variant_id": chosen_m.ad_id,
            "scope": {"scope_id": chosen_m.scope_id},
            "allocation_usd": clean_num(chosen_amt),
        }
    ]
    unalloc = round(budget - chosen_amt, 2)
    lim_row = ad_limits.get((chosen_m.scope_id, chosen_m.ad_id))
    return allocations, clean_num(unalloc), {
        "candidate_count": len(candidates),
        "capped_candidates": [f"{chosen_m.ad_id}@{chosen_m.scope_id}"],
        "budget_exhausted": unalloc <= 1e-9,
        "indivisible_block": True,
        "projections": projections,
        "used_limit_ids": [lim_row["limit_id"]] if lim_row else [],
    }
