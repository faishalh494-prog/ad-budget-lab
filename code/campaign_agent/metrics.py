"""Deterministic metric calculation with snapshot semantics and evidence provenance.

Rules:
  - Latest snapshot per (delivery_id) with reported_on <= as_of (tie-broken by report_id).
  - Outcome rows are filtered strictly to stage == 'outcome' and event == req['success_event'].
  - Snapshot is 'confirmed' only when value is non-null AND (settles_on is empty or <= as_of).
    Otherwise 'pending' (value must be null). Missing snapshot -> 'unavailable'.
  - Pooling across multiple deliveries of the same (ad_id, scope_id) sums raw numerators and
    denominators rather than averaging rates.
  - M1 fix: for partial_window primaries, spend is pooled over ONLY the confirmed deliveries so
    cost_per_outcome / net_value match the confirmed outcome subset (total_spend_usd is tracked
    separately).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .config import CONFIRMED, PARTIAL, PENDING, UNAVAILABLE
from .datastore import DataStore


def clean_num(val: float | int | None, decimals: int = 2) -> int | float | None:
    """Round numeric outputs and emit integers when whole."""
    if val is None:
        return None
    rounded = round(float(val), decimals)
    if rounded == 0:
        return 0
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return rounded


def latest_by_key(rows: list[dict[str, Any]], key_fn) -> dict[Any, dict[str, Any]]:
    """Keep the latest snapshot per key (assumes input ordered chronologically)."""
    out: dict[Any, dict[str, Any]] = {}
    for row in rows:
        out[key_fn(row)] = row
    return out


def snapshot_status(row: dict[str, Any] | None, as_of: str, value_field: str) -> str:
    """Determine snapshot evidence status at cutoff as_of."""
    if row is None:
        return UNAVAILABLE
    if row.get(value_field) is None:
        return PENDING
    settles_on = row.get("settles_on")
    if settles_on and settles_on > as_of:
        return PENDING
    return CONFIRMED


def combine_statuses(statuses: list[str]) -> str:
    """Aggregate per-delivery statuses into a pooled status."""
    unique = set(statuses)
    if not unique or unique == {UNAVAILABLE}:
        return UNAVAILABLE
    if unique == {CONFIRMED}:
        return CONFIRMED
    if CONFIRMED in unique:
        return PARTIAL
    return PENDING


def evaluate_limit(value: float | None, operator: str, limit: float) -> bool | None:
    """Check whether a secondary metric satisfies the client's limit."""
    if value is None:
        return None
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    raise ValueError(f"Unsupported secondary_operator: {operator!r}")


@dataclass
class AdScopeMetrics:
    ad_id: str
    scope_id: str
    spend_usd: float
    confirmed_spend_usd: float
    delivery_ids: list[str]
    outcomes: int | float | None
    primary_name: str
    primary_value: int | float | None
    primary_status: str
    secondary_name: str
    secondary_value: int | float | None
    secondary_status: str
    meets_limit: bool | None
    outcome_report_ids: list[str] = field(default_factory=list)
    secondary_report_ids: list[str] = field(default_factory=list)
    caveats: list[str] = field(default_factory=list)

    def to_decision_metric(self, operator: str, limit: float) -> dict[str, Any]:
        """Serialize to the dataset/output_json.md decision_metrics_json object shape."""
        unit = {
            "cost_per_outcome": "USD",
            "net_value": "USD",
            "max_confirmed_outcomes": "count",
        }[self.primary_name]
        return {
            "ad_variant_id": self.ad_id,
            "scope": {"scope_id": self.scope_id},
            "primary": {
                "name": self.primary_name,
                "value": clean_num(self.primary_value),
                "unit": unit,
                "status": self.primary_status,
            },
            "secondary": {
                "name": self.secondary_name,
                "value": clean_num(self.secondary_value),
                "unit": "percent",
                "status": self.secondary_status,
                "operator": operator,
                "limit": clean_num(limit),
                "meets_limit": self.meets_limit,
            },
        }


def _compute_primary_value(
    objective: str,
    spend_used: float,
    outcomes: int | float | None,
    primary_status: str,
    outcome_value_usd: float | None,
    incentive_cost_usd: float | None,
) -> tuple[int | float | None, str]:
    """Compute primary metric value & handle zero-denominator or missing-value cases."""
    if primary_status not in (CONFIRMED, PARTIAL) or outcomes is None:
        return None, primary_status

    if objective == "cost_per_outcome":
        if outcomes <= 0:
            return None, UNAVAILABLE
        return clean_num(spend_used / outcomes), primary_status

    if objective == "max_confirmed_outcomes":
        return clean_num(outcomes), primary_status

    if objective == "net_value":
        if outcome_value_usd is None:
            return None, UNAVAILABLE
        unit_net = float(outcome_value_usd) - float(incentive_cost_usd or 0.0)
        return clean_num(outcomes * unit_net - spend_used), primary_status

    raise ValueError(f"Unsupported objective: {objective!r}")


def compute_case_metrics(
    store: DataStore,
    case_id: str,
    outcome_value_override: float | None = None,
    per_ad_value_overrides: dict[str, float] | None = None,
) -> tuple[list[AdScopeMetrics], dict[str, Any]]:
    """Compute deterministic per-(ad, eligible scope) metrics and return provenance context."""
    req = store.request(case_id)
    as_of = req["as_of"]
    scopes = store.scopes(case_id, eligible_only=True)
    scope_ids = [s["scope_id"] for s in scopes]
    deliveries = store.deliveries(scope_ids, as_of)
    delivery_ids = [d["delivery_id"] for d in deliveries]

    all_outcome_rows = store.outcome_reports(delivery_ids, as_of)
    filtered_outcomes = [
        r for r in all_outcome_rows if r["stage"] == "outcome" and r["event"] == req["success_event"]
    ]
    latest_out = latest_by_key(filtered_outcomes, lambda r: r["delivery_id"])

    sec_rows = store.secondary_reports(delivery_ids, req["secondary_metric"], as_of)
    latest_sec = latest_by_key(sec_rows, lambda r: r["delivery_id"])

    by_ad_scope: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in deliveries:
        by_ad_scope[(d["ad_id"], d["scope_id"])].append(d)

    objective = req["objective"]
    eff_outcome_val = outcome_value_override if outcome_value_override is not None else req["outcome_value_usd"]
    incentive_cost = req["incentive_cost_usd"]
    sec_op = req["secondary_operator"]
    sec_limit = float(req["secondary_limit_pct"])

    results: list[AdScopeMetrics] = []
    for (ad_id, scope_id), group_deliveries in sorted(by_ad_scope.items()):
        total_spend = sum(float(d["spend_usd"]) for d in group_deliveries)

        p_statuses: list[str] = []
        s_statuses: list[str] = []
        confirmed_spend = 0.0
        confirmed_outcomes = 0
        out_ids: list[str] = []
        sec_ids: list[str] = []
        caveats: list[str] = []
        sec_num = 0
        sec_den = 0

        for d in group_deliveries:
            did = d["delivery_id"]
            orow = latest_out.get(did)
            pst = snapshot_status(orow, as_of, "count")
            p_statuses.append(pst)
            if orow is not None:
                out_ids.append(orow["report_id"])
                md = orow.get("measurement_definition")
                if md:
                    caveats.append(md)
                if pst == CONFIRMED:
                    confirmed_outcomes += int(orow["count"])
                    confirmed_spend += float(d["spend_usd"])

            srow = latest_sec.get(did)
            sst = snapshot_status(srow, as_of, "numerator")
            s_statuses.append(sst)
            if srow is not None:
                sec_ids.append(srow["report_id"])
                if sst == CONFIRMED and srow.get("denominator") is not None:
                    sec_num += int(srow["numerator"])
                    sec_den += int(srow["denominator"])

        p_status = combine_statuses(p_statuses)
        outcomes_val: int | float | None = (
            confirmed_outcomes if p_status in (CONFIRMED, PARTIAL) else None
        )
        spend_for_primary = total_spend if p_status == CONFIRMED else confirmed_spend
        ad_outcome_val = (
            per_ad_value_overrides[ad_id]
            if (eff_outcome_val is None and per_ad_value_overrides and ad_id in per_ad_value_overrides)
            else eff_outcome_val
        )
        p_val, p_status = _compute_primary_value(
            objective=objective,
            spend_used=spend_for_primary,
            outcomes=outcomes_val,
            primary_status=p_status,
            outcome_value_usd=ad_outcome_val,
            incentive_cost_usd=incentive_cost,
        )

        s_status = combine_statuses(s_statuses)
        if s_status in (CONFIRMED, PARTIAL):
            if sec_den > 0:
                s_val = clean_num(100.0 * sec_num / sec_den)
            else:
                s_val = None
                s_status = UNAVAILABLE
        else:
            s_val = None

        meets = evaluate_limit(float(s_val) if s_val is not None else None, sec_op, sec_limit)
        if s_status != CONFIRMED:
            # Output contract: meets_limit is null if evidence cannot establish pass/fail at cutoff
            if s_status in (PENDING, UNAVAILABLE):
                meets = None

        results.append(
            AdScopeMetrics(
                ad_id=ad_id,
                scope_id=scope_id,
                spend_usd=round(total_spend, 2),
                confirmed_spend_usd=round(confirmed_spend, 2),
                delivery_ids=[d["delivery_id"] for d in group_deliveries],
                outcomes=outcomes_val,
                primary_name=objective,
                primary_value=p_val,
                primary_status=p_status,
                secondary_name=req["secondary_metric"],
                secondary_value=s_val,
                secondary_status=s_status,
                meets_limit=meets,
                outcome_report_ids=out_ids,
                secondary_report_ids=sec_ids,
                caveats=caveats,
            )
        )

    provenance = {
        "delivery_ids": delivery_ids,
        "outcome_report_ids": [r["report_id"] for r in all_outcome_rows],
        "secondary_report_ids": [r["report_id"] for r in sec_rows],
    }
    return results, provenance
