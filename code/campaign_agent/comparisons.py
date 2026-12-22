"""Deterministic A/B comparison arm computation and proposed-test builder."""
from __future__ import annotations

from collections import defaultdict
from typing import Any

from .config import CONFIRMED, PENDING, UNAVAILABLE
from .datastore import DataStore
from .evidence_classifier import CaveatClassifier, _deterministic_caveat_heuristic
from .metrics import clean_num, combine_statuses, evaluate_limit, latest_by_key, snapshot_status


def summarize_ab_comparisons(
    store: DataStore,
    req: dict[str, Any],
    delivery_ids: list[str],
    caveat_classifier: CaveatClassifier | None = None,
) -> list[dict[str, Any]]:
    """Compute exact per-arm primary & secondary results for all A/B comparisons visible at as_of."""
    as_of = req["as_of"]
    seed_rows = store.ab_rows(delivery_ids, as_of)
    comp_ids = sorted({r["comparison_id"] for r in seed_rows})
    if not comp_ids:
        return []

    all_ab_rows = store.ab_comparison_rows(comp_ids, as_of)
    all_arm_dids = sorted({r["delivery_id"] for r in all_ab_rows})

    # Fetch delivery spend, outcome reports, secondary reports gated by as_of
    deliveries_by_id: dict[str, dict[str, Any]] = {}
    if all_arm_dids:
        placeholders = ",".join("?" * len(all_arm_dids))
        d_rows = store._query(
            "delivery",
            f"SELECT * FROM delivery_report WHERE delivery_id IN ({placeholders}) AND delivery_date <= ?",
            (*all_arm_dids, as_of),
        )
        deliveries_by_id = {d["delivery_id"]: d for d in d_rows}

    out_rows = [
        r
        for r in store.outcome_reports(all_arm_dids, as_of)
        if r["stage"] == "outcome" and r["event"] == req["success_event"]
    ]
    latest_out = latest_by_key(out_rows, lambda r: r["delivery_id"])
    sec_rows = store.secondary_reports(all_arm_dids, req["secondary_metric"], as_of)
    latest_sec = latest_by_key(sec_rows, lambda r: r["delivery_id"])

    by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in all_ab_rows:
        by_comp[row["comparison_id"]].append(row)

    summaries: list[dict[str, Any]] = []
    for cid, rows in sorted(by_comp.items()):
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_arm[r["arm_id"]].append(r)

        arm_details: list[dict[str, Any]] = []
        changed_texts: list[str] = []
        held_texts: list[str] = []
        assignment_flags: list[str] = []

        for arm_id, arows in sorted(by_arm.items()):
            arm_dids = [a["delivery_id"] for a in arows if a["delivery_id"] in deliveries_by_id]
            total_spend = sum(float(deliveries_by_id[d]["spend_usd"]) for d in arm_dids)
            p_sts, s_sts = [], []
            conf_outcomes, conf_spend = 0, 0.0
            sec_num, sec_den = 0, 0
            out_rids, sec_rids = [], []

            for did in arm_dids:
                orow = latest_out.get(did)
                pst = snapshot_status(orow, as_of, "count")
                if orow is not None:
                    out_rids.append(orow["report_id"])
                    md = orow.get("measurement_definition") or ""
                    if md and pst == CONFIRMED:
                        lbl = (
                            caveat_classifier.get_label("outcome", md) if caveat_classifier else None
                        ) or _deterministic_caveat_heuristic("outcome", md)
                        if lbl in ("still_open", "placeholder", "provisional"):
                            pst = PENDING
                        elif lbl in ("superseded", "contaminated"):
                            pst = UNAVAILABLE
                    if pst == CONFIRMED:
                        conf_outcomes += int(orow["count"])
                        conf_spend += float(deliveries_by_id[did]["spend_usd"])
                p_sts.append(pst)

                srow = latest_sec.get(did)
                sst = snapshot_status(srow, as_of, "numerator")
                s_sts.append(sst)
                if srow is not None:
                    sec_rids.append(srow["report_id"])
                    if sst == CONFIRMED and srow.get("denominator"):
                        sec_num += int(srow["numerator"])
                        sec_den += int(srow["denominator"])

            for a in arows:
                if a.get("changed_element"):
                    changed_texts.append(a["changed_element"])
                if a.get("held_fixed"):
                    held_texts.append(a["held_fixed"])
                am = a.get("assignment_method") or ""
                if am:
                    lbl = (caveat_classifier.get_label("ab", am) if caveat_classifier else None) or _deterministic_caveat_heuristic("ab", am)
                    if lbl != "clean_randomized":
                        assignment_flags.append(f"{arm_id}:{lbl}")

            p_st = combine_statuses(p_sts)
            s_st = combine_statuses(s_sts)
            cpo = clean_num(conf_spend / conf_outcomes) if (p_st == CONFIRMED and conf_outcomes > 0) else None
            sec_rate = clean_num(100.0 * sec_num / sec_den) if (s_st == CONFIRMED and sec_den > 0) else None
            meets = evaluate_limit(float(sec_rate) if sec_rate is not None else None, req["secondary_operator"], float(req["secondary_limit_pct"]))

            arm_details.append(
                {
                    "arm_id": arm_id,
                    "delivery_ids": arm_dids,
                    "spend_usd": clean_num(conf_spend if p_st != CONFIRMED else total_spend),
                    "outcomes": conf_outcomes if p_st == CONFIRMED else None,
                    "cost_per_outcome_usd": cpo,
                    "primary_status": p_st,
                    "secondary_rate_pct": sec_rate,
                    "secondary_counts": f"{sec_num}/{sec_den}" if sec_den else None,
                    "secondary_status": s_st,
                    "meets_limit": meets,
                    "report_ids": out_rids + sec_rids,
                }
            )

        summaries.append(
            {
                "comparison_id": cid,
                "arms": [a["arm_id"] for a in arm_details],
                "arm_details": arm_details,
                "varied_notes": sorted(set(changed_texts)),
                "held_fixed_notes": sorted(set(held_texts)),
                "assignment_caveats": sorted(set(assignment_flags)),
            }
        )
    return summaries


def build_deterministic_analyzed_comparisons(
    ab_summaries: list[dict[str, Any]],
    req: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build schema-valid analyzed comparison objects grounded in exact arm counts."""
    entries: list[dict[str, Any]] = []
    op = req["secondary_operator"]
    lim = clean_num(float(req["secondary_limit_pct"]))
    sec_name = req["secondary_metric"]

    for comp in ab_summaries:
        arm_parts = []
        for a in comp["arm_details"]:
            p_desc = (
                f"${a['cost_per_outcome_usd']}/outcome ({a['outcomes']} outcomes on ${a['spend_usd']})"
                if a["cost_per_outcome_usd"] is not None
                else f"primary {a['primary_status']}"
            )
            s_desc = (
                f"{a['secondary_rate_pct']}% {sec_name} ({a['secondary_counts']}, "
                f"{'meets' if a['meets_limit'] else 'fails'} {op}{lim}%)"
                if a["secondary_rate_pct"] is not None
                else f"{sec_name} {a['secondary_status']}"
            )
            arm_parts.append(f"{a['arm_id']} [{','.join(a['delivery_ids'])}]: {p_desc}; {s_desc}")

        caveat_note = f" Caveats: {', '.join(comp['assignment_caveats'])}." if comp["assignment_caveats"] else ""
        finding = "; ".join(arm_parts) + "." + caveat_note
        varied = comp["varied_notes"][:2] if comp["varied_notes"] else ["creative/placement variant"]
        held = comp["held_fixed_notes"][:2] if comp["held_fixed_notes"] else ["audience, placement, offer"]
        entries.append(
            {
                "status": "analyzed",
                "comparison_id": comp["comparison_id"],
                "arms": comp["arms"],
                "varied": varied,
                "held_fixed": held,
                "finding": finding,
            }
        )
    return entries


def build_proposed_test_entry(
    req: dict[str, Any],
    case_spec: dict[str, Any],
    unallocated_budget_usd: float,
) -> dict[str, Any] | None:
    """Construct a schema-valid proposed test comparison when case_spec carries test terms."""
    pt = (case_spec or {}).get("proposed_test") or {}
    est_cost = pt.get("estimated_cost_usd")
    if est_cost is None and not pt.get("result_deadline"):
        return None

    op = req["secondary_operator"]
    lim = clean_num(float(req["secondary_limit_pct"]))
    entry: dict[str, Any] = {
        "status": "proposed",
        "comparison_id": None,
        "arms": ["current control", "proposed variant"],
        "varied": ["targeted copy/creative element from request"],
        "held_fixed": ["audience", "placement", "offer", "equal arm spend"],
        "decision_rule": (
            f"Switch if treatment improves {req['objective']} while keeping {req['secondary_metric']} "
            f"{op} {lim}% after both arms settle."
        ),
    }
    if est_cost is not None:
        entry["estimated_cost_usd"] = clean_num(float(est_cost))
        entry["available_for_test_usd"] = clean_num(float(unallocated_budget_usd))
        entry["fits_budget"] = float(unallocated_budget_usd) + 1e-9 >= float(est_cost)
    if pt.get("fits_deadline") is not None:
        entry["fits_deadline"] = bool(pt["fits_deadline"])
    return entry
