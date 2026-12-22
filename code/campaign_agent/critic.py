"""Conditional batch LLM critic + bounded revision loop."""
from __future__ import annotations

import json
from typing import Any

from .batching import run_batched_stage
from .llm_client import LLMClient, stage_llm_budget
from .prompts import CRITIC_SYSTEM_PROMPT, get_critic_batch_messages, normalize_structure
from .strategist import run_strategist_for_case, snap_and_build_row
from .validator import validate_row_independently

_CRITIC_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["approve", "revise", "reject_to_baseline"]},
        "evidence_ok": {"type": "boolean"},
        "reasoning_ok": {"type": "boolean"},
        "decision_ok": {"type": "boolean"},
        "diff_feedback": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": ["verdict", "evidence_ok", "reasoning_ok", "decision_ok", "diff_feedback", "summary"],
    "additionalProperties": False,
}

_CRITIC_BATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "cases": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "verdict": {"type": "string", "enum": ["approve", "revise", "reject_to_baseline"]},
                    "evidence_ok": {"type": "boolean"},
                    "reasoning_ok": {"type": "boolean"},
                    "decision_ok": {"type": "boolean"},
                    "diff_feedback": {"type": "array", "items": {"type": "string"}},
                    "summary": {"type": "string"},
                },
                "required": ["case_id", "verdict", "evidence_ok", "reasoning_ok", "decision_ok", "diff_feedback", "summary"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["cases"],
    "additionalProperties": False,
}


def effective_critic_verdict(critic_obj: dict[str, Any] | None) -> str:
    """Enforce strict rule: effective verdict is approve iff verdict=='approve' and all three booleans hold."""
    if not critic_obj:
        return "unavailable"
    raw = str(critic_obj.get("verdict") or "revise")
    if raw == "approve":
        if bool(critic_obj.get("evidence_ok")) and bool(critic_obj.get("reasoning_ok")) and bool(critic_obj.get("decision_ok")):
            return "approve"
        return "revise"
    return raw if raw in ("revise", "reject_to_baseline") else "revise"


def should_invoke_critic(
    routing_flags: list[str],
    validator_problems: list[str],
    used_llm_strategist: bool,
    *,
    tier: str | None = None,
    claim_warnings: list[str] | None = None,
    has_creative_or_test: bool = False,
    alloc_differs_from_det: bool = False,
) -> bool:
    """Determine if independent critic review is required for a case."""
    if validator_problems or claim_warnings:
        return True
    if not used_llm_strategist:
        return False
    if tier in ("T1", "T2") or has_creative_or_test or alloc_differs_from_det:
        return True
    high_risk = {
        "outcome_caveat_text",
        "value_terms_in_question_text",
        "completed_ab_present",
        "no_supported_candidate",
    }
    return any(f in high_risk for f in routing_flags)


def run_critic_batch(
    *,
    client: LLMClient,
    audit_items: list[dict[str, Any]],
    batch_size: int = 5,
) -> dict[str, dict[str, Any]]:
    """Run batch critic (K=5) with strict JSON schema."""
    def _validate(cid: str, obj: dict[str, Any], raw_it: dict[str, Any]) -> tuple[bool, Any]:
        if str(obj.get("case_id")) != cid:
            return False, "case_id_mismatch"
        return True, obj

    return run_batched_stage(
        stage="critic",
        items=audit_items,
        batch_size=batch_size,
        build_messages=get_critic_batch_messages,
        json_schema=_CRITIC_BATCH_SCHEMA,
        schema_name="critic_batch_verdict",
        extract_items=lambda d: d.get("cases") if isinstance(d.get("cases"), list) else [],
        validate_item=_validate,
        client=client,
        id_key="case_id",
    )


def review_and_revise_case(
    *,
    store,
    client: LLMClient,
    ledger: dict[str, Any],
    row: dict[str, Any],
    routing_flags: list[str],
    scopes: list[dict[str, Any]],
    limits: list[dict[str, Any]],
    metrics,
    client_metrics,
    ads_by_id: dict[str, dict[str, Any]],
    ab_summaries: list[dict[str, Any]],
    case_spec: dict[str, Any],
    allowed_source_ids: set[str],
    caveat_labels: dict[str, str],
    used_llm_strategist: bool,
    max_revisions: int = 2,
    tier: str | None = None,
    claim_warnings: list[str] | None = None,
    has_creative_or_test: bool = False,
    alloc_differs_from_det: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run independent validation + conditional critic with <=2 bounded revisions and honest status."""
    req = store.request(row["case_id"])
    problems = validate_row_independently(
        store,
        row,
        allowed_source_ids=allowed_source_ids,
        case_spec=case_spec,
        caveat_labels=caveat_labels,
    )
    revisions_run = 0
    critic_result: dict[str, Any] | None = None
    fell_back_to_baseline = False
    critic_status = "not_required"

    for rev in range(max_revisions + 1):
        invoke = should_invoke_critic(
            routing_flags,
            problems,
            used_llm_strategist,
            tier=tier,
            claim_warnings=claim_warnings,
            has_creative_or_test=has_creative_or_test,
            alloc_differs_from_det=alloc_differs_from_det,
        )
        if not invoke and rev == 0:
            critic_status = "not_required"
            break

        if invoke and client.provider != "offline":
            critic_payload = {
                "case_id": req["case_id"],
                "validator_problems": problems,
                "claim_warnings": claim_warnings or [],
                "proposed_row": row,
                "evidence_ledger": ledger,
            }
            critic_parsed, _meta = client.chat_json(
                "critic",
                [
                    {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(normalize_structure(critic_payload), ensure_ascii=False)},
                ],
                json_schema=_CRITIC_SCHEMA,
                schema_name="critic_verdict",
                case_ids=[req["case_id"]],
                **stage_llm_budget("critic", getattr(client, "profile", None)),
            )
            if critic_parsed:
                critic_result = critic_parsed
                eff_v = effective_critic_verdict(critic_result)
            else:
                critic_result = None
                eff_v = "unavailable"
        elif invoke:
            eff_v = "unavailable"
        else:
            eff_v = "not_required"

        if eff_v == "unavailable" and not problems:
            critic_status = "unavailable_uncritiqued" if used_llm_strategist else "not_required"
            break

        needs_revision = bool(problems) or eff_v == "revise"
        reject_to_base = eff_v == "reject_to_baseline"

        if not needs_revision and not reject_to_base:
            critic_status = "revised_then_approved" if revisions_run > 0 else "approved"
            break

        if reject_to_base or rev >= max_revisions or client.provider == "offline":
            row, snap_meta = snap_and_build_row(
                store=store,
                req=req,
                scopes=scopes,
                limits=limits,
                metrics=metrics,
                client_metrics=client_metrics,
                ads_by_id=ads_by_id,
                ab_summaries=ab_summaries,
                case_spec=case_spec,
                allowed_source_ids=allowed_source_ids,
                caveat_labels=caveat_labels,
                proposal=None,
            )
            problems = snap_meta["validator_problems"]
            fell_back_to_baseline = True
            critic_status = "rejected_to_baseline"
            break

        diff = list(problems) + list((critic_result or {}).get("diff_feedback") or [])
        revisions_run += 1
        revised_prop, _ = run_strategist_for_case(
            client=client,
            ledger=ledger,
            revision_diff=diff,
            prior_plan={
                "allocations_json": row.get("allocations_json"),
                "creative_recommendations_json": row.get("creative_recommendations_json"),
                "comparisons_json": row.get("comparisons_json"),
                "rationale": row.get("rationale"),
            },
        )
        row, snap_meta = snap_and_build_row(
            store=store,
            req=req,
            scopes=scopes,
            limits=limits,
            metrics=metrics,
            client_metrics=client_metrics,
            ads_by_id=ads_by_id,
            ab_summaries=ab_summaries,
            case_spec=case_spec,
            allowed_source_ids=allowed_source_ids,
            caveat_labels=caveat_labels,
            proposal=revised_prop,
        )
        problems = snap_meta["validator_problems"]

    return row, {
        "validator_problems": problems,
        "revisions_run": revisions_run,
        "critic_verdict": critic_result,
        "effective_verdict": effective_critic_verdict(critic_result) if critic_result else critic_status,
        "critic_status": critic_status,
        "fell_back_to_baseline": fell_back_to_baseline,
    }
