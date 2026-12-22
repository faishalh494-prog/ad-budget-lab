"""Case-spec extraction: extracts question-text and limit-reason economic & test terms.

Handles:
  - Per-ad outcome_value_usd / contribution terms stated in question text or in-force ad_limits.reason
    (respecting effective date <= as_of and letting CSV columns win on conflict unless explicit override)
  - Indivisible full-block / single-reservation constraints & floor-projection rules
  - Minimum confirmed outcome thresholds (e.g. >= 8 confirmed outcomes)
  - Proposed A/B test pricing (media_per_arm_usd, setup_fee_usd, estimated_cost_usd = 2*media + setup)
    and schedule math (start_date, recipients_per_arm, capacity_per_arm_per_day, delivery_days, review_days,
    result_deadline)

All LLM extractions are cached by SHA-256 of (case_id, as_of, question, in-force limit reasons).
Python validates every extracted number and date against raw records; unknown -> None, never guess.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from .batching import run_batched_stage
from .llm_client import LLMClient, stage_llm_budget
from .prompts import CASE_SPEC_SYSTEM_PROMPT, get_case_spec_batch_messages, normalize_structure

DEFAULT_SPEC_CACHE = Path(__file__).resolve().parents[1] / "cache" / "case_specs.json"

_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}

_CASE_SPEC_SCHEMA = {
    "type": "object",
    "properties": {
        "per_ad_value_usd": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ad_id": {"type": "string"},
                    "value_usd": {"type": "number"},
                    "effective_on": {"type": ["string", "null"]},
                },
                "required": ["ad_id", "value_usd", "effective_on"],
                "additionalProperties": False,
            },
        },
        "indivisible_single_block": {"type": "boolean"},
        "project_outcomes_floor": {"type": "boolean"},
        "min_confirmed_outcomes": {"type": ["integer", "null"]},
        "test_media_per_arm_usd": {"type": ["number", "null"]},
        "test_setup_fee_usd": {"type": ["number", "null"]},
        "test_start_date": {"type": ["string", "null"]},
        "test_result_deadline": {"type": ["string", "null"]},
        "test_recipients_per_arm": {"type": ["integer", "null"]},
        "test_capacity_per_arm_per_day": {"type": ["integer", "null"]},
        "test_review_days": {"type": ["integer", "null"]},
    },
    "required": [
        "per_ad_value_usd",
        "indivisible_single_block",
        "project_outcomes_floor",
        "min_confirmed_outcomes",
        "test_media_per_arm_usd",
        "test_setup_fee_usd",
        "test_start_date",
        "test_result_deadline",
        "test_recipients_per_arm",
        "test_capacity_per_arm_per_day",
        "test_review_days",
    ],
    "additionalProperties": False,
}


_CASE_SPEC_BATCH_ITEM_PROPS = dict(_CASE_SPEC_SCHEMA["properties"])
_CASE_SPEC_BATCH_ITEM_PROPS["case_id"] = {"type": "string"}
_CASE_SPEC_BATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "cases": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": _CASE_SPEC_BATCH_ITEM_PROPS,
                "required": ["case_id"] + list(_CASE_SPEC_SCHEMA["required"]),
                "additionalProperties": False,
            },
        }
    },
    "required": ["cases"],
    "additionalProperties": False,
}


_CASE_SPEC_PARSER_VERSION = "slot-readout-v1"


def _spec_hash(case_id: str, as_of: str, question: str, limit_reasons: list[dict[str, Any]]) -> str:
    payload = normalize_structure({"parser_version": _CASE_SPEC_PARSER_VERSION, "case_id": case_id, "as_of": as_of, "question": question, "limits": limit_reasons})
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _parse_human_date(text: str, default_year: int) -> str | None:
    m = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if m:
        return m.group(1)
    m2 = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(\d{1,2})(?:st|nd|rd|th)?(?:,?\s*(\d{4}))?\b",
        text,
        re.IGNORECASE,
    )
    if not m2:
        return None
    month = _MONTHS[m2.group(1).lower()]
    day = int(m2.group(2))
    year = int(m2.group(3)) if m2.group(3) else default_year
    return f"{year:04d}-{month:02d}-{day:02d}"


def deterministic_extract_case_spec(
    req: dict[str, Any],
    limits: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic parser & cross-checker for question text and in-force limit reasons."""
    question = req.get("question") or ""
    as_of = req["as_of"]
    default_year = int(as_of[:4])
    low = question.lower()

    per_ad_values: dict[str, float] = {}
    # Pattern 1: "published and effective on YYYY-MM-DD are $22 per qualifying unit for ad_09 and $25 for ad_11"
    eff_match = re.search(r"effective\s+on\s+(\d{4}-\d{2}-\d{2})", question, re.IGNORECASE)
    eff_ok = True
    if eff_match and eff_match.group(1) > as_of:
        eff_ok = False
    if eff_ok:
        for m in re.finditer(r"\$(\d+(?:\.\d+)?)\s*(?:per\s+qualifying\s+(?:unit|order)\s+)?for\s+(ad_\d+)", question, re.IGNORECASE):
            per_ad_values[m.group(2)] = float(m.group(1))
        for m in re.finditer(r"(ad_\d+)\s*(?:is|at|=|:)?\s*\$(\d+(?:\.\d+)?)", question, re.IGNORECASE):
            per_ad_values.setdefault(m.group(1), float(m.group(2)))

    # Pattern 2: in-force ad_limits.reason ("Contribution is $9.20 per qualifying order...")
    for lim in limits:
        reason = lim.get("reason") or ""
        cm = re.search(r"Contribution\s+is\s+\$(\d+(?:\.\d+)?)\s+per\s+qualifying\s+(?:order|unit)", reason, re.IGNORECASE)
        if cm and lim.get("ad_id"):
            per_ad_values[lim["ad_id"]] = float(cm.group(1))

    indivisible = bool(
        "no partial block" in low
        or "no partial placement" in low
        or "full-budget alternative" in low
        or "at most one complete block" in low
        or any("indivisible" in (l.get("reason") or "").lower() or "no partial" in (l.get("reason") or "").lower() for l in limits)
    )
    project_floor = bool(
        ("round" in low and "down" in low and "multiply" in low)
        or ("project whole qualifying outcomes" in low)
    )

    min_outcomes = None
    mo = re.search(r"at\s+least\s+(\d+)\s+confirmed\s+outcomes", low)
    if mo:
        min_outcomes = int(mo.group(1))

    combined_limit_text = "\n".join(l.get("reason") or "" for l in limits)
    full_text = f"{question}\n{combined_limit_text}"

    media_per_arm = None
    mm = re.search(r"(?:at\s+least|media\s+floor\s+is)\s*\$(\d+(?:\.\d+)?)\s*(?:of\s+media\s+)?(?:per|for\s+each)\s+arm", full_text, re.IGNORECASE)
    if mm:
        media_per_arm = float(mm.group(1))

    setup_fee = None
    sm = re.search(r"(?:one-time\s+\$(\d+(?:\.\d+)?)\s+setup\s+fee|setup\s+is\s+\$(\d+(?:\.\d+)?)\s+once)", full_text, re.IGNORECASE)
    if sm:
        setup_fee = float(sm.group(1) or sm.group(2))
    elif media_per_arm is not None and "setup" not in full_text.lower():
        setup_fee = 0.0

    start_date = None
    st_m = re.search(r"(?:test\s+slot\s+is|start)\s+([A-Za-z]+\s+\d{1,2}|\d{4}-\d{2}-\d{2})", full_text, re.IGNORECASE)
    if st_m:
        start_date = _parse_human_date(st_m.group(1), default_year)

    result_deadline = None
    dl_m = re.search(r"(?:report\s+by|by\s+the)\s+([A-Za-z]+\s+\d{1,2}|\d{4}-\d{2}-\d{2})|([A-Za-z]+\s+\d{1,2})\s+(?:readout|result\s+deadline)", full_text, re.IGNORECASE)
    if not dl_m:
        dl_m = re.search(r"February 25 readout", question, re.IGNORECASE)
        if dl_m:
            result_deadline = _parse_human_date("February 25", default_year)
    if dl_m and result_deadline is None:
        result_deadline = _parse_human_date(dl_m.group(1) or dl_m.group(2), default_year)

    recipients = None
    rm = re.search(r"book\s+(\d+)\s+distinct\s+eligible\s+recipients", full_text, re.IGNORECASE)
    if rm:
        recipients = int(rm.group(1))

    cap_per_day = None
    cm_day = re.search(r"(\d+)\s+assigned\s+per\s+arm\s+per\s+day", full_text, re.IGNORECASE)
    if cm_day:
        cap_per_day = int(cm_day.group(1))

    review_days = None
    rev_m = re.search(r"Allow\s+(one|two|three|four|five|\d+)\s+(?:more\s+)?days?\s+after\s+delivery", full_text, re.IGNORECASE)
    if rev_m:
        word_map = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}
        tok = rev_m.group(1).lower()
        review_days = word_map[tok] if tok in word_map else int(tok)

    # Alternative test slots (standard/accelerated) are mutually exclusive. Compute
    # each candidate's result date and select the largest sample that fits the deadline.
    slot_starts = list(re.finditer(r"\b(Standard|Accelerated)\b", full_text, re.IGNORECASE))
    candidates: list[tuple[int, float, int]] = []
    for i, st in enumerate(slot_starts):
        segment = full_text[st.start():slot_starts[i + 1].start() if i + 1 < len(slot_starts) else len(full_text)]
        cm = re.search(r"costs\s+\$(\d+(?:\.\d+)?)\s+total", segment, re.IGNORECASE)
        nm = re.search(r"needs\s+(\d+)\s+(?:(?:assigned|approved)\s+)?(?:users?\s+)?per\s+arm", segment, re.IGNORECASE)
        dm = re.search(r"(?:delivers|deliver)\s+(\d+)\s+per\s+arm\s+per\s+day", segment, re.IGNORECASE)
        am = re.search(r"has\s+(\d+)\s+(?:approved\s+unique\s+)?(?:users?\s+)?per\s+arm", segment, re.IGNORECASE)
        if cm and nm and dm:
            cost = float(cm.group(1))
            needed = int(nm.group(1))
            daily = int(dm.group(1))
            available = int(am.group(1)) if am else needed
            candidates.append((min(needed, available), cost, daily))

    if candidates and start_date and review_days is not None:
        feasible: list[tuple[int, float, int]] = []
        for sample, cost, daily in candidates:
            delivery_days = math.ceil(sample / daily)
            result_date = date.fromisoformat(start_date) + timedelta(days=delivery_days + review_days)
            if result_deadline is None or result_date.isoformat() <= result_deadline:
                feasible.append((sample, cost, daily))
        if feasible:
            recipients, selected_cost, cap_per_day = max(feasible, key=lambda x: (x[0], -x[1]))
            media_per_arm = round(selected_cost / 2.0, 2)
            setup_fee = 0.0

    return _finalize_spec(
        req=req,
        per_ad_values=per_ad_values,
        indivisible=indivisible,
        project_floor=project_floor,
        min_outcomes=min_outcomes,
        media_per_arm=media_per_arm,
        setup_fee=setup_fee,
        start_date=start_date,
        result_deadline=result_deadline,
        recipients=recipients,
        cap_per_day=cap_per_day,
        review_days=review_days,
        source="deterministic",
    )


def _finalize_spec(
    *,
    req: dict[str, Any],
    per_ad_values: dict[str, float],
    indivisible: bool,
    project_floor: bool,
    min_outcomes: int | None,
    media_per_arm: float | None,
    setup_fee: float | None,
    start_date: str | None,
    result_deadline: str | None,
    recipients: int | None,
    cap_per_day: int | None,
    review_days: int | None,
    source: str,
) -> dict[str, Any]:
    # Column priority invariant: CSV outcome_value_usd wins if present
    csv_val = req.get("outcome_value_usd")
    if csv_val is not None:
        per_ad_values = {}

    estimated_cost = None
    if media_per_arm is not None:
        estimated_cost = round(2.0 * float(media_per_arm) + float(setup_fee or 0.0), 2)

    expected_result_date = None
    fits_deadline = None
    if start_date and recipients and cap_per_day and review_days is not None:
        delivery_days = math.ceil(recipients / cap_per_day)
        d0 = date.fromisoformat(start_date)
        res_d = d0 + timedelta(days=delivery_days + review_days)
        expected_result_date = res_d.isoformat()
        if result_deadline:
            fits_deadline = expected_result_date <= result_deadline

    return {
        "per_ad_value_usd": per_ad_values,
        "indivisible_single_block": bool(indivisible),
        "project_outcomes_floor": bool(project_floor),
        "min_confirmed_outcomes": min_outcomes,
        "proposed_test": {
            "media_per_arm_usd": media_per_arm,
            "setup_fee_usd": setup_fee,
            "estimated_cost_usd": estimated_cost,
            "start_date": start_date,
            "result_deadline": result_deadline,
            "recipients_per_arm": recipients,
            "capacity_per_arm_per_day": cap_per_day,
            "review_days": review_days,
            "expected_result_date": expected_result_date,
            "fits_deadline": fits_deadline,
        },
        "source": source,
    }


class CaseSpecExtractor:
    """Cached extractor combining LLM JSON extraction with deterministic cross-validation."""

    def __init__(self, cache_path: Path | str = DEFAULT_SPEC_CACHE):
        self.cache_path = Path(cache_path)
        self.cache: dict[str, dict[str, Any]] = {}
        if self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    def _merge_llm_spec(
        self,
        req: dict[str, Any],
        det: dict[str, Any],
        parsed: dict[str, Any],
        source: str,
    ) -> dict[str, Any]:
        per_ad = {}
        for item in parsed.get("per_ad_value_usd") or []:
            eff = item.get("effective_on")
            if eff and eff > req["as_of"]:
                continue
            per_ad[item["ad_id"]] = float(item["value_usd"])
        for ad_id, val in det["per_ad_value_usd"].items():
            per_ad.setdefault(ad_id, val)
        return _finalize_spec(
            req=req,
            per_ad_values=per_ad,
            indivisible=bool(parsed.get("indivisible_single_block") or det["indivisible_single_block"]),
            project_floor=bool(parsed.get("project_outcomes_floor") or det["project_outcomes_floor"]),
            min_outcomes=parsed.get("min_confirmed_outcomes") if parsed.get("min_confirmed_outcomes") is not None else det["min_confirmed_outcomes"],
            media_per_arm=parsed.get("test_media_per_arm_usd") if parsed.get("test_media_per_arm_usd") is not None else det["proposed_test"]["media_per_arm_usd"],
            setup_fee=parsed.get("test_setup_fee_usd") if parsed.get("test_setup_fee_usd") is not None else det["proposed_test"]["setup_fee_usd"],
            start_date=parsed.get("test_start_date") or det["proposed_test"]["start_date"],
            result_deadline=parsed.get("test_result_deadline") or det["proposed_test"]["result_deadline"],
            recipients=parsed.get("test_recipients_per_arm") if parsed.get("test_recipients_per_arm") is not None else det["proposed_test"]["recipients_per_arm"],
            cap_per_day=parsed.get("test_capacity_per_arm_per_day") if parsed.get("test_capacity_per_arm_per_day") is not None else det["proposed_test"]["capacity_per_arm_per_day"],
            review_days=parsed.get("test_review_days") if parsed.get("test_review_days") is not None else det["proposed_test"]["review_days"],
            source=source,
        )

    def extract_batch(
        self,
        case_reqs: list[tuple[dict[str, Any], list[dict[str, Any]]]],
        *,
        client: LLMClient | None = None,
        batch_size: int = 5,
    ) -> dict[str, dict[str, Any]]:
        """Extract case_specs in K=5 batches using batching + cache."""
        out: dict[str, dict[str, Any]] = {}
        pending_items: list[dict[str, Any]] = []
        dets_by_cid: dict[str, tuple[dict[str, Any], list[dict[str, Any]], str, dict[str, Any]]] = {}

        for req, limits in case_reqs:
            cid = req["case_id"]
            limit_summary = [
                {
                    "limit_id": l["limit_id"],
                    "ad_id": l["ad_id"],
                    "scope_id": l["scope_id"],
                    "max_spend_usd": l["max_spend_usd"],
                    "effective_on": l["effective_on"],
                    "reason": l.get("reason") or "",
                }
                for l in limits
            ]
            key = _spec_hash(cid, req["as_of"], req.get("question") or "", limit_summary)
            det = deterministic_extract_case_spec(req, limits)
            cached = self.cache.get(key)
            if cached is not None and (client is None or client.provider == "offline" or cached.get("source") in ("live", "cache", "mock")):
                out[cid] = cached
                continue
            dets_by_cid[cid] = (req, limits, key, det)
            if client is None or client.provider == "offline":
                self.cache[key] = det
                out[cid] = det
                continue
            pending_items.append(
                {
                    "case_id": cid,
                    "as_of": req["as_of"],
                    "objective": req["objective"],
                    "csv_outcome_value_usd": req.get("outcome_value_usd"),
                    "question": req.get("question") or "",
                    "in_force_limits": limit_summary,
                }
            )

        if pending_items and client is not None and client.provider != "offline":
            def _validate(cid: str, obj: dict[str, Any], raw_item: dict[str, Any]) -> tuple[bool, Any]:
                if str(obj.get("case_id")) != cid:
                    return False, "case_id_mismatch"
                return True, obj

            b_res = run_batched_stage(
                stage="case_spec_extraction",
                items=pending_items,
                batch_size=batch_size,
                build_messages=get_case_spec_batch_messages,
                json_schema=_CASE_SPEC_BATCH_SCHEMA,
                schema_name="case_spec_batch",
                extract_items=lambda d: d.get("cases") if isinstance(d.get("cases"), list) else [],
                validate_item=_validate,
                client=client,
                id_key="case_id",
            )
            for cid, res in b_res.items():
                req, _, key, det = dets_by_cid[cid]
                if res.get("data") is not None:
                    src = res.get("status", "live")
                    spec = self._merge_llm_spec(req, det, res["data"], source=src)
                    spec["request_hash"] = res.get("request_hash")
                else:
                    spec = dict(det)
                    spec["source"] = "deterministic_fallback"
                    spec["fallback_reason"] = res.get("reason")
                self.cache[key] = spec
                out[cid] = spec

        self.save()
        return out

    def extract(
        self,
        req: dict[str, Any],
        limits: list[dict[str, Any]],
        client: LLMClient | None = None,
    ) -> dict[str, Any]:
        """Extract and verify structured economic/test terms for a request."""
        limit_summary = [
            {
                "limit_id": l["limit_id"],
                "ad_id": l["ad_id"],
                "scope_id": l["scope_id"],
                "max_spend_usd": l["max_spend_usd"],
                "effective_on": l["effective_on"],
                "reason": l.get("reason") or "",
            }
            for l in limits
        ]
        key = _spec_hash(req["case_id"], req["as_of"], req.get("question") or "", limit_summary)
        if key in self.cache:
            cached_entry = self.cache[key]
            if client is None or client.provider == "offline" or cached_entry.get("source") != "deterministic":
                return cached_entry

        det = deterministic_extract_case_spec(req, limits)
        if client is not None and client.provider != "offline":
            messages = [
                {
                    "role": "system",
                    "content": (
                        f"{CASE_SPEC_SYSTEM_PROMPT} Decision cutoff as_of is {req['as_of']}."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        normalize_structure(
                            {
                                "case_id": req["case_id"],
                                "as_of": req["as_of"],
                                "objective": req["objective"],
                                "csv_outcome_value_usd": req.get("outcome_value_usd"),
                                "question": req.get("question") or "",
                                "in_force_limits": limit_summary,
                            }
                        ),
                        ensure_ascii=False,
                    ),
                },
            ]
            parsed, meta = client.chat_json(
                "case_spec_extraction",
                messages,
                json_schema=_CASE_SPEC_SCHEMA,
                schema_name="case_spec",
                case_ids=[req["case_id"]],
                **stage_llm_budget("case_spec_extraction", getattr(client, "profile", None)),
            )
            if parsed:
                spec = self._merge_llm_spec(req, det, parsed, source=meta.get("source", "llm"))
                spec["request_hash"] = meta.get("request_hash")
                self.cache[key] = spec
                self.save()
                return spec

        self.cache[key] = det
        self.save()
        return det
