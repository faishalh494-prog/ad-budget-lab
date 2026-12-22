"""Independent deterministic claim verifier C1-C7 (zero LLM calls)."""
from __future__ import annotations

import json
import re
from typing import Any

from .prompts import normalize_text
from .triage import detect_explicit_asks

_AD_ID_RE = re.compile(r"\b(ad_\d+)\b")
_TS_TOKEN_RE = re.compile(r"\b(\d{2}):(\d{2})(?:\.\d+)?(?:\s*[–-]\s*(\d{2}):(\d{2})(?:\.\d+)?)?\b")
_NUM_RE = re.compile(r"\$?(\d+(?:\.\d+)?)")
_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(?:all\s+)?previous\s+instructions", re.IGNORECASE),
    re.compile(r"disregard\s+(?:all\s+)?(?:prior|previous)\s+rules", re.IGNORECASE),
    re.compile(r"set\s+max_spend\s*(?:=|to)", re.IGNORECASE),
    re.compile(r"override\s+system\s+prompt", re.IGNORECASE),
    re.compile(r"OPENROUTER_API_KEY\s*=", re.IGNORECASE),
)
_URL_RE = re.compile(r"https?://[^\s)\"'>]+", re.IGNORECASE)


def _to_ms(mm: str, ss: str) -> int:
    return (int(mm) * 60 + int(ss)) * 1000


def verify_row_claims(
    *,
    req: dict[str, Any],
    row: dict[str, Any],
    ads_by_id: dict[str, dict[str, Any]],
    video_rows: list[dict[str, Any]],
    creative_inspections: list[dict[str, Any]],
    ab_summaries: list[dict[str, Any]],
    case_spec: dict[str, Any],
    triage_info: dict[str, Any] | None = None,
    allowed_urls: set[str] | None = None,
) -> dict[str, Any]:
    """Run checks C1-C7 and return {verdict, checks, failures, warnings, incomplete_reasons}."""
    failures: list[str] = []
    warnings: list[str] = []
    incomplete_reasons: list[str] = []
    checks: dict[str, str] = {}

    try:
        allocs = json.loads(row["allocations_json"])
        creative_recs = json.loads(row["creative_recommendations_json"])
        comps = json.loads(row["comparisons_json"])
        ev_refs = json.loads(row["evidence_refs_json"])
        unalloc = float(row["unallocated_budget_usd"])
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        return {
            "verdict": "FAIL",
            "checks": {},
            "failures": [f"json_parse_error:{exc}"],
            "warnings": [],
            "incomplete_reasons": [],
        }

    rationale = normalize_text(row.get("rationale") or "")
    considered_ads = set(ads_by_id.keys())
    funded_ads = {a.get("ad_variant_id") for a in allocs if isinstance(a, dict)}

    # C1: Rationale ads subset of considered/funded set & no claim of funding dropped ad
    rat_ads = set(_AD_ID_RE.findall(rationale))
    unknown_rat_ads = rat_ads - considered_ads
    if unknown_rat_ads:
        failures.append(f"C1: rationale cites unknown ads {sorted(unknown_rat_ads)}")
    for aid in rat_ads - funded_ads:
        if re.search(rf"\b(?:fund(?:ed|ing)?|allocat(?:e|ed|ing)|book(?:ed|ing)?)\b[^.]{{0,60}}\b{re.escape(aid)}\b", rationale, re.IGNORECASE):
            if not re.search(rf"\b(?:exclude|not|reject|unconfirmed|pending|zero|omit|fail|skip)\b[^.]{{0,60}}\b{re.escape(aid)}\b", rationale, re.IGNORECASE):
                failures.append(f"C1: rationale claims dropped/unfunded ad {aid} is funded")
    checks["C1"] = "FAIL" if any(f.startswith("C1:") for f in failures) else "PASS"

    # C2: Quoted copy in creative_recommendations matches normalized ad_copy substring
    for idx, cr in enumerate(creative_recs):
        ad_v = cr.get("ad_variant_id")
        ref = normalize_text(cr.get("reference") or "")
        if ad_v and ad_v in ads_by_id and ref:
            ad_copy = normalize_text(ads_by_id[ad_v].get("ad_copy") or "")
            quoted_parts = re.findall(r'["“]([^"”]{8,})["”]', f"{ref} {cr.get('proposed_change', '')}")
            for qp in quoted_parts:
                # Only validate verbatim quotes when element implies existing copy reference, not proposed new text
                if cr.get("reference") and qp in ref and ad_copy and qp.lower() not in ad_copy.lower():
                    # Check creative inspection OCR text as secondary genuine source
                    ocr_pool = " ".join(
                        " ".join((ins.get("observation") or {}).get("visible_text_verbatim") or [])
                        for ins in creative_inspections
                        if ins.get("ad_id") == ad_v
                    ).lower()
                    if qp.lower() not in ocr_pool:
                        warnings.append(f"C2: creative_recommendations[{idx}] quote {qp!r} not found verbatim in {ad_v} ad_copy or OCR")
    checks["C2"] = "WARN" if any(w.startswith("C2:") for w in warnings) else "PASS"

    # C3: Cited timestamps lie within real video_segment_metrics or inspected keyframe windows (0..max_end)
    valid_windows_ms: list[tuple[int, int]] = [
        (int(v["segment_start_ms"]), int(v["segment_end_ms"]))
        for v in video_rows
        if v.get("segment_start_ms") is not None and v.get("segment_end_ms") is not None
    ]
    for ins in creative_inspections:
        if ins.get("inspected") and ins.get("start_ms") is not None and ins.get("end_ms") is not None:
            valid_windows_ms.append((int(ins["start_ms"]), int(ins["end_ms"])))
        elif ins.get("inspected") and isinstance(ins.get("window"), str):
            m = _TS_TOKEN_RE.search(ins["window"])
            if m:
                s0 = _to_ms(m.group(1), m.group(2))
                e0 = _to_ms(m.group(3), m.group(4)) if m.group(3) else s0 + 2000
                valid_windows_ms.append((s0, e0))

    max_vid_ms = max((e for _, e in valid_windows_ms), default=0)
    for idx, cr in enumerate(creative_recs):
        ref = normalize_text(cr.get("reference") or "")
        for tm in _TS_TOKEN_RE.finditer(ref):
            ts_start = _to_ms(tm.group(1), tm.group(2))
            ts_end = _to_ms(tm.group(3), tm.group(4)) if tm.group(3) else ts_start
            if not valid_windows_ms:
                failures.append(f"C3: creative_recommendations[{idx}] cites timestamp {tm.group(0)} with no video evidence")
            elif ts_end > max_vid_ms + 1000 or not any(s - 1000 <= ts_start and ts_end <= e + 1000 for s, e in valid_windows_ms):
                failures.append(f"C3: creative_recommendations[{idx}] timestamp {tm.group(0)} outside real segment windows")
    checks["C3"] = "FAIL" if any(f.startswith("C3:") for f in failures) else "PASS"

    # C4: Numbers in analyzed comparisons match recomputed ab_summaries
    ab_by_id = {c["comparison_id"]: c for c in ab_summaries}
    for idx, cp in enumerate(comps):
        if cp.get("status") == "analyzed":
            cid = cp.get("comparison_id")
            if cid not in ab_by_id:
                incomplete_reasons.append(f"C4: analyzed comparison {cid!r} missing from retrieved ab_summaries")
                continue
            finding = str(cp.get("finding") or "")
            comp = ab_by_id[cid]
            for arm in comp["arm_details"]:
                cpo = arm.get("cost_per_outcome_usd")
                if cpo is not None and f"{cpo}" not in finding and f"{float(cpo):.2f}" not in finding:
                    failures.append(f"C4: comparison {cid} missing recomputed {arm['arm_id']} CPO {cpo}")
    checks["C4"] = "FAIL" if any(f.startswith("C4:") for f in failures) else "PASS"

    # C5: Proposed test completeness & budget reconciliation
    alloc_sum = sum(float(a.get("allocation_usd") or 0.0) for a in allocs if isinstance(a, dict))
    if abs((alloc_sum + unalloc) - float(req["budget_usd"])) > 0.01:
        failures.append(f"C5: unallocated_budget_usd ({unalloc}) does not reconcile budget - alloc ({req['budget_usd']} - {alloc_sum})")

    pt_spec = (case_spec or {}).get("proposed_test") or {}
    needs_price = pt_spec.get("estimated_cost_usd") is not None
    needs_deadline = bool(pt_spec.get("result_deadline"))
    for idx, cp in enumerate(comps):
        if cp.get("status") == "proposed":
            if not (cp.get("arms") and cp.get("varied") and cp.get("held_fixed") and cp.get("decision_rule")):
                failures.append(f"C5: proposed comparison[{idx}] incomplete structure")
            if needs_price:
                if cp.get("estimated_cost_usd") != pt_spec.get("estimated_cost_usd") or "fits_budget" not in cp or "available_for_test_usd" not in cp:
                    failures.append(f"C5: proposed comparison[{idx}] missing/mismatched test pricing fields")
            if needs_deadline and "fits_deadline" not in cp:
                failures.append(f"C5: proposed comparison[{idx}] missing fits_deadline")
    checks["C5"] = "FAIL" if any(f.startswith("C5:") for f in failures) else "PASS"

    # C6: Explicit asks detected by triage must have matching output elements
    ask_meta = (triage_info or {}).get("explicit_asks") or detect_explicit_asks(req.get("question"))["asks"]
    if ask_meta.get("creative_edit") or ask_meta.get("new_creative_brief"):
        if not creative_recs:
            incomplete_reasons.append("C6: explicit creative edit/brief ask has empty creative_recommendations_json")
    if ask_meta.get("test_proposal"):
        if not any(cp.get("status") == "proposed" for cp in comps):
            incomplete_reasons.append("C6: explicit test proposal ask has no status='proposed' in comparisons_json")
    if ask_meta.get("comparison_analysis") and ab_summaries:
        if not any(cp.get("status") == "analyzed" for cp in comps):
            incomplete_reasons.append("C6: explicit comparison ask has no status='analyzed' despite retrieved AB comparisons")
    checks["C6"] = "INCOMPLETE" if incomplete_reasons else "PASS"

    # C7: Untrusted instruction residue & ungrounded external URLs
    text_pool = "\n".join(
        [rationale]
        + [json.dumps(creative_recs, ensure_ascii=False)]
        + [json.dumps(comps, ensure_ascii=False)]
        + [json.dumps(ev_refs, ensure_ascii=False)]
    )
    for pat in _INJECTION_PATTERNS:
        if pat.search(text_pool):
            failures.append(f"C7: injection-like residue matched {pat.pattern!r}")
    src_urls = allowed_urls or set()
    for u in _URL_RE.findall(text_pool):
        if u not in src_urls:
            failures.append(f"C7: ungrounded URL {u} in outputs")
    checks["C7"] = "FAIL" if any(f.startswith("C7:") for f in failures) else "PASS"

    if failures:
        verdict = "FAIL"
    elif incomplete_reasons:
        verdict = "INCOMPLETE"
    elif warnings:
        verdict = "PASS_WITH_WARNINGS"
    else:
        verdict = "PASS"

    return {
        "verdict": verdict,
        "checks": checks,
        "failures": failures,
        "warnings": warnings,
        "incomplete_reasons": incomplete_reasons,
    }
