"""Full multi-stage campaign decision pipeline with wave triage, batching, crash-safe resume, claims verification, and RUN_STATUS."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .case_spec import CaseSpecExtractor
from .claims import verify_row_claims
from .comparisons import summarize_ab_comparisons
from .config import DATASET_DIR, OUTPUT_COLUMNS
from .creative import CreativeInspector, build_creative_coverage_report
from .critic import effective_critic_verdict, run_critic_batch, should_invoke_critic
from .datastore import DataStore
from .evidence_classifier import CaveatClassifier, apply_outcome_caveats, text_hash
from .ledger import RequestLedger
from .llm_client import DEFAULT_MAX_LIVE_CALLS, DEFAULT_MODEL, DEFAULT_PROVIDER, LLMClient, UsageTracker
from .metrics import compute_case_metrics
from .prompts import normalize_text
from .router import compute_routing_flags
from .runstate import RunStateStore, row_sha256
from .strategist import (
    build_evidence_ledger,
    run_strategist_batch,
    snap_and_build_row,
)
from .template_fallback import build_template_fallback_extras
from .triage import classify_case_tier, triage_sort_key
from .validator import validate_row_independently
from .writer import build_baseline_case


def _needs_creative_inspection(
    req: dict[str, Any],
    flags: list[str],
    limits: list[dict[str, Any]],
    video_rows: list[dict[str, Any]],
    triage_info: dict[str, Any],
) -> bool:
    """Evidence-driven + explicit-ask gate for creative inspection."""
    if triage_info.get("explicit_asks", {}).get("creative_edit") or triage_info.get("explicit_asks", {}).get("new_creative_brief"):
        return True
    q_low = (req.get("question") or "").lower()
    creative_cues = any(
        w in q_low
        for w in ("creative", "video", "image", "opening", "demo", "hook", "cut", "caption", "visual", "fit", "side-on", "render", "version", "which ad")
    )
    limit_cues = any(
        any(w in (l.get("reason") or "").lower() for w in ("render", "cropped", "must show", "footage", "photo", "side-on", "caption", "creative"))
        for l in limits
    )
    return bool(creative_cues or limit_cues or video_rows or "completed_ab_present" in flags)


def _new_stage_bucket() -> dict[str, int]:
    return {
        "eligible_units": 0,
        "live_success": 0,
        "live_failed": 0,
        "cache_hits_live": 0,
        "cache_hits_fallback": 0,
        "mock_calls": 0,
        "deterministic_fallbacks": 0,
        "heuristic_fallbacks": 0,
        "not_invoked": 0,
    }


def _classify_origin_into_bucket(bucket: dict[str, int], source: str | None, *, fallback_kind: str = "deterministic_fallbacks") -> None:
    if source in ("live", "live_success"):
        bucket["live_success"] += 1
    elif source in ("cache", "cache_live"):
        bucket["cache_hits_live"] += 1
    elif source == "mock":
        bucket["mock_calls"] += 1
    elif source == "heuristic_fallback":
        bucket["heuristic_fallbacks"] += 1
    elif source == "not_required":
        bucket["not_invoked"] += 1
    else:
        bucket[fallback_kind] += 1


def _need_case_spec_llm(req: dict[str, Any]) -> bool:
    q_low = (req.get("question") or "").lower()
    return bool(
        (req["objective"] == "net_value" and req["outcome_value_usd"] is None)
        or "setup" in q_low
        or "deadline" in q_low
    )


def _priority_case_media_ads(
    req: dict[str, Any],
    client_metrics,
    ads_by_id: dict[str, dict[str, Any]],
    limits: list[dict[str, Any]],
    ab_summaries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Order eligible ads for creative inspection: candidate/funded, contrasting A/B, named in ask, creative limit."""
    q_low = (req.get("question") or "").lower()
    limit_ad_ids = {l["ad_id"] for l in limits if l.get("reason")}
    ab_delivery_ids = {d for c in ab_summaries for a in c["arm_details"] for d in a["delivery_ids"]}
    ab_ad_ids = {m.ad_id for m in client_metrics if set(m.delivery_ids) & ab_delivery_ids}
    candidate_ids = {m.ad_id for m in client_metrics}

    scored_ads: list[tuple[int, str, dict[str, Any]]] = []
    for aid, ad in ads_by_id.items():
        if not ad.get("media_files"):
            continue
        is_client = ad.get("ad_source") != "peer"
        prio = 100
        if is_client and aid in candidate_ids:
            prio -= 40
        if aid in ab_ad_ids:
            prio -= 20
        if aid.lower() in q_low or ("peer" in q_low and not is_client):
            prio -= 15
        if aid in limit_ad_ids:
            prio -= 10
        scored_ads.append((prio, aid, ad))
    scored_ads.sort(key=lambda x: (x[0], x[1]))
    return [x[2] for x in scored_ads]


def run_full_pipeline(
    *,
    provider: str | None = None,
    model: str | None = None,
    max_live_calls: int = DEFAULT_MAX_LIVE_CALLS,
    max_spec_cases: int = -1,
    max_strategist_cases: int = -1,
    max_vision_media: int = -1,
    limit: int = 0,
    case_ids: list[str] | None = None,
    include_samples: bool = False,
    enable_case_spec_llm: bool = True,
    enable_llm_strategist: bool = True,
    enable_llm_critic: bool = True,
    enable_vision: bool = True,
    run_mode: str = "full",
    template_fallback: bool = False,
    mock_handler=None,
    cache_root: Path | None = None,
    state_root: Path | None = None,
    ledger_path: Path | None = None,
    replay_dir: Path | None = None,
    profile_path: Path | None = None,
    ledger_md_path: Path | None = None,
    isolated_mode: bool = False,
) -> dict[str, Any]:
    """Execute resumable priority-tiered campaign decision pipeline across selected cases."""
    code_dir = Path(__file__).resolve().parents[1]
    croot = cache_root or (code_dir / "cache")
    sroot = state_root or (code_dir / "evaluation" / "run_state")

    eff_provider = provider or DEFAULT_PROVIDER
    eff_model = model or DEFAULT_MODEL
    tracker = UsageTracker(provider=eff_provider, model=eff_model)

    # Never pollute production requests.jsonl during offline/mock runs without explicit path
    eff_ledger_path = ledger_path
    if eff_ledger_path is None and eff_provider == "openrouter":
        eff_ledger_path = code_dir / "evaluation" / "run_ledger" / "requests.jsonl"
    req_ledger = RequestLedger(eff_ledger_path) if (eff_ledger_path is not None or eff_provider in ("openrouter", "replay")) else None

    is_assemble_only = run_mode == "assemble"
    client = LLMClient(
        provider=("replay" if is_assemble_only and eff_provider == "openrouter" else eff_provider),
        model=eff_model,
        cache_dir=croot / "llm_responses",
        max_live_calls=(0 if is_assemble_only else max_live_calls),
        mock_handler=mock_handler,
        tracker=tracker,
        ledger=req_ledger,
        profile_path=profile_path,
        replay_dir=replay_dir,
    )
    provider = client.provider
    batch_sizes = client.profile.get("batch_sizes") or {"strategist": 4, "critic": 5, "case_spec": 5, "vision": 4}

    caveat_clf = CaveatClassifier(cache_path=croot / "caveat_classifications.json")
    spec_ext = CaseSpecExtractor(cache_path=croot / "case_specs.json")
    creative_insp = CreativeInspector(DATASET_DIR, cache_path=croot / "creative_insights.json")
    state_store = RunStateStore(sroot)

    stage_accounting = {
        "p3_evidence_classifier": _new_stage_bucket(),
        "p4_case_spec": _new_stage_bucket(),
        "p5_strategist": _new_stage_bucket(),
        "p6_critic": _new_stage_bucket(),
        "p7_creative": _new_stage_bucket(),
    }

    routing_map: dict[str, list[str]] = {}
    flag_counts: Counter[str] = Counter()
    tier_counts: Counter[str] = Counter()
    validation_failures: dict[str, list[str]] = {}
    verdict_counts: Counter[str] = Counter()

    with DataStore() as store:
        all_scored = store.case_ids(scored_only=True)
        if case_ids is not None:
            valid_ids = set(store.case_ids(scored_only=False) if include_samples else all_scored)
            selected: list[str] = []
            seen_sel: set[str] = set()
            for cid in case_ids:
                if cid not in valid_ids:
                    raise ValueError(f"Unknown or out-of-scope case_id: {cid!r}")
                if cid not in seen_sel:
                    seen_sel.add(cid)
                    selected.append(cid)
            target_case_ids = selected
        else:
            pool = store.case_ids(scored_only=False) if include_samples else all_scored
            target_case_ids = pool[:limit] if limit > 0 else pool

        # Step A: batch-classify all distinct caveat texts once (skipping live-cached entries)
        all_outcome_mds: list[str] = []
        all_ab_methods: list[str] = []
        all_limit_reasons: list[str] = []
        for cid in target_case_ids:
            req = store.request(cid)
            as_of = req["as_of"]
            sids = [s["scope_id"] for s in store.scopes(cid, eligible_only=True)]
            dids = [d["delivery_id"] for d in store.deliveries(sids, as_of)]
            for orow in store.outcome_reports(dids, as_of):
                if orow["stage"] == "outcome" and orow["event"] == req["success_event"] and orow.get("measurement_definition"):
                    all_outcome_mds.append(orow["measurement_definition"])
            for ab in store.ab_rows(dids, as_of):
                if ab.get("assignment_method"):
                    all_ab_methods.append(ab["assignment_method"])
            for lim in store.ad_limits(sids, as_of):
                if lim.get("reason"):
                    all_limit_reasons.append(lim["reason"])

        outcome_labels = caveat_clf.classify_batch("outcome", all_outcome_mds, client=(None if is_assemble_only else client), batch_size=35)
        ab_labels = caveat_clf.classify_batch("ab", all_ab_methods, client=(None if is_assemble_only else client), batch_size=70)
        limit_labels = caveat_clf.classify_batch("limit", all_limit_reasons, client=(None if is_assemble_only else client), batch_size=70)

        p3_bucket = stage_accounting["p3_evidence_classifier"]
        p3_case_statuses: dict[str, dict[str, Any]] = {}
        for kind, lbl_map in (("outcome", outcome_labels), ("ab", ab_labels), ("limit", limit_labels)):
            for txt in lbl_map:
                p3_bucket["eligible_units"] += 1
                src = (caveat_clf.cache.get(text_hash(kind, txt)) or {}).get("source", "heuristic_fallback")
                _classify_origin_into_bucket(p3_bucket, src, fallback_kind="heuristic_fallbacks")
        for st_name in ("evidence_classifier_outcome", "evidence_classifier_ab", "evidence_classifier_limit"):
            st = tracker.per_stage.get(st_name)
            if st:
                p3_bucket["live_failed"] += st["live_failed"]

        # Step B: Deterministic pre-pass (compute raw evidence, routing flags, triage T1..T4, datastore calls)
        contexts: dict[str, dict[str, Any]] = {}
        for cid in target_case_ids:
            req = store.request(cid)
            as_of = req["as_of"]
            brief = store.brief(req["campaign_id"])
            scopes = store.scopes(cid, eligible_only=True)
            scope_ids = [s["scope_id"] for s in scopes]
            limits = store.ad_limits(scope_ids, as_of)
            deliveries = store.deliveries(scope_ids, as_of)
            dids = [d["delivery_id"] for d in deliveries]
            out_raw = store.outcome_reports(dids, as_of)
            sec_raw = store.secondary_reports(dids, req["secondary_metric"], as_of)
            ab_rows = store.ab_rows(dids, as_of)
            video_rows = store.video_segments(dids, as_of)

            # Determine initial deterministic case_spec + whether LLM case_spec is needed
            det_spec = spec_ext.extract(req, limits, client=None)
            need_spec = _need_case_spec_llm(req)
            m_det, m_prov = compute_case_metrics(store, cid, per_ad_value_overrides=det_spec.get("per_ad_value_usd") or None)
            m_det, _ = apply_outcome_caveats(m_det, caveat_clf)
            ad_ids_needed = sorted({m.ad_id for m in m_det} | {a["ad_id"] for a in store.campaign_ads(req["campaign_id"])})
            ads_by_id = {a["ad_id"]: a for a in store.ads(ad_ids_needed)}
            c_metrics = [m for m in m_det if ads_by_id.get(m.ad_id, {}).get("ad_source") != "peer"]

            flags = compute_routing_flags(
                store,
                {
                    "req": req,
                    "metrics": m_det,
                    "client_metrics": c_metrics,
                    "limits": limits,
                    "ab_rows": ab_rows,
                    "video_rows": video_rows,
                    "ads_by_id": ads_by_id,
                },
            )
            triage_info = classify_case_tier(req.get("question"), flags)
            routing_map[cid] = flags
            flag_counts.update(flags)
            tier_counts[triage_info["tier"]] += 1

            ds_calls = [
                {"fn": "scopes", "rows": len(scopes)},
                {"fn": "deliveries", "rows": len(deliveries)},
                {"fn": "outcome_reports", "rows": len(out_raw)},
                {"fn": "secondary_reports", "rows": len(sec_raw)},
                {"fn": "ad_limits", "rows": len(limits)},
                {"fn": "ab_rows", "rows": len(ab_rows)},
                {"fn": "video_segments", "rows": len(video_rows)},
                {"fn": "ads", "rows": len(ads_by_id)},
            ]
            contexts[cid] = {
                "cid": cid,
                "req": req,
                "as_of": as_of,
                "brief": brief,
                "scopes": scopes,
                "scope_ids": scope_ids,
                "limits": limits,
                "need_spec_llm": need_spec,
                "spec_eligible": need_spec or any(l.get("reason") for l in limits),
                "case_spec": det_spec,
                "ab_rows": ab_rows,
                "video_rows": video_rows,
                "ads_by_id": ads_by_id,
                "triage": triage_info,
                "flags": flags,
                "ds_calls": ds_calls,
                "saved_state": state_store.load_case(cid) or {},
            }

        # Step C: Execute case_spec batches (priority order) for remaining pending flagged cases
        ordered_cids = sorted(target_case_ids, key=lambda c: triage_sort_key(c, contexts[c]["triage"]))
        p4_candidates = [
            (contexts[c]["req"], contexts[c]["limits"])
            for c in ordered_cids
            if contexts[c]["need_spec_llm"] and not state_store.is_stage_done(contexts[c]["saved_state"], "p4")
        ]
        if max_spec_cases >= 0:
            p4_candidates = p4_candidates[:max_spec_cases]

        if enable_case_spec_llm and provider != "offline" and not is_assemble_only and p4_candidates:
            batch_specs = spec_ext.extract_batch(
                p4_candidates,
                client=client,
                batch_size=int(batch_sizes.get("case_spec", 5)),
            )
            for cid, sp in batch_specs.items():
                contexts[cid]["case_spec"] = sp

        # Recompute metrics & retrieved IDs using finalized case_specs
        p4_bucket = stage_accounting["p4_case_spec"]
        for cid in ordered_cids:
            ctx = contexts[cid]
            if not ctx["need_spec_llm"]:
                # Deterministic extraction is exact here -> not_required
                p4_bucket["not_invoked"] += 1
                ctx["p4_status"] = "not_required"
            else:
                # Re-read cache in case prior window cached live spec
                sp = spec_ext.extract(ctx["req"], ctx["limits"], client=None)
                ctx["case_spec"] = sp
                p4_bucket["eligible_units"] += 1
                src = sp.get("source")
                _classify_origin_into_bucket(p4_bucket, src, fallback_kind="deterministic_fallbacks")
                ctx["p4_status"] = (
                    "cache_live" if src == "cache" else ("live" if src in ("live", "mock") else "fallback_deterministic")
                )

            metrics, mprov = compute_case_metrics(
                store, cid, per_ad_value_overrides=ctx["case_spec"].get("per_ad_value_usd") or None
            )
            metrics, caveat_notes = apply_outcome_caveats(metrics, caveat_clf)
            client_metrics = [m for m in metrics if ctx["ads_by_id"].get(m.ad_id, {}).get("ad_source") != "peer"]
            ab_summaries = summarize_ab_comparisons(store, ctx["req"], mprov["delivery_ids"], caveat_classifier=caveat_clf)
            ab_comp_ids = {c["comparison_id"] for c in ab_summaries}
            ab_report_ids = {rid for c in ab_summaries for a in c["arm_details"] for rid in a["report_ids"]}
            all_retrieved_ids = (
                set(mprov["delivery_ids"])
                | set(mprov["outcome_report_ids"])
                | set(mprov["secondary_report_ids"])
                | {r["limit_id"] for r in ctx["limits"]}
                | ab_comp_ids
                | ab_report_ids
                | {r["segment_report_id"] for r in ctx["video_rows"]}
                | set(ctx["ads_by_id"].keys())
                | set(ctx["scope_ids"])
            )
            ctx.update(
                {
                    "metrics": metrics,
                    "mprov": mprov,
                    "caveat_notes": caveat_notes,
                    "client_metrics": client_metrics,
                    "ab_summaries": ab_summaries,
                    "allowed_source_ids": all_retrieved_ids,
                }
            )

        # Step D: Process T1 -> T2 -> T3 waves (vision -> strategist -> critic + revisions)
        required_media_paths: set[str] = set()
        skipped_media_reasons: dict[str, str] = {}
        vision_sent_pairs: set[tuple[str, str]] = set()
        vision_budget_left = None if max_vision_media < 0 else max_vision_media
        strat_budget_left = None if max_strategist_cases < 0 else max_strategist_cases
        p7_bucket = stage_accounting["p7_creative"]
        p5_bucket = stage_accounting["p5_strategist"]
        p6_bucket = stage_accounting["p6_critic"]

        waves = ("T1", "T2", "T3")
        for tier_name in waves:
            wave_cids = [c for c in ordered_cids if contexts[c]["triage"]["tier"] == tier_name]
            if tier_name == "T1":
                t4_creative_cids = [
                    c for c in ordered_cids
                    if contexts[c]["triage"]["tier"] == "T4"
                    and _needs_creative_inspection(
                        contexts[c]["req"], contexts[c]["flags"], contexts[c]["limits"],
                        contexts[c]["video_rows"], contexts[c]["triage"],
                    )
                ]
                wave_cids.extend(t4_creative_cids)
            if not wave_cids:
                continue

            # D1: Collect needed creative media units across this wave (carousel + multi-window keyframes)
            wave_units: list[dict[str, Any]] = []
            case_unit_map: dict[str, list[dict[str, Any]]] = {}
            for cid in wave_cids:
                ctx = contexts[cid]
                if not _needs_creative_inspection(ctx["req"], ctx["flags"], ctx["limits"], ctx["video_rows"], ctx["triage"]):
                    ctx["p7_status"] = "not_required"
                    ctx["creative_notes"] = []
                    p7_bucket["not_invoked"] += 1
                    continue
                ads_prio = _priority_case_media_ads(ctx["req"], ctx["client_metrics"], ctx["ads_by_id"], ctx["limits"], ctx["ab_summaries"])
                if not ads_prio:
                    ctx["p7_status"] = "not_required"
                    ctx["creative_notes"] = []
                    p7_bucket["not_invoked"] += 1
                    continue
                units_for_case: list[dict[str, Any]] = []
                for ad_row in ads_prio[:2]:
                    ad_dids = {m.delivery_ids[0] for m in ctx["client_metrics"] if m.ad_id == ad_row["ad_id"] and m.delivery_ids}
                    ad_vids = [v for v in ctx["video_rows"] if v["delivery_id"] in ad_dids]
                    u_list = creative_insp.plan_ad_requests(ad_row, ad_vids, all_files=True)
                    units_for_case.extend(u_list)
                    for u in u_list:
                        if not u.get("error_status"):
                            required_media_paths.add(u["media_path"])
                case_unit_map[cid] = units_for_case
                wave_units.extend(units_for_case)

            # Split cached/offline vs live-eligible up to max_vision_media.
            # Prefer static-image coverage over a run of MP4 units so short caps
            # still account for both carousel/JPG and video evidence. 
            wave_units.sort(key=lambda u: (0 if str(u.get("media_path", "")).lower().endswith(".jpg") else (1 if str(u.get("media_path", "")).lower().endswith(".jpeg") else 2), str(u.get("media_path", "")), str(u.get("window", ""))))
            if wave_units:
                cached_or_err: list[dict[str, Any]] = []
                to_inspect_live: list[dict[str, Any]] = []
                skipped_units: list[dict[str, Any]] = []
                for u in wave_units:
                    pair = (u["media_path"], u["window"])
                    from .creative import _media_cache_key
                    if u.get("error_status") or _media_cache_key(u["media_path"], u["window"]) in creative_insp.cache:
                        cached_or_err.append(u)
                    elif not enable_vision or provider == "offline" or is_assemble_only or client._circuit_open:
                        skipped_units.append(u)
                    elif vision_budget_left is not None and pair not in vision_sent_pairs and vision_budget_left <= 0:
                        skipped_units.append(u)
                    else:
                        if pair not in vision_sent_pairs:
                            vision_sent_pairs.add(pair)
                            if vision_budget_left is not None:
                                vision_budget_left -= 1
                        to_inspect_live.append(u)

                res_cached = creative_insp.inspect_media_batch(cached_or_err, client=None, allow_live_vision=False) if cached_or_err else []
                res_live = (
                    creative_insp.inspect_media_batch(
                        to_inspect_live,
                        client=client,
                        allow_live_vision=True,
                        batch_size=int(batch_sizes.get("vision", 4)),
                    )
                    if to_inspect_live
                    else []
                )
                res_skip = creative_insp.inspect_media_batch(skipped_units, client=None, allow_live_vision=False) if skipped_units else []
                by_pair = {(r.get("media_path"), r.get("window")): r for r in (res_cached + res_live + res_skip)}

                for cid, u_list in case_unit_map.items():
                    cnotes = [by_pair[(u["media_path"], u["window"])] for u in u_list if (u["media_path"], u["window"]) in by_pair]
                    contexts[cid]["creative_notes"] = cnotes
                    inspected_items = [r for r in cnotes if r.get("inspected")]
                    for r in cnotes:
                        p7_bucket["eligible_units"] += 1
                        if r.get("inspected"):
                            src = r.get("cache_origin") or r.get("source") or "live"
                            _classify_origin_into_bucket(p7_bucket, src, fallback_kind="deterministic_fallbacks")
                        else:
                            p7_bucket["deterministic_fallbacks"] += 1
                            skipped_media_reasons[r.get("media_path", "")] = str(r.get("reason") or "not_inspected")
                    if not cnotes:
                        contexts[cid]["p7_status"] = "not_required"
                    elif len(inspected_items) == len(cnotes):
                        first_src = inspected_items[0].get("cache_origin") or inspected_items[0].get("source") or "live"
                        contexts[cid]["p7_status"] = "cache_live" if first_src in ("cache", "cache_live") else ("mock" if first_src == "mock" else "live")
                    else:
                        contexts[cid]["p7_status"] = "fallback_vision"

            # D2: Strategist batching for unfinished T1-T3 cases in wave
            pending_strat_payloads: list[dict[str, Any]] = []
            for cid in wave_cids:
                ctx = contexts[cid]
                ledger = build_evidence_ledger(
                    req=ctx["req"],
                    brief=ctx["brief"],
                    scopes=ctx["scopes"],
                    limits=ctx["limits"],
                    client_metrics=ctx["client_metrics"],
                    ads_by_id=ctx["ads_by_id"],
                    ab_summaries=ctx["ab_summaries"],
                    video_rows=ctx["video_rows"],
                    creative_notes=ctx.get("creative_notes") or [],
                    case_spec=ctx["case_spec"],
                    triage_info=ctx["triage"],
                )
                ctx["ledger"] = ledger

                saved = ctx["saved_state"]
                saved_prop = (saved.get("stage_outputs") or {}).get("p5_proposal")
                if state_store.is_stage_done(saved, "p5") and saved_prop is not None:
                    ctx["proposal"] = saved_prop
                    ctx["p5_status"] = "cache_live"
                    ctx["p5_req_hashes"] = ((saved.get("stages") or {}).get("p5") or {}).get("request_hashes") or []
                    continue

                can_send_strat = (
                    ctx["triage"]["tier"] != "T4"
                    and enable_llm_strategist
                    and provider != "offline"
                    and not is_assemble_only
                    and not client._circuit_open
                    and (strat_budget_left is None or strat_budget_left > 0)
                )
                if can_send_strat:
                    if strat_budget_left is not None:
                        strat_budget_left -= 1
                    pending_strat_payloads.append({"evidence_ledger": ledger})
                else:
                    ctx["proposal"] = None
                    ctx["p5_status"] = "fallback_offline_or_capped"
                    ctx["p5_req_hashes"] = []

            if pending_strat_payloads:
                strat_res = run_strategist_batch(
                    client=client,
                    case_payloads=pending_strat_payloads,
                    batch_size=int(batch_sizes.get("strategist", 4)),
                    is_revision=False,
                )
                for cid, res in strat_res.items():
                    ctx = contexts[cid]
                    rh = [res["request_hash"]] if res.get("request_hash") else []
                    ctx["p5_req_hashes"] = rh
                    if res.get("data") is not None:
                        ctx["proposal"] = res["data"]
                        st = res.get("status", "live")
                        ctx["p5_status"] = "cache_live" if st == "cache_live" else ("mock" if st == "mock" else "live")
                    else:
                        ctx["proposal"] = None
                        ctx["p5_status"] = f"fallback_{res.get('reason', 'failed')}"

            # D3: Snap + Claim Verify + Critic batch + 1 bounded revision per window
            critic_candidates: list[dict[str, Any]] = []
            for cid in wave_cids:
                ctx = contexts[cid]
                if ctx["triage"]["tier"] == "T4":
                    continue
                prop = ctx.get("proposal")
                p5_bucket["eligible_units"] += 1
                _classify_origin_into_bucket(p5_bucket, ctx.get("p5_status"), fallback_kind="deterministic_fallbacks")

                row, snap_meta = snap_and_build_row(
                    store=store,
                    req=ctx["req"],
                    scopes=ctx["scopes"],
                    limits=ctx["limits"],
                    metrics=ctx["metrics"],
                    client_metrics=ctx["client_metrics"],
                    ads_by_id=ctx["ads_by_id"],
                    ab_summaries=ctx["ab_summaries"],
                    case_spec=ctx["case_spec"],
                    allowed_source_ids=ctx["allowed_source_ids"],
                    caveat_labels=outcome_labels,
                    proposal=prop,
                    apply_parity_fallback=False,
                )
                claims = verify_row_claims(
                    req=ctx["req"],
                    row=row,
                    ads_by_id=ctx["ads_by_id"],
                    video_rows=ctx["video_rows"],
                    creative_inspections=ctx.get("creative_notes") or [],
                    ab_summaries=ctx["ab_summaries"],
                    case_spec=ctx["case_spec"],
                    triage_info=ctx["triage"],
                )
                ctx["row"] = row
                ctx["snap_meta"] = snap_meta
                ctx["claims"] = claims
                ctx["revisions_run"] = 0
                ctx["critic_verdict"] = None
                ctx["fell_back_to_baseline"] = False

                saved = ctx["saved_state"]
                saved_crit = (saved.get("stage_outputs") or {}).get("p6_critic")
                if state_store.is_stage_done(saved, "p6") and prop is not None:
                    ctx["critic_status"] = saved.get("critic_status") or "approved"
                    ctx["critic_verdict"] = saved_crit
                    ctx["p6_status"] = "cache_live" if ctx["critic_status"] != "not_required" else "not_required"
                    ctx["p6_req_hashes"] = ((saved.get("stages") or {}).get("p6") or {}).get("request_hashes") or []
                    continue

                has_cre_or_test = bool(json.loads(row["creative_recommendations_json"]) or any(c.get("status") == "proposed" for c in json.loads(row["comparisons_json"])))
                alloc_differs = snap_meta.get("allocation_origin") == "llm" and snap_meta.get("parity", {}).get("status") not in ("equivalent", "indivisible_deterministic")
                need_critic = should_invoke_critic(
                    ctx["flags"],
                    snap_meta["validator_problems"],
                    prop is not None,
                    tier=ctx["triage"]["tier"],
                    claim_warnings=claims["failures"] + claims["warnings"],
                    has_creative_or_test=has_cre_or_test,
                    alloc_differs_from_det=alloc_differs,
                )
                ctx["need_critic"] = need_critic
                if not need_critic:
                    ctx["critic_status"] = "not_required"
                    ctx["p6_status"] = "not_required"
                    ctx["p6_req_hashes"] = []
                    p6_bucket["not_invoked"] += 1
                elif not enable_llm_critic or provider == "offline" or is_assemble_only or client._circuit_open:
                    ctx["critic_status"] = "unavailable_uncritiqued" if prop is not None else "not_required"
                    ctx["p6_status"] = "unavailable_uncritiqued" if prop is not None else "not_required"
                    ctx["p6_req_hashes"] = []
                    if prop is not None:
                        p6_bucket["eligible_units"] += 1
                        p6_bucket["deterministic_fallbacks"] += 1
                    else:
                        p6_bucket["not_invoked"] += 1
                else:
                    critic_candidates.append(
                        {
                            "case_id": cid,
                            "validator_problems": snap_meta["validator_problems"],
                            "claim_verifier": claims,
                            "parity_check": snap_meta["parity"],
                            "proposed_row": row,
                            "evidence_ledger": ctx["ledger"],
                        }
                    )

            if critic_candidates:
                crit_res = run_critic_batch(
                    client=client,
                    audit_items=critic_candidates,
                    batch_size=int(batch_sizes.get("critic", 5)),
                )
                revise_payloads: list[dict[str, Any]] = []
                for item in critic_candidates:
                    cid = item["case_id"]
                    ctx = contexts[cid]
                    res = crit_res.get(cid) or {}
                    rh = [res["request_hash"]] if res.get("request_hash") else []
                    ctx["p6_req_hashes"] = rh
                    p6_bucket["eligible_units"] += 1

                    c_obj = res.get("data")
                    if c_obj is None:
                        ctx["critic_status"] = "unavailable_uncritiqued" if ctx.get("proposal") is not None else "not_required"
                        ctx["p6_status"] = "unavailable_uncritiqued"
                        p6_bucket["deterministic_fallbacks"] += 1
                        continue

                    _classify_origin_into_bucket(p6_bucket, res.get("status", "live"), fallback_kind="deterministic_fallbacks")
                    ctx["critic_verdict"] = c_obj
                    eff_v = effective_critic_verdict(c_obj)
                    parity_dom = bool(ctx["snap_meta"].get("parity", {}).get("dominated"))
                    needs_rev = bool(ctx["snap_meta"]["validator_problems"]) or eff_v == "revise" or parity_dom
                    if eff_v == "reject_to_baseline":
                        row_b, snap_b = snap_and_build_row(
                            store=store,
                            req=ctx["req"],
                            scopes=ctx["scopes"],
                            limits=ctx["limits"],
                            metrics=ctx["metrics"],
                            client_metrics=ctx["client_metrics"],
                            ads_by_id=ctx["ads_by_id"],
                            ab_summaries=ctx["ab_summaries"],
                            case_spec=ctx["case_spec"],
                            allowed_source_ids=ctx["allowed_source_ids"],
                            caveat_labels=outcome_labels,
                            proposal=None,
                        )
                        ctx["row"] = row_b
                        ctx["snap_meta"] = snap_b
                        ctx["fell_back_to_baseline"] = True
                        ctx["critic_status"] = "rejected_to_baseline"
                        ctx["p6_status"] = "live" if res.get("status") == "live" else res.get("status", "live")
                    elif not needs_rev:
                        ctx["critic_status"] = "approved"
                        ctx["p6_status"] = "live" if res.get("status") == "live" else res.get("status", "live")
                    else:
                        diff_list = (
                            list(ctx["snap_meta"]["validator_problems"])
                            + list(ctx["claims"]["failures"])
                            + list(c_obj.get("diff_feedback") or [])
                        )
                        if ctx["snap_meta"]["parity"]["dominated"]:
                            diff_list.append(ctx["snap_meta"]["parity"]["status"])
                        revise_payloads.append(
                            {
                                "evidence_ledger": ctx["ledger"],
                                "prior_plan": ctx.get("proposal"),
                                "validator_or_critic_diff_to_fix": diff_list,
                            }
                        )

                if revise_payloads and not client._circuit_open:
                    rev_res = run_strategist_batch(
                        client=client,
                        case_payloads=revise_payloads,
                        batch_size=int(batch_sizes.get("strategist", 4)),
                        is_revision=True,
                    )
                    re_crit_items: list[dict[str, Any]] = []
                    for rp in revise_payloads:
                        cid = rp["evidence_ledger"]["case_id"]
                        ctx = contexts[cid]
                        r_out = rev_res.get(cid) or {}
                        rev_prop = r_out.get("data")
                        if rev_prop is not None:
                            ctx["revisions_run"] += 1
                            ctx["proposal"] = rev_prop
                            if r_out.get("request_hash"):
                                ctx["p5_req_hashes"].append(r_out["request_hash"])
                        row2, snap2 = snap_and_build_row(
                            store=store,
                            req=ctx["req"],
                            scopes=ctx["scopes"],
                            limits=ctx["limits"],
                            metrics=ctx["metrics"],
                            client_metrics=ctx["client_metrics"],
                            ads_by_id=ctx["ads_by_id"],
                            ab_summaries=ctx["ab_summaries"],
                            case_spec=ctx["case_spec"],
                            allowed_source_ids=ctx["allowed_source_ids"],
                            caveat_labels=outcome_labels,
                            proposal=ctx.get("proposal"),
                            apply_parity_fallback=True,
                        )
                        claims2 = verify_row_claims(
                            req=ctx["req"],
                            row=row2,
                            ads_by_id=ctx["ads_by_id"],
                            video_rows=ctx["video_rows"],
                            creative_inspections=ctx.get("creative_notes") or [],
                            ab_summaries=ctx["ab_summaries"],
                            case_spec=ctx["case_spec"],
                            triage_info=ctx["triage"],
                        )
                        ctx["row"] = row2
                        ctx["snap_meta"] = snap2
                        ctx["claims"] = claims2
                        re_crit_items.append(
                            {
                                "case_id": cid,
                                "validator_problems": snap2["validator_problems"],
                                "claim_verifier": claims2,
                                "parity_check": snap2["parity"],
                                "proposed_row": row2,
                                "evidence_ledger": ctx["ledger"],
                            }
                        )

                    if re_crit_items and not client._circuit_open:
                        rc_res = run_critic_batch(
                            client=client,
                            audit_items=re_crit_items,
                            batch_size=int(batch_sizes.get("critic", 5)),
                        )
                        for it in re_crit_items:
                            cid = it["case_id"]
                            ctx = contexts[cid]
                            rc = rc_res.get(cid) or {}
                            if rc.get("request_hash"):
                                ctx["p6_req_hashes"].append(rc["request_hash"])
                            rc_obj = rc.get("data")
                            if rc_obj is None:
                                ctx["critic_status"] = "unavailable_uncritiqued"
                                ctx["p6_status"] = "unavailable_uncritiqued"
                            elif effective_critic_verdict(rc_obj) == "approve" and not ctx["snap_meta"]["validator_problems"]:
                                ctx["critic_verdict"] = rc_obj
                                ctx["critic_status"] = "revised_then_approved"
                                ctx["p6_status"] = "live" if rc.get("status") == "live" else rc.get("status", "live")
                            else:
                                # Bounded fallback on rejected post-revision row
                                row_b, snap_b = snap_and_build_row(
                                    store=store,
                                    req=ctx["req"],
                                    scopes=ctx["scopes"],
                                    limits=ctx["limits"],
                                    metrics=ctx["metrics"],
                                    client_metrics=ctx["client_metrics"],
                                    ads_by_id=ctx["ads_by_id"],
                                    ab_summaries=ctx["ab_summaries"],
                                    case_spec=ctx["case_spec"],
                                    allowed_source_ids=ctx["allowed_source_ids"],
                                    caveat_labels=outcome_labels,
                                    proposal=None,
                                )
                                ctx["row"] = row_b
                                ctx["snap_meta"] = snap_b
                                ctx["critic_verdict"] = rc_obj
                                ctx["fell_back_to_baseline"] = True
                                ctx["critic_status"] = "rejected_to_baseline"
                                ctx["p6_status"] = "live" if rc.get("status") == "live" else rc.get("status", "live")

        # Step E: Finalize T4 cases (strategist not_required, critic not_required) + remaining assembly + optional template fallback
        rows: list[dict[str, Any]] = []
        traces: list[dict[str, Any]] = []
        saved_states: list[dict[str, Any]] = []

        for cid in target_case_ids:
            ctx = contexts[cid]
            if ctx["triage"]["tier"] == "T4":
                ctx["p7_status"] = "not_required"
                ctx["creative_notes"] = []
                p7_bucket["not_invoked"] += 1
                p5_bucket["not_invoked"] += 1
                p6_bucket["not_invoked"] += 1
                ctx["p5_status"] = "not_required"
                ctx["p6_status"] = "not_required"
                ctx["critic_status"] = "not_required"
                row, snap_meta = snap_and_build_row(
                    store=store,
                    req=ctx["req"],
                    scopes=ctx["scopes"],
                    limits=ctx["limits"],
                    metrics=ctx["metrics"],
                    client_metrics=ctx["client_metrics"],
                    ads_by_id=ctx["ads_by_id"],
                    ab_summaries=ctx["ab_summaries"],
                    case_spec=ctx["case_spec"],
                    allowed_source_ids=ctx["allowed_source_ids"],
                    caveat_labels=outcome_labels,
                    proposal=None,
                )
                ctx["row"] = row
                ctx["snap_meta"] = snap_meta

            row = ctx["row"]
            snap_meta = ctx["snap_meta"]

            # Enforce safety check on unavailable_uncritiqued: revert to baseline if any validator/claim FAIL exists
            claims = verify_row_claims(
                req=ctx["req"],
                row=row,
                ads_by_id=ctx["ads_by_id"],
                video_rows=ctx["video_rows"],
                creative_inspections=ctx.get("creative_notes") or [],
                ab_summaries=ctx["ab_summaries"],
                case_spec=ctx["case_spec"],
                triage_info=ctx["triage"],
            )
            if ctx.get("critic_status") == "unavailable_uncritiqued" and (snap_meta["validator_problems"] or claims["failures"]):
                row, snap_meta = snap_and_build_row(
                    store=store,
                    req=ctx["req"],
                    scopes=ctx["scopes"],
                    limits=ctx["limits"],
                    metrics=ctx["metrics"],
                    client_metrics=ctx["client_metrics"],
                    ads_by_id=ctx["ads_by_id"],
                    ab_summaries=ctx["ab_summaries"],
                    case_spec=ctx["case_spec"],
                    allowed_source_ids=ctx["allowed_source_ids"],
                    caveat_labels=outcome_labels,
                    proposal=None,
                )
                ctx["fell_back_to_baseline"] = True
                ctx["critic_status"] = "rejected_to_baseline"

            # Optional template fallback ONLY if CLI enabled AND execution_ledger approves
            tpl_used = False
            if template_fallback and ctx["triage"]["tier"] == "T1":
                cur_cre = json.loads(row["creative_recommendations_json"])
                cur_cmp = json.loads(row["comparisons_json"])
                needs_cre = (ctx["triage"]["explicit_asks"].get("creative_edit") or ctx["triage"]["explicit_asks"].get("new_creative_brief")) and not cur_cre
                needs_tst = ctx["triage"]["explicit_asks"].get("test_proposal") and not any(c.get("status") == "proposed" for c in cur_cmp)
                if needs_cre or needs_tst:
                    tpl = build_template_fallback_extras(
                        req=ctx["req"],
                        triage_info=ctx["triage"],
                        client_metrics=ctx["client_metrics"],
                        ads_by_id=ctx["ads_by_id"],
                        video_rows=ctx["video_rows"],
                        case_spec=ctx["case_spec"],
                        unallocated_budget_usd=float(row["unallocated_budget_usd"]),
                        ledger_md_path=ledger_md_path,
                        cli_enabled=True,
                    )
                    if tpl["applied"]:
                        tpl_used = True
                        if needs_cre and tpl["creative_recommendations"]:
                            cur_cre.extend(tpl["creative_recommendations"])
                            row["creative_recommendations_json"] = json.dumps(cur_cre, ensure_ascii=False, separators=(",", ":"))
                            snap_meta["creative_origin"] = "deterministic_template"
                        if needs_tst and tpl["proposed_test"]:
                            cur_cmp.append(tpl["proposed_test"])
                            row["comparisons_json"] = json.dumps(cur_cmp, ensure_ascii=False, separators=(",", ":"))
                            snap_meta["test_origin"] = "deterministic_template"
                        cur_refs = json.loads(row["evidence_refs_json"])
                        seen_r = {r["source_id"] for r in cur_refs}
                        for sid in tpl["source_ids"]:
                            if sid in ctx["allowed_source_ids"] and sid not in seen_r:
                                cur_refs.append({"source_id": sid, "detail": f"Evidence record {sid} cited by template fallback."})
                                seen_r.add(sid)
                        row["evidence_refs_json"] = json.dumps(cur_refs, ensure_ascii=False, separators=(",", ":"))

            final_problems = validate_row_independently(
                store,
                row,
                allowed_source_ids=ctx["allowed_source_ids"],
                case_spec=ctx["case_spec"],
                caveat_labels=outcome_labels,
            )
            final_claims = verify_row_claims(
                req=ctx["req"],
                row=row,
                ads_by_id=ctx["ads_by_id"],
                video_rows=ctx["video_rows"],
                creative_inspections=ctx.get("creative_notes") or [],
                ab_summaries=ctx["ab_summaries"],
                case_spec=ctx["case_spec"],
                triage_info=ctx["triage"],
            )
            verdict_counts[final_claims["verdict"]] += 1
            if final_problems:
                validation_failures[cid] = final_problems

            # Deterministic baseline reference hash for provenance
            det_row, _ = build_baseline_case(store, cid)
            det_hash = row_sha256(det_row)
            fin_hash = row_sha256(row)

            # Determine caveat-classifier case status from cache sources used by case
            p3_hashes = []
            p3_srcs = []
            for m in ctx["metrics"]:
                for txt in m.caveats:
                    rec = caveat_clf.cache.get(text_hash("outcome", txt)) or {}
                    p3_srcs.append(rec.get("source", "heuristic_fallback"))
                    if rec.get("request_hash"):
                        p3_hashes.append(rec["request_hash"])
            if not p3_srcs:
                p3_st = "not_required"
            elif all(s in ("live", "cache", "cache_live", "mock") for s in p3_srcs):
                p3_st = "cache_live" if all(s in ("cache", "cache_live") for s in p3_srcs) else "live"
            else:
                p3_st = "heuristic_fallback"

            stages_rec = {
                "p3": {"status": p3_st, "request_hashes": p3_hashes},
                "p4": {"status": ctx.get("p4_status", "not_required"), "request_hashes": [ctx["case_spec"]["request_hash"]] if ctx["case_spec"].get("request_hash") else []},
                "p7": {"status": ctx.get("p7_status", "not_required"), "request_hashes": [r["request_hash"] for r in (ctx.get("creative_notes") or []) if r.get("request_hash")]},
                "p5": {"status": ctx.get("p5_status", "not_required"), "request_hashes": ctx.get("p5_req_hashes") or []},
                "p6": {"status": ctx.get("p6_status", "not_required"), "request_hashes": ctx.get("p6_req_hashes") or []},
            }

            saved_c = state_store.save_case(
                cid,
                {
                    "tier": ctx["triage"]["tier"],
                    "explicit_asks": ctx["triage"]["explicit_asks"],
                    "routing_flags": ctx["flags"],
                    "retrieved_ids_count": len(ctx["allowed_source_ids"]),
                    "stages": stages_rec,
                    "stage_outputs": {
                        "p5_proposal": ctx.get("proposal") if ctx.get("p5_status") in ("live", "cache_live", "mock") else None,
                        "p6_critic": ctx.get("critic_verdict"),
                    },
                    "has_llm_plan": ctx.get("proposal") is not None,
                    "critic_status": ctx.get("critic_status", "not_required"),
                    "pending_critic": ctx.get("critic_status") == "unavailable_uncritiqued",
                    "baseline_row_hash": det_hash,
                    "final_row_hash": fin_hash,
                    "final_row": row,
                    "claim_verifier": final_claims,
                },
            )
            saved_states.append(saved_c)

            # Rich scored trace
            traces.append(
                {
                    "case_id": cid,
                    "as_of": ctx["as_of"],
                    "tier": ctx["triage"]["tier"],
                    "explicit_asks": ctx["triage"]["explicit_asks"],
                    "routing_flags": ctx["flags"],
                    "caveat_notes": ctx["caveat_notes"],
                    "retrieved_ids_by_type": {
                        "deliveries": sorted(ctx["mprov"]["delivery_ids"]),
                        "outcome_reports": sorted(ctx["mprov"]["outcome_report_ids"]),
                        "secondary_reports": sorted(ctx["mprov"]["secondary_report_ids"]),
                        "limits": sorted({l["limit_id"] for l in ctx["limits"]}),
                        "ab_comparisons": sorted({c["comparison_id"] for c in ctx["ab_summaries"]}),
                        "video_segments": sorted({v["segment_report_id"] for v in ctx["video_rows"]}),
                        "ads": sorted(ctx["ads_by_id"].keys()),
                        "scopes": sorted(ctx["scope_ids"]),
                    },
                    "datastore_calls": ctx["ds_calls"],
                    "stages": stages_rec,
                    "case_spec_source": ctx["case_spec"].get("source"),
                    "indivisible_single_block": ctx["case_spec"].get("indivisible_single_block"),
                    "creative_inspections": [
                        {
                            "ad_id": c.get("ad_id"),
                            "media_path": c.get("media_path"),
                            "status": c.get("status"),
                            "source": c.get("cache_origin") or c.get("source"),
                            "window": c.get("window"),
                        }
                        for c in (ctx.get("creative_notes") or [])
                    ],
                    "strategist_source": ctx.get("p5_status"),
                    "allocation_origin": snap_meta.get("allocation_origin"),
                    "creative_origin": snap_meta.get("creative_origin"),
                    "test_origin": snap_meta.get("test_origin"),
                    "rationale_origin": snap_meta.get("rationale_origin"),
                    "template_fallback_used": tpl_used,
                    "used_fallback_alloc": snap_meta.get("used_fallback_alloc"),
                    "snap_changes": snap_meta.get("snap_changes"),
                    "parity": snap_meta.get("parity"),
                    "revisions_run": ctx.get("revisions_run", 0),
                    "critic_status": ctx.get("critic_status", "not_required"),
                    "critic_verdict": (ctx.get("critic_verdict") or {}).get("verdict") if ctx.get("critic_verdict") else None,
                    "fell_back_to_baseline": ctx.get("fell_back_to_baseline", False),
                    "claim_verifier": final_claims,
                    "validator_problems": final_problems,
                    "allowed_source_ids_count": len(ctx["allowed_source_ids"]),
                    "final_row_hash": fin_hash,
                }
            )
            rows.append(row)

    # Fold tracker live_failed into stage accounting
    if "case_spec_extraction" in tracker.per_stage:
        stage_accounting["p4_case_spec"]["live_failed"] += tracker.per_stage["case_spec_extraction"]["live_failed"]
    for stn in ("strategist", "strategist_revision"):
        if stn in tracker.per_stage:
            stage_accounting["p5_strategist"]["live_failed"] += tracker.per_stage[stn]["live_failed"]
    if "critic" in tracker.per_stage:
        stage_accounting["p6_critic"]["live_failed"] += tracker.per_stage["critic"]["live_failed"]
    if "creative_vision" in tracker.per_stage:
        stage_accounting["p7_creative"]["live_failed"] += tracker.per_stage["creative_vision"]["live_failed"]

    creative_coverage = build_creative_coverage_report(
        DATASET_DIR,
        creative_insp,
        required_media=required_media_paths,
        skipped_reasons=skipped_media_reasons,
    )
    run_status = state_store.compute_run_status(
        run_id=f"{eff_provider}_{run_mode}_{len(rows)}",
        provider=eff_provider,
        rows_total=len(rows),
        case_states=saved_states,
        window_note=(
            {
                "mode": run_mode,
                "live_calls": tracker.live_calls,
                "live_failed": tracker.live_failed_calls,
                "rate_limited_daily": client._rate_limited_daily,
                "circuit_open": client._circuit_open,
            }
            if tracker.live_calls + tracker.live_failed_calls > 0
            else None
        ),
    )

    return {
        "rows": rows,
        "traces": traces,
        "routing": routing_map,
        "flag_counts": dict(flag_counts),
        "tier_counts": dict(tier_counts),
        "verdict_counts": dict(verdict_counts),
        "validation_failures": validation_failures,
        "tracker": tracker,
        "ledger": req_ledger,
        "stage_accounting": stage_accounting,
        "creative_coverage": creative_coverage,
        "run_status": run_status,
        "circuit_open": client._circuit_open,
        "circuit_reason": client._circuit_reason,
        "rate_limited_daily": client._rate_limited_daily,
        "throttled": tracker.throttled,
        "retry_after": tracker.retry_after,
        "outcome_labels": outcome_labels,
    }


def _summarize_stage_gate(bucket: dict[str, int], *, count_mock_as_live: bool = False) -> dict[str, Any]:
    live_equiv = bucket["live_success"] + bucket["cache_hits_live"] + (bucket["mock_calls"] if count_mock_as_live else 0)
    fallbacks = bucket["deterministic_fallbacks"] + bucket["heuristic_fallbacks"] + bucket["cache_hits_fallback"]
    denom = live_equiv + fallbacks
    if denom == 0:
        return {
            "status": "not_invoked",
            "denominator": 0,
            "live_or_cached": 0,
            "live_failed": bucket["live_failed"],
            "fallbacks": 0,
            "not_invoked": bucket["not_invoked"],
            "live_coverage": None,
            "fallback_rate": None,
        }
    return {
        "status": "evaluated",
        "denominator": denom,
        "live_or_cached": live_equiv,
        "live_failed": bucket["live_failed"],
        "fallbacks": fallbacks,
        "not_invoked": bucket["not_invoked"],
        "live_coverage": round(live_equiv / denom, 4),
        "fallback_rate": round(fallbacks / denom, 4),
    }


def check_adoption_gate(
    rows: list[dict[str, Any]],
    traces: list[dict[str, Any]],
    *,
    tracker: UsageTracker | None = None,
    stage_accounting: dict[str, dict[str, int]] | None = None,
    run_status: dict[str, Any] | None = None,
    circuit_open: bool = False,
    require_llm: bool = True,
    max_fallback_rate: float = 0.05,
    min_live_coverage: float = 0.95,
    count_mock_as_live: bool = False,
    expected_rows: int = 500,
) -> dict[str, Any]:
    """Verify calibration against dataset/sample_output.csv, validation, and tiered RUN_STATUS metrics."""
    with DataStore() as store:
        with open(DATASET_DIR / "sample_output.csv", encoding="utf-8", newline="") as f:
            samples = list(csv.DictReader(f))
        expected_sample_metrics = sum(len(json.loads(s["decision_metrics_json"])) for s in samples)
        expected_sample_allocs = len(samples)
        sample_metrics_ok = 0
        sample_alloc_ok = 0
        for srow in samples:
            cid = srow["case_id"]
            ms, _ = compute_case_metrics(store, cid)
            by_k = {(m.ad_id, m.scope_id): m for m in ms}
            for d in json.loads(srow["decision_metrics_json"]):
                m = by_k[(d["ad_variant_id"], d["scope"]["scope_id"])]
                if m.primary_status == d["primary"]["status"] and m.meets_limit == d["secondary"]["meets_limit"]:
                    sample_metrics_ok += 1
            brow, bctx = build_baseline_case(store, cid)
            if validate_row_independently(store, brow, bctx["allowed_source_ids"]) == []:
                mine_map = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in json.loads(brow["allocations_json"])}
                true_map = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in json.loads(srow["allocations_json"])}
                if mine_map == true_map:
                    sample_alloc_ok += 1

    val_fail_cases = sum(1 for t in traces if t.get("validator_problems"))
    safety_passed = (
        len(rows) == expected_rows
        and val_fail_cases == 0
        and sample_metrics_ok == expected_sample_metrics
        and sample_alloc_ok == expected_sample_allocs
    )

    per_stage: dict[str, Any] = {}
    if stage_accounting is not None:
        for stage_name, bucket in stage_accounting.items():
            per_stage[stage_name] = _summarize_stage_gate(bucket, count_mock_as_live=count_mock_as_live)
        total_denom = sum(s["denominator"] for s in per_stage.values())
        total_live_equiv = sum(s["live_or_cached"] for s in per_stage.values())
        total_fallbacks = sum(s["fallbacks"] for s in per_stage.values())
        total_live_failed = sum(s["live_failed"] for s in per_stage.values())
    elif tracker is not None:
        live_equiv = tracker.live_calls + tracker.cache_hits_live + (tracker.mock_calls if count_mock_as_live else 0)
        fallbacks = tracker.fallbacks + tracker.cache_hits_fallback
        total_denom = live_equiv + fallbacks
        total_live_equiv = live_equiv
        total_fallbacks = fallbacks
        total_live_failed = tracker.live_failed_calls
    else:
        total_denom = 0
        total_live_equiv = 0
        total_fallbacks = 0
        total_live_failed = 0

    if total_denom == 0:
        overall_live_coverage = 0.0
        overall_fallback_rate = None
    else:
        overall_live_coverage = round(total_live_equiv / total_denom, 4)
        overall_fallback_rate = round(total_fallbacks / total_denom, 4)

    strat_gate = per_stage.get("p5_strategist")
    strategist_ok = True
    if require_llm and strat_gate is not None and strat_gate["denominator"] > 0:
        strategist_ok = strat_gate["live_or_cached"] > 0

    if not safety_passed:
        status = "FAILED_SAFETY_CHECKS"
        passed = False
    elif not require_llm:
        status = "DETERMINISTIC_BASELINE_VALID"
        passed = True
    elif run_status and run_status.get("status") == "COMPLETE_LIVE":
        status = "ADOPTED_LLM"
        passed = True
    elif (
        total_denom == 0
        or total_live_equiv == 0
        or circuit_open
        or overall_fallback_rate is None
        or overall_fallback_rate > max_fallback_rate
        or overall_live_coverage < min_live_coverage
        or not strategist_ok
    ):
        status = "INSUFFICIENT_LIVE_COVERAGE"
        passed = False
    else:
        status = "ADOPTED_LLM"
        passed = True

    return {
        "passed": passed,
        "status": status,
        "run_status": (run_status or {}).get("status"),
        "safety_checks_passed": safety_passed,
        "scored_rows": len(rows),
        "validator_failures": val_fail_cases,
        "sample_metrics_ok": sample_metrics_ok,
        "sample_metrics_expected": expected_sample_metrics,
        "sample_alloc_ok": sample_alloc_ok,
        "sample_alloc_expected": expected_sample_allocs,
        "circuit_open": circuit_open,
        "throttled": tracker.throttled if tracker is not None else False,
        "retry_after": tracker.retry_after if tracker is not None else None,
        "overall_denominator": total_denom,
        "overall_live_or_cached": total_live_equiv,
        "overall_live_failed": total_live_failed,
        "overall_fallbacks": total_fallbacks,
        "overall_live_coverage": overall_live_coverage,
        "overall_fallback_rate": overall_fallback_rate,
        "per_stage": per_stage,
    }
