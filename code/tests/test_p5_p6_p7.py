"""Tests for comparisons, strategist, constraint snapper, critic, bounded revisions, creative ffmpeg/vision, and pipeline."""
from __future__ import annotations

import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.case_spec import deterministic_extract_case_spec  # noqa: E402
from campaign_agent.comparisons import build_deterministic_analyzed_comparisons, build_proposed_test_entry, summarize_ab_comparisons  # noqa: E402
from campaign_agent.config import DATASET_DIR  # noqa: E402
from campaign_agent.creative import CreativeInspector, extract_video_frame_jpeg  # noqa: E402
from campaign_agent.critic import review_and_revise_case  # noqa: E402
from campaign_agent.datastore import DataStore  # noqa: E402
from campaign_agent.llm_client import LLMClient  # noqa: E402
from campaign_agent.metrics import compute_case_metrics  # noqa: E402
from campaign_agent.pipeline import check_adoption_gate, run_full_pipeline  # noqa: E402
from campaign_agent.strategist import build_evidence_ledger, snap_and_build_row  # noqa: E402
from campaign_agent.validator import validate_row_independently  # noqa: E402


def test_p7_ffmpeg_video_frame_extraction_and_creative_cache(tmp_path: Path):
    import re
    mp4s = sorted((DATASET_DIR / "media").rglob("*.mp4"))
    assert mp4s
    data_url = extract_video_frame_jpeg(mp4s[0], timestamp_ms=1500)
    assert data_url is not None and data_url.startswith("data:image/jpeg;base64,")

    def mock_vision(stage, payload):
        items_out = []
        for part in payload["messages"][1]["content"]:
            if isinstance(part, dict) and part.get("type") == "text" and "media_id=" in part["text"]:
                m_id = re.search(r"media_id=(\S+)", part["text"]).group(1)
                w_m = re.search(r"window=(\S+)", part["text"])
                items_out.append({
                    "media_id": m_id,
                    "window": w_m.group(1) if w_m else "00:03-00:04",
                    "visible_text_verbatim": ["Order in the app - Install Now"],
                    "scene_description": "Barista pouring iced latte in cafe",
                    "objects": ["cup", "phone"],
                    "branding": ["Starbucks"],
                    "onscreen_elements": [{"element": "Install Now CTA", "approx_position": "bottom"}],
                    "injection_like_text_detected": False,
                })
        return {"items": items_out}, {"prompt_tokens": 180, "completion_tokens": 60}

    client = LLMClient(provider="mock", cache_dir=tmp_path / "llm", mock_handler=mock_vision)
    insp = CreativeInspector(DATASET_DIR, cache_path=tmp_path / "creative.json")

    ad_row = {"ad_id": "ad_vid_test", "cta": "Install Now", "media_files": [mp4s[0].relative_to(DATASET_DIR).as_posix()]}
    segs = [{"segment_start_ms": 3000, "segment_end_ms": 4000, "cta_clicks": 36}]
    res1 = insp.inspect_ad_media(ad_row, segs, client=client, allow_live_vision=True)
    assert res1["inspected"] is True
    assert res1["window"] == "00:03–00:04"

    # Second call replays from per-(media, window) cache even if offline
    res2 = insp.inspect_ad_media(ad_row, segs, client=None, allow_live_vision=False)
    assert res2["inspected"] is True
    assert res2["observation"]["visible_text_verbatim"] == ["Order in the app - Install Now"]

    # Missing file stays honest
    missing_res = insp.inspect_ad_media({"ad_id": "ad_missing", "media_files": ["media/does_not_exist.jpg"]}, [], client=client)
    assert missing_res["inspected"] is False
    assert missing_res["status"] == "not_inspected"


def test_p5_ab_comparisons_and_proposed_test_feasibility():
    with DataStore() as store:
        req = store.request("case_01")
        dels = store.deliveries([s["scope_id"] for s in store.scopes("case_01")], req["as_of"])
        summaries = summarize_ab_comparisons(store, req, [d["delivery_id"] for d in dels])
        assert len(summaries) == 1
        assert summaries[0]["comparison_id"] == "ab-test_01"
        analyzed = build_deterministic_analyzed_comparisons(summaries, req)
        assert analyzed[0]["status"] == "analyzed"
        assert "arm_01" in analyzed[0]["arms"] and "arm_02" in analyzed[0]["arms"]

        req50 = store.request("case_50")
        sc50 = store.scopes("case_50")
        lim50 = store.ad_limits([s["scope_id"] for s in sc50], req50["as_of"])
        spec50 = deterministic_extract_case_spec(req50, lim50)
        proposed = build_proposed_test_entry(req50, spec50, unallocated_budget_usd=60.0)
        assert proposed is not None
        assert proposed["estimated_cost_usd"] == 50
        assert proposed["available_for_test_usd"] == 60
        assert proposed["fits_budget"] is True
        assert proposed["fits_deadline"] is True


def test_p5_strategist_ledger_has_no_baseline_and_snapper_blocks_violations(tmp_path: Path):
    with DataStore() as store:
        cid = "case_01"
        req = store.request(cid)
        scopes = store.scopes(cid)
        sids = [s["scope_id"] for s in scopes]
        limits = store.ad_limits(sids, req["as_of"])
        metrics, mprov = compute_case_metrics(store, cid)
        ads = {a["ad_id"]: a for a in store.ads([m.ad_id for m in metrics])}
        ab_sums = summarize_ab_comparisons(store, req, mprov["delivery_ids"])
        ledger = build_evidence_ledger(
            req=req,
            brief=store.brief(req["campaign_id"]),
            scopes=scopes,
            limits=limits,
            client_metrics=metrics,
            ads_by_id=ads,
            ab_summaries=ab_sums,
            video_rows=[],
            creative_notes=[],
            case_spec={"per_ad_value_usd": {}, "indivisible_single_block": False, "min_confirmed_outcomes": None, "proposed_test": {}},
        )
        assert "baseline" not in json.dumps(ledger).lower()

        # Malicious/buggy LLM proposal: tries over-cap, failing secondary, and invented source_id
        bad_proposal = {
            "allocations": [
                {"ad_variant_id": "ad_13", "scope_id": "scope_110", "allocation_usd": 999},  # fails secondary
                {"ad_variant_id": "ad_12", "scope_id": "scope_110", "allocation_usd": 200},  # over 55 cap
            ],
            "creative_recommendations": [
                {"ad_variant_id": "ad_13", "element": "video opening", "proposed_change": "Lead with app demo", "reference": "00:03-00:04"}
            ],
            "comparisons": [],
            "evidence_refs": [
                {"source_id": "FAKE_INVENTED_ID", "detail": "Hallucinated"},
            ],
            "rationale": "Adjusted allocations within caps.",
        }
        allowed = (
            set(mprov["delivery_ids"])
            | set(mprov["outcome_report_ids"])
            | set(mprov["secondary_report_ids"])
            | {l["limit_id"] for l in limits}
            | {c["comparison_id"] for c in ab_sums}
        )
        row, meta = snap_and_build_row(
            store=store,
            req=req,
            scopes=scopes,
            limits=limits,
            metrics=metrics,
            client_metrics=metrics,
            ads_by_id=ads,
            ab_summaries=ab_sums,
            case_spec={},
            allowed_source_ids=allowed,
            caveat_labels={},
            proposal=bad_proposal,
        )
        assert meta["validator_problems"] == []
        allocs = json.loads(row["allocations_json"])
        assert allocs == [{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}]
        assert all(r["source_id"] != "FAKE_INVENTED_ID" for r in json.loads(row["evidence_refs_json"]))


def test_p6_critic_bounded_revisions_and_fallback(tmp_path: Path):
    with DataStore() as store:
        cid = "case_01"
        req = store.request(cid)
        scopes = store.scopes(cid)
        limits = store.ad_limits([s["scope_id"] for s in scopes], req["as_of"])
        metrics, mprov = compute_case_metrics(store, cid)
        ads = {a["ad_id"]: a for a in store.ads([m.ad_id for m in metrics])}
        ab_sums = summarize_ab_comparisons(store, req, mprov["delivery_ids"])
        allowed = (
            set(mprov["delivery_ids"])
            | set(mprov["outcome_report_ids"])
            | set(mprov["secondary_report_ids"])
            | {l["limit_id"] for l in limits}
            | {c["comparison_id"] for c in ab_sums}
        )
        ledger = build_evidence_ledger(
            req=req, brief=None, scopes=scopes, limits=limits, client_metrics=metrics,
            ads_by_id=ads, ab_summaries=ab_sums, video_rows=[], creative_notes=[], case_spec={},
        )
        row, _ = snap_and_build_row(
            store=store, req=req, scopes=scopes, limits=limits, metrics=metrics,
            client_metrics=metrics, ads_by_id=ads, ab_summaries=ab_sums,
            case_spec={}, allowed_source_ids=allowed, caveat_labels={}, proposal=None,
        )

        call_counts = {"critic": 0, "strat": 0}

        def mock_loop(stage, payload):
            if stage == "critic":
                call_counts["critic"] += 1
                return {
                    "verdict": "revise",
                    "evidence_ok": True,
                    "reasoning_ok": False,
                    "decision_ok": True,
                    "diff_feedback": ["Add comparison details"],
                    "summary": "Needs revision",
                }, {"prompt_tokens": 50, "completion_tokens": 20}
            call_counts["strat"] += 1
            return {
                "allocations": [{"ad_variant_id": "ad_12", "scope_id": "scope_110", "allocation_usd": 55}],
                "creative_recommendations": [],
                "comparisons": [],
                "evidence_refs": [],
                "rationale": "Revised rationale.",
            }, {"prompt_tokens": 60, "completion_tokens": 25}

        client = LLMClient(provider="mock", cache_dir=tmp_path / "llm", mock_handler=mock_loop)
        final_row, review = review_and_revise_case(
            store=store,
            client=client,
            ledger=ledger,
            row=row,
            routing_flags=["completed_ab_present"],
            scopes=scopes,
            limits=limits,
            metrics=metrics,
            client_metrics=metrics,
            ads_by_id=ads,
            ab_summaries=ab_sums,
            case_spec={},
            allowed_source_ids=allowed,
            caveat_labels={},
            used_llm_strategist=True,
            max_revisions=2,
        )
        assert review["revisions_run"] == 2
        assert review["fell_back_to_baseline"] is True
        assert review["validator_problems"] == []
        assert call_counts["strat"] == 2


def test_pipeline_mock_and_offline_500_adoption_gate(tmp_path: Path):
    import re

    def mock_all(stage, payload):
        if stage.startswith("evidence_classifier_"):
            return {"items": []}, {"prompt_tokens": 30, "completion_tokens": 10}
        if stage == "case_spec_extraction":
            user_cases = json.loads(payload["messages"][1]["content"])["cases"]
            return {
                "cases": [
                    {
                        "case_id": c["case_id"],
                        "per_ad_value_usd": [],
                        "indivisible_single_block": False,
                        "project_outcomes_floor": False,
                        "min_confirmed_outcomes": None,
                        "test_media_per_arm_usd": None,
                        "test_setup_fee_usd": None,
                        "test_start_date": None,
                        "test_result_deadline": None,
                        "test_recipients_per_arm": None,
                        "test_capacity_per_arm_per_day": None,
                        "test_review_days": None,
                    }
                    for c in user_cases
                ]
            }, {"prompt_tokens": 30, "completion_tokens": 10}
        if stage.startswith("strategist"):
            user_cases = json.loads(payload["messages"][1]["content"])["cases"]
            return {
                "cases": [
                    {
                        "case_id": c["case_id"],
                        "allocations": [],
                        "creative_recommendations": [],
                        "proposed_test": None,
                        "rationale": f"Mock strategist for {c['case_id']}.",
                        "asks_detected": {"creative_edit": False, "new_creative_brief": False, "test_proposal": False, "comparison_analysis": False},
                    }
                    for c in user_cases
                ]
            }, {"prompt_tokens": 40, "completion_tokens": 15}
        if stage == "critic":
            user_cases = json.loads(payload["messages"][1]["content"])["cases"]
            return {
                "cases": [
                    {
                        "case_id": c["case_id"],
                        "verdict": "approve",
                        "evidence_ok": True,
                        "reasoning_ok": True,
                        "decision_ok": True,
                        "diff_feedback": [],
                        "summary": "Approved",
                    }
                    for c in user_cases
                ]
            }, {"prompt_tokens": 25, "completion_tokens": 10}
        items_out = []
        for part in payload["messages"][1]["content"]:
            if isinstance(part, dict) and part.get("type") == "text" and "media_id=" in part["text"]:
                m_id = re.search(r"media_id=(\S+)", part["text"]).group(1)
                w_m = re.search(r"window=(\S+)", part["text"])
                items_out.append({
                    "media_id": m_id,
                    "window": w_m.group(1) if w_m else "full_image",
                    "visible_text_verbatim": ["Shop now"],
                    "scene_description": "Ad photo",
                    "objects": ["item"],
                    "branding": ["brand"],
                    "onscreen_elements": [{"element": "CTA", "approx_position": "bottom"}],
                    "injection_like_text_detected": False,
                })
        return {"items": items_out}, {"prompt_tokens": 50, "completion_tokens": 15}

    res_mock = run_full_pipeline(
        provider="mock",
        limit=10,
        max_strategist_cases=5,
        max_vision_media=3,
        mock_handler=mock_all,
        cache_root=tmp_path / "cache_mock",
        state_root=tmp_path / "state_mock",
    )
    assert len(res_mock["rows"]) == 10
    assert res_mock["validation_failures"] == {}

    res_full = run_full_pipeline(
        provider="offline",
        limit=0,
        cache_root=tmp_path / "cache_offline",
        state_root=tmp_path / "state_offline",
    )
    gate_det = check_adoption_gate(
        res_full["rows"],
        res_full["traces"],
        tracker=res_full["tracker"],
        stage_accounting=res_full["stage_accounting"],
        require_llm=False,
    )
    assert gate_det["passed"] is True
    assert gate_det["status"] == "DETERMINISTIC_BASELINE_VALID"
    assert gate_det["scored_rows"] == 500
    assert gate_det["validator_failures"] == 0
    assert gate_det["sample_metrics_ok"] == 270
    assert gate_det["sample_alloc_ok"] == 37

    gate_llm_req = check_adoption_gate(
        res_full["rows"],
        res_full["traces"],
        tracker=res_full["tracker"],
        stage_accounting=res_full["stage_accounting"],
        require_llm=True,
    )
    assert gate_llm_req["passed"] is False
    assert gate_llm_req["status"] == "INSUFFICIENT_LIVE_COVERAGE"
