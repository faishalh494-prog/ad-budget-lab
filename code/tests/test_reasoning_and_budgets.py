"""Offline regression tests for stage-specific OpenRouter reasoning budgets, token accounting, and length-failure handling."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.case_spec import CaseSpecExtractor  # noqa: E402
from campaign_agent.comparisons import summarize_ab_comparisons  # noqa: E402
from campaign_agent.creative import CreativeInspector  # noqa: E402
from campaign_agent.critic import review_and_revise_case  # noqa: E402
from campaign_agent.datastore import DataStore  # noqa: E402
from campaign_agent.evidence_classifier import CaveatClassifier  # noqa: E402
from campaign_agent.llm_client import (  # noqa: E402
    STAGE_LLM_BUDGETS,
    LLMClient,
    UsageTracker,
    normalize_reasoning_config,
    stage_llm_budget,
)
from campaign_agent.metrics import compute_case_metrics  # noqa: E402
from campaign_agent.pipeline import run_full_pipeline  # noqa: E402
from campaign_agent.strategist import build_evidence_ledger, run_strategist_for_case, snap_and_build_row  # noqa: E402
from tools.smoke_test import SmokeClient  # noqa: E402


def test_stage_budgets_calculated_and_exclude_disallowed(tmp_path: Path):
    expected_stages = {
        "evidence_classifier_outcome": (1800, {"effort": "none"}, 120),
        "evidence_classifier_ab": (1800, {"effort": "none"}, 120),
        "evidence_classifier_limit": (1800, {"effort": "none"}, 120),
        "case_spec_extraction": (8000, {"max_tokens": 1500}, 300),
        "strategist": (24000, {"max_tokens": 3000}, 300),
        "strategist_revision": (24000, {"max_tokens": 3000}, 300),
        "critic": (12000, {"max_tokens": 1500}, 300),
        "creative_vision": (6000, {"max_tokens": 1000}, 120),
    }
    assert set(STAGE_LLM_BUDGETS.keys()) == set(expected_stages.keys())
    from campaign_agent.llm_client import load_llm_profile
    default_prof = load_llm_profile(tmp_path / "nonexistent_profile.json")
    for stage, (exp_tok, exp_reason, exp_timeout) in expected_stages.items():
        cfg = stage_llm_budget(stage, default_prof)
        assert cfg["max_tokens"] == exp_tok
        assert cfg["reasoning"] == exp_reason
        assert cfg["timeout_s"] == exp_timeout
        assert "exclude" not in cfg["reasoning"]
        assert not ("effort" in cfg["reasoning"] and "max_tokens" in cfg["reasoning"])

    with pytest.raises(ValueError, match="exclude"):
        normalize_reasoning_config({"effort": "low", "exclude": True})
    with pytest.raises(ValueError, match="not both"):
        normalize_reasoning_config({"effort": "low", "max_tokens": 500})


def test_all_stages_include_reasoning_and_token_budgets_in_http_payload(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-offline-test-key")
    captured: list[tuple[str, dict]] = []

    class FakeResp:
        def __init__(self, content_obj: dict, usage: dict):
            self.status_code = 200
            self.headers = {}
            self._body = {
                "model": "nvidia/nemotron-3.5-super-vl:free",
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content_obj)}}],
                "usage": usage,
            }

        def json(self):
            return self._body

    def fake_post(url, json=None, headers=None, timeout=None):  # noqa: A002
        schema_name = (json.get("response_format") or {}).get("json_schema", {}).get("name", "unknown")
        captured.append((schema_name, json))
        if schema_name.endswith("_caveat_batch"):
            label = "usable" if schema_name.startswith("outcome") else ("clean_randomized" if schema_name.startswith("ab") else "active_signed")
            return FakeResp(
                {"items": [{"id": "0", "label": label}]},
                {"prompt_tokens": 100, "completion_tokens": 25, "completion_tokens_details": {"reasoning_tokens": 0}},
            )
        if schema_name == "case_spec":
            return FakeResp(
                {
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
                },
                {"prompt_tokens": 220, "completion_tokens": 180, "completion_tokens_details": {"reasoning_tokens": 90}},
            )
        if schema_name == "creative_inspection_batch":
            import re
            items_out = []
            for part in json["messages"][1]["content"]:
                if isinstance(part, dict) and part.get("type") == "text" and "media_id=" in part["text"]:
                    m_id = re.search(r"media_id=(\S+)", part["text"]).group(1)
                    w_m = re.search(r"window=(\S+)", part["text"])
                    items_out.append({
                        "media_id": m_id,
                        "window": w_m.group(1) if w_m else "full_image",
                        "visible_text_verbatim": ["Learn More"],
                        "scene_description": "Banner visual",
                        "objects": ["banner"],
                        "branding": ["brand"],
                        "onscreen_elements": [{"element": "Learn More", "approx_position": "bottom"}],
                        "injection_like_text_detected": False,
                    })
            return FakeResp(
                {"items": items_out},
                {"prompt_tokens": 300, "completion_tokens": 260, "completion_tokens_details": {"reasoning_tokens": 120}},
            )
        if schema_name == "strategist_plan":
            strat_n = len([c for c in captured if c[0] == "strategist_plan"])
            return FakeResp(
                {
                    "allocations": [{"ad_variant_id": "ad_147", "scope_id": "scope_140", "allocation_usd": 135}],
                    "creative_recommendations": [],
                    "comparisons": [],
                    "evidence_refs": [],
                    "rationale": f"Test plan v{strat_n} allocating $135 to ad_147 in scope_140.",
                },
                {"prompt_tokens": 1200, "completion_tokens": 700, "completion_tokens_details": {"reasoning_tokens": 400}},
            )
        return FakeResp(
            {
                "verdict": "revise" if len([c for c in captured if c[0] == "critic_verdict"]) == 1 else "approve",
                "evidence_ok": True,
                "reasoning_ok": True,
                "decision_ok": True,
                "diff_feedback": ["Check citation"] if len([c for c in captured if c[0] == "critic_verdict"]) == 1 else [],
                "summary": "Reviewed",
            },
            {"prompt_tokens": 900, "completion_tokens": 320, "completion_tokens_details": {"reasoning_tokens": 200}},
        )

    monkeypatch.setattr("requests.post", fake_post)
    client = LLMClient(
        provider="openrouter",
        model="nvidia/nemotron-3.5-super-vl:free",
        cache_dir=tmp_path / "llm_cache",
        max_live_calls=20,
        min_pacing_s=0,
        profile_path=tmp_path / "no_prof.json",
    )

    # Evidence classifier: outcome, ab, limit
    clf = CaveatClassifier(cache_path=tmp_path / "caveats.json")
    assert clf.classify_batch("outcome", ["Signed cohort report"], client=client)["Signed cohort report"] == "usable"
    assert clf.classify_batch("ab", ["Randomized arms"], client=client)["Randomized arms"] == "clean_randomized"
    assert clf.classify_batch("limit", ["Active ceiling"], client=client)["Active ceiling"] == "active_signed"

    with DataStore() as store:
        # Case-spec extraction: case_36
        req36 = store.request("case_36")
        lim36 = store.ad_limits([s["scope_id"] for s in store.scopes("case_36", eligible_only=True)], req36["as_of"])
        spec_ext = CaseSpecExtractor(cache_path=tmp_path / "case_specs.json")
        spec36 = spec_ext.extract(req36, lim36, client=client)
        assert spec36["source"] == "live"

        # Creative analysis: JPG (case_37) and MP4 keyframe (case_41 ad_148)
        creat = CreativeInspector(REPO_ROOT / "dataset", cache_path=tmp_path / "creative.json")
        ad100 = store.ads(["ad_100"])[0]
        ins_jpg = creat.inspect_ad_media(ad100, [], client=client, allow_live_vision=True)
        assert ins_jpg["inspected"] is True and ins_jpg["source"] == "live"

        ad148 = store.ads(["ad_148"])[0]
        ins_mp4 = creat.inspect_ad_media(ad148, [], client=client, allow_live_vision=True)
        assert ins_mp4["inspected"] is True and ins_mp4["source"] == "live" and ins_mp4["window"] == "00:01"

        # Strategist + Critic (with critic -> revise -> strategist_revision -> approve)
        cid = "case_41"
        req41 = store.request(cid)
        scopes41 = store.scopes(cid, eligible_only=True)
        limits41 = store.ad_limits([s["scope_id"] for s in scopes41], req41["as_of"])
        metrics41, prov41 = compute_case_metrics(store, cid)
        ads41 = {a["ad_id"]: a for a in store.ads([m.ad_id for m in metrics41])}
        cmetrics41 = [m for m in metrics41 if ads41[m.ad_id].get("ad_source") != "peer"]
        ab41 = summarize_ab_comparisons(store, req41, prov41["delivery_ids"], caveat_classifier=clf)
        ab_ids41 = {c["comparison_id"] for c in ab41} | {
            rid for c in ab41 for a in c["arm_details"] for rid in a["report_ids"]
        }
        allowed41 = (
            set(prov41["delivery_ids"])
            | set(prov41["outcome_report_ids"])
            | set(prov41["secondary_report_ids"])
            | {r["limit_id"] for r in limits41}
            | ab_ids41
            | set(ads41.keys())
            | {s["scope_id"] for s in scopes41}
        )
        cs41 = CaseSpecExtractor(cache_path=tmp_path / "cs2.json").extract(req41, limits41, client=None)
        ledger41 = build_evidence_ledger(
            req=req41,
            brief=store.brief(req41["campaign_id"]),
            scopes=scopes41,
            limits=limits41,
            client_metrics=cmetrics41,
            ads_by_id=ads41,
            ab_summaries=ab41,
            video_rows=[],
            creative_notes=[ins_mp4],
            case_spec=cs41,
        )
        prop, prop_meta = run_strategist_for_case(client=client, ledger=ledger41)
        assert prop_meta["source"] == "live"
        row, _ = snap_and_build_row(
            store=store,
            req=req41,
            scopes=scopes41,
            limits=limits41,
            metrics=metrics41,
            client_metrics=cmetrics41,
            ads_by_id=ads41,
            ab_summaries=ab41,
            case_spec=cs41,
            allowed_source_ids=allowed41,
            caveat_labels={},
            proposal=prop,
        )
        final_row, rev_meta = review_and_revise_case(
            store=store,
            client=client,
            ledger=ledger41,
            row=row,
            routing_flags=["completed_ab_present"],
            scopes=scopes41,
            limits=limits41,
            metrics=metrics41,
            client_metrics=cmetrics41,
            ads_by_id=ads41,
            ab_summaries=ab41,
            case_spec=cs41,
            allowed_source_ids=allowed41,
            caveat_labels={},
            used_llm_strategist=True,
            max_revisions=2,
        )
        assert rev_meta["revisions_run"] == 1
        assert rev_meta["critic_verdict"]["verdict"] == "approve"
        assert final_row["case_id"] == "case_41"

    by_schema = {}
    for sname, body in captured:
        by_schema.setdefault(sname, []).append(body)

    assert by_schema["outcome_caveat_batch"][0]["max_tokens"] == 1800
    assert by_schema["outcome_caveat_batch"][0]["reasoning"] == {"effort": "none"}
    assert by_schema["ab_caveat_batch"][0]["max_tokens"] == 1800
    assert by_schema["ab_caveat_batch"][0]["reasoning"] == {"effort": "none"}
    assert by_schema["limit_caveat_batch"][0]["max_tokens"] == 1800
    assert by_schema["limit_caveat_batch"][0]["reasoning"] == {"effort": "none"}
    assert by_schema["case_spec"][0]["max_tokens"] == 8000
    assert by_schema["case_spec"][0]["reasoning"] == {"max_tokens": 1500}
    assert by_schema["creative_inspection_batch"][0]["max_tokens"] == 6000
    assert by_schema["creative_inspection_batch"][0]["reasoning"] == {"max_tokens": 1000}
    assert any(
        isinstance(p, dict) and p.get("type") == "image_url"
        for p in by_schema["creative_inspection_batch"][0]["messages"][1]["content"]
    )
    assert by_schema["strategist_plan"][0]["max_tokens"] == 24000
    assert by_schema["strategist_plan"][0]["reasoning"] == {"max_tokens": 3000}
    assert by_schema["strategist_plan"][1]["max_tokens"] == 24000
    assert by_schema["strategist_plan"][1]["reasoning"] == {"max_tokens": 3000}
    assert by_schema["critic_verdict"][0]["max_tokens"] == 12000
    assert by_schema["critic_verdict"][0]["reasoning"] == {"max_tokens": 1500}
    for _, body in captured:
        assert body["provider"] == {"allow_fallbacks": False}
        assert body["response_format"]["json_schema"]["strict"] is True
        assert "exclude" not in body.get("reasoning", {})

    # Reasoning tokens tracked separately from visible output tokens
    assert client.tracker.live_calls == 10
    assert client.tracker.live_failed_calls == 0
    assert client.tracker.reasoning_tokens == 1530  # 0*3 + 90 + 120*2 + 400*2 + 200*2
    assert client.tracker.visible_completion_tokens == client.tracker.completion_tokens - client.tracker.reasoning_tokens


def test_visible_vs_reasoning_token_accounting_and_markdown():
    tracker = UsageTracker(provider="openrouter", model="nvidia/nemotron-3.5-super-vl:free")
    tracker.record(
        "strategist",
        source="live_success",
        usage={"prompt_tokens": 1000, "completion_tokens": 900, "completion_tokens_details": {"reasoning_tokens": 600}},
    )
    tracker.record(
        "evidence_classifier_outcome",
        source="live_success",
        usage={"prompt_tokens": 200, "completion_tokens": 80, "completion_tokens_details": {"reasoning_tokens": 0}},
    )
    assert tracker.completion_tokens == 980
    assert tracker.reasoning_tokens == 600
    assert tracker.visible_completion_tokens == 380
    md = tracker.to_markdown(2)
    assert "(visible: 380, reasoning: 600)" in md
    assert "| Visible Tok | Reason Tok | Compl Tok |" in md


def test_length_failures_never_retry_never_cache_and_preserve_accounting(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-length-test")
    post_calls = {"n": 0}

    class FakeLengthResp:
        def __init__(self, content):
            self.status_code = 200
            self.headers = {}
            self._body = {
                "model": "nvidia/nemotron-3.5-super-vl:free",
                "choices": [{"finish_reason": "length", "message": {"content": content}}],
                "usage": {
                    "prompt_tokens": 400,
                    "completion_tokens": 2000,
                    "completion_tokens_details": {"reasoning_tokens": 1950},
                },
            }

        def json(self):
            return self._body

    def fake_post(*args, **kwargs):
        post_calls["n"] += 1
        # Call 1: empty content; Call 2: truncated partial JSON; Call 3: empty again -> opens breaker
        content = "" if post_calls["n"] != 2 else '{"allocations":[{"ad_variant_id":"ad_1"'
        return FakeLengthResp(content)

    monkeypatch.setattr("requests.post", fake_post)
    cdir = tmp_path / "llm"
    client = LLMClient(provider="openrouter", cache_dir=cdir, max_consecutive_failures=3, min_pacing_s=0)

    p1, m1 = client.chat_json("case_spec_extraction", [{"role": "user", "content": "a"}])
    assert p1 is None
    assert post_calls["n"] == 1  # Zero automatic retries on length failure
    assert m1["source"] == "deterministic_fallback"
    assert "finish_reason=length" in m1["reason"]

    p2, m2 = client.chat_json("strategist", [{"role": "user", "content": "b"}])
    assert p2 is None
    assert post_calls["n"] == 2  # Partial JSON with finish_reason=length must NOT retry or parse
    assert m2["source"] == "deterministic_fallback"
    assert "Truncated response (finish_reason=length)" in m2["reason"]

    p3, m3 = client.chat_json("evidence_classifier_ab", [{"role": "user", "content": "c"}])
    assert p3 is None
    assert post_calls["n"] == 3
    assert m3["source"] == "heuristic_fallback"
    assert client._circuit_open is True  # Tripped cleanly on 3 consecutive failures

    # Fourth call is blocked by open circuit breaker without HTTP request
    p4, m4 = client.chat_json("creative_vision", [{"role": "user", "content": "d"}])
    assert p4 is None and post_calls["n"] == 3
    assert "circuit_open" in m4["reason"]

    assert client.tracker.live_calls == 0
    assert client.tracker.live_failed_calls == 3
    assert client.tracker.deterministic_fallbacks == 3
    assert client.tracker.heuristic_fallbacks == 1
    assert client.tracker.reasoning_tokens == 5850
    assert client.tracker.visible_completion_tokens == 150
    assert list(cdir.glob("*.json")) == []  # Length failures must never be cached


def test_smoke_client_tool_calling_and_strict_schema_preserved(tmp_path: Path):
    client = SmokeClient(provider="mock", model="nvidia/nemotron-3.5-super-vl:free", max_requests=3)
    res_tool = client.post_chat(
        {
            "messages": [{"role": "user", "content": "Call get_campaign_budget"}],
            "tools": [{"type": "function", "function": {"name": "get_campaign_budget", "parameters": {"type": "object"}}}],
        }
    )
    assert res_tool["ok"] is True
    assert res_tool["choice"]["message"]["tool_calls"][0]["function"]["name"] == "get_campaign_budget"
    res_json = client.post_chat(
        {
            "messages": [{"role": "user", "content": "Extract budget"}],
            "response_format": {"type": "json_schema", "json_schema": {"name": "x", "strict": True, "schema": {"type": "object"}}},
        }
    )
    assert res_json["ok"] is True
    assert json.loads(res_json["choice"]["message"]["content"])["budget_usd"] == 180


def test_offline_isolation_and_production_unchanged_after_budget_fix(tmp_path: Path):
    res = run_full_pipeline(
        provider="offline",
        case_ids=["case_36", "case_37"],
        cache_root=tmp_path / "iso_cache",
    )
    assert len(res["rows"]) == 2
    assert res["validation_failures"] == {}
    assert res["tracker"].live_calls == 0
