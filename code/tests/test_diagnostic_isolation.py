"""Tests for diagnostic isolation (--case-ids, --cache-dir, --eval-dir, --no-case-spec) and caveat-classifier-only probe."""
from __future__ import annotations

import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.config import REPO_ROOT  # noqa: E402
from campaign_agent.pipeline import run_full_pipeline  # noqa: E402

SIX_CASES = ["case_36", "case_37", "case_41", "case_43", "case_71", "case_164"]


def _snapshot_hashes(paths: list[Path]) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in paths:
        out[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    return out


def test_diagnostic_cli_isolates_caches_eval_and_root_output(tmp_path: Path):
    protected_paths = [
        REPO_ROOT / "output.csv",
        CODE_DIR / "cache" / "case_specs.json",
        CODE_DIR / "cache" / "caveat_classifications.json",
        CODE_DIR / "cache" / "creative_insights.json",
        CODE_DIR / "evaluation" / "routing_report.json",
        CODE_DIR / "evaluation" / "scored_traces.jsonl",
        CODE_DIR / "evaluation" / "usage_report.md",
        CODE_DIR / "evaluation" / "evaluation.md",
    ]
    before = _snapshot_hashes(protected_paths)

    diag_cache = tmp_path / "diag_cache"
    diag_eval = tmp_path / "diag_eval"
    diag_out = tmp_path / "diag_output.csv"

    proc = subprocess.run(
        [
            sys.executable,
            str(CODE_DIR / "main.py"),
            "--provider",
            "offline",
            "--case-ids",
            ",".join(SIX_CASES),
            "--cache-dir",
            str(diag_cache),
            "--eval-dir",
            str(diag_eval),
            "--out",
            str(diag_out),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert diag_out.exists()
    with open(diag_out, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["case_id"] for r in rows] == SIX_CASES

    # All caches and eval reports routed to isolated temp dirs
    assert (diag_cache / "llm_responses").is_dir()
    assert (diag_cache / "case_specs.json").exists()
    assert (diag_cache / "caveat_classifications.json").exists()
    assert (diag_eval / "routing_report.json").exists()
    assert (diag_eval / "scored_traces.jsonl").exists()
    assert (diag_eval / "usage_report.md").exists()

    # Run isolated evaluator too
    eval_proc = subprocess.run(
        [
            sys.executable,
            str(CODE_DIR / "evaluation" / "main.py"),
            "--csv",
            str(diag_out),
            "--traces",
            str(diag_eval / "scored_traces.jsonl"),
            "--cache-dir",
            str(diag_cache),
            "--out",
            str(diag_eval / "evaluation.md"),
            "--partial",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert eval_proc.returncode == 0, eval_proc.stderr + eval_proc.stdout
    assert (diag_eval / "evaluation.md").exists()

    # Protected production files must be 100% untouched
    after = _snapshot_hashes(protected_paths)
    assert after == before


def test_diagnostic_case_ids_refuses_to_overwrite_root_output():
    proc = subprocess.run(
        [sys.executable, str(CODE_DIR / "main.py"), "--provider", "offline", "--case-ids", "case_43"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "cannot overwrite root output.csv" in (proc.stderr + proc.stdout)


def test_p3_liveness_probe_cannot_consume_p4_to_p7_calls(tmp_path: Path):
    stages_called: list[str] = []

    def mock_p3_only(stage: str, payload: dict):
        stages_called.append(stage)
        items = [{"id": str(i), "label": "usable" if stage != "evidence_classifier_limit" else "active_signed"} for i in range(10)]
        return {"items": items}, {"prompt_tokens": 30, "completion_tokens": 15}

    res = run_full_pipeline(
        provider="mock",
        case_ids=["case_43"],
        max_live_calls=3,
        max_spec_cases=0,
        max_strategist_cases=0,
        max_vision_media=0,
        enable_case_spec_llm=False,
        enable_llm_strategist=False,
        enable_llm_critic=False,
        enable_vision=False,
        mock_handler=mock_p3_only,
        cache_root=tmp_path / "p3_probe_cache",
    )
    assert len(res["rows"]) == 1
    assert res["rows"][0]["case_id"] == "case_43"
    assert res["validation_failures"] == {}
    assert all(s.startswith("evidence_classifier_") for s in stages_called)
    assert len(stages_called) <= 3
    for non_p3 in ("p4_case_spec", "p5_strategist", "p6_critic", "p7_creative"):
        assert res["stage_accounting"][non_p3]["mock_calls"] == 0
        assert res["stage_accounting"][non_p3]["live_success"] == 0


def test_six_case_matrix_exercises_p3_p4_p5_p6_and_p7_with_video(tmp_path: Path):
    import re
    seen_stages: dict[str, int] = {}

    def mock_matrix(stage: str, payload: dict):
        seen_stages[stage] = seen_stages.get(stage, 0) + 1
        if stage.startswith("evidence_classifier_"):
            default_lbl = {"evidence_classifier_outcome": "usable", "evidence_classifier_ab": "clean_randomized", "evidence_classifier_limit": "active_signed"}[stage]
            return {"items": [{"id": str(i), "label": default_lbl} for i in range(50)]}, {"prompt_tokens": 40, "completion_tokens": 20}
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
            }, {"prompt_tokens": 40, "completion_tokens": 20}
        if stage == "creative_vision":
            items_out = []
            for part in payload["messages"][1]["content"]:
                if isinstance(part, dict) and part.get("type") == "text" and "media_id=" in part["text"]:
                    m_id = re.search(r"media_id=(\S+)", part["text"]).group(1)
                    w_m = re.search(r"window=(\S+)", part["text"])
                    items_out.append({
                        "media_id": m_id,
                        "window": w_m.group(1) if w_m else "full_image",
                        "visible_text_verbatim": ["CTA verified"],
                        "scene_description": "Visual verified",
                        "objects": ["product"],
                        "branding": ["brand"],
                        "onscreen_elements": [{"element": "CTA", "approx_position": "bottom"}],
                        "injection_like_text_detected": False,
                    })
            return {"items": items_out}, {"prompt_tokens": 80, "completion_tokens": 25}
        if stage.startswith("strategist"):
            user_cases = json.loads(payload["messages"][1]["content"])["cases"]
            return {
                "cases": [
                    {
                        "case_id": c["case_id"],
                        "allocations": [],
                        "creative_recommendations": [],
                        "proposed_test": None,
                        "rationale": f"Matrix test rationale for {c['case_id']}.",
                        "asks_detected": {"creative_edit": False, "new_creative_brief": False, "test_proposal": False, "comparison_analysis": False},
                    }
                    for c in user_cases
                ]
            }, {"prompt_tokens": 60, "completion_tokens": 20}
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
            }, {"prompt_tokens": 50, "completion_tokens": 15}
        raise AssertionError(f"Unexpected stage {stage}")

    diag_cache = tmp_path / "matrix_cache"
    res = run_full_pipeline(
        provider="mock",
        case_ids=SIX_CASES,
        max_live_calls=30,
        max_spec_cases=4,
        max_strategist_cases=6,
        max_vision_media=6,
        mock_handler=mock_matrix,
        cache_root=diag_cache,
        state_root=tmp_path / "matrix_state",
    )
    assert [r["case_id"] for r in res["rows"]] == SIX_CASES
    assert res["validation_failures"] == {}
    # All 5 stages genuinely invoked (batched K=4 strategist, K=5 critic)
    assert any(k.startswith("evidence_classifier_") for k in seen_stages)
    assert seen_stages.get("case_spec_extraction", 0) >= 1
    assert seen_stages.get("strategist", 0) >= 2
    assert seen_stages.get("critic", 0) >= 1
    assert seen_stages.get("creative_vision", 0) >= 2

    # Creative stage genuinely extracted video segment frame from case_71 (.mp4) and image from case_37 (.jpg)
    creative_cache = json.loads((diag_cache / "creative_insights.json").read_text(encoding="utf-8"))
    media_keys = [v["media_path"] for v in creative_cache.values()]
    assert any(m.endswith(".mp4") for m in media_keys)
    assert any(m.endswith(".jpg") for m in media_keys)
    assert any(v.get("window", "").startswith("00:") for v in creative_cache.values() if v["media_path"].endswith(".mp4"))
