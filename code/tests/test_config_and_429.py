"""Tests for env/CLI model configurability and enhanced HTTP 429 Retry-After handling."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.llm_client import LLMClient, UsageTracker  # noqa: E402
from campaign_agent.pipeline import check_adoption_gate  # noqa: E402


def test_env_model_and_provider_config_with_cli_override(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("ADBUDGET_LLM_PROVIDER", "offline")
    monkeypatch.setenv("ADBUDGET_LLM_MODEL", "nvidia/nemotron-3.5-super-vl:free")

    client = LLMClient(cache_dir=tmp_path / "c1")
    assert client.provider == "offline"
    assert client.model == "nvidia/nemotron-3.5-super-vl:free"

    # Explicit constructor override takes precedence over env
    client2 = LLMClient(provider="mock", model="custom/free:free", cache_dir=tmp_path / "c2")
    assert client2.provider == "mock"
    assert client2.model == "custom/free:free"

    # CLI override (--model) works with --case-ids isolated run
    diag_cache = tmp_path / "cli_cache"
    diag_eval = tmp_path / "cli_eval"
    diag_out = tmp_path / "cli_out.csv"
    proc = subprocess.run(
        [
            sys.executable,
            str(CODE_DIR / "main.py"),
            "--provider",
            "offline",
            "--model",
            "nvidia/nemotron-3.5-super-vl:free",
            "--case-ids",
            "case_43",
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
    usage_md = (diag_eval / "usage_report.md").read_text(encoding="utf-8")
    assert "`nvidia/nemotron-3.5-super-vl:free`" in usage_md


def test_http_429_captures_retry_after_provider_and_prevents_repeats(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-secret-429-token")
    monkeypatch.setattr("time.sleep", lambda _s: None)
    post_calls = {"n": 0}

    class FakeDaily429:
        status_code = 429
        headers = {"Retry-After": "3600"}
        text = '{"error":{"message":"Provider returned error","code":429,"metadata":{"raw":"free-models-per-day quota exceeded for sk-secret-429-token","provider_name":"Google"}}}'

        def json(self):
            return json.loads(self.text)

    def fake_daily_post(*args, **kwargs):
        post_calls["n"] += 1
        return FakeDaily429()

    monkeypatch.setattr("requests.post", fake_daily_post)
    tracker = UsageTracker(provider="openrouter", model="nvidia/nemotron-3.5-super-vl:free")
    client = LLMClient(
        provider="openrouter",
        model="nvidia/nemotron-3.5-super-vl:free",
        cache_dir=tmp_path / "c429",
        min_pacing_s=0,
        tracker=tracker,
    )

    p1, m1 = client.chat_json("evidence_classifier_outcome", [{"role": "user", "content": "a"}])
    p2, m2 = client.chat_json("evidence_classifier_limit", [{"role": "user", "content": "b"}])
    p3, m3 = client.chat_json("strategist", [{"role": "user", "content": "c"}])

    assert p1 is None and p2 is None and p3 is None
    assert post_calls["n"] == 1  # Daily 429 stops immediately without repeated HTTP calls
    assert client._circuit_open is True
    assert client._rate_limited_daily is True
    assert tracker.throttled is True
    assert tracker.retry_after == "3600"
    assert tracker.throttled_provider == "Google"
    assert tracker.live_calls == 0
    assert tracker.cache_hits_live == 0
    assert tracker.live_failed_calls == 1
    assert tracker.heuristic_fallbacks == 2
    assert tracker.deterministic_fallbacks == 1
    assert m1["source"] == "heuristic_fallback"
    assert m2["source"] == "heuristic_fallback"
    assert m3["source"] == "deterministic_fallback"

    md = tracker.to_markdown(1)
    assert "Rate-Limit / Throttle State" in md
    assert "sk-secret-429-token" not in md

    # Separate minute-level 429: sleeps up to 2 times without opening permanent circuit breaker
    rpm_calls = {"n": 0}

    class FakeMinute429:
        status_code = 429
        headers = {"Retry-After": "15"}
        text = '{"error":{"message":"Rate limited","code":429,"metadata":{"raw":"rpm limit reached","provider_name":"Nvidia"}}}'

        def json(self):
            return json.loads(self.text)

    monkeypatch.setattr("requests.post", lambda *a, **kw: (rpm_calls.__setitem__("n", rpm_calls["n"] + 1) or FakeMinute429()))
    c_rpm = LLMClient(provider="openrouter", cache_dir=tmp_path / "crpm", min_pacing_s=0)
    pr, mr = c_rpm.chat_json("evidence_classifier_outcome", [{"role": "user", "content": "rpm"}])
    assert pr is None
    assert rpm_calls["n"] == 2
    assert c_rpm._rpm_sleeps == 1
    assert c_rpm._rate_limited_daily is False
    assert mr["outcome"] == "rate_limited_minute"
    assert "`3600`" in md
    assert "Google" in md
    assert "sk-secret-429-token" not in md
    assert "***REDACTED***" in md

    gate = check_adoption_gate(
        [{"case_id": "c"}],
        [{"case_id": "c", "validator_problems": []}],
        tracker=tracker,
        circuit_open=True,
        require_llm=True,
        expected_rows=1,
    )
    assert gate["throttled"] is True
    assert gate["retry_after"] == "3600"
    assert gate["passed"] is False
