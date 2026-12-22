"""Unified LLM client with request-hash disk cache, append-only ledger, replay, and rate/circuit guards."""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from .ledger import RequestLedger, load_replay_ledger, redact_text, utc_now_iso

ALLOWED_MODEL = "nvidia/nemotron-3.5-super-vl:free"
DEFAULT_PROVIDER = os.environ.get("ADBUDGET_LLM_PROVIDER", "openrouter")
DEFAULT_MODEL = os.environ.get("ADBUDGET_LLM_MODEL", ALLOWED_MODEL)
DEFAULT_MAX_LIVE_CALLS = 45
MIN_PACING_SECONDS = 4.0
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[1] / "cache" / "llm_responses"
DEFAULT_PROFILE_PATH = Path(__file__).resolve().parents[1] / "config" / "llm_profile.json"
DEFAULT_REPLAY_DIR = Path(__file__).resolve().parents[1] / "evaluation" / "llm_run_ledger"

# Safe default hypotheses (overridden when code/config/llm_profile.json exists)
DEFAULT_STAGE_PROFILES: dict[str, dict[str, Any]] = {
    "evidence_classifier_outcome": {"max_tokens": 1800, "reasoning": {"effort": "none"}, "timeout_s": 120},
    "evidence_classifier_ab": {"max_tokens": 1800, "reasoning": {"effort": "none"}, "timeout_s": 120},
    "evidence_classifier_limit": {"max_tokens": 1800, "reasoning": {"effort": "none"}, "timeout_s": 120},
    "case_spec_extraction": {"max_tokens": 8000, "reasoning": {"max_tokens": 1500}, "timeout_s": 300},
    "creative_vision": {"max_tokens": 6000, "reasoning": {"max_tokens": 1000}, "timeout_s": 120},
    "strategist": {"max_tokens": 24000, "reasoning": {"max_tokens": 3000}, "timeout_s": 300},
    "strategist_revision": {"max_tokens": 24000, "reasoning": {"max_tokens": 3000}, "timeout_s": 300},
    "critic": {"max_tokens": 12000, "reasoning": {"max_tokens": 1500}, "timeout_s": 300},
}


def redact_secrets(text: str) -> str:
    """Scrub any known secret env var values from strings."""
    return redact_text(text)


def normalize_reasoning_config(reasoning: dict[str, Any] | None) -> dict[str, Any] | None:
    """Validate OpenRouter reasoning config (never allow exclude or simultaneous effort + max_tokens)."""
    if reasoning is None:
        return None
    cfg = dict(reasoning)
    if "exclude" in cfg:
        raise ValueError("reasoning.exclude is disallowed because hidden reasoning still consumes completion budget.")
    if "effort" in cfg and "max_tokens" in cfg:
        raise ValueError("OpenRouter reasoning accepts either 'effort' or 'max_tokens', not both simultaneously.")
    return cfg


def load_llm_profile(profile_path: Path | str | None = None) -> dict[str, Any]:
    """Load validated LLM profile (defaults to built-in profile unless config/llm_profile.json exists)."""
    path = Path(profile_path) if profile_path is not None else DEFAULT_PROFILE_PATH
    if not path.exists():
        return {
            "profile_name": "w2_default",
            "model": ALLOWED_MODEL,
            "include_analysis": False,
            "batch_sizes": {"strategist": 4, "critic": 5, "case_spec": 5, "vision": 4},
            "stages": {k: dict(v) for k, v in DEFAULT_STAGE_PROFILES.items()},
        }

    raw = json.loads(path.read_text(encoding="utf-8"))
    if raw.get("model") and raw["model"] != ALLOWED_MODEL:
        raise ValueError(f"Profile model {raw['model']!r} != allowed model {ALLOWED_MODEL!r}")
    stages: dict[str, dict[str, Any]] = {k: dict(v) for k, v in DEFAULT_STAGE_PROFILES.items()}
    for st_name, st_cfg in (raw.get("stages") or {}).items():
        if not isinstance(st_cfg, dict):
            continue
        norm_r = normalize_reasoning_config(st_cfg.get("reasoning"))
        merged = dict(stages.get(st_name, {}))
        merged.update(st_cfg)
        merged["reasoning"] = norm_r
        stages[st_name] = merged

    return {
        "profile_name": raw.get("profile_name", "calibrated"),
        "model": raw.get("model", ALLOWED_MODEL),
        "include_analysis": bool(raw.get("include_analysis", False)),
        "batch_sizes": raw.get("batch_sizes") or {"strategist": 4, "critic": 5, "case_spec": 5, "vision": 4},
        "stages": stages,
    }


def _active_stage_budgets() -> dict[str, dict[str, Any]]:
    prof = load_llm_profile()
    return prof["stages"]


STAGE_LLM_BUDGETS = {k: {"max_tokens": v["max_tokens"], "reasoning": v["reasoning"]} for k, v in DEFAULT_STAGE_PROFILES.items()}


def stage_llm_budget(stage: str, profile: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return {max_tokens, reasoning, timeout_s} for a stage from active profile."""
    stages = (profile or load_llm_profile())["stages"]
    base = stages.get(stage)
    if base is None:
        return {"max_tokens": 1800, "reasoning": None, "timeout_s": 120}
    return {
        "max_tokens": int(base["max_tokens"]),
        "reasoning": normalize_reasoning_config(base.get("reasoning")),
        "timeout_s": int(base.get("timeout_s", 120)),
    }


class CircuitBreakerOpen(RuntimeError):
    """Raised when live LLM calls are halted due to quota, cap, or repeated failures."""


def _empty_stage_stats() -> dict[str, Any]:
    return {
        "live_success": 0,
        "live_failed": 0,
        "cache_hits_live": 0,
        "cache_hits_fallback": 0,
        "mock_calls": 0,
        "deterministic_fallbacks": 0,
        "heuristic_fallbacks": 0,
        "prompt_tokens": 0,
        "visible_completion_tokens": 0,
        "reasoning_tokens": 0,
        "completion_tokens": 0,
        "latencies": [],
    }


@dataclass
class UsageTracker:
    """Tracks per-stage live successes, live failures, cache origin hits, fallbacks, tokens, latency, cost."""

    provider: str
    model: str
    live_calls: int = 0
    live_failed_calls: int = 0
    cache_hits: int = 0
    cache_hits_live: int = 0
    cache_hits_fallback: int = 0
    mock_calls: int = 0
    fallbacks: int = 0
    deterministic_fallbacks: int = 0
    heuristic_fallbacks: int = 0
    prompt_tokens: int = 0
    visible_completion_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    per_stage: dict[str, dict[str, Any]] = field(default_factory=dict)
    latencies_s: list[float] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    throttled: bool = False
    retry_after: str | None = None
    throttled_provider: str | None = None
    throttle_detail: str | None = None

    def record_throttle(
        self,
        *,
        status_code: int,
        retry_after: str | None,
        provider_name: str | None,
        detail: str,
    ) -> None:
        self.throttled = True
        self.retry_after = retry_after
        self.throttled_provider = provider_name
        self.throttle_detail = redact_secrets(f"HTTP {status_code}: {detail}")

    def record(
        self,
        stage: str,
        *,
        source: str,
        usage: dict[str, Any] | None = None,
        latency_s: float | None = None,
    ) -> None:
        st = self.per_stage.setdefault(stage, _empty_stage_stats())

        if source in ("live", "live_success"):
            self.live_calls += 1
            st["live_success"] += 1
        elif source == "live_failed":
            self.live_failed_calls += 1
            st["live_failed"] += 1
        elif source in ("cache", "cache_live"):
            self.cache_hits += 1
            self.cache_hits_live += 1
            st["cache_hits_live"] += 1
        elif source == "cache_fallback":
            self.cache_hits += 1
            self.cache_hits_fallback += 1
            st["cache_hits_fallback"] += 1
        elif source == "mock":
            self.mock_calls += 1
            st["mock_calls"] += 1
        elif source == "heuristic_fallback":
            self.fallbacks += 1
            self.heuristic_fallbacks += 1
            st["heuristic_fallbacks"] += 1
        elif source in ("fallback", "deterministic_fallback"):
            self.fallbacks += 1
            self.deterministic_fallbacks += 1
            st["deterministic_fallbacks"] += 1
        else:
            raise ValueError(f"Unsupported usage source: {source!r}")

        if latency_s is not None and source in ("live", "live_success", "live_failed", "mock"):
            lat = float(latency_s)
            self.latencies_s.append(lat)
            st["latencies"].append(lat)

        if usage and source in ("live", "live_success", "live_failed", "mock"):
            pt = int(usage.get("prompt_tokens") if usage.get("prompt_tokens") is not None else (usage.get("prompt") or 0))
            ct = int(usage.get("completion_tokens") if usage.get("completion_tokens") is not None else (usage.get("completion") or 0))
            details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
            rt = int(details.get("reasoning_tokens") if details.get("reasoning_tokens") is not None else (usage.get("reasoning") or 0))
            vt = max(0, ct - rt)
            tt = int(usage.get("total_tokens") or usage.get("total") or (pt + ct))
            self.prompt_tokens += pt
            self.visible_completion_tokens += vt
            self.completion_tokens += ct
            self.reasoning_tokens += rt
            self.total_tokens += tt
            st["prompt_tokens"] += pt
            st["visible_completion_tokens"] += vt
            st["reasoning_tokens"] += rt
            st["completion_tokens"] += ct
            cost = usage.get("cost")
            if isinstance(cost, (int, float)):
                self.estimated_cost_usd += float(cost)

    @staticmethod
    def _latency_summary(vals: list[float]) -> tuple[float, float, float]:
        if not vals:
            return 0.0, 0.0, 0.0
        sv = sorted(vals)
        idx = min(len(sv) - 1, max(0, int(0.95 * len(sv) - 0.0001)))
        return sum(sv), sum(sv) / len(sv), sv[idx]

    def to_markdown(self, num_requests: int = 500, *, run_status: str | None = None) -> str:
        """Render evaluation/usage_report.md token usage and cost summary."""
        avg_tokens = self.total_tokens / num_requests if num_requests else 0.0
        avg_cost = self.estimated_cost_usd / num_requests if num_requests else 0.0
        lat_tot, lat_avg, lat_p95 = self._latency_summary(self.latencies_s)
        lines = [
            "# Token Usage and Cost Analysis",
            "",
            f"- **Provider:** `{self.provider}`",
            f"- **Model:** `{self.model}`",
            f"- **Execution Status:** `{run_status or ('OFFLINE_ONLY' if self.provider == 'offline' else self.provider.upper())}`",
            f"- **Scored Requests:** {num_requests}",
            f"- **Live Successful Calls:** {self.live_calls}",
            f"- **Live Failed Calls:** {self.live_failed_calls}",
            f"- **Cache Replays (Live Origin):** {self.cache_hits_live}",
            f"- **Cache Replays (Fallback Origin):** {self.cache_hits_fallback}",
            f"- **Mock Calls:** {self.mock_calls}",
            f"- **Total Fallbacks:** {self.fallbacks} (deterministic: {self.deterministic_fallbacks}, heuristic: {self.heuristic_fallbacks})",
            f"- **Total Input (Prompt) Tokens:** {self.prompt_tokens}",
            f"- **Total Output (Completion) Tokens:** {self.completion_tokens} (visible: {self.visible_completion_tokens}, reasoning: {self.reasoning_tokens})",
            f"- **Total Tokens:** {self.total_tokens}",
            f"- **Average Tokens per Request:** {avg_tokens:.2f}",
            f"- **Estimated Total Cost (USD):** ${self.estimated_cost_usd:.4f}" + (" (free tier)" if self.estimated_cost_usd == 0 else ""),
            f"- **Estimated Cost per Request (USD):** ${avg_cost:.6f}",
            f"- **Latency (s):** total={lat_tot:.2f}, avg={lat_avg:.2f}, p95={lat_p95:.2f}",
            "",
            "## Per-Stage Breakdown",
            "",
            "| Stage | Live OK | Live Fail | Cache (Live) | Cache (Fallback) | Mock | Det Fallback | Heur Fallback | Prompt Tok | Visible Tok | Reason Tok | Compl Tok | Avg Lat (s) | P95 Lat (s) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for stage, s in sorted(self.per_stage.items()):
            _, s_avg, s_p95 = self._latency_summary(s.get("latencies") or [])
            lines.append(
                f"| {stage} | {s['live_success']} | {s['live_failed']} | {s['cache_hits_live']} | "
                f"{s['cache_hits_fallback']} | {s['mock_calls']} | {s['deterministic_fallbacks']} | "
                f"{s['heuristic_fallbacks']} | {s['prompt_tokens']} | {s['visible_completion_tokens']} | "
                f"{s['reasoning_tokens']} | {s['completion_tokens']} | {s_avg:.2f} | {s_p95:.2f} |"
            )
        if not self.per_stage:
            lines.append("| none | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |")
        if self.throttled:
            lines.extend([
                "",
                "## Rate-Limit / Throttle State",
                "",
                f"- **Throttled:** `{self.throttled}`",
                f"- **Upstream Provider:** `{self.throttled_provider or 'unknown'}`",
                f"- **Retry-After:** `{self.retry_after or 'not_provided'}`",
                f"- **Detail:** {self.throttle_detail or 'rate-limited'}",
            ])
        if self.errors:
            lines.extend(["", "## Provider Notes / Errors (Redacted)", ""])
            for err in self.errors[:10]:
                lines.append(f"- {redact_secrets(err)}")
        return "\n".join(lines) + "\n"


def _classify_429_scope(retry_after: str | None, err_detail: str) -> tuple[str, int]:
    """Return ('rate_limited_minute', sleep_s) or ('rate_limited_daily', 0)."""
    lower = (err_detail or "").lower()
    sleep_s = 0
    if retry_after:
        try:
            sleep_s = int(float(retry_after.strip()))
        except ValueError:
            sleep_s = 0
    if any(tok in lower for tok in ("daily", "per day", "free-models-per-day", "quota exceeded")):
        return "rate_limited_daily", 0
    if (sleep_s > 0 and sleep_s <= 120) or any(tok in lower for tok in ("minute", "rpm", "rate-limited upstream", "temporarily rate-limited")):
        return "rate_limited_minute", max(10, min(65, sleep_s or 30))
    return "rate_limited_daily", 0


class LLMClient:
    """Cached, budget-capped, ledger-recorded LLM gateway with strict free-tier safety guards."""

    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        cache_dir: Path | str = DEFAULT_CACHE_DIR,
        max_live_calls: int = DEFAULT_MAX_LIVE_CALLS,
        max_consecutive_failures: int = 3,
        timeout_s: int = 120,
        min_pacing_s: float = MIN_PACING_SECONDS,
        mock_handler=None,
        tracker: UsageTracker | None = None,
        ledger: RequestLedger | None = None,
        profile_path: Path | str | None = None,
        replay_dir: Path | str | None = None,
    ):
        self.provider = provider or os.environ.get("ADBUDGET_LLM_PROVIDER", DEFAULT_PROVIDER)
        self.model = model or os.environ.get("ADBUDGET_LLM_MODEL", DEFAULT_MODEL)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_live_calls = max_live_calls
        self.max_consecutive_failures = max_consecutive_failures
        self.timeout_s = timeout_s
        self.min_pacing_s = min_pacing_s
        self.mock_handler = mock_handler
        self.tracker = tracker or UsageTracker(provider=self.provider, model=self.model)
        self.ledger = ledger
        self.profile = load_llm_profile(profile_path)
        self.replay_dir = Path(replay_dir) if replay_dir is not None else DEFAULT_REPLAY_DIR
        self._replay_map = load_replay_ledger(self.replay_dir) if self.provider == "replay" else {}
        self._consecutive_failures = 0
        self._circuit_open = False
        self._circuit_reason = ""
        self._rate_limited_daily = False
        self._rpm_sleeps = 0
        self._last_live_ts: float | None = None

    @staticmethod
    def request_hash(provider: str, model: str, payload: dict[str, Any]) -> str:
        canonical = json.dumps(
            {"provider": provider, "model": model, "payload": payload},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _cache_path(self, req_hash: str) -> Path:
        return self.cache_dir / f"{req_hash}.json"

    def _trip_circuit(self, reason: str) -> None:
        self._circuit_open = True
        self._circuit_reason = redact_secrets(reason)
        self.tracker.errors.append(self._circuit_reason)

    @staticmethod
    def _fallback_kind_for_stage(stage: str) -> str:
        return "heuristic_fallback" if stage.startswith("evidence_classifier_") else "deterministic_fallback"

    def _pace_before_live_request(self) -> None:
        if self._last_live_ts is not None and self.min_pacing_s > 0:
            elapsed = time.monotonic() - self._last_live_ts
            if elapsed < self.min_pacing_s:
                time.sleep(self.min_pacing_s - elapsed)
        self._last_live_ts = time.monotonic()

    @staticmethod
    def _normalized_usage(usage: dict[str, Any] | None) -> dict[str, Any]:
        u = usage or {}
        pt = int(u.get("prompt_tokens") or 0)
        ct = int(u.get("completion_tokens") or 0)
        details = u.get("completion_tokens_details") or u.get("output_tokens_details") or {}
        rt = int(details.get("reasoning_tokens") or 0)
        vt = max(0, ct - rt)
        tt = int(u.get("total_tokens") or (pt + ct))
        cost = float(u.get("cost") or 0.0)
        return {"prompt": pt, "completion": ct, "reasoning": rt, "visible": vt, "total": tt, "cost": cost}

    def chat_json(
        self,
        stage: str,
        messages: list[dict[str, Any]],
        *,
        json_schema: dict[str, Any] | None = None,
        schema_name: str = "response",
        max_tokens: int | None = None,
        reasoning: dict[str, Any] | None = None,
        timeout_s: int | None = None,
        batch_id: str | None = None,
        case_ids: list[str] | None = None,
        use_cache: bool = True,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        """Execute a structured JSON chat completion, returning (parsed_json_or_None, meta)."""
        budget = stage_llm_budget(stage, self.profile)
        if max_tokens is None and reasoning is None:
            resolved_max_tokens = budget["max_tokens"]
            resolved_reasoning = budget.get("reasoning")
        else:
            resolved_max_tokens = int(max_tokens) if max_tokens is not None else budget["max_tokens"]
            resolved_reasoning = normalize_reasoning_config(reasoning)

        eff_timeout = int(timeout_s if timeout_s is not None else budget.get("timeout_s", self.timeout_s))

        payload: dict[str, Any] = {
            "messages": messages,
            "temperature": 0,
            "max_tokens": resolved_max_tokens,
        }
        if resolved_reasoning is not None:
            payload["reasoning"] = resolved_reasoning
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            }

        req_provider_key = "openrouter" if self.provider == "replay" else self.provider
        req_hash = self.request_hash(req_provider_key, self.model, payload)
        cpath = self._cache_path(req_hash)
        fb_kind = self._fallback_kind_for_stage(stage)

        if self.provider == "replay":
            rec = self._replay_map.get(req_hash)
            if rec is None and use_cache and cpath.exists():
                cached = json.loads(cpath.read_text(encoding="utf-8"))
                if cached.get("origin", "live") == "live":
                    rec = cached
            if rec is not None and "parsed" in rec:
                self.tracker.record(stage, source="cache_live", usage=rec.get("usage"))
                return rec["parsed"], {"source": "cache", "origin": "live", "request_hash": req_hash, "model": rec.get("model"), "outcome": "success"}
            self.tracker.record(stage, source=fb_kind)
            return None, {"source": "replay_missing", "reason": f"replay_missing:{req_hash}", "request_hash": req_hash, "outcome": "replay_missing"}

        if use_cache and self.provider != "mock" and cpath.exists():
            cached = json.loads(cpath.read_text(encoding="utf-8"))
            origin = cached.get("origin", "live")
            src = "cache_live" if origin == "live" else "cache_fallback"
            self.tracker.record(stage, source=src, usage=cached.get("usage"))
            return cached.get("parsed"), {
                "source": "cache",
                "origin": origin,
                "request_hash": req_hash,
                "model": cached.get("model"),
                "outcome": "success",
            }

        if self.ledger is not None and req_hash in self.ledger.success_by_hash and use_cache and self.provider != "mock":
            rec = self.ledger.success_by_hash[req_hash]
            self.tracker.record(stage, source="cache_live", usage=rec.get("usage"))
            return rec["parsed"], {
                "source": "cache",
                "origin": "live",
                "request_hash": req_hash,
                "model": rec.get("model"),
                "outcome": "success",
            }

        if self.ledger is not None and req_hash in self.ledger.negative_cache and self.provider == "openrouter":
            prev_out = self.ledger.negative_cache[req_hash]
            self.tracker.record(stage, source=fb_kind)
            return None, {
                "source": fb_kind,
                "reason": f"previously_failed:{prev_out}",
                "outcome": prev_out,
                "request_hash": req_hash,
            }

        if self.provider == "mock":
            if self.mock_handler is None:
                self.tracker.record(stage, source=fb_kind)
                return None, {"source": fb_kind, "reason": "no_mock_handler", "request_hash": req_hash}
            t0 = time.monotonic()
            parsed, usage = self.mock_handler(stage, payload)
            lat_s = round(time.monotonic() - t0, 4)
            self.tracker.record(stage, source="mock", usage=usage, latency_s=lat_s)
            if self.ledger is not None:
                self.ledger.record(
                    {
                        "provenance": "mock",
                        "utc_start": utc_now_iso(),
                        "latency_s": lat_s,
                        "stage": stage,
                        "batch_id": batch_id,
                        "case_ids": case_ids or [],
                        "request_hash": req_hash,
                        "model": "mock",
                        "profile_name": self.profile.get("profile_name"),
                        "http_status": 200,
                        "finish_reason": "stop",
                        "outcome": "success",
                        "usage": self._normalized_usage(usage),
                        "accepted_case_ids": case_ids or [],
                        "rejected_case_ids": [],
                        "raw_error": "",
                        "parsed": parsed,
                    }
                )
            return parsed, {"source": "mock", "origin": "mock", "request_hash": req_hash, "model": "mock", "outcome": "success", "latency_s": lat_s, "usage": usage}

        if self.provider == "offline":
            self.tracker.record(stage, source=fb_kind)
            return None, {"source": fb_kind, "reason": "offline_mode", "request_hash": req_hash}

        if self._circuit_open:
            self.tracker.record(stage, source=fb_kind)
            return None, {"source": fb_kind, "reason": f"circuit_open: {self._circuit_reason}", "outcome": "circuit_open", "request_hash": req_hash}

        if self.tracker.live_calls + self.tracker.live_failed_calls >= self.max_live_calls:
            self._trip_circuit(f"live call cap ({self.max_live_calls}) reached")
            self.tracker.record(stage, source=fb_kind)
            return None, {"source": fb_kind, "reason": self._circuit_reason, "outcome": "circuit_open", "request_hash": req_hash}

        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            self._trip_circuit("OPENROUTER_API_KEY missing")
            self.tracker.record(stage, source=fb_kind)
            return None, {"source": fb_kind, "reason": self._circuit_reason, "outcome": "circuit_open", "request_hash": req_hash}

        if self.model != ALLOWED_MODEL:
            self._trip_circuit(f"Disallowed model {self.model!r}; only free {ALLOWED_MODEL!r} permitted.")
            self.tracker.record(stage, source=fb_kind)
            return None, {"source": fb_kind, "reason": self._circuit_reason, "outcome": "circuit_open", "request_hash": req_hash}

        body = dict(payload)
        body["model"] = self.model
        body["provider"] = {"allow_fallbacks": False}
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        last_err = ""
        outcome = "http_error"
        http_status: int | None = None
        finish_reason: str | None = None
        live_attempted_failed = False
        failed_usage: dict[str, Any] | None = None
        parsed_result: dict[str, Any] | None = None
        resp_model: str = self.model

        t0 = time.monotonic()
        try:
            for send_try in range(2):
                self._pace_before_live_request()
                try:
                    resp = requests.post(OPENROUTER_URL, json=body, headers=headers, timeout=eff_timeout)
                except requests.exceptions.Timeout as exc:
                    live_attempted_failed = True
                    outcome = "timeout"
                    last_err = redact_secrets(f"Request timeout ({eff_timeout}s): {exc}")
                    self._consecutive_failures += 1
                    break
                except requests.exceptions.ConnectionError as exc:
                    if send_try == 0:
                        time.sleep(1.0)
                        continue
                    live_attempted_failed = True
                    outcome = "http_error"
                    last_err = redact_secrets(f"ConnectionError before send: {exc}")
                    self._consecutive_failures += 1
                    break
                except requests.RequestException as exc:
                    live_attempted_failed = True
                    outcome = "http_error"
                    last_err = redact_secrets(str(exc))
                    self._consecutive_failures += 1
                    break

                http_status = int(resp.status_code)

                if http_status in (401, 402, 403):
                    live_attempted_failed = True
                    outcome = "http_error"
                    last_err = f"HTTP {http_status}: {resp.text[:300]}"
                    self._trip_circuit(last_err)
                    break

                if http_status == 429:
                    headers_obj = getattr(resp, "headers", None) or {}
                    retry_after = headers_obj.get("Retry-After") or headers_obj.get("retry-after")
                    provider_name = None
                    err_detail = resp.text[:400]
                    try:
                        err_json = resp.json().get("error") or {}
                        meta_err = err_json.get("metadata") or {}
                        provider_name = meta_err.get("provider_name")
                        if meta_err.get("raw"):
                            err_detail = str(meta_err["raw"])
                    except Exception:
                        pass

                    rl_outcome, sleep_s = _classify_429_scope(retry_after, err_detail)
                    self.tracker.record_throttle(
                        status_code=429,
                        retry_after=retry_after,
                        provider_name=provider_name,
                        detail=err_detail,
                    )
                    if rl_outcome == "rate_limited_minute" and self._rpm_sleeps < 2 and send_try == 0:
                        self._rpm_sleeps += 1
                        if self.ledger is not None:
                            self.ledger.record(
                                {
                                    "provenance": "live",
                                    "utc_start": utc_now_iso(),
                                    "latency_s": round(time.monotonic() - t0, 4),
                                    "stage": stage,
                                    "batch_id": batch_id,
                                    "case_ids": case_ids or [],
                                    "request_hash": req_hash,
                                    "model": self.model,
                                    "profile_name": self.profile.get("profile_name"),
                                    "http_status": 429,
                                    "finish_reason": None,
                                    "outcome": "rate_limited_minute",
                                    "usage": self._normalized_usage(None),
                                    "accepted_case_ids": [],
                                    "rejected_case_ids": [],
                                    "raw_error": redact_secrets(err_detail),
                                }
                            )
                        self.tracker.record(stage, source="live_failed")
                        time.sleep(sleep_s)
                        continue

                    live_attempted_failed = True
                    outcome = rl_outcome
                    last_err = f"HTTP 429 {rl_outcome} (provider={provider_name or 'unknown'}, retry_after={retry_after}): {err_detail}"
                    if rl_outcome == "rate_limited_daily":
                        self._rate_limited_daily = True
                        self._trip_circuit(f"RESUME required: {last_err}")
                    else:
                        self._consecutive_failures += 1
                    break

                if http_status >= 400:
                    live_attempted_failed = True
                    outcome = "http_error"
                    last_err = f"HTTP {http_status}: {resp.text[:300]}"
                    self._consecutive_failures += 1
                    break

                data = resp.json()
                usage = data.get("usage") or {}
                cost_val = usage.get("cost")
                if isinstance(cost_val, (int, float)) and float(cost_val) != 0.0:
                    live_attempted_failed = True
                    failed_usage = usage
                    outcome = "http_error"
                    last_err = f"Non-zero cost detected ({cost_val}); aborting free-tier run."
                    self._trip_circuit(last_err)
                    break

                resp_model = data.get("model") or self.model
                choice = (data.get("choices") or [{}])[0]
                finish_reason = choice.get("finish_reason")
                content = (choice.get("message") or {}).get("content")

                if not content or not str(content).strip():
                    live_attempted_failed = True
                    failed_usage = usage
                    outcome = "empty_length" if finish_reason == "length" else "invalid_json"
                    last_err = f"Empty content (finish_reason={finish_reason})"
                    self._consecutive_failures += 1
                    break

                if finish_reason == "length":
                    live_attempted_failed = True
                    failed_usage = usage
                    outcome = "truncated"
                    last_err = "Truncated response (finish_reason=length)"
                    self._consecutive_failures += 1
                    break

                try:
                    parsed_result = json.loads(content)
                except json.JSONDecodeError as exc:
                    live_attempted_failed = True
                    failed_usage = usage
                    outcome = "invalid_json"
                    last_err = redact_secrets(f"Invalid JSON response: {exc}")
                    self._consecutive_failures += 1
                    break

                outcome = "success"
                self._consecutive_failures = 0
                lat_s = round(time.monotonic() - t0, 4)
                self.tracker.record(stage, source="live_success", usage=usage, latency_s=lat_s)
                record = {
                    "request_hash": req_hash,
                    "origin": "live",
                    "provider": self.provider,
                    "model": resp_model,
                    "usage": usage,
                    "parsed": parsed_result,
                }
                if use_cache:
                    cpath.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                if self.ledger is not None:
                    self.ledger.record(
                        {
                            "provenance": "live",
                            "utc_start": utc_now_iso(),
                            "latency_s": lat_s,
                            "stage": stage,
                            "batch_id": batch_id,
                            "case_ids": case_ids or [],
                            "request_hash": req_hash,
                            "model": resp_model,
                            "profile_name": self.profile.get("profile_name"),
                            "http_status": http_status,
                            "finish_reason": finish_reason,
                            "outcome": "success",
                            "usage": self._normalized_usage(usage),
                            "accepted_case_ids": case_ids or [],
                            "rejected_case_ids": [],
                            "raw_error": "",
                            "parsed": parsed_result,
                        }
                    )
                return parsed_result, {
                    "source": "live",
                    "origin": "live",
                    "request_hash": req_hash,
                    "model": resp_model,
                    "outcome": "success",
                    "latency_s": lat_s,
                    "usage": usage,
                }
        finally:
            if live_attempted_failed:
                lat_s = round(time.monotonic() - t0, 4)
                self.tracker.record(stage, source="live_failed", usage=failed_usage, latency_s=lat_s)
                if self.ledger is not None:
                    self.ledger.record(
                        {
                            "provenance": "live",
                            "utc_start": utc_now_iso(),
                            "latency_s": lat_s,
                            "stage": stage,
                            "batch_id": batch_id,
                            "case_ids": case_ids or [],
                            "request_hash": req_hash,
                            "model": resp_model,
                            "profile_name": self.profile.get("profile_name"),
                            "http_status": http_status,
                            "finish_reason": finish_reason,
                            "outcome": outcome,
                            "usage": self._normalized_usage(failed_usage),
                            "accepted_case_ids": [],
                            "rejected_case_ids": case_ids or [],
                            "raw_error": redact_secrets(last_err),
                        }
                    )

        if self._consecutive_failures >= self.max_consecutive_failures and not self._circuit_open:
            self._trip_circuit(f"consecutive failures ({self._consecutive_failures}): {last_err}")

        self.tracker.record(stage, source=fb_kind)
        if last_err:
            self.tracker.errors.append(redact_secrets(f"{stage}: {last_err}"))
        return None, {
            "source": fb_kind,
            "reason": redact_secrets(last_err or self._circuit_reason),
            "outcome": outcome,
            "request_hash": req_hash,
        }
