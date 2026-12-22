"""OpenRouter preflight verification without completion spending."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_KEY_URL = "https://openrouter.ai/api/v1/key"
DEFAULT_ALLOWED_MODEL = "nvidia/nemotron-3.5-super-vl:free"
FREE_DAILY_LIMIT_CAP = 50
WINDOW_SAFE_CAP = 45


def run_preflight(
    *,
    model: str = DEFAULT_ALLOWED_MODEL,
    ledger_path: Path | None = None,
    timeout_s: int = 20,
) -> dict[str, Any]:
    """Run metadata-only checks: key presence, zero pricing, and remaining free-tier requests."""
    if model != DEFAULT_ALLOWED_MODEL:
        raise RuntimeError(f"Model {model!r} is disallowed; only {DEFAULT_ALLOWED_MODEL!r} is permitted.")

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")

    req_m = urllib.request.Request(OPENROUTER_MODELS_URL)
    with urllib.request.urlopen(req_m, timeout=timeout_s) as resp:
        models = json.loads(resp.read().decode("utf-8")).get("data", [])

    matched = [m for m in models if m.get("id") == model]
    if not matched:
        raise RuntimeError(f"Model {model!r} not found in OpenRouter /api/v1/models.")
    m_meta = matched[0]
    pricing = m_meta.get("pricing") or {}
    p_prompt = float(pricing.get("prompt", -1))
    p_compl = float(pricing.get("completion", -1))
    if p_prompt != 0.0 or p_compl != 0.0:
        raise RuntimeError(f"Non-zero pricing detected for {model}: {pricing}")

    req_k = urllib.request.Request(OPENROUTER_KEY_URL, headers={"Authorization": f"Bearer {api_key}"})
    with urllib.request.urlopen(req_k, timeout=timeout_s) as resp:
        k_headers = {k.lower(): v for k, v in resp.headers.items() if "ratelimit" in k.lower() or "retry" in k.lower()}
        k_data = json.loads(resp.read().decode("utf-8")).get("data", {})

    daily_info = k_data.get("free_model_daily_requests") or {}
    rem_raw = daily_info.get("remaining")
    quota_source = "openrouter_key_api"
    if isinstance(rem_raw, (int, float)):
        remaining = int(rem_raw)
    else:
        quota_source = "local_ledger_estimate"
        used_24h = 0
        if ledger_path and ledger_path.exists():
            for line in ledger_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    used_24h += 1
        remaining = max(0, FREE_DAILY_LIMIT_CAP - used_24h)

    planned_window_requests = max(0, min(remaining - 3, WINDOW_SAFE_CAP))
    return {
        "ok": True,
        "model": model,
        "pricing": {"prompt": p_prompt, "completion": p_compl},
        "context_length": m_meta.get("context_length"),
        "max_completion_tokens": (m_meta.get("top_provider") or {}).get("max_completion_tokens"),
        "supported_parameters": m_meta.get("supported_parameters") or [],
        "reasoning_mandatory": (m_meta.get("reasoning") or {}).get("mandatory"),
        "quota_source": quota_source,
        "is_free_tier": k_data.get("is_free_tier"),
        "free_model_daily_requests": daily_info,
        "remaining_daily_requests": remaining,
        "planned_window_requests": planned_window_requests,
        "quota_reset_exposed": k_data.get("limit_reset") is not None,
        "rate_headers": k_headers,
    }
