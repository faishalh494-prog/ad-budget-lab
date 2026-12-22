"""Bounded OpenRouter free-tier smoke test (hard cap: max 3 API calls).

Tests strictly:
  1. Strict JSON-schema output (response_format json_schema)
  2. Tool calling (function tool definition)
  3. Image input (multimodal base64 JPEG from dataset/media)

Safety guarantees:
  - Uses ONLY OPENROUTER_API_KEY (or --provider mock for offline self-test).
  - Never touches ANTHROPIC_AUTH_TOKEN.
  - Enforces provider.allow_fallbacks = false (no paid model fallbacks).
  - Enforces a hard ceiling of 3 HTTP calls per invocation.
  - Redacts any secret tokens from console output and saved reports.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = "nvidia/nemotron-3.5-super-vl:free"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_REQUESTS = 3


def redact_secrets(text: str) -> str:
    """Redact any sensitive environment variable values from output."""
    for key in ("OPENROUTER_API_KEY", "ANTHROPIC_AUTH_TOKEN", "LLM_API_KEY", "WATSONX_API_KEY"):
        val = os.environ.get(key)
        if val:
            text = text.replace(val, "***REDACTED***")
    return text


def _pick_sample_jpeg() -> Path:
    media_dir = REPO_ROOT / "dataset" / "media"
    jpgs = sorted(media_dir.rglob("*.jpg"))
    if not jpgs:
        raise FileNotFoundError(f"No .jpg files found under {media_dir}")
    return min(jpgs, key=lambda p: p.stat().st_size)


def _encode_resized_jpeg_data_url(path: Path, max_side: int = 512) -> str:
    with Image.open(path) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((max_side, max_side))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=80)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class SmokeClient:
    """Thin OpenRouter client with a strict per-run request counter."""

    def __init__(self, provider: str, model: str, max_requests: int = MAX_REQUESTS):
        self.provider = provider
        self.model = model
        self.max_requests = max_requests
        self.calls_made = 0

    def post_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self.calls_made >= self.max_requests:
            raise RuntimeError(f"Hard request cap ({self.max_requests}) reached; aborting.")
        self.calls_made += 1

        if self.provider == "mock":
            return self._mock_response(payload)

        api_key = os.environ.get("OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set in environment.")

        body = dict(payload)
        body["model"] = self.model
        body["provider"] = {"allow_fallbacks": False}
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        t0 = time.perf_counter()
        resp = requests.post(OPENROUTER_URL, json=body, headers=headers, timeout=90)
        latency = round(time.perf_counter() - t0, 3)

        rate_headers = {
            k: v
            for k, v in resp.headers.items()
            if "ratelimit" in k.lower() or "openrouter" in k.lower()
        }

        if resp.status_code >= 400:
            return {
                "ok": False,
                "status_code": resp.status_code,
                "latency_s": latency,
                "rate_headers": rate_headers,
                "error": redact_secrets(resp.text[:800]),
            }

        data = resp.json()
        return {
            "ok": True,
            "status_code": resp.status_code,
            "latency_s": latency,
            "rate_headers": rate_headers,
            "model_returned": data.get("model"),
            "usage": data.get("usage"),
            "choice": (data.get("choices") or [{}])[0],
        }

    @staticmethod
    def _mock_response(payload: dict[str, Any]) -> dict[str, Any]:
        if "tools" in payload:
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_mock_1",
                        "type": "function",
                        "function": {"name": "get_campaign_budget", "arguments": '{"case_id":"case_01"}'},
                    }
                ],
            }
        elif any(
            isinstance(c, list) and any(p.get("type") == "image_url" for p in c if isinstance(p, dict))
            for c in (m.get("content") for m in payload.get("messages", []))
        ):
            msg = {"role": "assistant", "content": "A product photograph with text overlay."}
        else:
            msg = {"role": "assistant", "content": '{"objective":"cost_per_outcome","budget_usd":180}'}
        return {
            "ok": True,
            "status_code": 200,
            "latency_s": 0.001,
            "rate_headers": {},
            "model_returned": "mock",
            "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
            "choice": {"message": msg, "finish_reason": "stop"},
        }


def run_smoke_tests(provider: str, model: str, max_tokens: int = 1500) -> dict[str, Any]:
    client = SmokeClient(provider=provider, model=model, max_requests=MAX_REQUESTS)
    results: dict[str, Any] = {"provider": provider, "model": model, "max_tokens": max_tokens, "tests": {}}

    # 1. Strict JSON-schema output
    json_payload = {
        "messages": [
            {
                "role": "user",
                "content": "Extract objective='cost_per_outcome' and budget_usd=180 as JSON.",
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "budget_spec",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": {
                        "objective": {"type": "string", "enum": ["cost_per_outcome", "net_value", "max_confirmed_outcomes"]},
                        "budget_usd": {"type": "number"},
                    },
                    "required": ["objective", "budget_usd"],
                    "additionalProperties": False,
                },
            },
        },
    }
    r1 = client.post_chat(json_payload)
    json_valid = False
    parsed_json = None
    if r1.get("ok"):
        content = (r1["choice"].get("message") or {}).get("content") or ""
        try:
            parsed_json = json.loads(content)
            json_valid = (
                isinstance(parsed_json, dict)
                and parsed_json.get("objective") == "cost_per_outcome"
                and parsed_json.get("budget_usd") == 180
            )
        except json.JSONDecodeError:
            json_valid = False
    r1["json_valid"] = json_valid
    r1["parsed_json"] = parsed_json
    results["tests"]["strict_json_schema"] = r1

    # 2. Tool calling
    tool_payload = {
        "messages": [
            {
                "role": "user",
                "content": "Call get_campaign_budget for case_id 'case_01'. Do not answer in prose.",
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_campaign_budget",
                    "description": "Retrieve budget for a campaign case_id.",
                    "parameters": {
                        "type": "object",
                        "properties": {"case_id": {"type": "string"}},
                        "required": ["case_id"],
                        "additionalProperties": False,
                    },
                },
            }
        ],
        "tool_choice": "auto",
    }
    r2 = client.post_chat(tool_payload)
    tool_valid = False
    if r2.get("ok"):
        tcalls = (r2["choice"].get("message") or {}).get("tool_calls") or []
        tool_valid = any((tc.get("function") or {}).get("name") == "get_campaign_budget" for tc in tcalls)
    r2["tool_valid"] = tool_valid
    results["tests"]["tool_calling"] = r2

    # 3. Image input
    img_path = _pick_sample_jpeg()
    data_url = _encode_resized_jpeg_data_url(img_path)
    vision_payload = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "What specific product is shown and what exact text or CTA appears in this ad image? Reply concisely in 1-2 sentences.",
                    },
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    r3 = client.post_chat(vision_payload)
    r3["image_file"] = img_path.relative_to(REPO_ROOT).as_posix()
    results["tests"]["image_input"] = r3
    results["calls_made"] = client.calls_made
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["openrouter", "mock"], default="openrouter")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--max-tokens", type=int, default=1500)
    args = ap.parse_args()

    res = run_smoke_tests(provider=args.provider, model=args.model, max_tokens=args.max_tokens)
    print(redact_secrets(json.dumps(res, indent=2, ensure_ascii=False)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
