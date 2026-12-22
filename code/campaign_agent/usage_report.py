"""Generate evaluation/usage_report.md from requests.jsonl and RunStateStore."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .ledger import RequestLedger
from .llm_client import UsageTracker


def _p95(vals: list[float]) -> tuple[float, float, float]:
    if not vals:
        return 0.0, 0.0, 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(0.95 * len(s) - 0.0001)))
    return sum(s), sum(s) / len(s), s[idx]


def render_usage_report_markdown(
    *,
    provider: str,
    model: str,
    num_requests: int,
    run_status: dict[str, Any] | None,
    tracker: UsageTracker,
    ledger: RequestLedger | None = None,
    traces: list[dict[str, Any]] | None = None,
) -> str:
    """Build usage_report.md splitting final-CSV tokens vs wasted attempts."""
    status_str = (run_status or {}).get("status") or ("OFFLINE_ONLY" if provider == "offline" else provider.upper())
    windows_cnt = len((run_status or {}).get("windows") or []) or (1 if tracker.live_calls + tracker.live_failed_calls > 0 else 0)

    # Aggregate ledger if populated; fall back to UsageTracker for single-process mock/offline runs
    l_sum = ledger.summarize(live_only=(provider == "openrouter")) if (ledger and ledger.entries) else None

    if l_sum and l_sum["requests"] > 0:
        all_t = l_sum["totals"]
        succ_t = l_sum["success_totals"]
        by_outcome = l_sum["by_outcome"]
        by_model = l_sum["by_model"]
        by_stage = l_sum["by_stage"]
        lat_tot, lat_avg, lat_p95 = _p95(l_sum["latencies"])
        total_http = l_sum["requests"]
        live_ok = by_outcome.get("success", 0)
        live_fail = sum(v for k, v in by_outcome.items() if k not in ("success", "circuit_open"))
    else:
        all_t = {
            "prompt": tracker.prompt_tokens,
            "visible": tracker.visible_completion_tokens,
            "reasoning": tracker.reasoning_tokens,
            "completion": tracker.completion_tokens,
            "total": tracker.total_tokens,
            "cost": tracker.estimated_cost_usd,
        }
        succ_t = dict(all_t)
        by_outcome = {}
        if tracker.live_calls:
            by_outcome["success"] = tracker.live_calls
        if tracker.live_failed_calls:
            by_outcome["failed"] = tracker.live_failed_calls
        by_model = {
            model: {
                "calls": tracker.live_calls + tracker.live_failed_calls + tracker.mock_calls,
                "success": tracker.live_calls,
                "failed": tracker.live_failed_calls,
                "prompt": tracker.prompt_tokens,
                "visible": tracker.visible_completion_tokens,
                "reasoning": tracker.reasoning_tokens,
                "completion": tracker.completion_tokens,
                "total": tracker.total_tokens,
                "cost": tracker.estimated_cost_usd,
                "latencies": tracker.latencies_s,
            }
        }
        by_stage = {
            st: {
                "calls": s["live_success"] + s["live_failed"] + s["mock_calls"],
                "success": s["live_success"],
                "failed": s["live_failed"],
                "prompt": s["prompt_tokens"],
                "visible": s["visible_completion_tokens"],
                "reasoning": s["reasoning_tokens"],
                "completion": s["completion_tokens"],
                "total": s["prompt_tokens"] + s["completion_tokens"],
                "cost": 0.0,
                "latencies": s.get("latencies") or [],
            }
            for st, s in tracker.per_stage.items()
        }
        lat_tot, lat_avg, lat_p95 = _p95(tracker.latencies_s)
        total_http = tracker.live_calls + tracker.live_failed_calls
        live_ok = tracker.live_calls
        live_fail = tracker.live_failed_calls

    # Tokens whose results actually appear in final CSV (matched by request hashes in traces)
    used_hashes: set[str] = set()
    if traces:
        for tr in traces:
            for st_rec in (tr.get("stages") or {}).values():
                for rh in st_rec.get("request_hashes") or []:
                    used_hashes.add(rh)

    final_csv_tokens = {"prompt": 0, "visible": 0, "reasoning": 0, "completion": 0, "total": 0}
    if ledger and used_hashes:
        seen_h: set[str] = set()
        for rh in used_hashes:
            if rh in seen_h:
                continue
            seen_h.add(rh)
            rec = ledger.success_by_hash.get(rh)
            if rec:
                u = rec.get("usage") or {}
                pt = int(u.get("prompt") or 0)
                ct = int(u.get("completion") or 0)
                rt = int(u.get("reasoning") or 0)
                vt = int(u.get("visible") if u.get("visible") is not None else max(0, ct - rt))
                tt = int(u.get("total") or (pt + ct))
                final_csv_tokens["prompt"] += pt
                final_csv_tokens["visible"] += vt
                final_csv_tokens["reasoning"] += rt
                final_csv_tokens["completion"] += ct
                final_csv_tokens["total"] += tt
    else:
        final_csv_tokens = {
            "prompt": succ_t["prompt"],
            "visible": succ_t["visible"],
            "reasoning": succ_t["reasoning"],
            "completion": succ_t["completion"],
            "total": succ_t["total"],
        }

    avg_tokens = all_t["total"] / num_requests if num_requests else 0.0
    avg_cost = all_t["cost"] / num_requests if num_requests else 0.0
    cost_label = "$0.00 — free tier" if all_t["cost"] == 0 else f"${all_t['cost']:.4f}"

    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Execution Status:** `{status_str}`",
        f"- **Provider:** `{provider}`",
        f"- **Model:** `{model}`",
        f"- **Scored Requests:** {num_requests}",
        f"- **Daily Windows Executed:** {windows_cnt}",
        f"- **Total HTTP Requests:** {total_http} (success={live_ok}, failed={live_fail})",
        f"- **Request Outcomes:** {by_outcome or {'offline': num_requests}}",
        f"- **Cache Replays (Live Origin):** {tracker.cache_hits_live}",
        f"- **Cache Replays (Fallback Origin):** {tracker.cache_hits_fallback}",
        f"- **Mock Calls:** {tracker.mock_calls}",
        f"- **Total Fallbacks:** {tracker.fallbacks} (deterministic: {tracker.deterministic_fallbacks}, heuristic: {tracker.heuristic_fallbacks})",
        f"- **Total Input (Prompt) Tokens:** {all_t['prompt']}",
        f"- **Total Output (Completion) Tokens:** {all_t['completion']} (visible: {all_t['visible']}, reasoning: {all_t['reasoning']})",
        f"- **Total Tokens:** {all_t['total']}",
        f"- **Average Tokens per Request (total / {num_requests}):** {avg_tokens:.2f}",
        f"- **Estimated Total Cost (USD):** {cost_label}",
        f"- **Estimated Cost per Request (USD):** ${avg_cost:.6f}",
        f"- **Latency (s):** total={lat_tot:.2f}, avg={lat_avg:.2f}, p95={lat_p95:.2f}",
        "",
        "## Tokens used by requests whose results appear in the final CSV",
        "",
        f"- **Input Tokens:** {final_csv_tokens['prompt']}",
        f"- **Output Tokens:** {final_csv_tokens['completion']} (visible: {final_csv_tokens['visible']}, reasoning: {final_csv_tokens['reasoning']})",
        f"- **Total Tokens:** {final_csv_tokens['total']}",
        "",
        "## All attempts including wasted/failed",
        "",
        f"- **Input Tokens:** {all_t['prompt']}",
        f"- **Output Tokens:** {all_t['completion']} (visible: {all_t['visible']}, reasoning: {all_t['reasoning']})",
        f"- **Total Tokens:** {all_t['total']}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Model | Calls | OK | Fail | Prompt Tok | Visible Tok | Reason Tok | Compl Tok | Total Tok | Cost (USD) | Avg Lat (s) | P95 Lat (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m_name, m_s in sorted(by_model.items()):
        _, m_avg, m_p95 = _p95(m_s.get("latencies") or [])
        lines.append(
            f"| {m_name} | {m_s['calls']} | {m_s['success']} | {m_s['failed']} | "
            f"{m_s['prompt']} | {m_s['visible']} | {m_s['reasoning']} | {m_s['completion']} | "
            f"{m_s['total']} | ${m_s['cost']:.4f} | {m_avg:.2f} | {m_p95:.2f} |"
        )
    if not by_model:
        lines.append(f"| {model} | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | $0.0000 | 0.00 | 0.00 |")

    lines.extend([
        "",
        "## Per-Stage Breakdown",
        "",
        "| Stage | Calls | OK | Fail | Prompt Tok | Visible Tok | Reason Tok | Compl Tok | Total Tok | Avg Lat (s) | P95 Lat (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for st_name, s in sorted(by_stage.items()):
        _, s_avg, s_p95 = _p95(s.get("latencies") or [])
        lines.append(
            f"| {st_name} | {s['calls']} | {s['success']} | {s['failed']} | "
            f"{s['prompt']} | {s['visible']} | {s['reasoning']} | {s['completion']} | "
            f"{s['total']} | {s_avg:.2f} | {s_p95:.2f} |"
        )
    if not by_stage:
        lines.append("| none | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.00 | 0.00 |")

    if tracker.throttled:
        lines.extend([
            "",
            "## Rate-Limit / Throttle State",
            "",
            f"- **Throttled:** `{tracker.throttled}`",
            f"- **Upstream Provider:** `{tracker.throttled_provider or 'unknown'}`",
            f"- **Retry-After:** `{tracker.retry_after or 'not_provided'}`",
            f"- **Detail:** {tracker.throttle_detail or 'rate-limited'}",
        ])
    if tracker.errors:
        lines.extend(["", "## Provider Notes / Errors (Redacted)", ""])
        for err in tracker.errors[:15]:
            lines.append(f"- {err}")

    return "\n".join(lines) + "\n"
