"""Append-only JSONL HTTP attempt ledger and replay store."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_SECRET_KEYS = ("OPENROUTER_API_KEY", "ANTHROPIC_AUTH_TOKEN", "LLM_API_KEY", "WATSONX_API_KEY")

PERMANENT_FAILURE_OUTCOMES = frozenset({
    "empty_length",
    "truncated",
    "invalid_json",
    "schema_invalid",
    "http_error",
    "timeout",
    "rate_limited_daily",
})


def redact_text(text: str) -> str:
    out = text
    for key in _SECRET_KEYS:
        val = os.environ.get(key)
        if val:
            out = out.replace(val, "***REDACTED***")
    return out


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class RequestLedger:
    """Append-only per-request ledger (`requests.jsonl`) driving negative cache, replay, and reporting."""

    def __init__(self, ledger_path: Path | str | None = None):
        self.path = Path(ledger_path) if ledger_path is not None else None
        self.entries: list[dict[str, Any]] = []
        self.negative_cache: dict[str, str] = {}
        self.success_by_hash: dict[str, dict[str, Any]] = {}
        if self.path is not None and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self._index_entry(entry)

    def _index_entry(self, entry: dict[str, Any]) -> None:
        self.entries.append(entry)
        req_hash = entry.get("request_hash")
        outcome = entry.get("outcome")
        if not req_hash:
            return
        if outcome == "success":
            self.success_by_hash[req_hash] = entry
            self.negative_cache.pop(req_hash, None)
        elif outcome in PERMANENT_FAILURE_OUTCOMES and req_hash not in self.success_by_hash:
            self.negative_cache[req_hash] = str(outcome)

    def next_seq(self) -> int:
        return len(self.entries) + 1

    def record(self, entry: dict[str, Any]) -> dict[str, Any]:
        clean = dict(entry)
        clean.setdefault("seq", self.next_seq())
        clean.setdefault("utc_start", utc_now_iso())
        if clean.get("raw_error"):
            clean["raw_error"] = redact_text(str(clean["raw_error"]))
        self._index_entry(clean)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(clean, ensure_ascii=False, separators=(",", ":")) + "\n")
                f.flush()
        return clean

    def has_live_entries(self) -> bool:
        return any(e.get("provenance", "live") == "live" for e in self.entries)

    def get_replay_record(self, request_hash: str) -> dict[str, Any] | None:
        return self.success_by_hash.get(request_hash)

    def summarize(self, *, live_only: bool = False) -> dict[str, Any]:
        """Aggregate exact request counts, token splits, cost, latency, and per-stage/model stats."""
        rows = [
            e for e in self.entries
            if not live_only or e.get("provenance", "live") == "live"
        ]
        by_outcome: dict[str, int] = {}
        by_stage: dict[str, dict[str, Any]] = {}
        by_model: dict[str, dict[str, Any]] = {}
        latencies: list[float] = []
        totals = {"prompt": 0, "completion": 0, "reasoning": 0, "visible": 0, "total": 0, "cost": 0.0}
        success_totals = {"prompt": 0, "completion": 0, "reasoning": 0, "visible": 0, "total": 0, "cost": 0.0}

        for e in rows:
            outcome = str(e.get("outcome") or "unknown")
            stage = str(e.get("stage") or "unknown")
            model = str(e.get("model") or "unknown")
            lat = e.get("latency_s")
            if isinstance(lat, (int, float)):
                latencies.append(float(lat))

            by_outcome[outcome] = by_outcome.get(outcome, 0) + 1
            u = e.get("usage") or {}
            pt = int(u.get("prompt") or 0)
            ct = int(u.get("completion") or 0)
            rt = int(u.get("reasoning") or 0)
            vt = int(u.get("visible") if u.get("visible") is not None else max(0, ct - rt))
            tt = int(u.get("total") or (pt + ct))
            cost = float(u.get("cost") or 0.0)

            totals["prompt"] += pt
            totals["completion"] += ct
            totals["reasoning"] += rt
            totals["visible"] += vt
            totals["total"] += tt
            totals["cost"] += cost
            if outcome == "success":
                success_totals["prompt"] += pt
                success_totals["completion"] += ct
                success_totals["reasoning"] += rt
                success_totals["visible"] += vt
                success_totals["total"] += tt
                success_totals["cost"] += cost

            for bucket, key in ((by_stage, stage), (by_model, model)):
                b = bucket.setdefault(
                    key,
                    {
                        "calls": 0,
                        "success": 0,
                        "failed": 0,
                        "prompt": 0,
                        "visible": 0,
                        "reasoning": 0,
                        "completion": 0,
                        "total": 0,
                        "cost": 0.0,
                        "latencies": [],
                    },
                )
                b["calls"] += 1
                if outcome == "success":
                    b["success"] += 1
                elif outcome != "circuit_open":
                    b["failed"] += 1
                b["prompt"] += pt
                b["visible"] += vt
                b["reasoning"] += rt
                b["completion"] += ct
                b["total"] += tt
                b["cost"] += cost
                if isinstance(lat, (int, float)):
                    b["latencies"].append(float(lat))

        return {
            "requests": len(rows),
            "by_outcome": by_outcome,
            "totals": totals,
            "success_totals": success_totals,
            "by_stage": by_stage,
            "by_model": by_model,
            "latencies": latencies,
        }


def load_replay_ledger(ledger_dir: Path) -> dict[str, dict[str, Any]]:
    """Load sanitized successful records from evaluation/llm_run_ledger/ for --provider replay."""
    records: dict[str, dict[str, Any]] = {}
    if not ledger_dir.exists():
        return records
    jpath = ledger_dir / "successful_requests.jsonl"
    if jpath.exists():
        for line in jpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rh = rec.get("request_hash")
            if rh and "parsed" in rec:
                records[rh] = rec
    for p in sorted(ledger_dir.glob("*.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        rh = rec.get("request_hash") or p.stem
        if "parsed" in rec:
            records.setdefault(rh, rec)
    return records


def export_sanitized_run_ledger(ledger: RequestLedger, dest_dir: Path) -> int:
    """Write sanitized successful request records into evaluation/llm_run_ledger/."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_file = dest_dir / "successful_requests.jsonl"
    kept: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for rh, e in sorted(ledger.success_by_hash.items()):
        if rh in seen_hashes or "parsed" not in e:
            continue
        seen_hashes.add(rh)
        kept.append(
            {
                "request_hash": rh,
                "stage": e.get("stage"),
                "case_ids": e.get("case_ids") or [],
                "model": e.get("model"),
                "profile_name": e.get("profile_name"),
                "usage": e.get("usage") or {},
                "origin": "live",
                "parsed": e["parsed"],
            }
        )
    with open(out_file, "w", encoding="utf-8", newline="\n") as f:
        for rec in kept:
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    return len(kept)
