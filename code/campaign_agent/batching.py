"""Generic batch runner with strict ID validation, single-item retry, and split-on-length recovery."""
from __future__ import annotations

from typing import Any, Callable

from .llm_client import LLMClient


def run_batched_stage(
    *,
    stage: str,
    items: list[dict[str, Any]],
    batch_size: int,
    build_messages: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    json_schema: dict[str, Any],
    schema_name: str,
    extract_items: Callable[[dict[str, Any]], list[dict[str, Any]]],
    validate_item: Callable[[str, dict[str, Any], dict[str, Any]], tuple[bool, Any]],
    client: LLMClient,
    id_key: str = "case_id",
) -> dict[str, dict[str, Any]]:
    """Execute a stage in batches with single split-on-length recovery and single-item retry.

    Returns {item_id: {"status": "live"|"cache_live"|"mock"|"fallback", "data": ..., "reason": ..., "request_hash": ...}}.
    """
    results: dict[str, dict[str, Any]] = {}
    if not items:
        return results

    items_by_id = {str(it[id_key]): it for it in items}
    ordered_ids = [str(it[id_key]) for it in items]

    length_poisoned: set[str] = set()
    single_retried: set[str] = set()
    retry_queue: list[str] = []
    batch_counter = 0

    def _run_chunk(chunk_ids: list[str], *, allow_split: bool) -> None:
        nonlocal batch_counter
        if not chunk_ids:
            return
        if len(chunk_ids) == 1 and chunk_ids[0] in length_poisoned:
            cid = chunk_ids[0]
            results.setdefault(cid, {"status": "fallback", "reason": "fallback:length", "data": None, "request_hash": None})
            return

        batch_counter += 1
        batch_id = f"{stage}_b{batch_counter:04d}"
        chunk_items = [items_by_id[cid] for cid in chunk_ids]
        messages = build_messages(chunk_items)

        parsed, meta = client.chat_json(
            stage,
            messages,
            json_schema=json_schema,
            schema_name=schema_name,
            batch_id=batch_id,
            case_ids=list(chunk_ids),
        )
        outcome = meta.get("outcome") or ""
        req_hash = meta.get("request_hash")

        if parsed is None and outcome in ("truncated", "empty_length"):
            if len(chunk_ids) > 1 and allow_split:
                mid = len(chunk_ids) // 2
                _run_chunk(chunk_ids[:mid], allow_split=False)
                _run_chunk(chunk_ids[mid:], allow_split=False)
                return
            for cid in chunk_ids:
                length_poisoned.add(cid)
                results[cid] = {"status": "fallback", "reason": "fallback:length", "data": None, "request_hash": req_hash}
            return

        if parsed is None:
            src = meta.get("source") or "fallback"
            reason = meta.get("reason") or outcome or src
            for cid in chunk_ids:
                results[cid] = {"status": src if "fallback" in src or src == "replay_missing" else "fallback", "reason": reason, "data": None, "request_hash": req_hash}
            return

        raw_list = extract_items(parsed)
        seen_ids: set[str] = set()
        duplicate_ids: set[str] = set()
        parsed_by_id: dict[str, dict[str, Any]] = {}
        chunk_set = set(chunk_ids)
        for obj in raw_list:
            if not isinstance(obj, dict):
                continue
            oid = str(obj.get(id_key) or "")
            if oid not in chunk_set:
                # Reject mismatched/hallucinated IDs cleanly to block cross-case contamination
                continue
            if oid in seen_ids:
                duplicate_ids.add(oid)
                continue
            seen_ids.add(oid)
            parsed_by_id[oid] = obj

        for dup in duplicate_ids:
            parsed_by_id.pop(dup, None)

        origin = meta.get("origin") or meta.get("source") or "live"
        if meta.get("source") == "cache":
            st_label = "cache_live" if origin == "live" else "cache_fallback"
        elif meta.get("source") == "mock":
            st_label = "mock"
        else:
            st_label = "live"

        for cid in chunk_ids:
            obj = parsed_by_id.get(cid)
            if obj is not None:
                ok, clean_or_reason = validate_item(cid, obj, items_by_id[cid])
                if ok:
                    results[cid] = {
                        "status": st_label,
                        "data": clean_or_reason,
                        "reason": "accepted",
                        "request_hash": req_hash,
                        "usage": meta.get("usage"),
                        "latency_s": meta.get("latency_s"),
                    }
                    continue
                reject_reason = str(clean_or_reason)
            else:
                reject_reason = "duplicate_id" if cid in duplicate_ids else "missing_id"

            if len(chunk_ids) > 1 and cid not in single_retried:
                single_retried.add(cid)
                retry_queue.append(cid)
            else:
                results[cid] = {
                    "status": "fallback",
                    "reason": f"rejected:{reject_reason}",
                    "data": None,
                    "request_hash": req_hash,
                }

    for i in range(0, len(ordered_ids), max(1, batch_size)):
        _run_chunk(ordered_ids[i : i + max(1, batch_size)], allow_split=True)

    for cid in retry_queue:
        if cid not in results:
            _run_chunk([cid], allow_split=False)

    return results
