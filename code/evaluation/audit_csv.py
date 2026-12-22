"""Standalone file-level CSV audit (independent of campaign_agent generation code).

Verifies output CSV file-level requirements:
  - UTF-8 encoding and LF-only line endings (no CRLF)
  - Exact 8-column header order
  - Row count and case_ids matching the requests CSV (no duplicates)
  - Every _json cell parses as a compact single-line JSON array
  - Finite numeric unallocated_budget_usd reconciling to budget_usd - sum(allocations)
  - No NaN / Infinity text in numeric/JSON outputs
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

EXPECTED_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]

_BAD_NUM_TOKEN_RE = re.compile(r"(?<!\w)(?:NaN|-?Infinity)\b")


def audit_csv_file(csv_path: Path | str, requests_csv_path: Path | str | None = None) -> list[str]:
    """Run independent file-level checks on output.csv. Returns list of failure descriptions."""
    path = Path(csv_path)
    repo_root = Path(__file__).resolve().parents[2]
    req_path = Path(requests_csv_path) if requests_csv_path else (repo_root / "dataset" / "marketing_requests.csv")

    errors: list[str] = []
    if not path.exists():
        return [f"File does not exist: {path}"]

    raw_bytes = path.read_bytes()
    if b"\r\n" in raw_bytes or b"\r" in raw_bytes:
        errors.append("File must use LF line endings only (found CR)")

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return [f"File is not valid UTF-8: {exc}"]

    with open(req_path, "r", encoding="utf-8", newline="") as f:
        expected_budgets = {r["case_id"]: float(r["budget_usd"]) for r in csv.DictReader(f)}

    if not text:
        return ["CSV file is empty"]

    reader = csv.reader(io.StringIO(text, newline=""))
    try:
        header = next(reader)
    except StopIteration:
        return ["Missing CSV header"]

    if header != EXPECTED_COLUMNS:
        errors.append(f"Header mismatch: got {header!r}, expected {EXPECTED_COLUMNS!r}")
        return errors

    seen_ids: set[str] = set()
    row_count = 0
    for idx, row_vals in enumerate(reader, start=1):
        row_count += 1
        if len(row_vals) != len(EXPECTED_COLUMNS):
            errors.append(f"Row {idx}: expected {len(EXPECTED_COLUMNS)} columns, got {len(row_vals)}")
            continue
        row = dict(zip(EXPECTED_COLUMNS, row_vals))
        cid = row["case_id"]
        if cid in seen_ids:
            errors.append(f"Duplicate case_id: {cid}")
        seen_ids.add(cid)

        # Unallocated numeric check
        bad_tok = _BAD_NUM_TOKEN_RE.search(row["unallocated_budget_usd"])
        if bad_tok:
            errors.append(f"{cid}: invalid numeric token {bad_tok.group(0)} in unallocated_budget_usd")
            unalloc = None
        else:
            try:
                unalloc = float(row["unallocated_budget_usd"])
                if not math.isfinite(unalloc) or unalloc < -1e-9:
                    errors.append(f"{cid}: unallocated_budget_usd must be finite >= 0, got {unalloc}")
            except ValueError:
                errors.append(f"{cid}: unallocated_budget_usd not numeric: {row['unallocated_budget_usd']!r}")
                unalloc = None

        alloc_sum = 0.0
        for col in JSON_COLUMNS:
            raw_cell = row[col]
            if "\n" in raw_cell or "\r" in raw_cell:
                errors.append(f"{cid}.{col}: JSON cell must be single-line")
            bad_cell_tok = _BAD_NUM_TOKEN_RE.search(raw_cell)
            if bad_cell_tok:
                errors.append(f"{cid}.{col}: contains {bad_cell_tok.group(0)}")
            try:
                parsed: Any = json.loads(raw_cell)
            except json.JSONDecodeError as exc:
                errors.append(f"{cid}.{col}: invalid JSON ({exc})")
                continue
            if not isinstance(parsed, list):
                errors.append(f"{cid}.{col}: JSON root must be an array")
                continue
            compact = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
            if raw_cell != compact:
                errors.append(f"{cid}.{col}: JSON must be compact single-line without extra whitespace")
            if col == "allocations_json":
                for item in parsed:
                    if isinstance(item, dict) and isinstance(item.get("allocation_usd"), (int, float)):
                        alloc_sum += float(item["allocation_usd"])

        if cid in expected_budgets and unalloc is not None:
            if abs((alloc_sum + unalloc) - expected_budgets[cid]) > 0.005:
                errors.append(
                    f"{cid}: budget reconciliation error (alloc {alloc_sum} + unalloc {unalloc} != {expected_budgets[cid]})"
                )

        if not row["rationale"].strip():
            errors.append(f"{cid}: rationale is empty")

    if row_count != len(expected_budgets):
        errors.append(f"Row count {row_count} != expected {len(expected_budgets)}")

    missing_ids = sorted(set(expected_budgets.keys()) - seen_ids)
    extra_ids = sorted(seen_ids - set(expected_budgets.keys()))
    if missing_ids:
        errors.append(f"Missing {len(missing_ids)} case_ids (first 5: {missing_ids[:5]})")
    if extra_ids:
        errors.append(f"Unexpected {len(extra_ids)} case_ids (first 5: {extra_ids[:5]})")

    return errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone file-level audit for output.csv")
    ap.add_argument("--csv", default=str(Path(__file__).resolve().parents[2] / "output.csv"))
    ap.add_argument("--requests", default=None)
    args = ap.parse_args()

    errors = audit_csv_file(args.csv, args.requests)
    if errors:
        print(f"AUDIT FAILED ({len(errors)} error(s)):")
        for err in errors[:20]:
            print(f"  - {err}")
        return 1
    print(f"AUDIT PASSED: {args.csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
