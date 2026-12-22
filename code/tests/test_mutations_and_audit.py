"""Mutation & file-audit negative tests for row validation and CSV auditing."""
from __future__ import annotations

import copy
import csv
import json
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.config import DATASET_DIR, OUTPUT_COLUMNS  # noqa: E402
from campaign_agent.datastore import DataStore  # noqa: E402
from campaign_agent.validator import validate_row_independently  # noqa: E402
from campaign_agent.writer import build_baseline_case, compact_json  # noqa: E402
from evaluation.audit_csv import audit_csv_file  # noqa: E402


@pytest.fixture(scope="module")
def store():
    with DataStore() as ds:
        yield ds


def _clone_funded_case(store: DataStore, case_id: str = "case_01"):
    row, ctx = build_baseline_case(store, case_id)
    return copy.deepcopy(row), copy.deepcopy(ctx)


def test_mutation_over_budget(store: DataStore):
    row, ctx = _clone_funded_case(store, "case_01")
    allocs = json.loads(row["allocations_json"])
    allocs[0]["allocation_usd"] = 500
    row["allocations_json"] = compact_json(allocs)
    assert any("budget" in p or "limit" in p for p in validate_row_independently(store, row, ctx["allowed_source_ids"]))


def test_mutation_over_scope_cap(store: DataStore):
    row, ctx = _clone_funded_case(store, "case_01")
    allocs = json.loads(row["allocations_json"])
    for a in allocs:
        if a["scope"]["scope_id"] == "scope_110":
            a["allocation_usd"] = 100  # scope_110 cap is 55
    row["allocations_json"] = compact_json(allocs)
    row["unallocated_budget_usd"] = 180 - sum(a["allocation_usd"] for a in allocs)
    assert any("scope cap" in p for p in validate_row_independently(store, row, ctx["allowed_source_ids"]))


def test_mutation_over_ad_limit(store: DataStore):
    row, ctx = _clone_funded_case(store, "case_01")
    allocs = json.loads(row["allocations_json"])
    for a in allocs:
        if a["ad_variant_id"] == "ad_12" and a["scope"]["scope_id"] == "scope_110":
            a["allocation_usd"] = 56  # ad-limit_01 on ad_12@scope_110 is 55
    row["allocations_json"] = compact_json(allocs)
    row["unallocated_budget_usd"] = 180 - sum(a["allocation_usd"] for a in allocs)
    assert any("ad limit" in p for p in validate_row_independently(store, row, ctx["allowed_source_ids"]))


def test_mutation_ineligible_scope_funded(store: DataStore):
    row, ctx = _clone_funded_case(store, "case_02")
    inelig = [s["scope_id"] for s in store.scopes("case_02", eligible_only=False) if not s["eligible"]]
    assert inelig
    allocs = json.loads(row["allocations_json"])
    allocs[0]["scope"]["scope_id"] = inelig[0]
    row["allocations_json"] = compact_json(allocs)
    assert any("ineligible scope" in p for p in validate_row_independently(store, row, ctx["allowed_source_ids"]))


def test_mutation_peer_ad_funded(store: DataStore):
    row, ctx = _clone_funded_case(store, "case_01")
    peer_id = store._db["ads"].execute("SELECT ad_id FROM ads WHERE ad_source='peer' LIMIT 1").fetchone()[0]
    allocs = json.loads(row["allocations_json"])
    allocs[0]["ad_variant_id"] = peer_id
    row["allocations_json"] = compact_json(allocs)
    assert any("peer ad" in p for p in validate_row_independently(store, row, ctx["allowed_source_ids"]))


def test_mutation_unconfirmed_or_failing_ad_funded(store: DataStore):
    # case_01 ad_12@scope_29 has pending secondary (meets_limit=None); ad_13@scope_110 fails secondary (12% > 10%)
    row, ctx = _clone_funded_case(store, "case_01")
    row["allocations_json"] = compact_json([{"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_29"}, "allocation_usd": 10}])
    row["unallocated_budget_usd"] = 170
    assert any("meets_limit=true" in p for p in validate_row_independently(store, row, ctx["allowed_source_ids"]))

    row2, ctx2 = _clone_funded_case(store, "case_01")
    row2["allocations_json"] = compact_json([{"ad_variant_id": "ad_13", "scope": {"scope_id": "scope_110"}, "allocation_usd": 10}])
    row2["unallocated_budget_usd"] = 170
    assert any("meets_limit=true" in p for p in validate_row_independently(store, row2, ctx2["allowed_source_ids"]))


def test_mutation_unreconciled_unallocated(store: DataStore):
    row, ctx = _clone_funded_case(store, "case_01")
    row["unallocated_budget_usd"] = 999
    assert any("unallocated_budget_usd mismatch" in p for p in validate_row_independently(store, row, ctx["allowed_source_ids"]))


def test_mutation_invented_and_post_cutoff_evidence_id(store: DataStore):
    row, ctx = _clone_funded_case(store, "case_01")
    refs = json.loads(row["evidence_refs_json"])
    refs.append({"source_id": "report_FAKE_99999", "detail": "Fabricated citation."})
    row["evidence_refs_json"] = compact_json(refs)
    assert any("unretrieved or post-cutoff" in p for p in validate_row_independently(store, row, ctx["allowed_source_ids"]))

    # Find a real report_id dated AFTER case_01 as_of
    as_of = store.request("case_01")["as_of"]
    future_rid = store._db["outcomes"].execute("SELECT report_id FROM outcome_reports WHERE reported_on > ? LIMIT 1", (as_of,)).fetchone()[0]
    row2, ctx2 = _clone_funded_case(store, "case_01")
    refs2 = json.loads(row2["evidence_refs_json"])
    refs2.append({"source_id": future_rid, "detail": "Post-cutoff report."})
    row2["evidence_refs_json"] = compact_json(refs2)
    assert any("unretrieved or post-cutoff" in p for p in validate_row_independently(store, row2, ctx2["allowed_source_ids"]))


def test_mutation_wrong_meets_limit_and_pending_number(store: DataStore):
    row, ctx = _clone_funded_case(store, "case_01")
    dm = json.loads(row["decision_metrics_json"])
    # Flip meets_limit on confirmed secondary
    for d in dm:
        if d["secondary"]["status"] == "confirmed":
            d["secondary"]["meets_limit"] = not d["secondary"]["meets_limit"]
            break
    row["decision_metrics_json"] = compact_json(dm)
    assert any("meets_limit inconsistent" in p for p in validate_row_independently(store, row, ctx["allowed_source_ids"]))

    # Put numeric value on pending secondary
    row2, ctx2 = _clone_funded_case(store, "case_01")
    dm2 = json.loads(row2["decision_metrics_json"])
    for d in dm2:
        if d["secondary"]["status"] == "pending":
            d["secondary"]["value"] = 5
            break
    row2["decision_metrics_json"] = compact_json(dm2)
    assert any("pending must have null" in p for p in validate_row_independently(store, row2, ctx2["allowed_source_ids"]))


def test_mutation_duplicate_placement_and_missing_dm(store: DataStore):
    row, ctx = _clone_funded_case(store, "case_01")
    allocs = json.loads(row["allocations_json"])
    allocs.append(copy.deepcopy(allocs[0]))
    allocs[0]["allocation_usd"] = 10
    allocs[-1]["allocation_usd"] = 10
    row["allocations_json"] = compact_json(allocs)
    row["unallocated_budget_usd"] = 180 - sum(a["allocation_usd"] for a in allocs)
    assert any("duplicate allocation" in p for p in validate_row_independently(store, row, ctx["allowed_source_ids"]))

    row2, ctx2 = _clone_funded_case(store, "case_01")
    row2["decision_metrics_json"] = "[]"
    assert any("missing from decision_metrics_json" in p for p in validate_row_independently(store, row2, ctx2["allowed_source_ids"]))


def test_v1_partial_window_value_allowed_and_v2_ab_citation_allowed(store: DataStore):
    row, ctx = _clone_funded_case(store, "case_01")
    dm = json.loads(row["decision_metrics_json"])
    dm[0]["primary"]["status"] = "partial_window"
    dm[0]["primary"]["value"] = 8.5
    row["decision_metrics_json"] = compact_json(dm)
    # partial_window carrying a numeric value must NOT trigger a schema error
    probs = validate_row_independently(store, row, ctx["allowed_source_ids"])
    assert not any("partial_window" in p for p in probs)

    # legitimate A/B comparison_id retrieved in case_01 must be allowed in evidence_refs_json
    ab_ids = sorted({r["comparison_id"] for r in ctx["ab_rows"]})
    assert ab_ids
    row2, ctx2 = _clone_funded_case(store, "case_01")
    refs2 = json.loads(row2["evidence_refs_json"])
    refs2.append({"source_id": ab_ids[0], "detail": "Completed A/B test retrieved for case_01."})
    row2["evidence_refs_json"] = compact_json(refs2)
    assert validate_row_independently(store, row2, ctx2["allowed_source_ids"]) == []


def test_v6_bad_creative_and_comparison_schemas(store: DataStore):
    row, ctx = _clone_funded_case(store, "case_01")
    row["creative_recommendations_json"] = compact_json([{"ad_variant_id": "ad_12"}])
    row["comparisons_json"] = compact_json([{"status": "proposed", "comparison_id": "ab-test_01", "arms": "bad", "varied": [], "held_fixed": []}])
    probs = validate_row_independently(store, row, ctx["allowed_source_ids"])
    assert any("creative_recommendations_json" in p for p in probs)
    assert any("comparisons_json" in p for p in probs)


def test_standalone_file_audit_rejects_all_file_mutations(tmp_path: Path, store: DataStore):
    # Create a tiny synthetic 2-row request file and matching valid CSV first
    req_file = tmp_path / "reqs.csv"
    req_file.write_text(
        "case_id,budget_usd\nc1,100\nc2,50\n",
        encoding="utf-8",
        newline="\n",
    )
    valid_row_1 = ["c1", '[{"ad_variant_id":"a1","scope":{"scope_id":"s1"},"allocation_usd":40}]', "60", "[]", "[]", "[]", "[]", "ok"]
    valid_row_2 = ["c2", "[]", "50", "[]", "[]", "[]", "[]", "ok"]

    def write_csv(path: Path, header: list[str], rows: list[list[str]], lineterminator: str = "\n"):
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator=lineterminator)
            w.writerow(header)
            w.writerows(rows)

    good = tmp_path / "good.csv"
    write_csv(good, OUTPUT_COLUMNS, [valid_row_1, valid_row_2])
    assert audit_csv_file(good, req_file) == []

    # 1. Malformed JSON
    bad_json = tmp_path / "bad_json.csv"
    write_csv(bad_json, OUTPUT_COLUMNS, [["c1", "{bad", "100", "[]", "[]", "[]", "[]", "ok"], valid_row_2])
    assert any("invalid JSON" in e for e in audit_csv_file(bad_json, req_file))

    # 2. Missing column
    miss_col = tmp_path / "miss_col.csv"
    write_csv(miss_col, OUTPUT_COLUMNS[:-1], [valid_row_1[:-1], valid_row_2[:-1]])
    assert any("Header mismatch" in e for e in audit_csv_file(miss_col, req_file))

    # 3. Swapped column order
    swapped = list(OUTPUT_COLUMNS)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    swap_csv = tmp_path / "swap.csv"
    write_csv(swap_csv, swapped, [valid_row_1, valid_row_2])
    assert any("Header mismatch" in e for e in audit_csv_file(swap_csv, req_file))

    # 4. Duplicate case_id
    dup_csv = tmp_path / "dup.csv"
    write_csv(dup_csv, OUTPUT_COLUMNS, [valid_row_1, valid_row_1])
    assert any("Duplicate case_id" in e for e in audit_csv_file(dup_csv, req_file))

    # 5. CRLF line endings
    crlf_csv = tmp_path / "crlf.csv"
    write_csv(crlf_csv, OUTPUT_COLUMNS, [valid_row_1, valid_row_2], lineterminator="\r\n")
    assert any("LF line endings" in e for e in audit_csv_file(crlf_csv, req_file))

    # 6. NaN text
    nan_csv = tmp_path / "nan.csv"
    write_csv(nan_csv, OUTPUT_COLUMNS, [["c1", "[]", "NaN", "[]", "[]", "[]", "[]", "ok"], valid_row_2])
    assert any("NaN" in e for e in audit_csv_file(nan_csv, req_file))
