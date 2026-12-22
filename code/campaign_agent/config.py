"""Configuration constants and controlled vocabularies."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = Path(os.environ.get("ADBUDGET_DATASET_DIR", REPO_ROOT / "dataset"))

# Status vocabulary from dataset/output_json.md
CONFIRMED = "confirmed"
PENDING = "pending"
UNAVAILABLE = "unavailable"
PARTIAL = "partial_window"
PROJECTED = "projected"

VALID_STATUSES = frozenset({CONFIRMED, PENDING, UNAVAILABLE, PARTIAL, PROJECTED})
VALID_OBJECTIVES = frozenset({"cost_per_outcome", "net_value", "max_confirmed_outcomes"})
VALID_OPERATORS = frozenset({"<=", ">="})

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]
