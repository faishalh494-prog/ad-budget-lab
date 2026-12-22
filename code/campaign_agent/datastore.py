"""Read-only SQLite, CSV, brief, and media access layer.

Invariants:
  1. All 8 SQLite databases are opened with URI mode=ro (write attempts raise OperationalError).
  2. Every SQL query uses parameterized (?) bindings (no string interpolation of inputs).
  3. Every time-dependent query requires an explicit ISO date `as_of` (YYYY-MM-DD) enforced in SQL.
  4. Every returned row preserves its source primary key for provenance and citation validation.
  5. Multi-image carousel `media_path` values separated by newlines are parsed into individual paths.
"""
from __future__ import annotations

import csv
import re
import sqlite3
from pathlib import Path
from typing import Any

from .config import DATASET_DIR

_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BRIEF_ID_RE = re.compile(r"\*\*Campaign ID\*\*\s*`(campaign_\d+)`")

_NUMERIC_REQUEST_FIELDS = frozenset({
    "budget_usd",
    "outcome_value_usd",
    "incentive_cost_usd",
    "secondary_limit_pct",
})


def validate_iso_date(value: str) -> str:
    """Validate that `value` is a strict YYYY-MM-DD date string."""
    if not isinstance(value, str) or not _ISO_DATE_RE.match(value):
        raise ValueError(f"as_of must be an ISO date YYYY-MM-DD, got {value!r}")
    return value


def _parse_optional_float(val: str | None) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def parse_media_paths(raw_media_path: str | None) -> list[str]:
    """Split newline-separated carousel paths into normalized relative paths."""
    if not raw_media_path:
        return []
    return [line.strip().replace("\\", "/") for line in raw_media_path.splitlines() if line.strip()]


class DataStore:
    """Read-only interface to the AdBudget Lab campaign dataset."""

    _DB_FILES = {
        "scopes": "case_scopes.sqlite",
        "limits": "ad_limits.sqlite",
        "ads": "ads.sqlite",
        "delivery": "delivery_report.sqlite",
        "outcomes": "outcome_reports.sqlite",
        "secondary": "secondary_reports.sqlite",
        "ab": "ab_tests.sqlite",
        "video": "video_segment_metrics.sqlite",
    }

    def __init__(self, dataset_dir: Path | str = DATASET_DIR):
        self.dir = Path(dataset_dir)
        self._db: dict[str, sqlite3.Connection] = {}
        for key, filename in self._DB_FILES.items():
            db_path = (self.dir / filename).resolve()
            conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
            self._db[key] = conn

        self._requests: dict[str, dict[str, Any]] = {}
        for filename, is_sample in (("marketing_requests.csv", False), ("sample_marketing_requests.csv", True)):
            with open(self.dir / filename, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    parsed: dict[str, Any] = {
                        k: (_parse_optional_float(v) if k in _NUMERIC_REQUEST_FIELDS else v)
                        for k, v in row.items()
                    }
                    parsed["is_sample"] = is_sample
                    self._requests[row["case_id"]] = parsed

        self._briefs: dict[str, str] = {}
        for brief_path in sorted((self.dir / "campaign_briefs").glob("*.md")):
            text = brief_path.read_text(encoding="utf-8")
            match = _BRIEF_ID_RE.search(text)
            if match:
                self._briefs[match.group(1)] = text

    def close(self) -> None:
        for conn in self._db.values():
            conn.close()
        self._db.clear()

    def __enter__(self) -> DataStore:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _query(self, db_key: str, sql: str, params: tuple[Any, ...]) -> list[dict[str, Any]]:
        rows = self._db[db_key].execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _placeholders(items: list[str] | tuple[str, ...]) -> str:
        return ",".join("?" * len(items))

    # ---- Requests & briefs ----------------------------------------------------
    def case_ids(self, scored_only: bool = True) -> list[str]:
        return [cid for cid, req in self._requests.items() if not (scored_only and req["is_sample"])]

    def request(self, case_id: str) -> dict[str, Any]:
        return dict(self._requests[case_id])

    def brief(self, campaign_id: str) -> str | None:
        return self._briefs.get(campaign_id)

    # ---- Non-dated metadata ---------------------------------------------------
    def scopes(self, case_id: str, eligible_only: bool = True) -> list[dict[str, Any]]:
        sql = "SELECT * FROM case_scopes WHERE case_id = ?"
        if eligible_only:
            sql += " AND eligible = 1"
        sql += " ORDER BY scope_id"
        return self._query("scopes", sql, (case_id,))

    def ads(self, ad_ids: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
        if not ad_ids:
            return []
        sql = f"SELECT * FROM ads WHERE ad_id IN ({self._placeholders(ad_ids)}) ORDER BY ad_id"
        rows = self._query("ads", sql, tuple(ad_ids))
        for row in rows:
            paths = parse_media_paths(row.get("media_path"))
            row["media_files"] = paths
            row["missing_media_files"] = [p for p in paths if not (self.dir / p).exists()]
        return rows

    def campaign_ads(self, campaign_id: str) -> list[dict[str, Any]]:
        sql = "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id"
        rows = self._query("ads", sql, (campaign_id,))
        for row in rows:
            paths = parse_media_paths(row.get("media_path"))
            row["media_files"] = paths
            row["missing_media_files"] = [p for p in paths if not (self.dir / p).exists()]
        return rows

    # ---- Time-gated evidence queries (as_of REQUIRED) -------------------------
    def deliveries(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        validate_iso_date(as_of)
        if not scope_ids:
            return []
        sql = (
            f"SELECT * FROM delivery_report WHERE scope_id IN ({self._placeholders(scope_ids)}) "
            "AND delivery_date <= ? ORDER BY ad_id, scope_id, delivery_date, delivery_id"
        )
        return self._query("delivery", sql, (*scope_ids, as_of))

    def outcome_reports(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        validate_iso_date(as_of)
        if not delivery_ids:
            return []
        sql = (
            f"SELECT * FROM outcome_reports WHERE delivery_id IN ({self._placeholders(delivery_ids)}) "
            "AND reported_on <= ? ORDER BY delivery_id, reported_on, report_id"
        )
        return self._query("outcomes", sql, (*delivery_ids, as_of))

    def secondary_reports(self, delivery_ids: list[str], metric: str, as_of: str) -> list[dict[str, Any]]:
        validate_iso_date(as_of)
        if not delivery_ids:
            return []
        sql = (
            f"SELECT * FROM secondary_reports WHERE delivery_id IN ({self._placeholders(delivery_ids)}) "
            "AND metric = ? AND reported_on <= ? ORDER BY delivery_id, reported_on, report_id"
        )
        return self._query("secondary", sql, (*delivery_ids, metric, as_of))

    def ad_limits(self, scope_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        validate_iso_date(as_of)
        if not scope_ids:
            return []
        sql = (
            f"SELECT * FROM ad_limits WHERE scope_id IN ({self._placeholders(scope_ids)}) "
            "AND reported_on <= ? AND effective_on <= ? "
            "ORDER BY scope_id, ad_id, effective_on, reported_on, limit_id"
        )
        return self._query("limits", sql, (*scope_ids, as_of, as_of))

    def ab_rows(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        validate_iso_date(as_of)
        if not delivery_ids:
            return []
        sql = (
            f"SELECT * FROM ab_tests WHERE delivery_id IN ({self._placeholders(delivery_ids)}) "
            "AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id"
        )
        return self._query("ab", sql, (*delivery_ids, as_of))

    def ab_comparison_rows(self, comparison_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        validate_iso_date(as_of)
        if not comparison_ids:
            return []
        sql = (
            f"SELECT * FROM ab_tests WHERE comparison_id IN ({self._placeholders(comparison_ids)}) "
            "AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id"
        )
        return self._query("ab", sql, (*comparison_ids, as_of))

    def video_segments(self, delivery_ids: list[str], as_of: str) -> list[dict[str, Any]]:
        validate_iso_date(as_of)
        if not delivery_ids:
            return []
        sql = (
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({self._placeholders(delivery_ids)}) "
            "AND reported_on <= ? ORDER BY delivery_id, segment_start_ms, segment_report_id"
        )
        return self._query("video", sql, (*delivery_ids, as_of))
