"""Regression, property, security, and calibration tests for datastore, metrics, and allocator."""
from __future__ import annotations

import csv
import json
import sqlite3
import sys
from pathlib import Path

import pytest

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.allocator import baseline_allocation  # noqa: E402
from campaign_agent.config import CONFIRMED, DATASET_DIR, PARTIAL, PENDING, REPO_ROOT  # noqa: E402
from campaign_agent.datastore import DataStore, parse_media_paths  # noqa: E402
from campaign_agent.metrics import AdScopeMetrics, compute_case_metrics  # noqa: E402
from campaign_agent.validator import validate_row_independently  # noqa: E402
from campaign_agent.writer import build_baseline_case  # noqa: E402


@pytest.fixture(scope="module")
def store():
    with DataStore() as ds:
        yield ds


def test_no_leakage_after_as_of_all_537_cases(store: DataStore):
    for cid in store.case_ids(scored_only=False):
        req = store.request(cid)
        as_of = req["as_of"]
        scopes = [s["scope_id"] for s in store.scopes(cid, eligible_only=False)]
        deliveries = store.deliveries(scopes, as_of)
        d_ids = [d["delivery_id"] for d in deliveries]
        assert all(d["delivery_date"] <= as_of for d in deliveries)
        assert all(r["reported_on"] <= as_of for r in store.outcome_reports(d_ids, as_of))
        assert all(r["reported_on"] <= as_of for r in store.secondary_reports(d_ids, req["secondary_metric"], as_of))
        assert all(r["reported_on"] <= as_of and r["effective_on"] <= as_of for r in store.ad_limits(scopes, as_of))
        assert all(r["reported_on"] <= as_of for r in store.ab_rows(d_ids, as_of))
        assert all(r["reported_on"] <= as_of for r in store.video_segments(d_ids, as_of))


def test_as_of_is_required_and_validated(store: DataStore):
    with pytest.raises(TypeError):
        store.outcome_reports(["delivery_01"])  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        store.outcome_reports(["delivery_01"], "not-a-date")


def test_databases_are_read_only(store: DataStore):
    with pytest.raises(sqlite3.OperationalError):
        store._db["outcomes"].execute("DELETE FROM outcome_reports")


def test_sql_injection_and_prompt_injection_are_harmless(store: DataStore):
    assert store.scopes("case_01' OR '1'='1") == []
    assert store.ads(["ad_01'; DROP TABLE ads; --"]) == []


def test_media_paths_all_resolve_after_newline_split(store: DataStore):
    cids = sorted({store.request(c)["campaign_id"] for c in store.case_ids(scored_only=False)})
    seen_ads = []
    for camp in cids:
        seen_ads.extend(store.campaign_ads(camp))
    assert len(seen_ads) == 221
    for a in seen_ads:
        assert a["missing_media_files"] == [], f"Missing media for {a['ad_id']}: {a['missing_media_files']}"
    assert parse_media_paths("media/a.jpg\nmedia/b.jpg") == ["media/a.jpg", "media/b.jpg"]


def test_pending_secondary_is_null_and_pooled_rates_sum_counts(store: DataStore):
    metrics, _ = compute_case_metrics(store, "case_01")
    by_key = {(m.ad_id, m.scope_id): m for m in metrics}
    m12 = by_key[("ad_12", "scope_29")]
    assert m12.secondary_status == PENDING
    assert m12.secondary_value is None
    assert m12.meets_limit is None
    assert m12.primary_value == 10
    assert m12.primary_status == CONFIRMED

    m13 = by_key[("ad_13", "scope_29")]
    assert m13.secondary_value == 3.33


def test_sample_calibration_270_metrics_and_37_allocations(store: DataStore):
    with open(DATASET_DIR / "sample_output.csv", encoding="utf-8", newline="") as f:
        sample_rows = list(csv.DictReader(f))
    assert len(sample_rows) == 37

    metric_count = 0
    for srow in sample_rows:
        cid = srow["case_id"]
        metrics, _ = compute_case_metrics(store, cid)
        by_key = {(m.ad_id, m.scope_id): m for m in metrics}
        for d in json.loads(srow["decision_metrics_json"]):
            m = by_key[(d["ad_variant_id"], d["scope"]["scope_id"])]
            p, s = d["primary"], d["secondary"]
            assert m.primary_status == p["status"]
            assert m.secondary_status == s["status"]
            assert m.meets_limit == s["meets_limit"]
            if m.primary_value is None:
                assert p["value"] is None
            else:
                assert abs(float(m.primary_value) - float(p["value"])) < 0.011
            if m.secondary_value is None:
                assert s["value"] is None
            else:
                assert abs(float(m.secondary_value) - float(s["value"])) < 0.011
            metric_count += 1

        mine, ctx = build_baseline_case(store, cid)
        assert validate_row_independently(store, mine, ctx["allowed_source_ids"]) == []
        mine_map = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in json.loads(mine["allocations_json"])}
        true_map = {(a["ad_variant_id"], a["scope"]["scope_id"]): a["allocation_usd"] for a in json.loads(srow["allocations_json"])}
        assert mine_map == true_map
        assert abs(float(mine["unallocated_budget_usd"]) - float(srow["unallocated_budget_usd"])) < 0.005

    assert metric_count == 270


def test_partial_window_pooling_excludes_pending_spend_m1(tmp_path: Path):
    """M1 regression test: partial_window primary must pool spend ONLY over confirmed deliveries."""
    # Build minimal isolated sqlite dataset in tmp_path
    for fn in (
        "case_scopes.sqlite",
        "ad_limits.sqlite",
        "ads.sqlite",
        "delivery_report.sqlite",
        "outcome_reports.sqlite",
        "secondary_reports.sqlite",
        "ab_tests.sqlite",
        "video_segment_metrics.sqlite",
    ):
        (tmp_path / fn).unlink(missing_ok=True)

    (tmp_path / "campaign_briefs").mkdir(exist_ok=True)
    (tmp_path / "campaign_briefs" / "c1.md").write_text("**Campaign ID** `campaign_1`\n", encoding="utf-8")
    header = "case_id,campaign_id,question,as_of,decision_deadline,budget_usd,objective,success_event,outcome_value_usd,incentive_cost_usd,secondary_metric,secondary_operator,secondary_limit_pct\n"
    row_req = "case_t1,campaign_1,Test?,2026-06-10,2026-06-20,100,cost_per_outcome,order,,,return_rate,<=,10\n"
    (tmp_path / "marketing_requests.csv").write_text(header + row_req, encoding="utf-8")
    (tmp_path / "sample_marketing_requests.csv").write_text(header, encoding="utf-8")

    def make_db(name: str, ddl: str, inserts: list[tuple]):
        conn = sqlite3.connect(tmp_path / name)
        conn.execute(ddl)
        if inserts:
            qmarks = ",".join("?" * len(inserts[0]))
            conn.executemany(f"INSERT INTO {name.split('.')[0]} VALUES ({qmarks})", inserts)
        conn.commit()
        conn.close()

    make_db("case_scopes.sqlite", "CREATE TABLE case_scopes (scope_id TEXT, case_id TEXT, country TEXT, region TEXT, audience TEXT, platform TEXT, channel TEXT, device TEXT, os TEXT, language TEXT, age_band TEXT, eligible INT, max_spend_usd REAL)", [("sc1", "case_t1", "US", "", "", "", "", "", "", "", "", 1, 100.0)])
    make_db("ads.sqlite", "CREATE TABLE ads (ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT, media_path TEXT, ad_source TEXT, brand TEXT)", [("ad1", "campaign_1", "copy", "Buy", "", "campaign", "B")])
    make_db("ad_limits.sqlite", "CREATE TABLE ad_limits (limit_id TEXT, scope_id TEXT, ad_id TEXT, max_spend_usd REAL, remaining_capacity INT, effective_on TEXT, reported_on TEXT, reason TEXT)", [])
    make_db("delivery_report.sqlite", "CREATE TABLE delivery_report (delivery_id TEXT, scope_id TEXT, delivery_date TEXT, impressions INT, clicks INT, interactions INT, video_starts INT, spend_usd REAL, ad_id TEXT)", [
        ("d1", "sc1", "2026-06-05", 100, 10, 10, 0, 50.0, "ad1"),
        ("d2", "sc1", "2026-06-09", 100, 10, 10, 0, 50.0, "ad1"),
    ])
    make_db("outcome_reports.sqlite", "CREATE TABLE outcome_reports (report_id TEXT, delivery_id TEXT, event TEXT, stage TEXT, count INT, reported_on TEXT, settles_on TEXT, measurement_definition TEXT)", [
        ("r1", "d1", "order", "outcome", 10, "2026-06-06", "2026-06-08", ""),
        ("r2", "d2", "order", "outcome", 2, "2026-06-10", "2026-06-15", ""),
    ])
    make_db("secondary_reports.sqlite", "CREATE TABLE secondary_reports (report_id TEXT, delivery_id TEXT, metric TEXT, numerator INT, denominator INT, window_days INT, reported_on TEXT, settles_on TEXT)", [
        ("s1", "d1", "return_rate", 1, 20, 7, "2026-06-06", "2026-06-08"),
        ("s2", "d2", "return_rate", 1, 20, 7, "2026-06-09", "2026-06-09"),
    ])
    make_db("ab_tests.sqlite", "CREATE TABLE ab_tests (comparison_id TEXT, arm_id TEXT, delivery_id TEXT, assignment_method TEXT, changed_element TEXT, held_fixed TEXT, reported_on TEXT)", [])
    make_db("video_segment_metrics.sqlite", "CREATE TABLE video_segment_metrics (segment_report_id TEXT, delivery_id TEXT, segment_start_ms INT, segment_end_ms INT, playbacks_at_start INT, playbacks_at_end INT, cta_clicks INT, reported_on TEXT)", [])

    with DataStore(tmp_path) as tmp_store:
        ms, _ = compute_case_metrics(tmp_store, "case_t1")
        assert len(ms) == 1
        m = ms[0]
        assert m.primary_status == PARTIAL
        # Confirmed spend is $50 over 10 outcomes -> $5/outcome (NOT $100/10 = $10)
        assert m.primary_value == 5


def test_remaining_capacity_zero_blocks_funding_m7():
    req = {"budget_usd": 100.0, "objective": "cost_per_outcome"}
    m = AdScopeMetrics(
        ad_id="ad_1",
        scope_id="sc_1",
        spend_usd=50.0,
        confirmed_spend_usd=50.0,
        delivery_ids=["d_1"],
        outcomes=10,
        primary_name="cost_per_outcome",
        primary_value=5,
        primary_status=CONFIRMED,
        secondary_name="ret",
        secondary_value=2,
        secondary_status=CONFIRMED,
        meets_limit=True,
    )
    scopes = [{"scope_id": "sc_1", "max_spend_usd": 100.0}]
    limits = [{"limit_id": "l_1", "scope_id": "sc_1", "ad_id": "ad_1", "max_spend_usd": 80.0, "remaining_capacity": 0}]
    ads = {"ad_1": {"ad_id": "ad_1", "ad_source": "campaign"}}
    alloc, unalloc, _ = baseline_allocation(req, [m], scopes, limits, ads)
    assert alloc == []
    assert unalloc == 100


def test_all_500_scored_cases_valid(store: DataStore):
    for cid in store.case_ids(scored_only=True):
        row, ctx = build_baseline_case(store, cid)
        probs = validate_row_independently(store, row, ctx["allowed_source_ids"])
        assert probs == [], f"{cid} failed validation: {probs}"
