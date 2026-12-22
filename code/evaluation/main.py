"""Independent full-run evaluator generating evaluation/evaluation.md."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.case_spec import CaseSpecExtractor  # noqa: E402
from campaign_agent.claims import verify_row_claims  # noqa: E402
from campaign_agent.comparisons import summarize_ab_comparisons  # noqa: E402
from campaign_agent.config import REPO_ROOT  # noqa: E402
from campaign_agent.datastore import DataStore  # noqa: E402
from campaign_agent.evidence_classifier import CaveatClassifier  # noqa: E402
from campaign_agent.metrics import compute_case_metrics  # noqa: E402
from campaign_agent.triage import classify_case_tier  # noqa: E402
from campaign_agent.router import compute_routing_flags  # noqa: E402
from campaign_agent.validator import validate_row_independently  # noqa: E402
from evaluation.audit_csv import audit_csv_file  # noqa: E402


def evaluate_output_csv(
    csv_path: Path,
    eval_md_path: Path,
    traces_path: Path | None = None,
    cache_dir: Path | None = None,
    run_status_path: Path | None = None,
    skip_full_file_audit: bool = False,
) -> tuple[int, int, list[str]]:
    """Evaluate every scored case using validator + C1-C7 claim verifier + stage provenance."""
    file_errors = [] if skip_full_file_audit else audit_csv_file(csv_path)
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))

    traces_by_id: dict[str, dict[str, Any]] = {}
    tpath = traces_path or (CODE_DIR / "evaluation" / "scored_traces.jsonl")
    if tpath.exists():
        for line in tpath.read_text(encoding="utf-8").splitlines():
            if line.strip():
                tr = json.loads(line)
                traces_by_id[tr["case_id"]] = tr

    cache_root = cache_dir or (CODE_DIR / "cache")
    spec_ext = CaseSpecExtractor(cache_path=cache_root / "case_specs.json")
    caveat_clf = CaveatClassifier(cache_path=cache_root / "caveat_classifications.json")
    caveat_labels = {v["text"]: v["label"] for v in caveat_clf.cache.values() if v.get("kind") == "outcome"}
    creative_cache_path = cache_root / "creative_insights.json"
    creative_cache = json.loads(creative_cache_path.read_text(encoding="utf-8")) if creative_cache_path.exists() else {}

    run_status_obj: dict[str, Any] = {}
    rstat_p = run_status_path or (CODE_DIR / "evaluation" / "run_state" / "RUN_STATUS.json")
    if rstat_p.exists():
        run_status_obj = json.loads(rstat_p.read_text(encoding="utf-8"))

    verdicts: list[str] = []
    verdict_counts: Counter[str] = Counter()
    stage_origin_counts: dict[str, Counter[str]] = {
        s: Counter() for s in ("p3", "p4", "p7", "p5", "p6")
    }
    asks_total = 0
    asks_answered = 0
    passed = 0
    failed = 0

    with DataStore() as store:
        for row in rows:
            cid = row["case_id"]
            req = store.request(cid)
            scopes = store.scopes(cid, eligible_only=True)
            scope_ids = [s["scope_id"] for s in scopes]
            limits = store.ad_limits(scope_ids, req["as_of"])
            case_spec = spec_ext.extract(req, limits, client=None)

            typed_row = dict(row)
            try:
                typed_row["unallocated_budget_usd"] = float(row["unallocated_budget_usd"])
            except (ValueError, TypeError):
                pass
            problems = validate_row_independently(
                store,
                typed_row,
                case_spec=case_spec,
                caveat_labels=caveat_labels,
            )

            metrics, mprov = compute_case_metrics(store, cid, per_ad_value_overrides=case_spec.get("per_ad_value_usd") or None)
            ab_summaries = summarize_ab_comparisons(store, req, mprov["delivery_ids"], caveat_classifier=caveat_clf)
            vid_rows = store.video_segments(mprov["delivery_ids"], req["as_of"])
            ads_by_id = {
                a["ad_id"]: a
                for a in store.ads(sorted({m.ad_id for m in metrics} | {a["ad_id"] for a in store.campaign_ads(req["campaign_id"])}))
            }
            cmetrics = [m for m in metrics if ads_by_id.get(m.ad_id, {}).get("ad_source") != "peer"]
            flags = compute_routing_flags(
                store,
                {"req": req, "metrics": metrics, "client_metrics": cmetrics, "limits": limits, "ab_rows": store.ab_rows(mprov["delivery_ids"], req["as_of"]), "video_rows": vid_rows, "ads_by_id": ads_by_id},
            )
            triage_info = classify_case_tier(req.get("question"), flags)

            tr = traces_by_id.get(cid, {})
            ins_list = []
            for cin in tr.get("creative_inspections") or []:
                mp = cin.get("media_path")
                if mp:
                    matched = [v for v in creative_cache.values() if v.get("media_path") == mp]
                    ins_list.extend(matched or [cin])

            claims = verify_row_claims(
                req=req,
                row=typed_row,
                ads_by_id=ads_by_id,
                video_rows=vid_rows,
                creative_inspections=ins_list,
                ab_summaries=ab_summaries,
                case_spec=case_spec,
                triage_info=triage_info,
            )

            if problems or claims["verdict"] == "FAIL":
                status = "FAIL"
                failed += 1
            elif claims["verdict"] == "INCOMPLETE":
                status = "INCOMPLETE"
                passed += 1  # Structural/validator checks pass; explicit ask unmet -> tracked distinctly from PASS
            elif claims["verdict"] == "PASS_WITH_WARNINGS":
                status = "PASS_WITH_WARNINGS"
                passed += 1
            else:
                status = "PASS"
                passed += 1

            verdict_counts[status] += 1
            if triage_info["explicit_ask"]:
                asks_total += 1
                if claims["checks"].get("C6") == "PASS":
                    asks_answered += 1

            stages_tr = tr.get("stages") or {}
            for sk in ("p3", "p4", "p7", "p5", "p6"):
                st_val = (stages_tr.get(sk) or {}).get("status") or ("deterministic" if sk == "p5" else "unknown")
                stage_origin_counts[sk][st_val] += 1

            allocs = json.loads(row["allocations_json"]) if row.get("allocations_json") else []
            ev_refs = json.loads(row["evidence_refs_json"]) if row.get("evidence_refs_json") else []
            dm = json.loads(row["decision_metrics_json"]) if row.get("decision_metrics_json") else []
            comps = json.loads(row["comparisons_json"]) if row.get("comparisons_json") else []
            creatives = json.loads(row["creative_recommendations_json"]) if row.get("creative_recommendations_json") else []

            evidence_ok = not any("evidence" in p or "cutoff" in p for p in problems)
            reasoning_ok = not any("decision_metrics" in p or "comparisons" in p or "creative" in p for p in problems) and not any(
                f.startswith(("C2:", "C3:", "C4:", "C5:")) for f in claims["failures"]
            )
            decision_ok = not any(
                "limit" in p or "budget" in p or "scope" in p or "peer" in p or "funded" in p or "unallocated" in p or "indivisible" in p
                for p in problems
            ) and not any(f.startswith(("C1:", "C7:")) for f in claims["failures"])

            c_status = tr.get("critic_status") or tr.get("critic_verdict") or "not_required"
            origins_str = ", ".join(
                f"{sk}={((stages_tr.get(sk) or {}).get('status') or 'det')}" for sk in ("p3", "p4", "p7", "p5", "p6")
            )
            verdict_line = (
                f"### {cid} — {status} [tier={triage_info['tier']}, origins=({origins_str}), critic={c_status}, revisions={tr.get('revisions_run', 0)}]\n"
                f"- **Evidence:** {'PASS' if evidence_ok else 'FAIL'} "
                f"(cutoff `as_of={req['as_of']}`, {len(dm)} client ad-scope rows, {len(ev_refs)} cited source IDs).\n"
                f"- **Reasoning & Claims:** {'PASS' if reasoning_ok else 'FAIL'} "
                f"(objective `{req['objective']}`, secondary `{req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%`, "
                f"{len(comps)} comparison(s), {len(creatives)} creative rec(s), claims={claims['checks']}).\n"
                f"- **Decision:** {'PASS' if decision_ok else 'FAIL'} "
                f"({len(allocs)} funded placement(s), `${row['unallocated_budget_usd']}` unallocated)."
            )
            notes = problems + claims["failures"] + claims["incomplete_reasons"] + claims["warnings"]
            if notes:
                verdict_line += f"\n- **Reason / Notes:** {'; '.join(notes)}"
            verdicts.append(verdict_line)

    run_state_label = run_status_obj.get("status") or "UNKNOWN"
    ask_cov_pct = round(100.0 * asks_answered / asks_total, 2) if asks_total else 100.0
    header_lines = [
        "# Evaluation Report (Independent Verifier + Claim Verifier + Scored Trace Audit)",
        "",
        f"- **Execution Status:** `{run_state_label}`",
        f"- **Evaluated CSV:** `{csv_path}`",
        f"- **File-Level Audit:** {'PASS' if not file_errors else 'FAIL (' + str(len(file_errors)) + ' errors)'}",
        f"- **Scored Cases Evaluated:** {len(rows)}",
        f"- **Traces Loaded:** {len(traces_by_id)}",
        f"- **Hard-Validator Passed:** {passed}",
        f"- **Hard-Validator Failed:** {failed}",
        f"- **Verdict Distribution:** {dict(verdict_counts)}",
        f"- **Explicit-Ask Coverage:** {asks_answered}/{asks_total} ({ask_cov_pct}%)",
        "",
        "## Per-Stage Origin Counts",
        "",
    ]
    for sk in ("p3", "p4", "p7", "p5", "p6"):
        header_lines.append(f"- **{sk.upper()}:** {dict(stage_origin_counts[sk])}")
    header_lines.extend(["", "## Per-Case Verdicts", ""])

    eval_md_path.parent.mkdir(parents=True, exist_ok=True)
    eval_md_path.write_text("\n".join(header_lines + verdicts) + "\n", encoding="utf-8", newline="\n")
    hard_failed = sum(1 for v in verdicts if f"— FAIL [" in v)
    return passed, failed, file_errors if hard_failed == 0 else file_errors


def main() -> int:
    ap = argparse.ArgumentParser(description="Run independent evaluator + claim verifier on output.csv")
    ap.add_argument("--csv", default=str(REPO_ROOT / "output.csv"))
    ap.add_argument("--out", default=str(CODE_DIR / "evaluation" / "evaluation.md"))
    ap.add_argument("--traces", default=str(CODE_DIR / "evaluation" / "scored_traces.jsonl"))
    ap.add_argument("--cache-dir", default=str(CODE_DIR / "cache"))
    ap.add_argument("--run-status", default=str(CODE_DIR / "evaluation" / "run_state" / "RUN_STATUS.json"))
    ap.add_argument("--partial", action="store_true", help="Skip 500-row full-file check for diagnostic subsets")
    args = ap.parse_args()

    passed, failed, file_errors = evaluate_output_csv(
        Path(args.csv),
        Path(args.out),
        traces_path=Path(args.traces),
        cache_dir=Path(args.cache_dir),
        run_status_path=Path(args.run_status),
        skip_full_file_audit=args.partial,
    )
    print(f"Evaluator complete: passed={passed}, failed={failed}, file_audit_errors={len(file_errors)}")
    if file_errors:
        for e in file_errors[:10]:
            print("  FILE ERROR:", e)
    return 1 if (failed > 0 or file_errors) else 0


if __name__ == "__main__":
    sys.exit(main())
