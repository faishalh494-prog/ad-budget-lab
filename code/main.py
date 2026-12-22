"""Main entrypoint for the AdBudget Lab campaign budget and decision-assistance pipeline."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.config import OUTPUT_COLUMNS, REPO_ROOT  # noqa: E402
from campaign_agent.llm_client import DEFAULT_MAX_LIVE_CALLS, DEFAULT_MODEL, DEFAULT_PROVIDER  # noqa: E402
from campaign_agent.pipeline import check_adoption_gate, run_full_pipeline  # noqa: E402
from campaign_agent.preflight import run_preflight  # noqa: E402
from campaign_agent.runstate import RunStateStore  # noqa: E402
from campaign_agent.usage_report import render_usage_report_markdown  # noqa: E402
from evaluation.audit_csv import audit_csv_file  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _archive_existing_file(src: Path, dest_dir: Path) -> Path | None:
    if not src.exists():
        return None
    dest_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    h8 = _sha256_file(src)[:8]
    dst = dest_dir / f"{src.stem}_{ts}_{h8}{src.suffix}"
    shutil.copy2(src, dst)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description="Run the AdBudget Lab campaign decision pipeline.")
    ap.add_argument(
        "--provider",
        choices=["openrouter", "offline", "mock", "replay"],
        default=os.environ.get("ADBUDGET_LLM_PROVIDER", DEFAULT_PROVIDER),
    )
    ap.add_argument("--model", default=os.environ.get("ADBUDGET_LLM_MODEL", DEFAULT_MODEL))
    ap.add_argument("--run-mode", choices=["campaign", "assemble", "full"], default="full")
    ap.add_argument("--max-requests", "--max-live-calls", dest="max_requests", type=int, default=DEFAULT_MAX_LIVE_CALLS, help="Hard cap on live free-tier API calls per process")
    ap.add_argument("--max-spec-cases", type=int, default=-1)
    ap.add_argument("--max-strategist-cases", type=int, default=-1)
    ap.add_argument("--max-vision-media", type=int, default=-1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--case-ids", default="", help="Comma-separated case_ids for diagnostic runs")
    ap.add_argument("--include-samples", action="store_true")
    ap.add_argument("--isolated", default="", help="Isolated run name -> diag_<name>/ dirs; refuses root output.csv")
    ap.add_argument("--publish-output", choices=["yes", "no"], default=None)
    ap.add_argument("--template-fallback", action="store_true")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--eval-dir", default=None)
    ap.add_argument("--state-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-case-spec", action="store_true")
    ap.add_argument("--no-strategist", action="store_true")
    ap.add_argument("--no-critic", action="store_true")
    ap.add_argument("--no-vision", action="store_true")
    args = ap.parse_args()

    ledger_path = CODE_DIR / "evaluation" / "run_ledger" / "requests.jsonl"

    if args.preflight:
        try:
            pf = run_preflight(model=args.model, ledger_path=ledger_path)
            print(json.dumps(pf, indent=2))
            return 0
        except Exception as exc:
            print(f"PREFLIGHT FAILED: {exc}", file=sys.stderr)
            return 2

    if args.status:
        state_root = Path(args.state_dir) if args.state_dir else (CODE_DIR / "evaluation" / "run_state")
        st_store = RunStateStore(state_root)
        st = st_store.load_status()
        print(json.dumps(st, indent=2))
        return 0

    selected_ids = [c.strip() for c in args.case_ids.split(",") if c.strip()] if args.case_ids else None
    is_full_run = (selected_ids is None) and (args.limit == 0) and (not args.include_samples)

    if args.isolated:
        diag_base = CODE_DIR / "evaluation" / f"diag_{args.isolated}"
        cache_dir = Path(args.cache_dir) if args.cache_dir else (diag_base / "cache")
        eval_dir = Path(args.eval_dir) if args.eval_dir else (diag_base / "eval")
        state_dir = Path(args.state_dir) if args.state_dir else (diag_base / "run_state")
        out_path = Path(args.out) if args.out else (diag_base / "output.csv")
        eff_ledger = eval_dir / "requests.jsonl"
    else:
        cache_dir = Path(args.cache_dir) if args.cache_dir else (CODE_DIR / "cache")
        eval_dir = Path(args.eval_dir) if args.eval_dir else (CODE_DIR / "evaluation")
        state_dir = Path(args.state_dir) if args.state_dir else (eval_dir / "run_state")
        out_path = Path(args.out) if args.out else (eval_dir / "assembled_output.csv" if args.run_mode == "campaign" else REPO_ROOT / "output.csv")
        eff_ledger = (eval_dir / "run_ledger" / "requests.jsonl") if args.provider == "openrouter" else None

    root_out = (REPO_ROOT / "output.csv").resolve()
    if (args.isolated or selected_ids or args.run_mode == "campaign" or args.publish_output == "no") and out_path.resolve() == root_out:
        if args.publish_output == "no" and out_path.resolve() == root_out:
            out_path = eval_dir / "staged_output.csv"
        else:
            raise SystemExit("ABORTED: diagnostic/campaign/isolated run cannot overwrite root output.csv; pass --out <isolated_path>.")

    if args.provider == "openrouter" and args.run_mode in ("campaign", "full"):
        try:
            pf = run_preflight(model=args.model, ledger_path=eff_ledger or ledger_path)
        except Exception as exc:
            raise SystemExit(f"ABORTED: preflight failed before live execution: {exc}") from exc
        cap_allowed = min(args.max_requests, pf["planned_window_requests"])
        args.max_requests = cap_allowed

    eff_replay_dir = (eval_dir / "llm_run_ledger") if (eval_dir / "llm_run_ledger").exists() else None
    result = run_full_pipeline(
        provider=args.provider,
        model=args.model,
        max_live_calls=args.max_requests,
        max_spec_cases=args.max_spec_cases,
        max_strategist_cases=args.max_strategist_cases,
        max_vision_media=args.max_vision_media,
        limit=args.limit,
        case_ids=selected_ids,
        include_samples=args.include_samples,
        enable_case_spec_llm=not args.no_case_spec,
        enable_llm_strategist=not args.no_strategist,
        enable_llm_critic=not args.no_critic,
        enable_vision=not args.no_vision,
        run_mode=args.run_mode,
        template_fallback=args.template_fallback,
        cache_root=cache_dir,
        state_root=state_dir,
        ledger_path=eff_ledger,
        replay_dir=eff_replay_dir,
        isolated_mode=bool(args.isolated),
    )

    if result["validation_failures"]:
        print(f"ABORTED: {len(result['validation_failures'])} case(s) failed independent validation:")
        for cid, probs in list(result["validation_failures"].items())[:10]:
            print(f"  {cid}: {probs}")
        return 1

    # Write CSV output (never touch root output.csv unless allowed)
    should_write_csv = (args.run_mode != "campaign") and (args.publish_output != "no" or out_path.resolve() != root_out)
    if should_write_csv:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if is_full_run and out_path.resolve() == root_out and out_path.exists():
            # Save a timestamped, hash-suffixed backup so historical outputs are never overwritten
            _archive_existing_file(out_path, CODE_DIR / "evaluation" / "baselines")
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(result["rows"])

    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "routing_report.json").write_text(
        json.dumps(
            {
                "flags": result["routing"],
                "flag_counts": result["flag_counts"],
                "tier_counts": result.get("tier_counts"),
                "verdict_counts": result.get("verdict_counts"),
                "invalid": result["validation_failures"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (eval_dir / "creative_coverage.json").write_text(
        json.dumps(result["creative_coverage"], indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    (eval_dir / "RUN_STATUS.json").write_text(
        json.dumps(result["run_status"], indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    traces_path = eval_dir / "scored_traces.jsonl"
    with open(traces_path, "w", encoding="utf-8", newline="\n") as tf:
        for tr in result["traces"]:
            tf.write(json.dumps(tr, ensure_ascii=False, separators=(",", ":")) + "\n")

    tracker = result["tracker"]
    (eval_dir / "usage_report.md").write_text(
        render_usage_report_markdown(
            provider=args.provider,
            model=args.model,
            num_requests=len(result["rows"]),
            run_status=result["run_status"],
            tracker=tracker,
            ledger=result.get("ledger"),
            traces=result["traces"],
        ),
        encoding="utf-8",
        newline="\n",
    )

    if is_full_run and should_write_csv:
        audit_errors = audit_csv_file(out_path)
        if audit_errors:
            print(f"FILE AUDIT FAILED ({len(audit_errors)} errors):")
            for err in audit_errors[:10]:
                print(" ", err)
            return 1
        gate = check_adoption_gate(
            result["rows"],
            result["traces"],
            tracker=tracker,
            stage_accounting=result["stage_accounting"],
            run_status=result["run_status"],
            circuit_open=result["circuit_open"],
            require_llm=(args.provider not in ("offline", "replay")),
            count_mock_as_live=(args.provider == "mock"),
        )
        print(f"Adoption gate: {json.dumps(gate)}")
    else:
        diag_gate = check_adoption_gate(
            result["rows"],
            result["traces"],
            tracker=tracker,
            stage_accounting=result["stage_accounting"],
            run_status=result["run_status"],
            circuit_open=result["circuit_open"],
            require_llm=(args.provider not in ("offline", "replay")),
            count_mock_as_live=(args.provider == "mock"),
            expected_rows=len(result["rows"]),
        )
        print(f"Diagnostic gate: {json.dumps(diag_gate)}")

    funded = sum(1 for r in result["rows"] if json.loads(r["allocations_json"]))
    print(f"Tier counts: {result.get('tier_counts')} | Verdicts: {result.get('verdict_counts')}")
    if should_write_csv:
        print(f"Wrote {len(result['rows'])} validated rows -> {out_path}")
    print(f"Funded cases: {funded} | Fully unallocated: {len(result['rows']) - funded}")
    print(
        f"LLM usage: live_calls={tracker.live_calls}, cache_hits={tracker.cache_hits}, "
        f"fallbacks={tracker.fallbacks}, total_tokens={tracker.total_tokens}, cost=${tracker.estimated_cost_usd:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
