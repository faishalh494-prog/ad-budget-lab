"""Optional, strictly gated deterministic template fallback for T1 explicit asks."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .comparisons import build_proposed_test_entry
from .creative import format_ms_range
from .metrics import AdScopeMetrics, clean_num
from .prompts import normalize_text

DEFAULT_LEDGER_MD = Path(__file__).resolve().parents[1] / "evaluation" / "execution_ledger.md"


def is_template_fallback_approved(ledger_md_path: Path | str | None = None) -> bool:
    """Enabled ONLY if execution_ledger.md contains exact line USER_APPROVED_TEMPLATE_FALLBACK=yes."""
    p = Path(ledger_md_path) if ledger_md_path is not None else DEFAULT_LEDGER_MD
    if not p.exists():
        return False
    return "USER_APPROVED_TEMPLATE_FALLBACK=yes" in {line.strip() for line in p.read_text(encoding="utf-8").splitlines()}


def build_template_fallback_extras(
    *,
    req: dict[str, Any],
    triage_info: dict[str, Any],
    client_metrics: list[AdScopeMetrics],
    ads_by_id: dict[str, dict[str, Any]],
    video_rows: list[dict[str, Any]],
    case_spec: dict[str, Any],
    unallocated_budget_usd: float,
    ledger_md_path: Path | str | None = None,
    cli_enabled: bool = False,
) -> dict[str, Any]:
    """Generate evidence-grounded creative/test fallback entries when explicitly approved & flagged."""
    if not (cli_enabled and is_template_fallback_approved(ledger_md_path)):
        return {"applied": False, "creative_recommendations": [], "proposed_test": None, "source_ids": []}

    asks = triage_info.get("explicit_asks") or {}
    client_ads = [ads_by_id[m.ad_id] for m in client_metrics if m.ad_id in ads_by_id]
    primary_ad = client_ads[0] if client_ads else (next(iter(ads_by_id.values()), None))

    creative_recs: list[dict[str, Any]] = []
    src_ids: list[str] = []

    if asks.get("creative_edit") or asks.get("new_creative_brief"):
        if video_rows:
            low_seg = min(video_rows, key=lambda v: (v.get("cta_clicks") or 0, int(v.get("segment_start_ms") or 0)))
            best_seg = max(video_rows, key=lambda v: (v.get("cta_clicks") or 0, -int(v.get("segment_start_ms") or 0)))
            ref = format_ms_range(int(best_seg["segment_start_ms"]), int(best_seg["segment_end_ms"]))
            creative_recs.append(
                {
                    "ad_variant_id": primary_ad["ad_id"] if primary_ad else None,
                    "element": "video opening hook",
                    "proposed_change": (
                        f"Test moving the high-engagement segment ({ref}, {best_seg['cta_clicks']} CTA clicks) "
                        f"ahead of the lower-engagement window ({format_ms_range(int(low_seg['segment_start_ms']), int(low_seg['segment_end_ms']))})."
                    ),
                    "reference": ref,
                }
            )
            src_ids.append(best_seg["segment_report_id"])
        elif primary_ad is not None:
            copy_txt = normalize_text(primary_ad.get("ad_copy") or "")
            first_line = re.split(r"(?<=[.!?])\s+|\n", copy_txt)[0].strip() if copy_txt else "primary copy"
            creative_recs.append(
                {
                    "ad_variant_id": primary_ad["ad_id"],
                    "element": "headline or opening copy",
                    "proposed_change": f"Test a focused clarity edit paired against the existing line '{first_line}'.",
                    "reference": first_line or "primary copy",
                }
            )
            src_ids.append(primary_ad["ad_id"])

    proposed_test = None
    if asks.get("test_proposal"):
        pt_priced = build_proposed_test_entry(req, case_spec, float(unallocated_budget_usd))
        if pt_priced is not None:
            proposed_test = pt_priced
        else:
            op = req["secondary_operator"]
            lim = clean_num(float(req["secondary_limit_pct"]))
            proposed_test = {
                "status": "proposed",
                "comparison_id": None,
                "arms": ["current control", "template clarity edit"],
                "varied": ["single copy or opening element"],
                "held_fixed": ["audience", "placement", "offer", "equal arm spend"],
                "decision_rule": f"Switch if treatment improves {req['objective']} while keeping {req['secondary_metric']} {op} {lim}% after both arms settle.",
            }

    return {
        "applied": bool(creative_recs or proposed_test),
        "origin": "deterministic_template",
        "creative_recommendations": creative_recs,
        "proposed_test": proposed_test,
        "source_ids": src_ids,
    }
