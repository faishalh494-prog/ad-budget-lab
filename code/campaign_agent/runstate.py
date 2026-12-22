"""Per-case resumable run state and RUN_STATUS aggregation."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DONE_STAGE_STATUSES = frozenset({"live", "cache_live", "mock", "not_required"})


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def row_sha256(row: dict[str, Any]) -> str:
    canonical = json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RunStateStore:
    """Persist per-case pipeline stage execution state for crash-safe multi-window resume."""

    def __init__(self, state_dir: Path | str):
        self.state_dir = Path(state_dir)
        self.cases_dir = self.state_dir / "cases"
        self.cases_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.state_dir / "RUN_STATUS.json"

    def case_path(self, case_id: str) -> Path:
        return self.cases_dir / f"{case_id}.json"

    def load_case(self, case_id: str) -> dict[str, Any] | None:
        p = self.case_path(case_id)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def save_case(self, case_id: str, data: dict[str, Any]) -> dict[str, Any]:
        payload = dict(data)
        payload["case_id"] = case_id
        payload["updated_at"] = _utc_now()
        self.case_path(case_id).write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return payload

    @staticmethod
    def is_stage_done(case_state: dict[str, Any] | None, stage_key: str) -> bool:
        if not case_state:
            return False
        st = ((case_state.get("stages") or {}).get(stage_key) or {}).get("status")
        return st in DONE_STAGE_STATUSES

    def load_all_cases(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for p in sorted(self.cases_dir.glob("*.json")):
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except json.JSONDecodeError:
                continue
        return out

    def load_status(self) -> dict[str, Any]:
        if self.status_path.exists():
            return json.loads(self.status_path.read_text(encoding="utf-8"))
        return {}

    def compute_run_status(
        self,
        *,
        run_id: str,
        provider: str,
        rows_total: int,
        case_states: list[dict[str, Any]] | None = None,
        window_note: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        states = case_states if case_states is not None else self.load_all_cases()
        prior = self.load_status()
        windows = list(prior.get("windows") or [])
        if window_note:
            windows.append(window_note)

        stage_keys = ("p3", "p4", "p7", "p5", "p6")
        per_stage: dict[str, dict[str, int]] = {
            sk: {"required": 0, "live": 0, "cache_live": 0, "not_required": 0, "fallback": 0, "pending": 0}
            for sk in stage_keys
        }

        rows_with_llm_plan = 0
        rows_uncritiqued = 0

        for cs in states:
            stages = cs.get("stages") or {}
            if cs.get("has_llm_plan"):
                rows_with_llm_plan += 1
            if cs.get("critic_status") == "unavailable_uncritiqued" or cs.get("pending_critic"):
                rows_uncritiqued += 1

            for sk in stage_keys:
                rec = stages.get(sk) or {}
                st = str(rec.get("status") or "pending")
                b = per_stage[sk]
                if st == "not_required":
                    b["not_required"] += 1
                else:
                    b["required"] += 1
                    if st == "live":
                        b["live"] += 1
                    elif st == "cache_live":
                        b["cache_live"] += 1
                    elif st in ("pending", "unavailable_uncritiqued"):
                        b["pending"] += 1
                    else:
                        b["fallback"] += 1

        if provider == "offline":
            overall = "OFFLINE_ONLY"
        else:
            incomplete = any(
                (b["pending"] > 0 or b["fallback"] > 0)
                for b in per_stage.values()
            )
            overall = (
                "COMPLETE_LIVE"
                if (not incomplete and rows_uncritiqued == 0 and rows_total > 0 and len(states) >= rows_total)
                else "PARTIAL_LIVE"
            )

        status_obj = {
            "run_id": run_id,
            "updated_at": _utc_now(),
            "provider": provider,
            "status": overall,
            "per_stage": per_stage,
            "windows": windows,
            "rows_total": rows_total,
            "cases_tracked": len(states),
            "rows_with_llm_plan": rows_with_llm_plan,
            "rows_uncritiqued": rows_uncritiqued,
        }
        self.status_path.write_text(
            json.dumps(status_obj, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        return status_obj
