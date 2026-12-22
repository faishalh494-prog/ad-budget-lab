"""Reconstruct the deterministic baseline via build_baseline_case and record SHA-256 hashes.

Note: Any earlier baseline output.csv was overwritten before its SHA-256 was recorded.
This script deterministically reconstructs the baseline from writer.build_baseline_case
and stores SHA-256 hashes alongside any preserved pre-repair and current outputs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.config import OUTPUT_COLUMNS, REPO_ROOT  # noqa: E402
from campaign_agent.datastore import DataStore  # noqa: E402
from campaign_agent.writer import build_baseline_case  # noqa: E402


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reconstruct_p2_baseline(out_csv: Path) -> str:
    """Regenerate the deterministic baseline CSV using build_baseline_case and return SHA-256."""
    rows: list[dict] = []
    with DataStore() as store:
        for cid in store.case_ids(scored_only=True):
            row, _ = build_baseline_case(store, cid)
            rows.append(row)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return sha256_file(out_csv)


def record_baseline_hashes() -> dict[str, object]:
    eval_dir = CODE_DIR / "evaluation"
    p2_csv = eval_dir / "reconstructed_p2_baseline.csv"
    pre_repair_p8 = eval_dir / "preserved_p8_output_pre_repair.csv"
    current_p8 = REPO_ROOT / "output.csv"

    p2_hash = reconstruct_p2_baseline(p2_csv)
    hashes = {
        "historical_note": (
            "reconstructed_p2_baseline.csv is reconstructed deterministically from writer.build_baseline_case; "
            "it is NOT an archived historical baseline CSV file."
        ),
        "reconstructed_p2_baseline": {
            "path": p2_csv.relative_to(REPO_ROOT).as_posix(),
            "sha256": p2_hash,
        },
        "preserved_p8_output_pre_repair": {
            "path": pre_repair_p8.relative_to(REPO_ROOT).as_posix(),
            "sha256": sha256_file(pre_repair_p8) if pre_repair_p8.exists() else None,
        },
        "current_output_csv": {
            "path": "output.csv",
            "sha256": sha256_file(current_p8) if current_p8.exists() else None,
        },
    }
    (eval_dir / "baseline_hashes.json").write_text(
        json.dumps(hashes, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    md_lines = [
        "# Baseline Preservation & Output SHA-256 Manifest",
        "",
        f"> **Notice:** {hashes['historical_note']}",
        "",
        "| Artifact | Path | SHA-256 |",
        "| --- | --- | --- |",
        f"| Reconstructed Deterministic Baseline | `{hashes['reconstructed_p2_baseline']['path']}` | `{hashes['reconstructed_p2_baseline']['sha256']}` |",
        f"| Preserved Pre-Repair Output | `{hashes['preserved_p8_output_pre_repair']['path']}` | `{hashes['preserved_p8_output_pre_repair']['sha256']}` |",
        f"| Current Post-Repair `output.csv` | `{hashes['current_output_csv']['path']}` | `{hashes['current_output_csv']['sha256']}` |",
    ]
    (eval_dir / "baseline_preservation.md").write_text(
        "\n".join(md_lines) + "\n", encoding="utf-8", newline="\n"
    )
    return hashes


if __name__ == "__main__":
    res = record_baseline_hashes()
    print(json.dumps(res, indent=2))
