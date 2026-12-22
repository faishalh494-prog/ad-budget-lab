"""Allowlist staging and zip packager for clean distributable code archives."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = REPO_ROOT / "code"

_SECRET_PATTERNS = (
    re.compile(r"sk-or-[A-Za-z0-9_-]{8,}"),
    re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"),
    re.compile(r"Bearer\s+(?!sk-test-|sk-offline-|sk-length-)[A-Za-z0-9._-]{16,}"),
    re.compile(r"OPENROUTER_API_KEY\s*=\s*\S+"),
)

_FORBIDDEN_NAME_PARTS = ("__pycache__", ".pytest_cache", ".venv", ".git", "dataset", "handoff")
_FORBIDDEN_EVAL_SUBDIRS = ("diag_", "offline_500_refresh_", "baselines", "run_state")
_FAKE_SECRET_MARKERS = (
    "sk-test-secret-12345",
    "sk-offline-dummy",
    "sk-length-dummy",
    "sk-or-1234567890",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_allowlisted_files(code_dir: Path = CODE_DIR) -> list[tuple[Path, str]]:
    """Return sorted (source_path, arcname) pairs permitted in code.zip."""
    pairs: list[tuple[Path, str]] = []

    for fname in ("main.py", "requirements.txt", "README.md", ".env.example"):
        p = code_dir / fname
        if p.is_file():
            pairs.append((p, fname))

    for folder in ("campaign_agent", "config", "tools", "tests"):
        base = code_dir / folder
        if not base.exists():
            continue
        for p in sorted(base.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(code_dir).as_posix()
            if "__pycache__" in p.parts or p.suffix == ".pyc":
                continue
            if folder == "campaign_agent" and p.suffix != ".py":
                continue
            if folder == "tests" and p.suffix != ".py":
                continue
            if folder == "config" and p.name != "llm_profile.json":
                continue
            pairs.append((p, rel))

    scripts_dir = code_dir / "scripts"
    if scripts_dir.exists():
        for p in sorted(scripts_dir.glob("*.py")):
            if p.name == "stage_traces.py":
                continue
            pairs.append((p, p.relative_to(code_dir).as_posix()))

    eval_dir = code_dir / "evaluation"
    eval_allow = (
        "main.py",
        "audit_csv.py",
        "evaluation.md",
        "usage_report.md",
        "scored_traces.jsonl",
        "routing_report.json",
        "creative_coverage.json",
        "RUN_STATUS.json",
        "interview_notes.md",
        "prompts_manifest.json",
    )
    for ename in eval_allow:
        p = eval_dir / ename
        if p.is_file():
            pairs.append((p, f"evaluation/{ename}"))

    ledger_dir = eval_dir / "llm_run_ledger"
    if ledger_dir.exists():
        for p in sorted(ledger_dir.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                pairs.append((p, p.relative_to(code_dir).as_posix()))

    return pairs


def scan_staged_tree(stage_dir: Path) -> list[str]:
    """Validate staged tree contains zero secrets, forbidden artifacts, nested zips, or CRLF reports."""
    errors: list[str] = []
    for p in sorted(stage_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(stage_dir).as_posix()
        if any(part in p.parts for part in _FORBIDDEN_NAME_PARTS):
            errors.append(f"Forbidden path component: {rel}")
        if p.name == ".env" or (p.name.startswith(".env.") and p.name != ".env.example"):
            errors.append(f"Forbidden env file: {rel}")
        if p.suffix.lower() == ".zip":
            errors.append(f"Nested zip prohibited: {rel}")
        if "previous_output" in p.name or "reconstructed" in p.name or "preserved" in p.name or p.name == "output.csv":
            errors.append(f"Forbidden CSV artifact: {rel}")
        if p.name == "execution_ledger.md":
            errors.append(f"Internal execution_ledger.md prohibited: {rel}")
        if rel.startswith("evaluation/") and any(sub in rel for sub in _FORBIDDEN_EVAL_SUBDIRS):
            errors.append(f"Forbidden evaluation subdir: {rel}")

        raw = p.read_bytes()
        if rel in ("evaluation/evaluation.md", "evaluation/usage_report.md") or p.suffix.lower() in (".csv", ".jsonl"):
            if b"\r" in raw:
                errors.append(f"CRLF/CR line ending detected in {rel}")
        try:
            txt = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        for pat in _SECRET_PATTERNS:
            if pat.search(txt):
                if rel == ".env.example" or any(marker in txt for marker in _FAKE_SECRET_MARKERS):
                    continue
                errors.append(f"Potential secret matched {pat.pattern!r} in {rel}")
    return errors


def build_submission_package(
    *,
    code_dir: Path = CODE_DIR,
    stage_dir: Path = REPO_ROOT / "submission-stage",
    out_zip: Path = REPO_ROOT / "code.zip",
    require_run_artifacts: bool = True,
) -> dict[str, object]:
    """Stage allowlisted files, export prompt manifest, verify clean scan, and build code.zip."""
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    from campaign_agent.prompts import export_prompts_manifest  # noqa: E402

    # Ensure prompts_manifest.json exists for inspection inside the packaged zip
    pm_path = code_dir / "evaluation" / "prompts_manifest.json"
    pm_path.parent.mkdir(parents=True, exist_ok=True)
    pm_path.write_text(json.dumps(export_prompts_manifest(), indent=2) + "\n", encoding="utf-8", newline="\n")

    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True, exist_ok=True)

    pairs = collect_allowlisted_files(code_dir)
    for src, rel in pairs:
        dst = stage_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)

    if require_run_artifacts:
        for req_rel in ("evaluation/evaluation.md", "evaluation/usage_report.md", "evaluation/scored_traces.jsonl"):
            if not (stage_dir / req_rel).exists():
                raise RuntimeError(f"Missing required evaluation artifact in stage: {req_rel}")

    scan_errors = scan_staged_tree(stage_dir)
    if scan_errors:
        raise RuntimeError("Staging scan failed:\n  - " + "\n  - ".join(scan_errors))

    if out_zip.exists():
        backup_dir = code_dir / "evaluation" / "baselines" / "code_zip_backups"
        backup_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        h8 = _sha256_file(out_zip)[:8]
        shutil.copy2(out_zip, backup_dir / f"code_{ts}_{h8}.zip")

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(stage_dir.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(stage_dir).as_posix())

    with zipfile.ZipFile(out_zip, "r") as zf:
        bad_member = zf.testzip()
        if bad_member is not None:
            raise RuntimeError(f"Corrupt zip member: {bad_member}")
        names = zf.namelist()

    return {
        "stage_dir": str(stage_dir),
        "out_zip": str(out_zip),
        "member_count": len(names),
        "sha256": _sha256_file(out_zip),
        "members_sample": names[:25],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage allowlisted code tree and build distributable zip archive.")
    ap.add_argument("--stage-dir", default=str(REPO_ROOT / "submission-stage"))
    ap.add_argument("--out-zip", default=str(REPO_ROOT / "code.zip"))
    ap.add_argument("--allow-partial-eval", action="store_true", help="Allow staging even before evaluation artifacts exist (dry-run)")
    args = ap.parse_args()

    res = build_submission_package(
        stage_dir=Path(args.stage_dir),
        out_zip=Path(args.out_zip),
        require_run_artifacts=not args.allow_partial_eval,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
