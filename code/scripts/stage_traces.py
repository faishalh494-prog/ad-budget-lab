"""Stage user-provided agent traces cleanly with secret/PII scanning and redaction."""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

_SKIP_FILENAMES = frozenset({"auth.json", "config.toml", "credentials.json", ".env"})
_REDACT_RULES: list[tuple[str, re.Pattern[str], str]] = [
    ("openrouter_key", re.compile(r"sk-or-[A-Za-z0-9_-]{8,}"), "***REDACTED_OPENROUTER_KEY***"),
    ("anthropic_key", re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"), "***REDACTED_ANTHROPIC_KEY***"),
    ("bearer_token", re.compile(r"(Bearer\s+)[A-Za-z0-9._-]{16,}"), r"\1***REDACTED_BEARER***"),
    ("env_api_key", re.compile(r"((?:OPENROUTER_API_KEY|ANTHROPIC_AUTH_TOKEN|LLM_API_KEY|WATSONX_API_KEY)\s*=\s*)[^\s\"']+"), r"\1***REDACTED***"),
    ("cookie_header", re.compile(r"((?:Cookie|Set-Cookie|Authorization)\s*:\s*)[^\r\n]+", re.IGNORECASE), r"\1***REDACTED_HEADER***"),
]


def stage_traces_directory(
    *,
    src_dir: Path = REPO_ROOT / "agent-trace",
    dest_dir: Path = REPO_ROOT / "submission-stage" / "agent-trace",
) -> dict[str, Any]:
    """Copy trace exports to dest_dir, skip credential files, and redact secrets in staged copies."""
    if not src_dir.exists():
        return {"ok": False, "reason": f"Source trace directory missing: {src_dir}", "copied": 0, "skipped": [], "redactions": []}

    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped: list[str] = []
    redactions: list[dict[str, Any]] = []

    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(src_dir).as_posix()
        if p.name in _SKIP_FILENAMES or p.name.startswith(".env"):
            skipped.append(rel)
            continue
        dst = dest_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)

        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8")
            applied: list[str] = []
            for rname, pat, repl in _REDACT_RULES:
                text, n = pat.subn(repl, text)
                if n > 0:
                    applied.append(f"{rname}({n})")
            if applied:
                redactions.append({"file": rel, "rules": applied})
            dst.write_text(text.replace("\r\n", "\n"), encoding="utf-8", newline="\n")
        except UnicodeDecodeError:
            shutil.copy2(p, dst)
        copied += 1

    return {"ok": True, "src_dir": str(src_dir), "dest_dir": str(dest_dir), "copied": copied, "skipped": skipped, "redactions": redactions}


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage and redact user-provided agent traces.")
    ap.add_argument("--src", default=str(REPO_ROOT / "agent-trace"))
    ap.add_argument("--dest", default=str(REPO_ROOT / "submission-stage" / "agent-trace"))
    args = ap.parse_args()

    res = stage_traces_directory(src_dir=Path(args.src), dest_dir=Path(args.dest))
    print(json.dumps(res, indent=2))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
