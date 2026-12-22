"""SHA-256 snapshot and verification for protected repository datasets, outputs, caches, and baselines."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "code" / "evaluation" / "protected_manifest_S0.json"

_EVAL_NAMED_FILES = (
    "baseline_hashes.json",
    "baseline_preservation.md",
    "evaluation.md",
    "routing_report.json",
    "scored_traces.jsonl",
    "usage_report.md",
    "interview_notes.md",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_protected_paths(repo_root: Path = REPO_ROOT) -> list[Path]:
    """Return sorted list of all files belonging to the protected repository artifact set."""
    paths: set[Path] = set()
    root_out = repo_root / "output.csv"
    if root_out.is_file():
        paths.add(root_out)

    for base in (repo_root / "dataset", repo_root / "code" / "cache"):
        if base.exists():
            for p in base.rglob("*"):
                if p.is_file() and "__pycache__" not in p.parts:
                    paths.add(p)

    eval_dir = repo_root / "code" / "evaluation"
    if eval_dir.exists():
        for p in eval_dir.glob("*.csv"):
            if p.is_file():
                paths.add(p)
        for name in _EVAL_NAMED_FILES:
            p = eval_dir / name
            if p.is_file():
                paths.add(p)
        for sub in eval_dir.iterdir():
            if sub.is_dir() and (sub.name.startswith("diag_") or sub.name.startswith("offline_500_refresh_")):
                for p in sub.rglob("*"):
                    if p.is_file() and "__pycache__" not in p.parts:
                        paths.add(p)

    return sorted(paths, key=lambda p: p.relative_to(repo_root).as_posix())


def build_snapshot(repo_root: Path = REPO_ROOT) -> dict[str, str]:
    return {
        p.relative_to(repo_root).as_posix(): _sha256(p)
        for p in collect_protected_paths(repo_root)
    }


def write_snapshot(manifest_path: Path = DEFAULT_MANIFEST, repo_root: Path = REPO_ROOT) -> dict[str, str]:
    snap = build_snapshot(repo_root)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"file_count": len(snap), "files": snap}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return snap


def verify_snapshot(
    manifest_path: Path = DEFAULT_MANIFEST,
    repo_root: Path = REPO_ROOT,
) -> tuple[bool, int, dict[str, list[str]]]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Protected manifest not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected: dict[str, str] = data.get("files", {})
    actual = build_snapshot(repo_root)

    added = sorted(set(actual) - set(expected))
    removed = sorted(set(expected) - set(actual))
    modified = sorted(k for k in (set(expected) & set(actual)) if expected[k] != actual[k])
    ok = not (added or removed or modified)
    return ok, len(expected), {"modified": modified, "added": added, "removed": removed}


def main() -> int:
    ap = argparse.ArgumentParser(description="Snapshot or verify protected repository artifacts.")
    ap.add_argument("action", choices=["snapshot", "verify"])
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    args = ap.parse_args()

    manifest = Path(args.manifest)
    if args.action == "snapshot":
        snap = write_snapshot(manifest)
        print(f"Snapshot written: {len(snap)} files -> {manifest}")
        return 0

    ok, total, diffs = verify_snapshot(manifest)
    if ok:
        print(f"{total}/{total} identical")
        return 0

    print(
        f"PROTECT_CHECK FAILED (expected={total}, modified={len(diffs['modified'])}, "
        f"added={len(diffs['added'])}, removed={len(diffs['removed'])})"
    )
    for kind in ("modified", "added", "removed"):
        for item in diffs[kind][:30]:
            print(f"  {kind}: {item}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
