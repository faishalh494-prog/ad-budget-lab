"""Tests for byte-identical offline cache replay and packaging staging verification."""
from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.config import REPO_ROOT  # noqa: E402
from campaign_agent.pipeline import run_full_pipeline  # noqa: E402


def test_offline_cache_replay_is_byte_identical(tmp_path: Path):
    cache_root = tmp_path / "cache_copy"
    src_cache = CODE_DIR / "cache"
    if src_cache.exists():
        shutil.copytree(src_cache, cache_root)
    else:
        cache_root.mkdir(parents=True, exist_ok=True)
    r1 = run_full_pipeline(provider="offline", limit=25, cache_root=cache_root, state_root=tmp_path / "st1")
    r2 = run_full_pipeline(provider="offline", limit=25, cache_root=cache_root, state_root=tmp_path / "st2")
    assert r1["rows"] == r2["rows"]


def test_code_zip_staging_excludes_forbidden_artifacts(tmp_path: Path):
    stage = tmp_path / "submission-stage"
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".venv", ".env", "*.zip", "dataset", ".pytest_cache")
    shutil.copytree(CODE_DIR, stage, ignore=ignore)

    # Verify required documentation and code files exist in clean stage
    assert (stage / "main.py").exists()
    assert (stage / "README.md").exists()
    assert (stage / "requirements.txt").exists()
    assert (stage / ".env.example").exists()
    assert (stage / "evaluation" / "main.py").exists()
    assert (stage / "evaluation" / "audit_csv.py").exists()

    zip_path = tmp_path / "code.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(stage.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(stage).as_posix())

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
        assert "main.py" in names
        assert "README.md" in names
        assert ".env.example" in names
        assert not any("__pycache__" in n for n in names)
        assert not any(Path(n).name == ".env" or (Path(n).name.startswith(".env.") and Path(n).name != ".env.example") for n in names)
        assert not any(n.endswith(".zip") for n in names)
        assert not any("dataset/" in n for n in names)
