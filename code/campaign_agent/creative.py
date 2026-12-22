"""Creative image and video intelligence with per-(media, window) caching and coverage tracking."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from .batching import run_batched_stage
from .llm_client import LLMClient, stage_llm_budget
from .prompts import VISION_SYSTEM_PROMPT, get_vision_batch_messages, normalize_text

DEFAULT_CREATIVE_CACHE = Path(__file__).resolve().parents[1] / "cache" / "creative_insights.json"

_CREATIVE_ITEM_PROPERTIES = {
    "media_id": {"type": "string"},
    "window": {"type": "string"},
    "visible_text_verbatim": {"type": "array", "items": {"type": "string"}},
    "scene_description": {"type": "string"},
    "objects": {"type": "array", "items": {"type": "string"}},
    "branding": {"type": "array", "items": {"type": "string"}},
    "onscreen_elements": {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "element": {"type": "string"},
                "approx_position": {"type": "string"},
            },
            "required": ["element", "approx_position"],
            "additionalProperties": False,
        },
    },
    "injection_like_text_detected": {"type": "boolean"},
}

_CREATIVE_BATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": _CREATIVE_ITEM_PROPERTIES,
                "required": list(_CREATIVE_ITEM_PROPERTIES.keys()),
                "additionalProperties": False,
            },
        }
    },
    "required": ["items"],
    "additionalProperties": False,
}

# Single-item backward-compatible view schema
_CREATIVE_SCHEMA = {
    "type": "object",
    "properties": {
        "visible_text_verbatim": {"type": "array", "items": {"type": "string"}},
        "scene_description": {"type": "string"},
        "objects": {"type": "array", "items": {"type": "string"}},
        "branding": {"type": "array", "items": {"type": "string"}},
        "onscreen_elements": _CREATIVE_ITEM_PROPERTIES["onscreen_elements"],
        "injection_like_text_detected": {"type": "boolean"},
    },
    "required": [
        "visible_text_verbatim",
        "scene_description",
        "objects",
        "branding",
        "onscreen_elements",
        "injection_like_text_detected",
    ],
    "additionalProperties": False,
}


def format_ms_range(start_ms: int, end_ms: int) -> str:
    """Format millisecond bounds as MM:SS–MM:SS for creative references."""
    def _fmt(ms: int) -> str:
        s = max(0, round(ms / 1000))
        return f"{s // 60:02d}:{s % 60:02d}"
    return f"{_fmt(start_ms)}–{_fmt(end_ms)}"


def extract_video_frame_jpeg(video_path: Path, timestamp_ms: int, max_side: int = 512) -> str | None:
    """Extract a single frame at timestamp_ms using ffmpeg and return a base64 JPEG data URL."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin or not video_path.exists():
        return None
    ts_sec = max(0.0, timestamp_ms / 1000.0)
    with tempfile.TemporaryDirectory() as tmpdir:
        out_img = Path(tmpdir) / "frame.jpg"
        cmd = [
            ffmpeg_bin,
            "-y",
            "-ss",
            f"{ts_sec:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-q:v",
            "4",
            str(out_img),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=30, check=False)
            if proc.returncode != 0 or not out_img.exists():
                return None
            return encode_image_data_url(out_img, max_side=max_side)
        except (subprocess.SubprocessError, OSError):
            return None


def encode_image_data_url(image_path: Path, max_side: int = 512) -> str | None:
    """Resize image and encode as base64 JPEG data URL, returning None safely on corrupt images."""
    if not image_path.exists():
        return None
    try:
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=80)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def _media_cache_key(media_rel_path: str, window_key: str) -> str:
    return hashlib.sha256(f"{media_rel_path}::{window_key}".encode("utf-8")).hexdigest()


def select_video_windows(video_segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select <= 3 non-overlapping target frames: opening (~250ms), highest CTA, and latest segment."""
    if not video_segments:
        return [{"window": "00:01", "timestamp_ms": 1000, "start_ms": 0, "end_ms": 2000}]

    chosen: list[dict[str, Any]] = []
    seen_win: set[str] = set()

    def _add(seg: dict[str, Any], ts_override: int | None = None) -> None:
        s_ms = int(seg.get("segment_start_ms") or 0)
        e_ms = int(seg.get("segment_end_ms") or max(s_ms + 1000, 1000))
        wkey = format_ms_range(s_ms, e_ms)
        if wkey in seen_win:
            return
        seen_win.add(wkey)
        ts_mid = ts_override if ts_override is not None else (s_ms + e_ms) // 2
        chosen.append({"window": wkey, "timestamp_ms": ts_mid, "start_ms": s_ms, "end_ms": e_ms})

    by_start = sorted(video_segments, key=lambda s: int(s.get("segment_start_ms") or 0))
    open_seg = by_start[0]
    _add(open_seg, ts_override=min(250, (int(open_seg.get("segment_start_ms") or 0) + int(open_seg.get("segment_end_ms") or 500)) // 2))

    peak_seg = max(video_segments, key=lambda s: (s.get("cta_clicks") or 0, -(int(s.get("segment_start_ms") or 0))))
    _add(peak_seg)

    latest_seg = max(video_segments, key=lambda s: int(s.get("segment_end_ms") or 0))
    _add(latest_seg)
    return chosen[:3]


class CreativeInspector:
    """Per-(media, window) cached visual inspector for carousels and multi-frame video clips."""

    def __init__(self, dataset_dir: Path, cache_path: Path | str = DEFAULT_CREATIVE_CACHE):
        self.dataset_dir = Path(dataset_dir)
        self.cache_path = Path(cache_path)
        self.cache: dict[str, dict[str, Any]] = {}
        if self.cache_path.exists():
            self.cache = json.loads(self.cache_path.read_text(encoding="utf-8"))

    def save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(
            json.dumps(self.cache, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    def _safe_media_path(self, rel_path: str) -> Path | None:
        base_dir = self.dataset_dir.resolve()
        abs_path = (base_dir / rel_path).resolve()
        try:
            abs_path.relative_to(base_dir)
        except ValueError:
            return None
        return abs_path

    def plan_ad_requests(
        self,
        ad_row: dict[str, Any],
        video_segments: list[dict[str, Any]],
        *,
        all_files: bool = True,
    ) -> list[dict[str, Any]]:
        """Enumerate (media_path, window) inspection units for an ad (supporting carousels)."""
        media_files: list[str] = ad_row.get("media_files") or []
        if not media_files:
            return []
        target_files = media_files if all_files else media_files[:1]
        units: list[dict[str, Any]] = []
        for rel in target_files:
            abs_p = self._safe_media_path(rel)
            if abs_p is None:
                units.append(
                    {
                        "ad_id": ad_row["ad_id"],
                        "media_path": rel,
                        "window": "full_image",
                        "error_status": "not_inspected",
                        "reason": "invalid_path_outside_dataset",
                    }
                )
                continue
            if not abs_p.exists():
                units.append(
                    {
                        "ad_id": ad_row["ad_id"],
                        "media_path": rel,
                        "window": "full_image",
                        "error_status": "not_inspected",
                        "reason": "media_file_missing_on_disk",
                    }
                )
                continue
            is_video = abs_p.suffix.lower() in (".mp4", ".mov", ".webm")
            windows = select_video_windows(video_segments) if is_video else [{"window": "full_image", "timestamp_ms": 0, "start_ms": None, "end_ms": None}]
            for w in windows:
                mid = hashlib.sha256(f"{rel}::{w['window']}".encode("utf-8")).hexdigest()[:16]
                units.append(
                    {
                        "media_id": mid,
                        "ad_id": ad_row["ad_id"],
                        "cta": ad_row.get("cta"),
                        "media_path": rel,
                        "abs_path": abs_p,
                        "is_video": is_video,
                        "window": w["window"],
                        "timestamp_ms": w["timestamp_ms"],
                        "start_ms": w["start_ms"],
                        "end_ms": w["end_ms"],
                    }
                )
        return units

    def inspect_media_batch(
        self,
        units: list[dict[str, Any]],
        *,
        client: LLMClient | None = None,
        allow_live_vision: bool = True,
        batch_size: int = 4,
    ) -> list[dict[str, Any]]:
        """Inspect multiple (media_path, window) units in K<=4 vision batches with deduped cache."""
        results_by_key: dict[tuple[str, str], dict[str, Any]] = {}
        to_send: list[dict[str, Any]] = []
        queued_keys: set[tuple[str, str]] = set()

        for u in units:
            rel = u["media_path"]
            win = u["window"]
            pair = (rel, win)
            if u.get("error_status"):
                results_by_key[pair] = {
                    "ad_id": u["ad_id"],
                    "media_path": rel,
                    "window": win,
                    "inspected": False,
                    "status": "not_inspected",
                    "reason": u["reason"],
                }
                continue

            ckey = _media_cache_key(rel, win)
            if ckey in self.cache:
                cached = dict(self.cache[ckey])
                if cached.get("source") == "live":
                    cached["cache_origin"] = "live"
                    cached["status"] = "inspected"
                results_by_key[pair] = cached
                continue

            if not allow_live_vision or client is None or client.provider == "offline":
                results_by_key[pair] = {
                    "ad_id": u["ad_id"],
                    "media_path": rel,
                    "window": win,
                    "inspected": False,
                    "status": "not_inspected",
                    "reason": "vision_offline_or_skipped",
                }
                continue

            if pair in queued_keys:
                continue

            data_url = (
                extract_video_frame_jpeg(u["abs_path"], u["timestamp_ms"])
                if u["is_video"]
                else encode_image_data_url(u["abs_path"])
            )
            if not data_url:
                results_by_key[pair] = {
                    "ad_id": u["ad_id"],
                    "media_path": rel,
                    "window": win,
                    "inspected": False,
                    "status": "not_inspected",
                    "reason": "frame_extraction_or_image_decode_failed",
                }
                continue

            queued_keys.add(pair)
            to_send.append({**u, "data_url": data_url})

        if to_send and client is not None and client.provider != "offline":
            unit_by_mid = {u["media_id"]: u for u in to_send}

            def _validate(mid: str, obj: dict[str, Any], raw_it: dict[str, Any]) -> tuple[bool, Any]:
                if str(obj.get("media_id")) != mid:
                    return False, "media_id_mismatch"
                if not isinstance(obj.get("visible_text_verbatim"), list):
                    return False, "visible_text_not_list"
                return True, obj

            b_res = run_batched_stage(
                stage="creative_vision",
                items=to_send,
                batch_size=batch_size,
                build_messages=get_vision_batch_messages,
                json_schema=_CREATIVE_BATCH_SCHEMA,
                schema_name="creative_inspection_batch",
                extract_items=lambda d: d.get("items") if isinstance(d.get("items"), list) else [],
                validate_item=_validate,
                client=client,
                id_key="media_id",
            )
            changed = False
            for mid, res in b_res.items():
                u = unit_by_mid[mid]
                rel, win = u["media_path"], u["window"]
                pair = (rel, win)
                ckey = _media_cache_key(rel, win)
                if res.get("data") is not None:
                    obs = dict(res["data"])
                    obs.pop("media_id", None)
                    src = res.get("status", "live")
                    record = {
                        "ad_id": u["ad_id"],
                        "media_id": mid,
                        "media_path": rel,
                        "window": win,
                        "start_ms": u.get("start_ms"),
                        "end_ms": u.get("end_ms"),
                        "inspected": True,
                        "status": "inspected",
                        "source": src,
                        "request_hash": res.get("request_hash"),
                        "observation": obs,
                    }
                    self.cache[ckey] = record
                    changed = True
                    results_by_key[pair] = record
                else:
                    results_by_key[pair] = {
                        "ad_id": u["ad_id"],
                        "media_id": mid,
                        "media_path": rel,
                        "window": win,
                        "inspected": False,
                        "status": "not_inspected",
                        "reason": res.get("reason", "vision_call_failed"),
                    }

            if changed:
                self.save()
        out: list[dict[str, Any]] = []
        for u in units:
            pair = (u["media_path"], u["window"])
            item = dict(results_by_key.get(pair, {"ad_id": u["ad_id"], "media_path": u["media_path"], "window": u["window"], "inspected": False, "status": "not_inspected"}))
            out.append(item)
        return out

    def inspect_ad_media(
        self,
        ad_row: dict[str, Any],
        video_segments: list[dict[str, Any]],
        client: LLMClient | None = None,
        allow_live_vision: bool = True,
    ) -> dict[str, Any]:
        """Inspect an ad's primary image or video frame (backward-compatible single-result wrapper)."""
        units = self.plan_ad_requests(ad_row, video_segments, all_files=False)
        if not units:
            return {"ad_id": ad_row["ad_id"], "inspected": False, "status": "no_media_attached"}
        # Preserve single primary window behavior for legacy callers
        unit = units[0]
        res = self.inspect_media_batch([unit], client=client, allow_live_vision=allow_live_vision, batch_size=1)
        return res[0] if res else {"ad_id": ad_row["ad_id"], "inspected": False, "status": "not_inspected"}


def build_creative_coverage_report(
    dataset_dir: Path,
    inspector: CreativeInspector,
    *,
    required_media: set[str] | None = None,
    skipped_reasons: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Generate creative_coverage.json covering every file under dataset/media/."""
    media_root = Path(dataset_dir) / "media"
    all_files = sorted(
        p.relative_to(dataset_dir).as_posix()
        for p in media_root.rglob("*")
        if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png", ".mp4", ".mov", ".webm")
    )
    req_set = required_media or set()
    skips = skipped_reasons or {}

    by_media_cache: dict[str, list[dict[str, Any]]] = {}
    for rec in inspector.cache.values():
        mp = rec.get("media_path")
        if mp:
            by_media_cache.setdefault(mp, []).append(rec)

    entries: list[dict[str, Any]] = []
    counts = {"inspected_live": 0, "inspected_cache_live": 0, "inspected_mock": 0, "not_required": 0, "not_inspected": 0}
    for rel in all_files:
        recs = [r for r in by_media_cache.get(rel, []) if r.get("inspected")]
        if recs:
            src = recs[0].get("source", "live")
            if src == "cache_live" or recs[0].get("cache_origin") == "live":
                st = "inspected(cache_live)"
                counts["inspected_cache_live"] += 1
            elif src == "mock":
                st = "inspected(mock)"
                counts["inspected_mock"] += 1
            else:
                st = "inspected(live)"
                counts["inspected_live"] += 1
            entries.append({"media_path": rel, "status": st, "windows": [r.get("window") for r in recs], "required": rel in req_set})
        elif rel in req_set:
            counts["not_inspected"] += 1
            entries.append({"media_path": rel, "status": f"not_inspected({skips.get(rel, 'skipped_or_pending')})", "windows": [], "required": True})
        else:
            counts["not_required"] += 1
            entries.append({"media_path": rel, "status": "not_required(unflagged_or_unreferenced_case)", "windows": [], "required": False})

    return {
        "total_media_files": len(all_files),
        "counts": counts,
        "files": entries,
    }
