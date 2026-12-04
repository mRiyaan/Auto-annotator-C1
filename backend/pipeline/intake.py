"""Data intake (KNOWLEDGE.md §2): inventory, clip review, frame extraction."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from pipeline import config as pcfg
from pipeline import imaging, paths
from pipeline.tasks import TaskContext

CLIP_DECISIONS = ("keep", "exclude", "pending", "eval_only")


def resolve_video_dir(raw: str) -> Path:
    path = Path(raw).expanduser().resolve()
    if not any(path == r or r in path.parents for r in pcfg.VIDEO_ROOTS):
        roots = ", ".join(str(r) for r in pcfg.VIDEO_ROOTS)
        raise ValueError(f"{path} is outside the allowed video folders ({roots}). Set PIPELINE_VIDEO_ROOTS.")
    if not path.is_dir():
        raise ValueError(f"{path} is not a folder.")
    return path


def _ffprobe(path: Path) -> Dict[str, Any]:
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration",
        "-of", "json", str(path),
    ]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip()[:300] or "ffprobe failed")
    data = json.loads(out.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise RuntimeError("no video stream")
    s = streams[0]
    num, _, den = (s.get("avg_frame_rate") or "0/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 0.0
    duration = float((data.get("format") or {}).get("duration") or 0.0)
    return {
        "codec": s.get("codec_name"),
        "width": int(s.get("width") or 0),
        "height": int(s.get("height") or 0),
        "fps": round(fps, 3),
        "durationSec": round(duration, 2),
    }


def _quick_hash(path: Path) -> str:
    """sha1 of size + first/last 4 MB (full hashes of long videos are slow)."""
    size = path.stat().st_size
    h = hashlib.sha1(str(size).encode())
    with path.open("rb") as fh:
        h.update(fh.read(4 << 20))
        if size > 8 << 20:
            fh.seek(-(4 << 20), 2)
            h.update(fh.read(4 << 20))
    return h.hexdigest()


def _middle_frame(path: Path, duration: float) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(path))
    try:
        if duration > 0:
            cap.set(cv2.CAP_PROP_POS_MSEC, duration * 500)
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def clip_id_for(video_root: Path, path: Path) -> str:
    rel = path.relative_to(video_root)
    return paths.slug("__".join(rel.with_suffix("").parts))


def inventory(ctx: TaskContext, project_id: str, video_dir: str, recursive: bool = True) -> Dict[str, Any]:
    root = resolve_video_dir(video_dir)
    pattern = "**/*" if recursive else "*"
    files = sorted(p for p in root.glob(pattern) if p.is_file() and p.suffix.lower() in pcfg.VIDEO_EXTENSIONS)
    proj = paths.root(project_id)
    inv_path = proj / "inventory" / "videos.json"
    inv = paths.read_json(inv_path, {"videos": {}})
    review_path = proj / "inventory" / "clip_review.json"
    review = paths.read_json(review_path, {})
    by_hash: Dict[str, str] = {
        v["hash"]: cid for cid, v in inv["videos"].items() if v.get("hash")
    }
    tiles = []
    new, broken, dups = 0, 0, 0
    for idx, path in enumerate(files):
        ctx.progress(100 * idx / max(1, len(files)), f"Probing {path.name} ({idx + 1}/{len(files)})")
        cid = clip_id_for(root, path)
        entry: Dict[str, Any] = {
            "clipId": cid,
            "path": str(path),
            "recording": path.parent.name,
            "camera": path.parent.name,
            "sizeBytes": path.stat().st_size,
        }
        problem = ""
        if entry["sizeBytes"] == 0:
            problem = "zero-byte file"
        else:
            try:
                entry.update(_ffprobe(path))
                if entry["durationSec"] <= 0:
                    problem = "no duration (missing index / moov atom?)"
            except Exception as exc:
                problem = f"unreadable: {exc}"
        if not problem:
            entry["hash"] = _quick_hash(path)
            dup_of = by_hash.get(entry["hash"])
            if dup_of and dup_of != cid:
                entry["duplicateOf"] = dup_of
                dups += 1
            else:
                by_hash[entry["hash"]] = cid
        entry["problem"] = problem or None
        if problem:
            broken += 1
        if cid not in inv["videos"]:
            new += 1
        inv["videos"][cid] = entry
        if cid not in review:
            if problem:
                review[cid] = {"decision": "exclude", "reason": problem}
            elif entry.get("duplicateOf"):
                review[cid] = {"decision": "exclude", "reason": f"duplicate of {entry['duplicateOf']}"}
            else:
                review[cid] = {"decision": "pending", "reason": ""}
        thumb = None if problem else _middle_frame(path, entry.get("durationSec", 0))
        if thumb is not None:
            thumb_path = proj / "inventory" / "thumbs" / f"{cid}.jpg"
            cv2.imwrite(str(thumb_path), imaging.letterbox_rect(thumb, 320, 180))
            entry["thumb"] = f"inventory/thumbs/{cid}.jpg"
        tiles.append((thumb, f"{idx + 1}. {cid}"))
    inv["videoDir"] = str(root)
    inv["updatedAtIso"] = paths.now_iso()
    paths.write_json(inv_path, inv)
    paths.write_json(review_path, review)
    sheet = imaging.contact_sheet(tiles, proj / "inventory" / "contact_sheet.jpg")
    paths.cleanup_log(project_id, f"inventory: {len(files)} videos in {root} ({new} new, {broken} broken, {dups} duplicates)")
    hours = sum(v.get("durationSec", 0) for v in inv["videos"].values()) / 3600
    return {
        "videoDir": str(root),
        "videos": len(files),
        "new": new,
        "broken": broken,
        "duplicates": dups,
        "totalHours": round(hours, 2),
        "contactSheet": "inventory/contact_sheet.jpg" if sheet else None,
        "pendingReview": sum(1 for r in review.values() if r["decision"] == "pending"),
    }


def list_clips(project_id: str) -> List[Dict[str, Any]]:
    proj = paths.root(project_id)
    inv = paths.read_json(proj / "inventory" / "videos.json", {"videos": {}})
    review = paths.read_json(proj / "inventory" / "clip_review.json", {})
    frames = frame_counts(project_id)
    holdout = set(paths.meta(project_id).get("holdoutClips") or [])
    out = []
    for cid, v in sorted(inv["videos"].items()):
        r = review.get(cid, {"decision": "pending", "reason": ""})
        out.append({
            **{k: v.get(k) for k in (
                "clipId", "path", "recording", "camera", "codec", "width", "height",
                "fps", "durationSec", "sizeBytes", "problem", "duplicateOf", "thumb",
            )},
            "decision": r["decision"],
            "reason": r.get("reason", ""),
            "holdout": cid in holdout,
            "framesExtracted": frames.get(cid, 0),
        })
    return out


def review_clips(project_id: str, clip_ids: List[str], decision: str, reason: str = "") -> Dict[str, Any]:
    if decision not in CLIP_DECISIONS:
        raise ValueError(f"decision must be one of {CLIP_DECISIONS}")
    proj = paths.root(project_id)
    path = proj / "inventory" / "clip_review.json"
    review = paths.read_json(path, {})
    inv = paths.read_json(proj / "inventory" / "videos.json", {"videos": {}})
    unknown = [c for c in clip_ids if c not in inv["videos"]]
    if unknown:
        raise ValueError(f"Unknown clip ids: {', '.join(unknown[:5])}")
    for cid in clip_ids:
        review[cid] = {"decision": decision, "reason": reason, "atIso": paths.now_iso()}
    paths.write_json(path, review)
    paths.cleanup_log(project_id, f"clip review: {len(clip_ids)} clips -> {decision} ({reason})")
    return {"updated": len(clip_ids), "decision": decision}


def set_holdout(project_id: str, clip_ids: List[str], holdout: bool) -> Dict[str, Any]:
    cur = set(paths.meta(project_id).get("holdoutClips") or [])
    cur = cur | set(clip_ids) if holdout else cur - set(clip_ids)
    paths.update_meta(project_id, holdoutClips=sorted(cur))
    return {"holdoutClips": sorted(cur)}


# ---- frames ------------------------------------------------------------------

def frames_index_path(project_id: str) -> Path:
    return paths.root(project_id) / "data" / "frames" / "index.jsonl"


def read_frames_index(project_id: str) -> List[Dict[str, Any]]:
    path = frames_index_path(project_id)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out


def frame_counts(project_id: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for f in read_frames_index(project_id):
        counts[f["clipId"]] = counts.get(f["clipId"], 0) + 1
    return counts


def extract_frames(
    ctx: TaskContext,
    project_id: str,
    clip_ids: Optional[List[str]] = None,
    fps: float = 2.0,
    min_dhash_bits: int = pcfg.THIN_DHASH_BITS,
    dark_threshold: float = 20.0,
    max_frames_per_clip: int = 400,
) -> Dict[str, Any]:
    proj = paths.root(project_id)
    inv = paths.read_json(proj / "inventory" / "videos.json", {"videos": {}})
    review = paths.read_json(proj / "inventory" / "clip_review.json", {})
    if clip_ids:
        chosen = [c for c in clip_ids if c in inv["videos"]]
    else:
        chosen = [c for c, r in review.items() if r["decision"] == "keep" and c in inv["videos"]]
    if not chosen:
        raise ValueError("No clips to extract: mark clips 'keep' in clip review first.")
    done = frame_counts(project_id)
    index_fh = frames_index_path(project_id).open("a", encoding="utf-8")
    stats = {"clips": 0, "kept": 0, "skippedDark": 0, "skippedSimilar": 0, "skippedAlreadyDone": 0}
    try:
        for ci, cid in enumerate(chosen):
            if done.get(cid):
                stats["skippedAlreadyDone"] += 1
                continue
            v = inv["videos"][cid]
            out_dir = proj / "data" / "frames" / cid
            out_dir.mkdir(parents=True, exist_ok=True)
            cap = cv2.VideoCapture(v["path"])
            src_fps = cap.get(cv2.CAP_PROP_FPS) or v.get("fps") or 25.0
            step = max(1, int(round(src_fps / max(0.01, fps))))
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            last_hash: Optional[int] = None
            kept = 0
            frame_no = 0
            try:
                while kept < max_frames_per_clip:
                    if not cap.grab():
                        break
                    if frame_no % step == 0:
                        ok, frame = cap.retrieve()
                        if ok:
                            if float(frame.mean()) < dark_threshold:
                                stats["skippedDark"] += 1
                            else:
                                h = imaging.dhash(frame)
                                if last_hash is not None and imaging.hamming(h, last_hash) <= min_dhash_bits:
                                    stats["skippedSimilar"] += 1
                                else:
                                    ms = int(frame_no * 1000 / src_fps)
                                    name = f"{cid}__t{ms:09d}.jpg"
                                    cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                                    index_fh.write(json.dumps({
                                        "frame": f"data/frames/{cid}/{name}",
                                        "clipId": cid,
                                        "recording": v.get("recording"),
                                        "camera": v.get("camera"),
                                        "tMs": ms,
                                        "dhash": f"{h:016x}",
                                        "width": frame.shape[1],
                                        "height": frame.shape[0],
                                    }) + "\n")
                                    last_hash = h
                                    kept += 1
                    frame_no += 1
                    if frame_no % 200 == 0:
                        pct = (ci + (frame_no / total if total else 0)) / len(chosen)
                        ctx.progress(100 * pct, f"{cid}: {kept} frames kept")
            finally:
                cap.release()
            index_fh.flush()
            stats["clips"] += 1
            stats["kept"] += kept
            ctx.log(f"{cid}: kept {kept} frames (step {step})")
    finally:
        index_fh.close()
    paths.cleanup_log(
        project_id,
        f"extract frames: {stats['kept']} frames from {stats['clips']} clips at {fps} fps "
        f"(dHash>{min_dhash_bits} bits, dark<{dark_threshold}); skipped {stats['skippedDark']} dark, "
        f"{stats['skippedSimilar']} near-duplicate",
    )
    return stats


def frame_stats(project_id: str) -> Dict[str, Any]:
    frames = read_frames_index(project_id)
    used = paths.ledger_used(project_id)
    return {
        "total": len(frames),
        "used": sum(1 for f in frames if f["frame"] in used),
        "unused": sum(1 for f in frames if f["frame"] not in used),
        "clips": len({f["clipId"] for f in frames}),
    }
