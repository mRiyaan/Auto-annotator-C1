"""Pre-label local frames (KNOWLEDGE.md §3) and build versioned sets (§6)."""
from __future__ import annotations

import csv
import hashlib
import os
import shutil
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from agent import store as agent_store
from pipeline import config as pcfg
from pipeline import imaging, intake, paths
from pipeline.tasks import TaskContext

SPLITS = ("train", "val", "test")


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


# ---- pre-label: an auto-annotate job made of local frames --------------------

def create_prelabel_job(
    project_id: str,
    *,
    model_id: str,
    prompt: str,
    classes: List[str],
    frames: Optional[List[str]] = None,
    max_frames: int = 200,
    output_mode: str = "bbox",
    sam_refiner_id: str = "none",
    confidence: float = 0.25,
    batch_size: int = 50,
    note: str = "",
) -> Dict[str, Any]:
    """Queue an auto-annotate job on extracted frames (default: unused ones).

    The job shows up in Verify & Edit like any other. Frames go into the ledger
    so they are never pre-labelled into two batches.
    """
    from auto_annotate import config as aa_config
    from auto_annotate import db as aa_db
    from auto_annotate.manager import auto_annotate_manager
    from auto_annotate.schemas import AutoJobRecord, ClassColorEntry
    from auto_annotate.roboflow_service import _build_batch_summaries

    proj_root = paths.root(project_id)
    index = intake.read_frames_index(project_id)
    by_frame = {f["frame"]: f for f in index}
    used = paths.ledger_used(project_id)
    if frames:
        chosen = [by_frame[f] for f in frames if f in by_frame]
        missing = [f for f in frames if f not in by_frame]
        if missing:
            raise ValueError(f"{len(missing)} frames are not in the frame index (e.g. {missing[0]}).")
    else:
        chosen = [f for f in index if f["frame"] not in used]
    chosen.sort(key=lambda f: (f.get("camera") or "", f["clipId"], f["tMs"]))
    chosen = chosen[: max(1, int(max_frames))]
    if not chosen:
        raise ValueError("No unused frames left. Extract more frames or pass a frame list.")

    detector = aa_config.get_detector_entry(model_id)
    if sam_refiner_id not in aa_config.SAM_REFINERS:
        raise ValueError(f"Unknown SAM refiner '{sam_refiner_id}'.")
    fixed = [c for c in (detector.get("fixed_classes") or []) if c]
    classes = [c.strip() for c in classes if c and c.strip()] or fixed or paths.meta(project_id)["classOrder"]
    palette = aa_config.DEFAULT_CLASS_COLORS
    colors = [ClassColorEntry(name=c, color=palette[i % len(palette)]) for i, c in enumerate(classes)]

    now = datetime.now(timezone.utc)
    local_now = datetime.now()
    job_id = f"aa-{local_now.strftime('%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    job_dir = aa_config.AUTO_JOBS_DIR / job_id
    raw_dir = job_dir / "raw_images"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "accepted").mkdir(parents=True, exist_ok=True)
    safe_batch = max(1, min(int(batch_size or 50), 200))

    items = []
    for idx, f in enumerate(chosen):
        seq = idx + 1
        batch_num = idx // safe_batch + 1
        src = proj_root / f["frame"]
        name = Path(f["frame"]).name
        save_name = f"{seq:04d}_{name}"
        _link_or_copy(src, raw_dir / save_name)
        items.append({
            "id": f"{job_id}-item-{seq:04d}",
            "jobId": job_id,
            "batchId": f"batch-{batch_num:02d}",
            "batchIndex": batch_num,
            "seqIndex": seq,
            "roboflowImageId": "",
            "filename": name,
            "localPath": str(raw_dir / save_name),
            "imageUrl": f"/api/v1/auto-annotate/files/{job_id}/raw_images/{save_name}",
            "width": int(f.get("width") or 0),
            "height": int(f.get("height") or 0),
            "split": "train",
            "sourceBatchId": None,
            "existingAnnotationsCount": 0,
            "inferenceStatus": "pending",
            "detections": [],
            "latencySec": 0.0,
            "reviewStatus": "pending",
            "rejectReason": None,
            "pushStatus": "not_pushed",
        })

    project = agent_store.get_project(project_id)
    label = f"local:{project.name if project else project_id}"
    record = AutoJobRecord(
        id=job_id,
        createdAtIso=now.isoformat(),
        createdAtDisplay=local_now.strftime("%b %d, %H:%M"),
        workspaceSlug="",
        projectSlug=label,
        projectName=label,
        projectType="instance-segmentation" if output_mode in ("polygon", "both") else "object-detection",
        classes=classes,
        classColors=colors,
        fetchScope="all",
        maxImages=len(items),
        batchSize=safe_batch,
        modelId=model_id,
        modelLabel=detector["label"],
        samRefinerId=sam_refiner_id,
        shotMode="zero-shot",
        outputMode=output_mode,
        prompt=prompt.strip() or ", ".join(classes),
        confidenceThreshold=float(confidence),
        status="queued",
        localAcceptedDir=str(job_dir / "accepted"),
    )
    aa_db.upsert_job(record, internal_meta={"ref_disk_paths": [], "ref_notes": [], "pipelineProject": project_id})
    aa_db.insert_batches(job_id, _build_batch_summaries(len(items), safe_batch))
    aa_db.insert_items(items)
    auto_annotate_manager.enqueue(job_id)

    paths.link_jobs(project_id, [job_id])
    paths.ledger_add(project_id, [f["frame"] for f in chosen], f"pre-label job {job_id}: {len(chosen)} frames")
    agent_store.append_run(project_id, {
        "type": "prelabel_job",
        "jobId": job_id,
        "modelId": model_id,
        "classes": classes,
        "frames": len(chosen),
        "note": note,
    })
    clips = Counter(f["clipId"] for f in chosen)
    return {
        "jobId": job_id,
        "frames": len(chosen),
        "batches": (len(items) + safe_batch - 1) // safe_batch,
        "clips": dict(clips.most_common(20)),
        "classes": classes,
    }


# ---- dataset build -------------------------------------------------------------

def _yolo_lines(dets: List[Any], class_idx: Dict[str, int], unmapped: Counter) -> List[str]:
    lines = []
    for d in dets:
        name = (d.label or "").strip().lower()
        if name not in class_idx:
            unmapped[d.label] += 1
            continue
        if len(d.bbox_2d) != 4:
            continue
        x1, y1, x2, y2 = [max(0.0, min(1000.0, float(v))) for v in d.bbox_2d]
        w, h = (x2 - x1) / 1000.0, (y2 - y1) / 1000.0
        if w <= 0 or h <= 0:
            continue
        cx, cy = (x1 + x2) / 2000.0, (y1 + y2) / 2000.0
        lines.append(f"{class_idx[name]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


def _assign_splits(
    groups: Dict[str, int],
    forced_test: set,
    fractions: Tuple[float, float, float],
) -> Dict[str, str]:
    """Greedy by frame count over groups in a stable hashed order."""
    total = sum(groups.values()) or 1
    target = dict(zip(SPLITS, fractions))
    filled = {s: 0 for s in SPLITS}
    out: Dict[str, str] = {}
    for g in groups:
        if g in forced_test:
            out[g] = "test"
            filled["test"] += groups[g]
    order = sorted(
        (g for g in groups if g not in forced_test),
        key=lambda g: hashlib.sha1(g.encode()).hexdigest(),
    )
    for g in order:
        deficit = {s: target[s] - filled[s] / total for s in SPLITS}
        if forced_test:  # holdout clips are the test set
            deficit.pop("test")
        split = max(deficit, key=deficit.get)
        out[g] = split
        filled[split] += groups[g]
    return out


def build_set(
    ctx: TaskContext,
    project_id: str,
    job_ids: Optional[List[str]] = None,
    fractions: Tuple[float, float, float] = (0.8, 0.1, 0.1),
    time_window_min: int = 10,
    include_pending: bool = False,
) -> Dict[str, Any]:
    from auto_annotate import db as aa_db

    proj_root = paths.root(project_id)
    meta = paths.meta(project_id)
    classes = [c.strip() for c in meta["classOrder"] if c.strip()]
    if not classes:
        raise ValueError("Set the project's classes (class order) before building a set.")
    class_idx = {c.lower(): i for i, c in enumerate(classes)}
    jobs = job_ids or paths.project_job_ids(project_id)
    if not jobs:
        raise ValueError("No jobs linked to this project yet. Pre-label frames or run auto-annotate first.")

    frames_by_name = {Path(f["frame"]).name: f for f in intake.read_frames_index(project_id)}
    holdout = set(meta.get("holdoutClips") or [])
    window_ms = max(1, time_window_min) * 60_000

    records = []
    skipped = Counter()
    unmapped: Counter = Counter()
    for ji, jid in enumerate(jobs):
        ctx.progress(30 * ji / len(jobs), f"Reading job {jid}")
        job = aa_db.get_job(jid)
        if not job:
            skipped["missing_job"] += 1
            continue
        for entry in aa_db.get_all_items_with_paths(jid):
            it = entry["item"]
            status = it.reviewStatus
            if status == "rejected":
                skipped["rejected_needs_fix"] += 1
                continue
            if status == "pending" and not include_pending:
                skipped["pending_review"] += 1
                continue
            src = Path(entry["localPath"] or "")
            if not src.is_file():
                skipped["image_missing"] += 1
                continue
            frame = frames_by_name.get(it.filename)
            if frame:
                source = paths.slug(frame.get("camera") or "local")
                clip = frame["clipId"]
                group = f"{clip}:{frame['tMs'] // window_ms}"
                dh = int(frame["dhash"], 16)
            else:
                source = paths.slug(job.projectSlug or "roboflow")
                clip = None
                group = f"{jid}:{it.sourceBatchId or it.batchId}"
                dh = None
            records.append({
                "item": it, "src": src, "source": source, "clip": clip, "group": group,
                "dhash": dh, "jobId": jid, "verify": "ok" if status == "accepted" else "pending",
            })
    if not records:
        raise ValueError(f"No reviewed frames to build from (skipped: {dict(skipped)}). Accept frames in Verify first.")

    # dedupe the same frame pulled into two jobs: keep the latest review
    seen: Dict[str, Dict[str, Any]] = {}
    for r in records:
        seen[f"{r['source']}::{r['item'].filename}"] = r
    dup_count = len(records) - len(seen)
    records = list(seen.values())

    ctx.progress(35, "Hashing images")
    for r in records:
        if r["dhash"] is None:
            r["dhash"] = imaging.dhash_file(r["src"]) or 0

    groups = Counter(r["group"] for r in records)
    forced_test = {r["group"] for r in records if r["clip"] in holdout}
    split_of = _assign_splits(groups, forced_test, fractions)
    for r in records:
        r["split"] = split_of[r["group"]]

    # leak removal: drop train frames within N bits of any val/test frame
    eval_hashes = np.array([r["dhash"] for r in records if r["split"] != "train"], dtype=np.uint64)
    train_recs = [r for r in records if r["split"] == "train"]
    train_hashes = np.array([r["dhash"] for r in train_recs], dtype=np.uint64)
    dist = imaging.min_hamming_to(train_hashes, eval_hashes)
    leaks = [r for r, d in zip(train_recs, dist) if d <= pcfg.LEAK_DHASH_BITS]
    leak_ids = {id(r) for r in leaks}
    records = [r for r in records if id(r) not in leak_ids]

    version = paths.next_version(proj_root / "sets", "set")
    set_dir = proj_root / "sets" / f"set_v{version}"
    set_dir.mkdir(parents=True)
    counts = {s: Counter() for s in SPLITS}
    empty = Counter()
    per_source = defaultdict(lambda: defaultdict(list))
    rows = []
    used_names = set()
    for i, r in enumerate(records):
        if i % 50 == 0:
            ctx.progress(40 + 55 * i / len(records), f"Writing set_v{version} ({i}/{len(records)})")
        it = r["item"]
        stem = paths.slug(f"{r['source']}__{Path(it.filename).stem}")
        if stem in used_names:
            stem = f"{stem}__{it.id[-4:]}"
        used_names.add(stem)
        ext = r["src"].suffix.lower() or ".jpg"
        img_dst = set_dir / "images" / r["split"] / f"{stem}{ext}"
        _link_or_copy(r["src"], img_dst)
        lines = _yolo_lines(it.detections, class_idx, unmapped)
        lbl = set_dir / "labels" / r["split"] / f"{stem}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        for ln in lines:
            counts[r["split"]][classes[int(ln.split()[0])]] += 1
        if not lines:
            empty[r["split"]] += 1
        per_source[r["split"]][r["source"]].append(str(img_dst))
        rows.append({
            "file": f"images/{r['split']}/{stem}{ext}", "split": r["split"], "source": r["source"],
            "group": r["group"], "clip": r["clip"] or "", "jobId": r["jobId"], "itemId": it.id,
            "verify": r["verify"], "boxes": len(lines), "dhash": f"{int(r['dhash']):016x}",
        })

    with (set_dir / "index.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    names_yaml = "\n".join(f"  {i}: {c}" for i, c in enumerate(classes))
    split_counts = Counter(r["split"] for r in rows)
    has = {s: split_counts.get(s, 0) > 0 for s in SPLITS}
    val_split = "val" if has["val"] else "test" if has["test"] else "train"
    test_split = "test" if has["test"] else val_split
    (set_dir / "data.yaml").write_text(
        f"path: {set_dir}\ntrain: images/train\nval: images/{val_split}\ntest: images/{test_split}\n"
        f"names:\n{names_yaml}\n",
        encoding="utf-8",
    )
    (set_dir / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    lists = set_dir / "lists"
    lists.mkdir()
    per_source_files = []
    for split in ("val", "test"):
        for src, files in per_source[split].items():
            lst = lists / f"{split}_{src}.txt"
            lst.write_text("\n".join(files) + "\n", encoding="utf-8")
            yml = set_dir / f"{split}_{src}.yaml"
            yml.write_text(
                f"path: {set_dir}\ntrain: images/train\nval: {lst}\nnames:\n{names_yaml}\n",
                encoding="utf-8",
            )
            per_source_files.append(yml.name)
    if leaks:
        with (set_dir / "removed_leaks.csv").open("w", encoding="utf-8") as fh:
            fh.write("jobId,itemId,filename,group\n")
            for r in leaks:
                fh.write(f"{r['jobId']},{r['item'].id},{r['item'].filename},{r['group']}\n")

    warnings = []
    for s in SPLITS:
        if not has[s]:
            warnings.append(f"'{s}' split is empty: too few groups (clips / time windows) to split by time and source.")
    for s in SPLITS:
        if split_counts.get(s) and empty[s] / split_counts[s] > 0.3:
            warnings.append(f"{s}: {empty[s]}/{split_counts[s]} frames have no boxes (background); consider capping them.")
    if leaks and len(leaks) > 0.3 * max(1, len(train_recs)):
        warnings.append(
            f"Leak check dropped {len(leaks)} of {len(train_recs)} train frames (within "
            f"{pcfg.LEAK_DHASH_BITS} dHash bits of a val/test frame). Fixed cameras make frames look alike; "
            "add clips from other times/cameras, or move more clips to hold-out."
        )
    if unmapped:
        warnings.append(f"Labels not in the class order were skipped: {dict(unmapped)}")

    summary = {
        "version": version,
        "name": f"set_v{version}",
        "createdAtIso": paths.now_iso(),
        "classes": classes,
        "labelRule": meta.get("labelRule", ""),
        "jobs": jobs,
        "frames": dict(split_counts),
        "boxes": {s: dict(counts[s]) for s in SPLITS},
        "background": dict(empty),
        "groups": len(groups),
        "holdoutClips": sorted(holdout),
        "leaksRemoved": len(leaks),
        "duplicatesMerged": dup_count,
        "skipped": dict(skipped),
        "perSourceYaml": per_source_files,
        "warnings": warnings,
        "dataYaml": str(set_dir / "data.yaml"),
    }
    paths.write_json(set_dir / "set.json", summary)
    shutil.copy2(set_dir / "index.csv", proj_root / "ledger" / f"set_v{version}.csv")
    paths.cleanup_log(
        project_id,
        f"build set_v{version}: {sum(split_counts.values())} frames {dict(split_counts)}, "
        f"{len(leaks)} leak frames dropped (see removed_leaks.csv), skipped {dict(skipped)}",
    )
    return summary


def list_sets(project_id: str) -> List[Dict[str, Any]]:
    out = []
    for p in sorted((paths.root(project_id) / "sets").glob("set_v*/set.json")):
        out.append(paths.read_json(p, {}))
    out.sort(key=lambda s: s.get("version", 0))
    return out
