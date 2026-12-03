"""Separate SQLite persistence for Roboflow Auto-Annotation (never touches studio.db)."""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from auto_annotate import config as aa_config
from auto_annotate.schemas import (
    AutoBatchSummary,
    AutoDetection,
    AutoItemRecord,
    AutoJobRecord,
    RejectReason,
    ReviewStatus,
)

_AUTO_DB_LOCK = threading.Lock()


def _connect(db_path: Path = aa_config.AUTO_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_auto_db(db_path: Path = aa_config.AUTO_DB_PATH) -> None:
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS auto_jobs (
                    id TEXT PRIMARY KEY,
                    created_at_iso TEXT NOT NULL,
                    status TEXT NOT NULL,
                    record_json TEXT NOT NULL,
                    internal_meta_json TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS auto_batches (
                    job_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    batch_index INTEGER NOT NULL,
                    label TEXT NOT NULL,
                    start_index INTEGER NOT NULL,
                    end_index INTEGER NOT NULL,
                    checked INTEGER NOT NULL DEFAULT 0,
                    checked_at_iso TEXT,
                    PRIMARY KEY (job_id, batch_id),
                    FOREIGN KEY (job_id) REFERENCES auto_jobs(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS auto_items (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    batch_id TEXT NOT NULL,
                    batch_index INTEGER NOT NULL,
                    seq_index INTEGER NOT NULL,
                    roboflow_image_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    local_path TEXT NOT NULL,
                    image_url TEXT NOT NULL,
                    width INTEGER NOT NULL,
                    height INTEGER NOT NULL,
                    split TEXT NOT NULL DEFAULT 'train',
                    source_batch_id TEXT,
                    existing_annotations_count INTEGER NOT NULL DEFAULT 0,
                    inference_status TEXT NOT NULL DEFAULT 'pending',
                    detections_json TEXT NOT NULL DEFAULT '[]',
                    latency_sec REAL NOT NULL DEFAULT 0.0,
                    error_message TEXT,
                    review_status TEXT NOT NULL DEFAULT 'pending',
                    reject_reason TEXT,
                    push_status TEXT NOT NULL DEFAULT 'not_pushed',
                    push_error TEXT,
                    pushed_at_iso TEXT,
                    FOREIGN KEY (job_id) REFERENCES auto_jobs(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_auto_items_job_seq ON auto_items(job_id, seq_index);"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_auto_items_job_batch ON auto_items(job_id, batch_id, seq_index);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vit_box_embeddings (
                    owl_model_id TEXT NOT NULL,
                    image_key TEXT NOT NULL,
                    bbox_key TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    matched_iou REAL NOT NULL DEFAULT 0.0,
                    updated_at_iso TEXT NOT NULL,
                    PRIMARY KEY (owl_model_id, image_key, bbox_key)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_vit_ref_pool (
                    job_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    detection_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    bbox_json TEXT NOT NULL,
                    updated_at_iso TEXT NOT NULL,
                    PRIMARY KEY (job_id, item_id, detection_id),
                    FOREIGN KEY (job_id) REFERENCES auto_jobs(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_job_vit_ref_pool_job ON job_vit_ref_pool(job_id, item_id);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_vit_neg_pool (
                    id TEXT PRIMARY KEY,
                    job_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    label TEXT NOT NULL,
                    bbox_json TEXT NOT NULL,
                    created_at_iso TEXT NOT NULL,
                    FOREIGN KEY (job_id) REFERENCES auto_jobs(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_job_vit_neg_pool_job ON job_vit_neg_pool(job_id, item_id);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vit_prev_class_refs (
                    project_slug TEXT NOT NULL,
                    owl_model_id TEXT NOT NULL,
                    class_key TEXT NOT NULL,
                    class_label TEXT NOT NULL,
                    source_job_id TEXT NOT NULL,
                    exemplar_count INTEGER NOT NULL,
                    frame_count INTEGER NOT NULL,
                    dim INTEGER NOT NULL,
                    embeddings_blob BLOB NOT NULL,
                    meta_json TEXT NOT NULL DEFAULT '[]',
                    neg_count INTEGER NOT NULL DEFAULT 0,
                    neg_embeddings_blob BLOB,
                    neg_meta_json TEXT NOT NULL DEFAULT '[]',
                    updated_at_iso TEXT NOT NULL,
                    PRIMARY KEY (project_slug, owl_model_id, class_key)
                )
                """
            )
            existing_prev_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(vit_prev_class_refs);").fetchall()
            }
            if "neg_count" not in existing_prev_cols:
                conn.execute(
                    "ALTER TABLE vit_prev_class_refs ADD COLUMN neg_count INTEGER NOT NULL DEFAULT 0;"
                )
            if "neg_embeddings_blob" not in existing_prev_cols:
                conn.execute(
                    "ALTER TABLE vit_prev_class_refs ADD COLUMN neg_embeddings_blob BLOB;"
                )
            if "neg_meta_json" not in existing_prev_cols:
                conn.execute(
                    "ALTER TABLE vit_prev_class_refs ADD COLUMN neg_meta_json TEXT NOT NULL DEFAULT '[]';"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_vit_prev_class_refs_proj ON vit_prev_class_refs(project_slug, owl_model_id, class_key);"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS job_vit_prev_checkpoint (
                    job_id TEXT NOT NULL,
                    owl_model_id TEXT NOT NULL,
                    class_key TEXT NOT NULL,
                    class_label TEXT NOT NULL,
                    source_job_id TEXT NOT NULL,
                    use_previous INTEGER NOT NULL DEFAULT 1,
                    exemplar_count INTEGER NOT NULL,
                    frame_count INTEGER NOT NULL,
                    dim INTEGER NOT NULL,
                    embeddings_blob BLOB NOT NULL,
                    meta_json TEXT NOT NULL DEFAULT '[]',
                    neg_count INTEGER NOT NULL DEFAULT 0,
                    neg_embeddings_blob BLOB,
                    neg_meta_json TEXT NOT NULL DEFAULT '[]',
                    updated_at_iso TEXT NOT NULL,
                    PRIMARY KEY (job_id, owl_model_id, class_key),
                    FOREIGN KEY (job_id) REFERENCES auto_jobs(id) ON DELETE CASCADE
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_job_vit_prev_ckpt_job ON job_vit_prev_checkpoint(job_id, owl_model_id);"
            )
            conn.commit()


def recover_interrupted_jobs(db_path: Path = aa_config.AUTO_DB_PATH) -> int:
    """Mark any jobs left in fetching/running/queued state across a server restart as failed."""
    if not db_path.is_file():
        return 0
    recovered = 0
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                "SELECT id, record_json FROM auto_jobs WHERE status IN ('fetching', 'running', 'queued')"
            ).fetchall()
            for row in rows:
                try:
                    job = AutoJobRecord.model_validate_json(row["record_json"])
                except Exception:
                    continue
                job.status = "failed"
                if not job.errorMessage:
                    job.errorMessage = "Interrupted by backend restart — please re-fetch or retry."
                conn.execute(
                    "UPDATE auto_jobs SET status = ?, record_json = ? WHERE id = ?",
                    ("failed", job.model_dump_json(), str(row["id"])),
                )
                recovered += 1
            if recovered:
                conn.commit()
    return recovered


def _row_to_item(row: sqlite3.Row) -> AutoItemRecord:
    raw_dets = json.loads(row["detections_json"] or "[]")
    dets = [AutoDetection.model_validate(d) for d in raw_dets]
    return AutoItemRecord(
        id=row["id"],
        jobId=row["job_id"],
        batchId=row["batch_id"],
        batchIndex=int(row["batch_index"]),
        seqIndex=int(row["seq_index"]),
        roboflowImageId=row["roboflow_image_id"],
        filename=row["filename"],
        imageUrl=row["image_url"],
        width=int(row["width"]),
        height=int(row["height"]),
        split=row["split"],
        sourceBatchId=row["source_batch_id"],
        existingAnnotationsCount=int(row["existing_annotations_count"] or 0),
        inferenceStatus=row["inference_status"],
        detections=dets,
        latencySec=float(row["latency_sec"] or 0.0),
        errorMessage=row["error_message"],
        reviewStatus=row["review_status"],
        rejectReason=row["reject_reason"],
        pushStatus=row["push_status"],
        pushError=row["push_error"],
        pushedAtIso=row["pushed_at_iso"],
    )


def _hydrate_job(conn: sqlite3.Connection, row: sqlite3.Row) -> AutoJobRecord:
    job = AutoJobRecord.model_validate_json(row["record_json"])
    batch_rows = conn.execute(
        "SELECT * FROM auto_batches WHERE job_id = ? ORDER BY batch_index ASC",
        (job.id,),
    ).fetchall()
    item_rows = conn.execute(
        "SELECT * FROM auto_items WHERE job_id = ? ORDER BY seq_index ASC",
        (job.id,),
    ).fetchall()

    batch_stats: Dict[str, Dict[str, int]] = {}
    reason_counts: Dict[str, int] = {
        "missed_object": 0,
        "false_detection": 0,
        "bad_box": 0,
        "double_box": 0,
    }
    total = len(item_rows)
    annotated = 0
    accepted = 0
    rejected = 0
    pending = 0
    pushed = 0

    for it in item_rows:
        bid = it["batch_id"]
        st = batch_stats.setdefault(
            bid,
            {"annotated": 0, "accepted": 0, "rejected": 0, "pending": 0, "pushed": 0},
        )
        if it["inference_status"] == "completed":
            annotated += 1
            st["annotated"] += 1
        rs = it["review_status"]
        if rs == "accepted":
            accepted += 1
            st["accepted"] += 1
        elif rs == "rejected":
            rejected += 1
            st["rejected"] += 1
            rr = it["reject_reason"]
            if rr in reason_counts:
                reason_counts[rr] += 1
        else:
            pending += 1
            st["pending"] += 1
        if it["push_status"] == "pushed":
            pushed += 1
            st["pushed"] += 1

    batches: List[AutoBatchSummary] = []
    checked_batches = 0
    for br in batch_rows:
        bid = br["batch_id"]
        st = batch_stats.get(
            bid,
            {"annotated": 0, "accepted": 0, "rejected": 0, "pending": 0, "pushed": 0},
        )
        is_checked = bool(br["checked"])
        if is_checked:
            checked_batches += 1
        b_total = int(br["end_index"]) - int(br["start_index"]) + 1
        batches.append(
            AutoBatchSummary(
                batchId=bid,
                batchIndex=int(br["batch_index"]),
                label=br["label"],
                startIndex=int(br["start_index"]),
                endIndex=int(br["end_index"]),
                total=max(b_total, st["accepted"] + st["rejected"] + st["pending"]),
                annotated=st["annotated"],
                accepted=st["accepted"],
                rejected=st["rejected"],
                pending=st["pending"],
                pushed=st["pushed"],
                checked=is_checked,
                checkedAtIso=br["checked_at_iso"],
            )
        )

    job.totalImages = total
    job.annotatedCount = annotated
    job.acceptedCount = accepted
    job.rejectedCount = rejected
    job.pendingCount = pending
    job.pushedCount = pushed
    job.checkedBatchesCount = checked_batches
    job.batches = batches
    job.rejectReasonCounts = reason_counts
    return job


def upsert_job(
    job: AutoJobRecord,
    internal_meta: Optional[Dict[str, Any]] = None,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> None:
    payload_json = job.model_dump_json()
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            if internal_meta is None:
                existing = conn.execute(
                    "SELECT internal_meta_json FROM auto_jobs WHERE id = ?", (job.id,)
                ).fetchone()
                meta_str = existing["internal_meta_json"] if existing else "{}"
            else:
                meta_str = json.dumps(internal_meta)

            conn.execute(
                """
                INSERT INTO auto_jobs (id, created_at_iso, status, record_json, internal_meta_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    created_at_iso = excluded.created_at_iso,
                    status = excluded.status,
                    record_json = excluded.record_json,
                    internal_meta_json = excluded.internal_meta_json
                """,
                (job.id, job.createdAtIso, job.status, payload_json, meta_str),
            )
            conn.commit()


def get_job(
    job_id: str, db_path: Path = aa_config.AUTO_DB_PATH
) -> Optional[AutoJobRecord]:
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            row = conn.execute(
                "SELECT * FROM auto_jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if not row:
                return None
            return _hydrate_job(conn, row)


def get_job_internal_meta(
    job_id: str, db_path: Path = aa_config.AUTO_DB_PATH
) -> Dict[str, Any]:
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            row = conn.execute(
                "SELECT internal_meta_json FROM auto_jobs WHERE id = ?", (job_id,)
            ).fetchone()
            if not row or not row["internal_meta_json"]:
                return {}
            return json.loads(row["internal_meta_json"])


def list_jobs(
    limit: int = 100, db_path: Path = aa_config.AUTO_DB_PATH
) -> List[AutoJobRecord]:
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM auto_jobs ORDER BY created_at_iso DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [_hydrate_job(conn, r) for r in rows]


def delete_job(job_id: str, db_path: Path = aa_config.AUTO_DB_PATH) -> bool:
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute("DELETE FROM auto_jobs WHERE id = ?", (job_id,))
            conn.commit()
            return cur.rowcount > 0


def insert_batches(
    job_id: str,
    batches: List[Dict[str, Any]],
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> None:
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO auto_batches (
                    job_id, batch_id, batch_index, label, start_index, end_index, checked, checked_at_iso
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        job_id,
                        b["batchId"],
                        int(b["batchIndex"]),
                        b["label"],
                        int(b["startIndex"]),
                        int(b["endIndex"]),
                        1 if b.get("checked") else 0,
                        b.get("checkedAtIso"),
                    )
                    for b in batches
                ],
            )
            conn.commit()


def insert_items(
    items: List[Dict[str, Any]], db_path: Path = aa_config.AUTO_DB_PATH
) -> None:
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO auto_items (
                    id, job_id, batch_id, batch_index, seq_index,
                    roboflow_image_id, filename, local_path, image_url,
                    width, height, split, source_batch_id, existing_annotations_count,
                    inference_status, detections_json, latency_sec, error_message,
                    review_status, reject_reason, push_status, push_error, pushed_at_iso
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        it["id"],
                        it["jobId"],
                        it["batchId"],
                        int(it["batchIndex"]),
                        int(it["seqIndex"]),
                        it["roboflowImageId"],
                        it["filename"],
                        it["localPath"],
                        it["imageUrl"],
                        int(it["width"]),
                        int(it["height"]),
                        it.get("split", "train"),
                        it.get("sourceBatchId"),
                        int(it.get("existingAnnotationsCount", 0)),
                        it.get("inferenceStatus", "pending"),
                        json.dumps(it.get("detections", [])),
                        float(it.get("latencySec", 0.0)),
                        it.get("errorMessage"),
                        it.get("reviewStatus", "pending"),
                        it.get("rejectReason"),
                        it.get("pushStatus", "not_pushed"),
                        it.get("pushError"),
                        it.get("pushedAtIso"),
                    )
                    for it in items
                ],
            )
            conn.commit()


def list_items(
    job_id: str,
    *,
    batch_id: Optional[str] = None,
    review_status: Optional[str] = None,
    reject_reason: Optional[str] = None,
    detection_filter: Optional[str] = None,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> List[AutoItemRecord]:
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            clauses = ["job_id = ?"]
            params: List[Any] = [job_id]
            if batch_id and batch_id != "all":
                clauses.append("batch_id = ?")
                params.append(batch_id)
            if review_status and review_status != "all":
                clauses.append("review_status = ?")
                params.append(review_status)
            if reject_reason and reject_reason != "all":
                clauses.append("reject_reason = ?")
                params.append(reject_reason)

            sql = f"SELECT * FROM auto_items WHERE {' AND '.join(clauses)} ORDER BY seq_index ASC"
            rows = conn.execute(sql, tuple(params)).fetchall()
            items = [_row_to_item(r) for r in rows]

    if detection_filter == "with_detections":
        items = [it for it in items if len(it.detections) > 0]
    elif detection_filter == "no_detections":
        items = [it for it in items if len(it.detections) == 0]
    return items


def get_item_with_path(
    job_id: str, item_id: str, db_path: Path = aa_config.AUTO_DB_PATH
) -> Optional[Dict[str, Any]]:
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            row = conn.execute(
                "SELECT * FROM auto_items WHERE job_id = ? AND id = ?",
                (job_id, item_id),
            ).fetchone()
            if not row:
                return None
            return {"item": _row_to_item(row), "localPath": row["local_path"]}


def get_all_items_with_paths(
    job_id: str, db_path: Path = aa_config.AUTO_DB_PATH
) -> List[Dict[str, Any]]:
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM auto_items WHERE job_id = ? ORDER BY seq_index ASC",
                (job_id,),
            ).fetchall()
            return [
                {"item": _row_to_item(r), "localPath": r["local_path"]}
                for r in rows
            ]


def update_item_inference(
    item_id: str,
    *,
    inference_status: str,
    detections: List[AutoDetection],
    latency_sec: float = 0.0,
    error_message: Optional[str] = None,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> None:
    det_json = json.dumps([d.model_dump() for d in detections])
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                """
                UPDATE auto_items
                SET inference_status = ?, detections_json = ?, latency_sec = ?, error_message = ?
                WHERE id = ?
                """,
                (inference_status, det_json, latency_sec, error_message, item_id),
            )
            conn.commit()


def update_item_review(
    job_id: str,
    item_id: str,
    *,
    review_status: ReviewStatus,
    reject_reason: Optional[RejectReason] = None,
    detections: Optional[List[AutoDetection]] = None,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> Optional[Dict[str, Any]]:
    clean_reason = reject_reason if review_status == "rejected" else None
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            if detections is not None:
                det_json = json.dumps([d.model_dump() for d in detections])
                conn.execute(
                    """
                    UPDATE auto_items
                    SET review_status = ?, reject_reason = ?, detections_json = ?,
                        push_status = 'not_pushed', push_error = NULL
                    WHERE job_id = ? AND id = ?
                    """,
                    (review_status, clean_reason, det_json, job_id, item_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE auto_items
                    SET review_status = ?, reject_reason = ?
                    WHERE job_id = ? AND id = ?
                    """,
                    (review_status, clean_reason, job_id, item_id),
                )
            conn.commit()
            row = conn.execute(
                "SELECT * FROM auto_items WHERE job_id = ? AND id = ?",
                (job_id, item_id),
            ).fetchone()
            if not row:
                return None
            return {"item": _row_to_item(row), "localPath": row["local_path"]}


def bulk_approve_batch_pending(
    job_id: str,
    batch_id: str,
    *,
    accept_pending: bool = True,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> List[Dict[str, Any]]:
    """
    Approve a batch without overriding rejected items:
    - If `accept_pending=True`, updates ONLY items with `review_status == 'pending'` -> 'accepted'.
    - Explicitly rejected items in this batch REMAIN 'rejected'.
    - Marks the batch `checked = 1`.
    """
    now_iso = datetime.now(timezone.utc).isoformat()
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            if accept_pending:
                conn.execute(
                    """
                    UPDATE auto_items
                    SET review_status = 'accepted', reject_reason = NULL
                    WHERE job_id = ? AND batch_id = ? AND review_status = 'pending'
                    """,
                    (job_id, batch_id),
                )
            conn.execute(
                """
                UPDATE auto_batches
                SET checked = 1, checked_at_iso = ?
                WHERE job_id = ? AND batch_id = ?
                """,
                (now_iso, job_id, batch_id),
            )
            conn.commit()
            rows = conn.execute(
                "SELECT * FROM auto_items WHERE job_id = ? AND batch_id = ? ORDER BY seq_index ASC",
                (job_id, batch_id),
            ).fetchall()
            return [
                {"item": _row_to_item(r), "localPath": r["local_path"]}
                for r in rows
            ]


def mark_items_push_status(
    item_ids: List[str],
    *,
    push_status: str,
    push_error: Optional[str] = None,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> None:
    if not item_ids:
        return
    now_iso = datetime.now(timezone.utc).isoformat() if push_status == "pushed" else None
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            conn.executemany(
                """
                UPDATE auto_items
                SET push_status = ?, push_error = ?, pushed_at_iso = ?
                WHERE id = ?
                """,
                [(push_status, push_error, now_iso, iid) for iid in item_ids],
            )
            conn.commit()


def canonical_bbox_key(bbox: Sequence[float]) -> str:
    """Return a canonical integer bbox string key ordered as (x1,y1,x2,y2)."""
    if len(bbox) != 4:
        raise ValueError("Bounding box must contain 4 coordinates.")
    x1 = min(float(bbox[0]), float(bbox[2]))
    y1 = min(float(bbox[1]), float(bbox[3]))
    x2 = max(float(bbox[0]), float(bbox[2]))
    y2 = max(float(bbox[1]), float(bbox[3]))
    return f"{int(round(x1))},{int(round(y1))},{int(round(x2))},{int(round(y2))}"


def resolve_image_key(roboflow_image_id: Optional[str], local_path: Any) -> str:
    """Resolve a stable image key preferring Roboflow image ID over resolved disk path."""
    rf_id = (roboflow_image_id or "").strip()
    if rf_id:
        return rf_id
    return str(Path(local_path).resolve())


def _fetch_vit_box_rows(
    owl_model_id: str,
    keys: List[Tuple[str, str]],
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> Dict[Tuple[str, str], Tuple[int, np.ndarray]]:
    """Batch-fetch raw (dim, float32_flat) rows from vit_box_embeddings."""
    if not keys:
        return {}
    wanted = {(str(ik), str(bk)) for ik, bk in keys}
    unique_imgs = list(dict.fromkeys(ik for ik, _ in wanted))
    out: Dict[Tuple[str, str], Tuple[int, np.ndarray]] = {}
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            chunk_size = 200
            for start in range(0, len(unique_imgs), chunk_size):
                chunk = unique_imgs[start : start + chunk_size]
                placeholders = ",".join("?" for _ in chunk)
                rows = conn.execute(
                    f"""
                    SELECT image_key, bbox_key, dim, embedding_blob
                    FROM vit_box_embeddings
                    WHERE owl_model_id = ? AND image_key IN ({placeholders})
                    """,
                    (owl_model_id, *chunk),
                ).fetchall()
                for row in rows:
                    pair = (str(row["image_key"]), str(row["bbox_key"]))
                    if pair not in wanted:
                        continue
                    blob = row["embedding_blob"]
                    if not blob:
                        continue
                    arr = np.frombuffer(blob, dtype=np.float32).copy()
                    dim = int(row["dim"] or len(arr))
                    if dim > 0 and len(arr) >= dim:
                        out[pair] = (dim, arr)
    return out


def get_vit_box_embeddings(
    owl_model_id: str,
    keys: List[Tuple[str, str]],
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> Dict[Tuple[str, str], np.ndarray]:
    """Batch-fetch cached OWLv2 box vectors keyed by (image_key, bbox_key)."""
    raw = _fetch_vit_box_rows(owl_model_id, keys, db_path=db_path)
    return {pair: arr[:dim] for pair, (dim, arr) in raw.items()}


def get_vit_box_embedding_matrix(
    owl_model_id: str,
    keys: List[Tuple[str, str]],
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> Dict[Tuple[str, str], np.ndarray]:
    """Batch-fetch cached multi-patch OWLv2 (K, dim) embedding matrices keyed by (image_key, bbox_key)."""
    raw = _fetch_vit_box_rows(owl_model_id, keys, db_path=db_path)
    out: Dict[Tuple[str, str], np.ndarray] = {}
    for pair, (dim, arr) in raw.items():
        usable = (len(arr) // dim) * dim
        if usable >= dim:
            out[pair] = arr[:usable].reshape(-1, dim).copy()
    return out


def upsert_vit_box_embeddings(
    rows: List[Tuple[str, str, str, int, bytes, float]],
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> None:
    """Persist extracted OWLv2 box vectors into the global cache table."""
    if not rows:
        return
    now_iso = datetime.now(timezone.utc).isoformat()
    payload = [
        (owl_id, img_key, bbox_key, int(dim), blob, float(iou), now_iso)
        for owl_id, img_key, bbox_key, dim, blob, iou in rows
    ]
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO vit_box_embeddings (
                    owl_model_id, image_key, bbox_key, dim, embedding_blob, matched_iou, updated_at_iso
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                payload,
            )
            conn.commit()


def get_job_vit_ref_pool(
    job_id: str, db_path: Path = aa_config.AUTO_DB_PATH
) -> Dict[str, List[str]]:
    """Return persisted per-job tagged/pooled detection IDs grouped by item_id."""
    out: Dict[str, List[str]] = {}
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                """
                SELECT item_id, detection_id
                FROM job_vit_ref_pool
                WHERE job_id = ?
                ORDER BY updated_at_iso ASC, item_id ASC, detection_id ASC
                """,
                (job_id,),
            ).fetchall()
            for r in rows:
                iid = str(r["item_id"])
                did = str(r["detection_id"])
                out.setdefault(iid, []).append(did)
    return out


def replace_job_vit_ref_pool(
    job_id: str,
    entries: List[Dict[str, Any]],
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> None:
    """Atomically replace a job's persisted ViT reference pool selections."""
    now_iso = datetime.now(timezone.utc).isoformat()
    seen: set[Tuple[str, str]] = set()
    rows: List[Tuple[str, str, str, str, str, str]] = []
    for entry in entries:
        iid = str(entry.get("itemId") or "").strip()
        did = str(entry.get("detectionId") or "").strip()
        if not iid or not did or (iid, did) in seen:
            continue
        seen.add((iid, did))
        lbl = str(entry.get("label") or "object").strip() or "object"
        bbox = entry.get("bbox_2d")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            bbox = []
        rows.append((job_id, iid, did, lbl, json.dumps(list(bbox)), now_iso))

    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute("DELETE FROM job_vit_ref_pool WHERE job_id = ?", (job_id,))
            if rows:
                conn.executemany(
                    """
                    INSERT INTO job_vit_ref_pool (
                        job_id, item_id, detection_id, label, bbox_json, updated_at_iso
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
            conn.commit()


def _row_to_neg_pool_entry(row: sqlite3.Row) -> Dict[str, Any]:
    try:
        raw_box = json.loads(row["bbox_json"] or "[]")
        bbox_2d = [int(v) for v in raw_box[:4]] if isinstance(raw_box, list) and len(raw_box) == 4 else []
    except Exception:
        bbox_2d = []
    return {
        "id": str(row["id"]),
        "jobId": str(row["job_id"]),
        "itemId": str(row["item_id"]),
        "label": str(row["label"]),
        "bbox_2d": bbox_2d,
        "seqIndex": int(row["seq_index"] or 0),
        "filename": str(row["filename"] or row["item_id"]),
        "roboflowImageId": str(row["roboflow_image_id"] or ""),
        "createdAtIso": str(row["created_at_iso"] or ""),
    }


def _normalize_neg_bbox_ints(bbox_2d: Sequence[float]) -> List[int]:
    if len(bbox_2d) != 4:
        raise ValueError("Negative bounding box must contain 4 coordinates.")
    x1 = int(min(max(round(min(float(bbox_2d[0]), float(bbox_2d[2]))), 0), 999))
    y1 = int(min(max(round(min(float(bbox_2d[1]), float(bbox_2d[3]))), 0), 999))
    x2 = int(min(max(round(max(float(bbox_2d[0]), float(bbox_2d[2]))), x1 + 1), 1000))
    y2 = int(min(max(round(max(float(bbox_2d[1]), float(bbox_2d[3]))), y1 + 1), 1000))
    return [x1, y1, x2, y2]


def get_job_vit_neg_pool(
    job_id: str, db_path: Path = aa_config.AUTO_DB_PATH
) -> List[Dict[str, Any]]:
    """Return persisted per-job hard negative boxes joined with item metadata."""
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                """
                SELECT n.id, n.job_id, n.item_id, n.label, n.bbox_json, n.created_at_iso,
                       i.seq_index, i.filename, i.roboflow_image_id
                FROM job_vit_neg_pool n
                INNER JOIN auto_items i
                    ON i.id = n.item_id AND i.job_id = n.job_id
                WHERE n.job_id = ?
                ORDER BY n.created_at_iso ASC
                """,
                (job_id,),
            ).fetchall()
            return [_row_to_neg_pool_entry(r) for r in rows]


def add_job_vit_neg_entry(
    job_id: str,
    item_id: str,
    label: str,
    bbox_2d: Sequence[float],
    neg_id: Optional[str] = None,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> Dict[str, Any]:
    """Persist a hard negative box for (job_id, item_id), deduplicating identical (label, bbox)."""
    norm_box = _normalize_neg_bbox_ints(bbox_2d)
    target_bkey = canonical_bbox_key(norm_box)
    clean_label = (label or "").strip() or "object"
    clean_lbl_low = clean_label.lower()
    now_iso = datetime.now(timezone.utc).isoformat()
    resolved_id = (neg_id or "").strip() or f"neg-{uuid.uuid4().hex[:8]}"

    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            existing_rows = conn.execute(
                """
                SELECT n.id, n.job_id, n.item_id, n.label, n.bbox_json, n.created_at_iso,
                       i.seq_index, i.filename, i.roboflow_image_id
                FROM job_vit_neg_pool n
                INNER JOIN auto_items i
                    ON i.id = n.item_id AND i.job_id = n.job_id
                WHERE n.job_id = ? AND n.item_id = ?
                ORDER BY n.created_at_iso ASC
                """,
                (job_id, item_id),
            ).fetchall()
            for r in existing_rows:
                entry = _row_to_neg_pool_entry(r)
                if (
                    entry["label"].strip().lower() == clean_lbl_low
                    and len(entry["bbox_2d"]) == 4
                    and canonical_bbox_key(entry["bbox_2d"]) == target_bkey
                ):
                    return entry

            conn.execute(
                """
                INSERT INTO job_vit_neg_pool (
                    id, job_id, item_id, label, bbox_json, created_at_iso
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (resolved_id, job_id, item_id, clean_label, json.dumps(norm_box), now_iso),
            )
            conn.commit()
            joined = conn.execute(
                """
                SELECT n.id, n.job_id, n.item_id, n.label, n.bbox_json, n.created_at_iso,
                       i.seq_index, i.filename, i.roboflow_image_id
                FROM job_vit_neg_pool n
                INNER JOIN auto_items i
                    ON i.id = n.item_id AND i.job_id = n.job_id
                WHERE n.id = ?
                """,
                (resolved_id,),
            ).fetchone()
            if joined is None:
                raise KeyError(f"Item '{item_id}' not found in job '{job_id}'.")
            return _row_to_neg_pool_entry(joined)


def delete_job_vit_neg_entry(
    job_id: str, neg_id: str, db_path: Path = aa_config.AUTO_DB_PATH
) -> bool:
    """Delete one persisted hard negative box from a job's ViT reference pool."""
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                "DELETE FROM job_vit_neg_pool WHERE job_id = ? AND id = ?",
                (job_id, neg_id),
            )
            conn.commit()
            return cur.rowcount > 0


def clear_job_vit_neg_pool(
    job_id: str, db_path: Path = aa_config.AUTO_DB_PATH
) -> int:
    """Remove all persisted hard negative boxes for a job."""
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            cur = conn.execute(
                "DELETE FROM job_vit_neg_pool WHERE job_id = ?",
                (job_id,),
            )
            conn.commit()
            return int(cur.rowcount or 0)


def list_prev_class_refs(
    project_slug: str,
    owl_model_id: str,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> List[Dict[str, Any]]:
    """List metadata for the 1-slot rolling previous class references for a project and model."""
    clean_proj = (project_slug or "").strip()
    clean_model = (owl_model_id or "").strip()
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                """
                SELECT class_label, class_key, owl_model_id, source_job_id,
                       exemplar_count, frame_count, neg_count, updated_at_iso
                FROM vit_prev_class_refs
                WHERE project_slug = ? AND owl_model_id = ?
                ORDER BY class_key ASC
                """,
                (clean_proj, clean_model),
            ).fetchall()
            return [
                {
                    "classLabel": str(r["class_label"]),
                    "classKey": str(r["class_key"]),
                    "owlModelId": str(r["owl_model_id"]),
                    "sourceJobId": str(r["source_job_id"]),
                    "exemplarCount": int(r["exemplar_count"]),
                    "frameCount": int(r["frame_count"]),
                    "negCount": int(r["neg_count"] or 0),
                    "updatedAtIso": str(r["updated_at_iso"]),
                }
                for r in rows
            ]


def _decode_prev_class_row(
    r: sqlite3.Row,
) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Decode one vit_prev_class_refs / job_vit_prev_checkpoint row into vectors + metadata."""
    ck = str(r["class_key"]).strip().lower()
    dim = int(r["dim"] or 0)
    blob = r["embeddings_blob"]
    if not blob or dim <= 0:
        return None
    flat = np.frombuffer(blob, dtype=np.float32)
    if len(flat) < dim or (len(flat) % dim) != 0:
        return None
    mat = flat.reshape(-1, dim).copy()
    try:
        meta_raw = json.loads(r["meta_json"] or "[]")
        if not isinstance(meta_raw, list):
            meta_raw = []
    except Exception:
        meta_raw = []
    vectors = [mat[i].copy() for i in range(mat.shape[0])]
    meta = [
        meta_raw[i] if i < len(meta_raw) and isinstance(meta_raw[i], dict) else {}
        for i in range(len(vectors))
    ]

    neg_vectors: List[np.ndarray] = []
    neg_meta: List[Dict[str, Any]] = []
    neg_blob = r["neg_embeddings_blob"]
    if neg_blob:
        neg_flat = np.frombuffer(neg_blob, dtype=np.float32)
        if len(neg_flat) >= dim and (len(neg_flat) % dim) == 0:
            neg_mat = neg_flat.reshape(-1, dim).copy()
            try:
                neg_meta_raw = json.loads(r["neg_meta_json"] or "[]")
                if not isinstance(neg_meta_raw, list):
                    neg_meta_raw = []
            except Exception:
                neg_meta_raw = []
            neg_vectors = [neg_mat[i].copy() for i in range(neg_mat.shape[0])]
            neg_meta = [
                neg_meta_raw[i]
                if i < len(neg_meta_raw) and isinstance(neg_meta_raw[i], dict)
                else {}
                for i in range(len(neg_vectors))
            ]

    return ck, {
        "label": str(r["class_label"]),
        "sourceJobId": str(r["source_job_id"]),
        "vectors": vectors,
        "meta": meta,
        "negVectors": neg_vectors,
        "negMeta": neg_meta,
    }


def load_prev_class_refs_with_vectors(
    project_slug: str,
    owl_model_id: str,
    class_keys: Optional[List[str]] = None,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Load saved 1-slot class reference positive and negative vectors and metadata into memory."""
    clean_proj = (project_slug or "").strip()
    clean_model = (owl_model_id or "").strip()
    allowed: Optional[set[str]] = None
    if class_keys is not None:
        allowed = {str(c).strip().lower() for c in class_keys if str(c).strip()}
        if not allowed:
            return {}

    out: Dict[str, Dict[str, Any]] = {}
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                """
                SELECT class_key, class_label, source_job_id, dim,
                       embeddings_blob, meta_json,
                       neg_embeddings_blob, neg_meta_json
                FROM vit_prev_class_refs
                WHERE project_slug = ? AND owl_model_id = ?
                ORDER BY class_key ASC
                """,
                (clean_proj, clean_model),
            ).fetchall()
            for r in rows:
                ck = str(r["class_key"]).strip().lower()
                if allowed is not None and ck not in allowed:
                    continue
                decoded = _decode_prev_class_row(r)
                if decoded:
                    out[decoded[0]] = decoded[1]
    return out


def get_job_vit_prev_checkpoint_summary(
    job_id: str,
    owl_model_id: str,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> Dict[str, Any]:
    """Return persistent per-job checkpoint status and frozen baseline summary."""
    clean_model = (owl_model_id or "").strip()
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                """
                SELECT class_label, source_job_id, use_previous, exemplar_count, neg_count
                FROM job_vit_prev_checkpoint
                WHERE job_id = ? AND owl_model_id = ?
                ORDER BY class_key ASC
                """,
                (job_id, clean_model),
            ).fetchall()
    active_rows = [r for r in rows if int(r["use_previous"] or 0) == 1]
    return {
        "usePrevious": bool(active_rows),
        "hasStoredBaseline": len(rows) > 0,
        "sourceJobId": (
            str(active_rows[0]["source_job_id"])
            if active_rows
            else (str(rows[0]["source_job_id"]) if rows else "")
        ),
        "exemplarCount": sum(int(r["exemplar_count"] or 0) for r in active_rows),
        "negCount": sum(int(r["neg_count"] or 0) for r in active_rows),
        "classes": [str(r["class_label"]) for r in active_rows],
    }


def load_job_vit_prev_checkpoint_vectors(
    job_id: str,
    owl_model_id: str,
    class_keys: Optional[List[str]] = None,
    active_only: bool = True,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> Tuple[bool, Dict[str, Dict[str, Any]]]:
    """Load frozen previous-ref baseline vectors from job_vit_prev_checkpoint."""
    clean_model = (owl_model_id or "").strip()
    allowed: Optional[set[str]] = None
    if class_keys is not None:
        allowed = {str(c).strip().lower() for c in class_keys if str(c).strip()}

    out: Dict[str, Dict[str, Any]] = {}
    has_active = False
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            rows = conn.execute(
                """
                SELECT class_key, class_label, source_job_id, use_previous, dim,
                       embeddings_blob, meta_json,
                       neg_embeddings_blob, neg_meta_json
                FROM job_vit_prev_checkpoint
                WHERE job_id = ? AND owl_model_id = ?
                ORDER BY class_key ASC
                """,
                (job_id, clean_model),
            ).fetchall()
            for r in rows:
                is_active = int(r["use_previous"] or 0) == 1
                if is_active:
                    has_active = True
                if active_only and not is_active:
                    continue
                if allowed is not None:
                    if not allowed:
                        continue
                    ck = str(r["class_key"]).strip().lower()
                    if ck not in allowed:
                        continue
                decoded = _decode_prev_class_row(r)
                if decoded:
                    out[decoded[0]] = decoded[1]
    return has_active, out


def activate_job_vit_prev_checkpoint(
    job_id: str,
    project_slug: str,
    owl_model_id: str,
    class_keys: Optional[List[str]] = None,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> Dict[str, Dict[str, Any]]:
    """Activate and freeze vit_prev_class_refs into job_vit_prev_checkpoint without overwriting existing baseline rows."""
    clean_proj = (project_slug or "").strip()
    clean_model = (owl_model_id or "").strip()
    allowed: Optional[set[str]] = None
    if class_keys is not None:
        allowed = {str(c).strip().lower() for c in class_keys if str(c).strip()}
        if not allowed:
            return {}
    now_iso = datetime.now(timezone.utc).isoformat()

    out: Dict[str, Dict[str, Any]] = {}
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            existing_rows = conn.execute(
                """
                SELECT class_key
                FROM job_vit_prev_checkpoint
                WHERE job_id = ? AND owl_model_id = ?
                """,
                (job_id, clean_model),
            ).fetchall()
            existing_ck = {str(r["class_key"]).strip().lower() for r in existing_rows}
            had_any_existing_ckpt = len(existing_ck) > 0

            if had_any_existing_ckpt:
                conn.execute(
                    """
                    UPDATE job_vit_prev_checkpoint
                    SET use_previous = 1, updated_at_iso = ?
                    WHERE job_id = ? AND owl_model_id = ?
                    """,
                    (now_iso, job_id, clean_model),
                )

            if clean_proj:
                prev_rows = conn.execute(
                    """
                    SELECT class_key, class_label, source_job_id,
                           exemplar_count, frame_count, dim, embeddings_blob, meta_json,
                           neg_count, neg_embeddings_blob, neg_meta_json
                    FROM vit_prev_class_refs
                    WHERE project_slug = ? AND owl_model_id = ?
                    ORDER BY class_key ASC
                    """,
                    (clean_proj, clean_model),
                ).fetchall()
                for pr in prev_rows:
                    ck = str(pr["class_key"]).strip().lower()
                    if ck in existing_ck:
                        continue
                    if had_any_existing_ckpt and str(pr["source_job_id"]) == job_id:
                        continue
                    conn.execute(
                        """
                        INSERT INTO job_vit_prev_checkpoint (
                            job_id, owl_model_id, class_key, class_label, source_job_id,
                            use_previous, exemplar_count, frame_count, dim,
                            embeddings_blob, meta_json, neg_count, neg_embeddings_blob,
                            neg_meta_json, updated_at_iso
                        ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            job_id,
                            clean_model,
                            ck,
                            str(pr["class_label"]),
                            str(pr["source_job_id"]),
                            int(pr["exemplar_count"]),
                            int(pr["frame_count"]),
                            int(pr["dim"]),
                            pr["embeddings_blob"],
                            str(pr["meta_json"] or "[]"),
                            int(pr["neg_count"] or 0),
                            pr["neg_embeddings_blob"],
                            str(pr["neg_meta_json"] or "[]"),
                            now_iso,
                        ),
                    )
                    existing_ck.add(ck)

            conn.commit()
            rows = conn.execute(
                """
                SELECT class_key, class_label, source_job_id, dim,
                       embeddings_blob, meta_json,
                       neg_embeddings_blob, neg_meta_json
                FROM job_vit_prev_checkpoint
                WHERE job_id = ? AND owl_model_id = ? AND use_previous = 1
                ORDER BY class_key ASC
                """,
                (job_id, clean_model),
            ).fetchall()
            for r in rows:
                ck = str(r["class_key"]).strip().lower()
                if allowed is not None and ck not in allowed:
                    continue
                decoded = _decode_prev_class_row(r)
                if decoded:
                    out[decoded[0]] = decoded[1]
    return out


def set_job_vit_prev_checkpoint_enabled(
    job_id: str,
    owl_model_id: str,
    enabled: bool,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> None:
    """Enable or disable the persisted per-job previous-ref checkpoint."""
    clean_model = (owl_model_id or "").strip()
    now_iso = datetime.now(timezone.utc).isoformat()
    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                """
                UPDATE job_vit_prev_checkpoint
                SET use_previous = ?, updated_at_iso = ?
                WHERE job_id = ? AND owl_model_id = ?
                """,
                (1 if enabled else 0, now_iso, job_id, clean_model),
            )
            conn.commit()


def save_prev_class_ref(
    project_slug: str,
    owl_model_id: str,
    class_label: str,
    source_job_id: str,
    vectors: List[np.ndarray],
    meta_entries: List[Dict[str, Any]],
    neg_vectors: Optional[List[np.ndarray]] = None,
    neg_meta_entries: Optional[List[Dict[str, Any]]] = None,
    db_path: Path = aa_config.AUTO_DB_PATH,
) -> None:
    """Overwrite the single rolling previous reference snapshot for (project, model, class)."""
    clean_proj = (project_slug or "").strip()
    clean_model = (owl_model_id or "").strip()
    clean_label = (class_label or "").strip() or "object"
    cls_key = clean_label.lower()
    if not clean_proj or not clean_model or not vectors:
        return

    dedup_vecs: List[np.ndarray] = []
    dedup_meta: List[Dict[str, Any]] = []
    seen_pairs: set[Tuple[str, str]] = set()
    frame_keys: set[str] = set()

    for idx, vec in enumerate(vectors):
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            continue
        meta = (
            dict(meta_entries[idx])
            if idx < len(meta_entries) and isinstance(meta_entries[idx], dict)
            else {}
        )
        img_key = str(meta.get("imageKey") or "").strip()
        bbox_key = str(meta.get("bboxKey") or "").strip()
        if img_key and bbox_key:
            pair = (img_key, bbox_key)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
        frame_id = img_key or str(meta.get("itemId") or "").strip() or str(meta.get("filename") or "").strip()
        if frame_id:
            frame_keys.add(frame_id)
        dedup_vecs.append(arr)
        dedup_meta.append(meta)

    if not dedup_vecs:
        return

    mat = np.ascontiguousarray(np.stack(dedup_vecs, axis=0).astype(np.float32, copy=False))
    dim = int(mat.shape[1])
    exemplar_count = int(mat.shape[0])
    frame_count = max(1, len(frame_keys)) if frame_keys else exemplar_count

    dedup_neg_vecs: List[np.ndarray] = []
    dedup_neg_meta: List[Dict[str, Any]] = []
    seen_neg_triples: set[Tuple[str, str, int]] = set()
    neg_box_keys: set[Tuple[str, str]] = set()
    raw_neg_vecs = neg_vectors or []
    raw_neg_meta = neg_meta_entries or []

    for idx, vec in enumerate(raw_neg_vecs):
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.size != dim:
            continue
        meta = (
            dict(raw_neg_meta[idx])
            if idx < len(raw_neg_meta) and isinstance(raw_neg_meta[idx], dict)
            else {}
        )
        img_key = str(meta.get("imageKey") or "").strip()
        bbox_key = str(meta.get("bboxKey") or "").strip()
        sub_idx = int(meta.get("subIdx") if meta.get("subIdx") is not None else 0)
        if img_key and bbox_key:
            triple = (img_key, bbox_key, sub_idx)
            if triple in seen_neg_triples:
                continue
            seen_neg_triples.add(triple)
            neg_box_keys.add((img_key, bbox_key))
        dedup_neg_vecs.append(arr)
        dedup_neg_meta.append(meta)

    if dedup_neg_vecs:
        neg_mat = np.ascontiguousarray(
            np.stack(dedup_neg_vecs, axis=0).astype(np.float32, copy=False)
        )
        neg_blob: Optional[bytes] = neg_mat.tobytes()
        neg_count = len(neg_box_keys) if neg_box_keys else len(dedup_neg_vecs)
    else:
        neg_blob = None
        neg_count = 0

    now_iso = datetime.now(timezone.utc).isoformat()

    with _AUTO_DB_LOCK:
        with _connect(db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO vit_prev_class_refs (
                    project_slug, owl_model_id, class_key, class_label, source_job_id,
                    exemplar_count, frame_count, dim, embeddings_blob, meta_json,
                    neg_count, neg_embeddings_blob, neg_meta_json, updated_at_iso
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    clean_proj,
                    clean_model,
                    cls_key,
                    clean_label,
                    str(source_job_id),
                    exemplar_count,
                    frame_count,
                    dim,
                    mat.tobytes(),
                    json.dumps(dedup_meta),
                    neg_count,
                    neg_blob,
                    json.dumps(dedup_neg_meta),
                    now_iso,
                ),
            )
            conn.commit()
