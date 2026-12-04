"""Per-project folder layout (KNOWLEDGE.md §10) plus ledger / cleanup log.

<PIPELINE_DATA_DIR>/<agent project id>/
    CLEANUP_LOG.md          every data operation, what moved where and why
    pipeline.json           label rule, class order, holdout clips, linked jobs
    inventory/              videos.json, clip_review.json, contact sheet, thumbs
    data/frames/<clip>/     extracted frames; data/frames/index.jsonl
    sets/set_vN/            built datasets (links + index.csv + data.yaml)
    runs/run_vN/            training, evaluation
    exports/model_vN/       ONNX, class order, calibration, Hailo scripts
    mining/                 mined hard-frame lists
    ledger/                 used frames per batch / set
    removed/<reason>/       nothing is deleted
    tasks/                  pipeline task records + logs
"""
from __future__ import annotations

import json
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from agent import store as agent_store
from pipeline import config as pcfg

_LOCK = threading.Lock()
SUBDIRS = (
    "inventory", "inventory/thumbs", "data/frames", "sets", "runs", "exports",
    "mining", "ledger", "removed", "tasks",
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def root(project_id: str) -> Path:
    agent_store.validate_id(project_id)
    path = pcfg.PIPELINE_DATA_DIR / project_id
    for sub in SUBDIRS:
        (path / sub).mkdir(parents=True, exist_ok=True)
    return path


def safe_child(base: Path, rel: str) -> Path:
    """Resolve rel under base, refusing anything that escapes it."""
    target = (base / rel).resolve()
    if base.resolve() not in target.parents and target != base.resolve():
        raise ValueError("Path escapes the project folder.")
    return target


def read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def cleanup_log(project_id: str, line: str) -> None:
    path = root(project_id) / "CLEANUP_LOG.md"
    with _LOCK, path.open("a", encoding="utf-8") as fh:
        if fh.tell() == 0:
            fh.write("# Cleanup / data operations log\n\n")
        fh.write(f"- {now_iso()} {line}\n")


# ---- project pipeline settings ---------------------------------------------

DEFAULT_META: Dict[str, Any] = {
    "labelRule": "",
    "classOrder": [],
    "holdoutClips": [],
    "linkedJobs": [],
    "deployConf": pcfg.DEPLOY_CONF,
    "deployIou": pcfg.DEPLOY_IOU,
    "imgsz": pcfg.DEFAULT_IMGSZ,
}


def meta(project_id: str) -> Dict[str, Any]:
    data = read_json(root(project_id) / "pipeline.json", {})
    out = dict(DEFAULT_META)
    out.update(data)
    if not out["classOrder"]:
        project = agent_store.get_project(project_id)
        if project:
            out["classOrder"] = list(project.classes)
    return out


def update_meta(project_id: str, **changes: Any) -> Dict[str, Any]:
    with _LOCK:
        cur = read_json(root(project_id) / "pipeline.json", {})
        cur.update({k: v for k, v in changes.items() if v is not None})
        write_json(root(project_id) / "pipeline.json", cur)
    return meta(project_id)


def link_jobs(project_id: str, job_ids: Iterable[str]) -> None:
    with _LOCK:
        cur = read_json(root(project_id) / "pipeline.json", {})
        linked: List[str] = list(cur.get("linkedJobs") or [])
        for jid in job_ids:
            if jid and jid not in linked:
                linked.append(jid)
        cur["linkedJobs"] = linked
        write_json(root(project_id) / "pipeline.json", cur)


def project_job_ids(project_id: str) -> List[str]:
    """Jobs that belong to this project: linked here or started by the agent."""
    ids: List[str] = list(meta(project_id).get("linkedJobs") or [])
    for run in agent_store.read_memory(project_id)["runs"]:
        jid = run.get("jobId")
        if jid and run.get("type") in ("annotation_run_started", "prelabel_job") and jid not in ids:
            ids.append(jid)
    return ids


# ---- ledger ----------------------------------------------------------------

def ledger_used(project_id: str) -> set:
    path = root(project_id) / "ledger" / "used_frames.txt"
    if not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()}


def ledger_add(project_id: str, frame_paths: Iterable[str], note: str) -> None:
    path = root(project_id) / "ledger" / "used_frames.txt"
    with _LOCK, path.open("a", encoding="utf-8") as fh:
        for fp in frame_paths:
            fh.write(f"{fp}\n")
    cleanup_log(project_id, f"ledger: {note}")


# ---- versions --------------------------------------------------------------

_VER_RE = re.compile(r"_v(\d+)$")


def next_version(folder: Path, prefix: str) -> int:
    best = 0
    for p in folder.glob(f"{prefix}_v*"):
        m = _VER_RE.search(p.name)
        if m:
            best = max(best, int(m.group(1)))
    return best + 1


def latest(folder: Path, prefix: str) -> Optional[Path]:
    found = []
    for p in folder.glob(f"{prefix}_v*"):
        m = _VER_RE.search(p.name)
        if m and p.is_dir():
            found.append((int(m.group(1)), p))
    return max(found)[1] if found else None


def slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", text).strip("-")[:80] or "x"
