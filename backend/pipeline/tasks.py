"""Background pipeline tasks.

CPU steps (inventory, frame extraction, dataset build, calibration) run in a
thread. GPU steps (train, evaluate, export, mine) run in a detached worker
process (`python -m pipeline.worker`) with a pid, a log, progress.json and
result.json, so a backend restart does not kill a training run; the monitor
re-attaches on startup.

Only one GPU step runs at a time, and the auto-annotate queue waits while one
is running (see auto_annotate.manager).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import psutil

from pipeline import config as pcfg
from pipeline import paths

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}

_gpu_lock = threading.Lock()
_gpu_owner: Optional[str] = None


def gpu_busy() -> bool:
    """True while a pipeline GPU step (training, eval, export, mining) runs."""
    return _gpu_owner is not None


class Cancelled(Exception):
    pass


class TaskContext:
    def __init__(self, manager: "PipelineTaskManager", rec: Dict[str, Any]):
        self._m = manager
        self.rec = rec
        self.cancel_event = threading.Event()

    def progress(self, pct: float, stage: str = "") -> None:
        if self.cancel_event.is_set():
            raise Cancelled()
        self.rec["progress"] = max(0, min(100, round(float(pct), 1)))
        if stage:
            self.rec["stage"] = stage
        self._m._save(self.rec, throttle=True)

    def log(self, line: str) -> None:
        log_path = Path(self.rec["logPath"])
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line.rstrip() + "\n")

    def check(self) -> None:
        if self.cancel_event.is_set():
            raise Cancelled()


class PipelineTaskManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._contexts: Dict[str, TaskContext] = {}
        self._last_save: Dict[str, float] = {}
        self._reattach()

    # ---- records ----------------------------------------------------------

    def _path(self, project_id: str, task_id: str) -> Path:
        return paths.root(project_id) / "tasks" / f"{task_id}.json"

    def _save(self, rec: Dict[str, Any], throttle: bool = False) -> None:
        now = time.monotonic()
        if throttle and now - self._last_save.get(rec["id"], 0) < 0.5:
            return
        self._last_save[rec["id"]] = now
        rec["updatedAtIso"] = paths.now_iso()
        paths.write_json(self._path(rec["projectId"], rec["id"]), rec)

    def get(self, project_id: str, task_id: str) -> Optional[Dict[str, Any]]:
        paths.root(project_id)
        ctx = self._contexts.get(task_id)
        if ctx:
            return ctx.rec
        rec = paths.read_json(self._path(project_id, task_id), None)
        return rec

    def list(self, project_id: str, limit: int = 50) -> List[Dict[str, Any]]:
        folder = paths.root(project_id) / "tasks"
        recs = []
        for p in folder.glob("pt-*.json"):
            rec = self._contexts.get(p.stem)
            recs.append(rec.rec if rec else paths.read_json(p, None))
        recs = [r for r in recs if r]
        recs.sort(key=lambda r: r.get("createdAtIso", ""), reverse=True)
        return recs[:limit]

    def active(self, project_id: str) -> List[Dict[str, Any]]:
        return [r for r in self.list(project_id) if r.get("status") not in TERMINAL]

    def log_tail(self, project_id: str, task_id: str, lines: int = 40) -> str:
        rec = self.get(project_id, task_id)
        if not rec:
            return ""
        try:
            text = Path(rec["logPath"]).read_text(encoding="utf-8", errors="replace")
        except FileNotFoundError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def _new(self, project_id: str, kind: str, params: Dict[str, Any], gpu: bool) -> Dict[str, Any]:
        task_id = f"pt-{time.strftime('%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        folder = paths.root(project_id) / "tasks"
        rec = {
            "id": task_id,
            "projectId": project_id,
            "kind": kind,
            "gpu": gpu,
            "status": "queued",
            "progress": 0,
            "stage": "Queued",
            "params": params,
            "result": None,
            "error": None,
            "pid": None,
            "workDir": None,
            "logPath": str(folder / f"{task_id}.log"),
            "createdAtIso": paths.now_iso(),
            "startedAtIso": None,
            "finishedAtIso": None,
        }
        self._save(rec)
        return rec

    def _finish(self, rec: Dict[str, Any], status: str, result: Any = None, error: str = "") -> None:
        rec["status"] = status
        rec["finishedAtIso"] = paths.now_iso()
        if result is not None:
            rec["result"] = result
        if error:
            rec["error"] = error
        if status == "completed":
            rec["progress"] = 100
            rec["stage"] = "Done"
        self._save(rec)
        self._contexts.pop(rec["id"], None)

    # ---- GPU lease --------------------------------------------------------

    def _gpu_conflict(self) -> Optional[str]:
        try:
            from auto_annotate import db as aa_db

            busy = [j.id for j in aa_db.list_jobs() if j.status in ("running", "queued", "fetching")]
        except Exception:
            busy = []
        if busy:
            return f"Auto-annotate jobs are running or queued ({', '.join(busy[:3])}). Wait for them or pause them first."
        if _gpu_owner:
            return f"Another GPU step is running ({_gpu_owner})."
        return None

    def _take_gpu(self, task_id: str) -> None:
        global _gpu_owner
        _gpu_lock.acquire()
        _gpu_owner = task_id
        try:  # free VRAM held by the annotation engines
            from auto_annotate.pytorch_engine import pytorch_engine
            from engines.florence_engine import florence_engine

            pytorch_engine.unload_pytorch()
            florence_engine.unload()
        except Exception:
            pass

    def _release_gpu(self, task_id: str) -> None:
        global _gpu_owner
        if _gpu_owner == task_id:
            _gpu_owner = None
            try:
                _gpu_lock.release()
            except RuntimeError:
                pass

    # ---- thread tasks -----------------------------------------------------

    def run_thread(
        self,
        project_id: str,
        kind: str,
        params: Dict[str, Any],
        fn: Callable[[TaskContext], Any],
    ) -> Dict[str, Any]:
        rec = self._new(project_id, kind, params, gpu=False)
        ctx = TaskContext(self, rec)
        self._contexts[rec["id"]] = ctx

        def _runner() -> None:
            rec["status"] = "running"
            rec["startedAtIso"] = paths.now_iso()
            self._save(rec)
            try:
                result = fn(ctx)
                self._finish(rec, "completed", result=result)
            except Cancelled:
                self._finish(rec, "cancelled")
            except Exception as exc:
                ctx.log(traceback.format_exc())
                self._finish(rec, "failed", error=str(exc))

        threading.Thread(target=_runner, daemon=True, name=f"pipeline-{rec['id']}").start()
        return rec

    # ---- worker-process tasks ----------------------------------------------

    def run_worker(
        self,
        project_id: str,
        kind: str,
        params: Dict[str, Any],
        work_dir: Path,
        worker_args: Dict[str, Any],
    ) -> Dict[str, Any]:
        conflict = self._gpu_conflict()
        if conflict:
            raise RuntimeError(conflict)
        rec = self._new(project_id, kind, params, gpu=True)
        rec["workDir"] = str(work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        for stale in ("progress.json", "result.json"):
            (work_dir / stale).unlink(missing_ok=True)
        paths.write_json(work_dir / "worker_args.json", {"command": kind, **worker_args})
        ctx = TaskContext(self, rec)
        self._contexts[rec["id"]] = ctx
        self._take_gpu(rec["id"])
        try:
            log_fh = open(rec["logPath"], "a", encoding="utf-8")
            proc = subprocess.Popen(
                [pcfg.PYTHON, "-m", "pipeline.worker", str(work_dir / "worker_args.json")],
                cwd=str(pcfg.BACKEND_DIR),
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "PYTHONUNBUFFERED": "1"},
            )
        except Exception:
            self._release_gpu(rec["id"])
            raise
        rec["pid"] = proc.pid
        rec["status"] = "running"
        rec["startedAtIso"] = paths.now_iso()
        rec["stage"] = "Starting"
        self._save(rec)
        threading.Thread(
            target=self._monitor, args=(rec, ctx, proc), daemon=True,
            name=f"pipeline-{rec['id']}",
        ).start()
        return rec

    def _monitor(self, rec: Dict[str, Any], ctx: TaskContext, proc: Optional[subprocess.Popen]) -> None:
        work_dir = Path(rec["workDir"])
        pid = rec["pid"]
        try:
            while True:
                alive = proc.poll() is None if proc else _pid_alive(pid)
                prog = paths.read_json(work_dir / "progress.json", None)
                if prog:
                    rec["progress"] = prog.get("pct", rec["progress"])
                    rec["stage"] = prog.get("stage", rec["stage"])
                    if prog.get("metrics"):
                        rec["live"] = prog["metrics"]
                    self._save(rec, throttle=True)
                if ctx.cancel_event.is_set() and alive:
                    _kill_tree(pid)
                if not alive:
                    break
                time.sleep(2)
            result = paths.read_json(work_dir / "result.json", None)
            if ctx.cancel_event.is_set():
                self._finish(rec, "cancelled")
            elif result and result.get("ok"):
                self._finish(rec, "completed", result=result)
            else:
                err = (result or {}).get("error") or "Worker exited without a result; see the log."
                self._finish(rec, "failed", result=result, error=err)
        finally:
            self._release_gpu(rec["id"])

    # ---- control ------------------------------------------------------------

    def cancel(self, project_id: str, task_id: str) -> Optional[Dict[str, Any]]:
        ctx = self._contexts.get(task_id)
        if ctx:
            ctx.cancel_event.set()
            if ctx.rec.get("pid"):
                _kill_tree(ctx.rec["pid"])
            return ctx.rec
        return self.get(project_id, task_id)

    def _reattach(self) -> None:
        """After a restart: re-attach to live workers, mark the rest interrupted."""
        if not pcfg.PIPELINE_DATA_DIR.exists():
            return
        for path in pcfg.PIPELINE_DATA_DIR.glob("*/tasks/pt-*.json"):
            rec = paths.read_json(path, None)
            if not rec or rec.get("status") in TERMINAL:
                continue
            if rec.get("gpu") and rec.get("pid") and _pid_alive(rec["pid"]):
                ctx = TaskContext(self, rec)
                self._contexts[rec["id"]] = ctx
                global _gpu_owner
                _gpu_lock.acquire()
                _gpu_owner = rec["id"]
                threading.Thread(target=self._monitor, args=(rec, ctx, None), daemon=True).start()
            else:
                rec["status"] = "interrupted"
                rec["error"] = "The backend restarted while this step was running."
                rec["finishedAtIso"] = paths.now_iso()
                paths.write_json(path, rec)


def _pid_alive(pid: Optional[int]) -> bool:
    if not pid:
        return False
    try:
        p = psutil.Process(pid)
        return p.is_running() and p.status() != psutil.STATUS_ZOMBIE
    except psutil.Error:
        return False


def _kill_tree(pid: Optional[int]) -> None:
    """Kill the worker and its children (compilers/dataloaders outlive parents)."""
    if not pid:
        return
    try:
        parent = psutil.Process(pid)
        procs = parent.children(recursive=True) + [parent]
    except psutil.Error:
        return
    for p in procs:
        try:
            p.send_signal(signal.SIGTERM)
        except psutil.Error:
            pass
    _, alive = psutil.wait_procs(procs, timeout=10)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass


pipeline_tasks = PipelineTaskManager()
