"""REST API for the data → model → edge pipeline (one per agent project)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from agent import store as agent_store
from pipeline import datasets, intake, paths, status, training
from pipeline.tasks import pipeline_tasks

router = APIRouter(prefix="/api/v1/pipeline", tags=["pipeline"])


def _project(project_id: str) -> str:
    if not agent_store.get_project(project_id):
        raise HTTPException(status_code=404, detail="Agent project not found.")
    return project_id


def _guard(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class SettingsBody(BaseModel):
    labelRule: Optional[str] = None
    classOrder: Optional[List[str]] = None
    deployConf: Optional[float] = Field(default=None, ge=0.01, le=0.99)
    deployIou: Optional[float] = Field(default=None, ge=0.1, le=0.95)
    imgsz: Optional[int] = Field(default=None, ge=160, le=1920)


class InventoryBody(BaseModel):
    videoDir: str
    recursive: bool = True


class ClipReviewBody(BaseModel):
    clipIds: List[str]
    decision: str
    reason: str = ""


class HoldoutBody(BaseModel):
    clipIds: List[str]
    holdout: bool = True


class ExtractBody(BaseModel):
    clipIds: Optional[List[str]] = None
    fps: float = Field(default=2.0, gt=0, le=30)
    minDhashBits: int = Field(default=10, ge=0, le=32)
    darkThreshold: float = 20.0
    maxFramesPerClip: int = Field(default=400, ge=1, le=20000)


class PrelabelBody(BaseModel):
    modelId: str
    prompt: str = ""
    classes: List[str] = Field(default_factory=list)
    frames: Optional[List[str]] = None
    fromMining: bool = False
    maxFrames: int = Field(default=200, ge=1, le=5000)
    outputMode: str = "bbox"
    samRefinerId: str = "none"
    confidence: float = 0.25
    batchSize: int = 50
    note: str = ""


class SetBody(BaseModel):
    jobIds: Optional[List[str]] = None
    trainFraction: float = 0.8
    valFraction: float = 0.1
    testFraction: float = 0.1
    timeWindowMin: int = 10
    includePending: bool = False


class TrainBody(BaseModel):
    set: Optional[str] = None
    base: str = "previous_best"
    epochs: int = Field(default=100, ge=1, le=1000)
    imgsz: Optional[int] = None
    batch: int = Field(default=16, ge=1, le=256)
    fineTune: Optional[bool] = None
    hyper: Dict[str, Any] = Field(default_factory=dict)
    resumeRun: Optional[str] = None


class EvalBody(BaseModel):
    run: Optional[str] = None
    set: Optional[str] = None
    split: str = "test"
    baseline: str = "current_best"


class BestBody(BaseModel):
    run: str
    reason: str = ""


class RunBody(BaseModel):
    run: Optional[str] = None


class CalibBody(BaseModel):
    run: Optional[str] = None
    count: int = Field(default=1024, ge=16, le=4096)
    padValue: int = Field(default=0, ge=0, le=255)


class MineBody(BaseModel):
    run: Optional[str] = None
    maxFrames: int = Field(default=200, ge=1, le=5000)
    onlyUnused: bool = True


@router.get("/projects/{project_id}/status")
def get_status(project_id: str) -> Dict[str, Any]:
    return status.summary(_project(project_id))


@router.patch("/projects/{project_id}/settings")
def update_settings(project_id: str, body: SettingsBody) -> Dict[str, Any]:
    _project(project_id)
    changes = body.model_dump(exclude_none=True)
    meta = paths.update_meta(project_id, **changes)
    if "labelRule" in changes:
        paths.cleanup_log(project_id, "label rule updated")
        agent_store.append_run(project_id, {"type": "label_rule", "summary": changes["labelRule"][:500]})
    return meta


@router.post("/projects/{project_id}/inventory")
def run_inventory(project_id: str, body: InventoryBody) -> Dict[str, Any]:
    _project(project_id)
    _guard(intake.resolve_video_dir, body.videoDir)
    return pipeline_tasks.run_thread(
        project_id, "inventory", body.model_dump(),
        lambda ctx: intake.inventory(ctx, project_id, body.videoDir, body.recursive),
    )


@router.get("/projects/{project_id}/clips")
def get_clips(project_id: str) -> List[Dict[str, Any]]:
    return intake.list_clips(_project(project_id))


@router.post("/projects/{project_id}/clips/review")
def post_clip_review(project_id: str, body: ClipReviewBody) -> Dict[str, Any]:
    return _guard(intake.review_clips, _project(project_id), body.clipIds, body.decision, body.reason)


@router.post("/projects/{project_id}/clips/holdout")
def post_holdout(project_id: str, body: HoldoutBody) -> Dict[str, Any]:
    return _guard(intake.set_holdout, _project(project_id), body.clipIds, body.holdout)


@router.post("/projects/{project_id}/frames/extract")
def post_extract(project_id: str, body: ExtractBody) -> Dict[str, Any]:
    _project(project_id)
    return pipeline_tasks.run_thread(
        project_id, "extract", body.model_dump(),
        lambda ctx: intake.extract_frames(
            ctx, project_id, body.clipIds, body.fps, body.minDhashBits,
            body.darkThreshold, body.maxFramesPerClip,
        ),
    )


@router.post("/projects/{project_id}/prelabel")
def post_prelabel(project_id: str, body: PrelabelBody) -> Dict[str, Any]:
    _project(project_id)
    frames = body.frames
    if body.fromMining:
        frames = [m["frame"] for m in training.mined_frames(project_id)]
        if not frames:
            raise HTTPException(status_code=400, detail="No mined frames yet.")
    return _guard(
        datasets.create_prelabel_job, project_id, model_id=body.modelId, prompt=body.prompt,
        classes=body.classes, frames=frames, max_frames=body.maxFrames, output_mode=body.outputMode,
        sam_refiner_id=body.samRefinerId, confidence=body.confidence, batch_size=body.batchSize,
        note=body.note,
    )


@router.post("/projects/{project_id}/sets")
def post_set(project_id: str, body: SetBody) -> Dict[str, Any]:
    _project(project_id)
    fr = (body.trainFraction, body.valFraction, body.testFraction)
    if abs(sum(fr) - 1.0) > 0.01:
        raise HTTPException(status_code=400, detail="Split fractions must add up to 1.")
    return pipeline_tasks.run_thread(
        project_id, "build_set", body.model_dump(),
        lambda ctx: datasets.build_set(ctx, project_id, body.jobIds, fr, body.timeWindowMin, body.includePending),
    )


@router.post("/projects/{project_id}/train")
def post_train(project_id: str, body: TrainBody) -> Dict[str, Any]:
    _project(project_id)
    return _guard(
        training.start_training, project_id, body.set, body.base, body.epochs, body.imgsz,
        body.batch, body.fineTune, body.hyper, body.resumeRun,
    )


@router.post("/projects/{project_id}/eval")
def post_eval(project_id: str, body: EvalBody) -> Dict[str, Any]:
    _project(project_id)
    return _guard(training.start_eval, project_id, body.run, body.set, body.split, body.baseline)


@router.post("/projects/{project_id}/best")
def post_best(project_id: str, body: BestBody) -> Dict[str, Any]:
    return _guard(training.mark_best, _project(project_id), body.run, body.reason)


@router.post("/projects/{project_id}/export")
def post_export(project_id: str, body: RunBody) -> Dict[str, Any]:
    _project(project_id)
    return _guard(training.start_export, project_id, body.run)


@router.post("/projects/{project_id}/calibration")
def post_calibration(project_id: str, body: CalibBody) -> Dict[str, Any]:
    _project(project_id)
    _guard(training._run_dir, project_id, body.run)
    return pipeline_tasks.run_thread(
        project_id, "calibration", body.model_dump(),
        lambda ctx: training.build_calibration(ctx, project_id, body.run, body.count, body.padValue),
    )


@router.post("/projects/{project_id}/mine")
def post_mine(project_id: str, body: MineBody) -> Dict[str, Any]:
    _project(project_id)
    return _guard(training.start_mining, project_id, body.run, body.maxFrames, body.onlyUnused)


@router.get("/projects/{project_id}/mined")
def get_mined(project_id: str) -> List[Dict[str, Any]]:
    return training.mined_frames(_project(project_id))


@router.get("/projects/{project_id}/tasks")
def get_tasks(project_id: str) -> List[Dict[str, Any]]:
    return pipeline_tasks.list(_project(project_id))


@router.get("/projects/{project_id}/tasks/{task_id}")
def get_task(project_id: str, task_id: str) -> Dict[str, Any]:
    _project(project_id)
    agent_store.validate_id(task_id)
    rec = pipeline_tasks.get(project_id, task_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Task not found.")
    return {**rec, "logTail": pipeline_tasks.log_tail(project_id, task_id)}


@router.post("/projects/{project_id}/tasks/{task_id}/cancel")
def cancel_task(project_id: str, task_id: str) -> Dict[str, Any]:
    _project(project_id)
    agent_store.validate_id(task_id)
    rec = pipeline_tasks.cancel(project_id, task_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Task not found.")
    return rec


@router.get("/projects/{project_id}/files/{rel_path:path}")
def get_file(project_id: str, rel_path: str) -> FileResponse:
    _project(project_id)
    try:
        target = paths.safe_child(paths.root(project_id), rel_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not target.is_file():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(target, filename=target.name if target.suffix not in (".jpg", ".png", ".jpeg") else None)
