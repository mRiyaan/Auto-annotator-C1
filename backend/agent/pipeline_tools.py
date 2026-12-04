"""`cv` tools for the data → model → edge pipeline (KNOWLEDGE.md).

They call /api/v1/pipeline/* on this backend. Long GPU steps run as pipeline
tasks; the agent starts them, waits a bounded time, and reports progress.
"""
from __future__ import annotations

import asyncio
import json
from typing import Any, Callable, Dict, List

import httpx
from claude_agent_sdk import tool

from agent import config as agent_config

# tool name → approval label (the dashboard asks the user first)
PIPELINE_APPROVAL_TOOLS = {
    "set_label_rule": "Set label rule",
    "train_model": "Start training",
    "mark_best_model": "Promote model",
    "build_calibration": "Build calibration set",
}

TERMINAL = {"completed", "failed", "cancelled", "interrupted"}


def _text(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, str):
        payload = json.dumps(payload, ensure_ascii=False, default=str)
    return {"content": [{"type": "text", "text": payload}]}


def _error(message: str) -> Dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "is_error": True}


def _task_brief(t: Dict[str, Any]) -> Dict[str, Any]:
    out = {k: t.get(k) for k in ("id", "kind", "status", "progress", "stage", "error", "params")}
    if t.get("live"):
        out["live"] = t["live"]
    if t.get("result") is not None:
        out["result"] = t["result"]
    if t.get("logTail") and t.get("status") == "failed":
        out["logTail"] = t["logTail"][-1500:]
    return out


def build_pipeline_tools(project_id: str, emit: Callable[[Dict[str, Any]], None]) -> List[Any]:
    base = f"{agent_config.SELF_API_BASE}/api/v1/pipeline/projects/{project_id}"
    files_base = f"{agent_config.SELF_API_BASE}/api/v1/pipeline/projects/{project_id}/files"

    async def _req(method: str, path: str, **kwargs: Any) -> Any:
        async with httpx.AsyncClient(timeout=300.0) as client:
            res = await client.request(method, f"{base}{path}", **kwargs)
        if res.status_code >= 400:
            try:
                detail = res.json().get("detail", res.text)
            except Exception:
                detail = res.text
            raise RuntimeError(f"{method} {path} -> {res.status_code}: {detail}")
        return res.json()

    def _started(task: Dict[str, Any], what: str) -> Dict[str, Any]:
        emit({"type": "pipeline", "text": f"{what}: task {task['id']}", "taskId": task["id"], "pipelineKind": task["kind"]})
        return _text({"started": True, "taskId": task["id"], "kind": task["kind"],
                      "next": "Call wait_for_pipeline_task with this taskId."})

    async def _call(method: str, path: str, what: str = "", **kwargs: Any) -> Dict[str, Any]:
        try:
            res = await _req(method, path, **kwargs)
        except Exception as exc:
            return _error(str(exc))
        if what and isinstance(res, dict) and str(res.get("id", "")).startswith("pt-"):
            return _started(res, what)
        return _text(res)

    @tool(
        "pipeline_status",
        "Where this project is in the data → model → edge pipeline: label rule, "
        "videos/clips, frames, pre-label jobs, Verify counts, sets, training runs "
        "(with eval results), exports, mined frames, recent pipeline tasks, and "
        "the suggested next stage. Call this first for any pipeline work.",
        {},
    )
    async def pipeline_status(_args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            s = await _req("GET", "/status")
        except Exception as exc:
            return _error(str(exc))
        s["clips"] = [
            {k: c.get(k) for k in ("clipId", "camera", "durationSec", "width", "height", "fps",
                                   "decision", "reason", "problem", "duplicateOf", "holdout", "framesExtracted")}
            for c in s.get("clips", [])
        ][:200]
        s["tasks"] = [_task_brief(t) for t in s.get("tasks", [])][:10]
        return _text(s)

    @tool(
        "set_label_rule",
        "Save the project's label rule (what gets a box and what doesn't: partial, "
        "occluded, wrong-place objects) and optionally the fixed class order. Needs "
        "the user's approval. Write it from how the model output is used downstream.",
        {
            "type": "object",
            "properties": {
                "labelRule": {"type": "string"},
                "classOrder": {"type": "array", "items": {"type": "string"}},
                "reason": {"type": "string"},
            },
            "required": ["labelRule"],
        },
    )
    async def set_label_rule(args: Dict[str, Any]) -> Dict[str, Any]:
        body = {"labelRule": args["labelRule"]}
        if args.get("classOrder"):
            body["classOrder"] = args["classOrder"]
        return await _call("PATCH", "/settings", json=body)

    @tool(
        "set_deploy_config",
        "Set the deployed config used for evaluation and export: deployConf "
        "(confidence), deployIou (NMS IoU, usually ~0.45), imgsz.",
        {"type": "object", "properties": {
            "deployConf": {"type": "number"}, "deployIou": {"type": "number"}, "imgsz": {"type": "integer"},
        }},
    )
    async def set_deploy_config(args: Dict[str, Any]) -> Dict[str, Any]:
        return await _call("PATCH", "/settings", json={k: v for k, v in args.items() if v is not None})

    @tool(
        "inventory_videos",
        "Inventory a folder of raw videos (codec, resolution, fps, duration, size, "
        "hash), flag broken files and duplicates, write a contact sheet, and seed "
        "clip_review.json. Starts a pipeline task.",
        {"type": "object", "properties": {
            "videoDir": {"type": "string", "description": "Absolute folder on this machine"},
            "recursive": {"type": "boolean", "default": True},
        }, "required": ["videoDir"]},
    )
    async def inventory_videos(args: Dict[str, Any]) -> Dict[str, Any]:
        return await _call("POST", "/inventory", "Video inventory", json=args)

    @tool(
        "review_clips",
        "Mark clips keep / exclude / pending / eval_only with a reason (source of "
        "truth: clip_review.json). Raw video is never moved or edited.",
        {"type": "object", "properties": {
            "clipIds": {"type": "array", "items": {"type": "string"}},
            "decision": {"type": "string", "enum": ["keep", "exclude", "pending", "eval_only"]},
            "reason": {"type": "string"},
        }, "required": ["clipIds", "decision", "reason"]},
    )
    async def review_clips(args: Dict[str, Any]) -> Dict[str, Any]:
        return await _call("POST", "/clips/review", json=args)

    @tool(
        "set_holdout_clips",
        "Mark clips as hold-out test clips: never trained on, never used to pick a "
        "checkpoint or for calibration. holdout=false removes them.",
        {"type": "object", "properties": {
            "clipIds": {"type": "array", "items": {"type": "string"}},
            "holdout": {"type": "boolean", "default": True},
        }, "required": ["clipIds"]},
    )
    async def set_holdout_clips(args: Dict[str, Any]) -> Dict[str, Any]:
        return await _call("POST", "/clips/holdout", json=args)

    @tool(
        "extract_frames",
        "Extract frames from kept clips (or the given clipIds): sample at fps, thin "
        "by dHash (keep a frame only if > minDhashBits from the last kept), skip "
        "dark frames. Starts a pipeline task.",
        {"type": "object", "properties": {
            "clipIds": {"type": "array", "items": {"type": "string"}},
            "fps": {"type": "number", "default": 2.0},
            "minDhashBits": {"type": "integer", "default": 10},
            "darkThreshold": {"type": "number", "default": 20},
            "maxFramesPerClip": {"type": "integer", "default": 400},
        }},
    )
    async def extract_frames(args: Dict[str, Any]) -> Dict[str, Any]:
        return await _call("POST", "/frames/extract", "Frame extraction", json=args)

    @tool(
        "prelabel_frames",
        "Pre-label extracted frames with a model (choose it with the "
        "choose-annotation-model skill): creates an auto-annotate job that appears "
        "in Verify & Edit. Defaults to frames not yet used (ledger); fromMining=true "
        "uses the latest mined hard frames. Returns the jobId; then wait_for_job.",
        {"type": "object", "properties": {
            "modelId": {"type": "string"},
            "prompt": {"type": "string"},
            "classes": {"type": "array", "items": {"type": "string"}},
            "maxFrames": {"type": "integer", "default": 200},
            "fromMining": {"type": "boolean", "default": False},
            "outputMode": {"type": "string", "default": "bbox"},
            "samRefinerId": {"type": "string", "default": "none"},
            "confidence": {"type": "number", "default": 0.25},
            "batchSize": {"type": "integer", "default": 50},
            "note": {"type": "string"},
        }, "required": ["modelId", "classes"]},
    )
    async def prelabel_frames(args: Dict[str, Any]) -> Dict[str, Any]:
        res = await _call("POST", "/prelabel", json=args)
        try:
            data = json.loads(res["content"][0]["text"])
            if data.get("jobId"):
                emit({"type": "job", "jobId": data["jobId"], "text": f"Pre-label job {data['jobId']}"})
                emit({"type": "page", "page": "verify", "url": f"/verify?job={data['jobId']}",
                      "label": f"Watch {data['jobId']} in Verify", "text": "Frames appear as they are pre-labelled.",
                      "jobId": data["jobId"]})
        except Exception:
            pass
        return res

    @tool(
        "build_dataset",
        "Build the next versioned set (set_vN) from Verify-accepted frames of this "
        "project's jobs: YOLO labels by class name, split by clip/time window or "
        "batch (never random frames), hold-out clips to test, train frames within 10 "
        "dHash bits of val/test dropped, per-source val yamls. Rejected/pending "
        "frames are skipped. Starts a pipeline task.",
        {"type": "object", "properties": {
            "jobIds": {"type": "array", "items": {"type": "string"}},
            "trainFraction": {"type": "number", "default": 0.8},
            "valFraction": {"type": "number", "default": 0.1},
            "testFraction": {"type": "number", "default": 0.1},
            "timeWindowMin": {"type": "integer", "default": 10},
        }},
    )
    async def build_dataset(args: Dict[str, Any]) -> Dict[str, Any]:
        return await _call("POST", "/sets", "Dataset build", json=args)

    @tool(
        "train_model",
        "Train YOLO on a set (default: latest). base: 'previous_best' (fine-tune the "
        "current best: AdamW lr 1e-4, freeze 10) or 'coco' (yolov8s from COCO). "
        "hyper overrides Ultralytics args (hsv_h, mosaic, degrees, ...). Needs the "
        "user's approval; runs detached on the GPU.",
        {"type": "object", "properties": {
            "set": {"type": "string"},
            "base": {"type": "string", "default": "previous_best"},
            "epochs": {"type": "integer", "default": 100},
            "imgsz": {"type": "integer"},
            "batch": {"type": "integer", "default": 16},
            "hyper": {"type": "object"},
            "resumeRun": {"type": "string", "description": "Resume an interrupted run instead"},
            "reason": {"type": "string"},
        }},
    )
    async def train_model(args: Dict[str, Any]) -> Dict[str, Any]:
        body = {k: v for k, v in args.items() if k != "reason" and v is not None}
        return await _call("POST", "/train", "Training", json=body)

    @tool(
        "evaluate_model",
        "Evaluate a run (default: latest) at the deployed config on the set's test "
        "split: mAP, P/R/F1 at deployConf, per class, per source, per clip, a "
        "threshold sweep, FP/FN buckets and an error contact sheet; compared with the "
        "current best model. Starts a GPU pipeline task.",
        {"type": "object", "properties": {
            "run": {"type": "string"}, "set": {"type": "string"},
            "split": {"type": "string", "default": "test"},
            "baseline": {"type": "string", "default": "current_best"},
        }},
    )
    async def evaluate_model(args: Dict[str, Any]) -> Dict[str, Any]:
        return await _call("POST", "/eval", "Evaluation", json=args)

    @tool(
        "mark_best_model",
        "Promote a run to the project's current best model (the one fine-tuned from "
        "and compared against). Only after it beats the current model per class and "
        "per source at the deployed config. Needs the user's approval.",
        {"type": "object", "properties": {"run": {"type": "string"}, "reason": {"type": "string"}},
         "required": ["run", "reason"]},
    )
    async def mark_best_model(args: Dict[str, Any]) -> Dict[str, Any]:
        return await _call("POST", "/best", json=args)

    @tool(
        "export_model",
        "Export a run's best.pt to ONNX (opset 11, simplified, fixed size, batch 1), "
        "write classes.txt and the Hailo bundle (model script, compile.sh, "
        "emu_check.py, deploy.sh with md5 + rollback), and check ONNX vs .pt on "
        "held-out frames. Starts a GPU pipeline task.",
        {"type": "object", "properties": {"run": {"type": "string"}}},
    )
    async def export_model(args: Dict[str, Any]) -> Dict[str, Any]:
        return await _call("POST", "/export", "Export", json=args)

    @tool(
        "build_calibration",
        "Build the Hailo calibration set: ~1024 training images letterboxed like the "
        "device (black bars), uint8 RGB .npy (about 1.2 GB at 640). Needs approval.",
        {"type": "object", "properties": {
            "run": {"type": "string"}, "count": {"type": "integer", "default": 1024},
            "padValue": {"type": "integer", "default": 0},
        }},
    )
    async def build_calibration(args: Dict[str, Any]) -> Dict[str, Any]:
        return await _call("POST", "/calibration", "Calibration set", json=args)

    @tool(
        "mine_hard_frames",
        "Run the current best (or given) model over frames not yet used and pick "
        "hard ones: weak detections, track gaps (object vanishes and reappears) and "
        "count flips, with spacing caps. Then prelabel_frames(fromMining=true) "
        "starts the next round. Starts a GPU pipeline task.",
        {"type": "object", "properties": {
            "run": {"type": "string"}, "maxFrames": {"type": "integer", "default": 200},
        }},
    )
    async def mine_hard_frames(args: Dict[str, Any]) -> Dict[str, Any]:
        return await _call("POST", "/mine", "Mining", json=args)

    @tool(
        "wait_for_pipeline_task",
        "Wait for a pipeline task to finish (up to timeoutSec, max 900) and return "
        "its result, or its progress if still running. Training takes long: wait "
        "once, report progress, and let the user come back later.",
        {"type": "object", "properties": {
            "taskId": {"type": "string"}, "timeoutSec": {"type": "integer", "default": 600},
        }, "required": ["taskId"]},
    )
    async def wait_for_pipeline_task(args: Dict[str, Any]) -> Dict[str, Any]:
        timeout = min(900, max(5, int(args.get("timeoutSec") or 600)))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        last_stage = ""
        while True:
            try:
                t = await _req("GET", f"/tasks/{args['taskId']}")
            except Exception as exc:
                return _error(str(exc))
            stage = f"{t.get('stage')} ({t.get('progress')}%)"
            if stage != last_stage:
                emit({"type": "progress", "text": f"{t['kind']}: {stage}"})
                last_stage = stage
            if t.get("status") in TERMINAL or loop.time() >= deadline:
                return _text(_task_brief(t))
            await asyncio.sleep(5)

    @tool(
        "cancel_pipeline_task",
        "Cancel a running pipeline task (kills the worker and its children).",
        {"taskId": str},
    )
    async def cancel_pipeline_task(args: Dict[str, Any]) -> Dict[str, Any]:
        return await _call("POST", f"/tasks/{args['taskId']}/cancel")

    @tool(
        "show_file",
        "Show the user a pipeline file as a button (contact sheet, error sheet, "
        "set.json, README_EDGE.md, deploy.sh ...). path is relative to the project's "
        "pipeline folder, as returned by pipeline_status / task results.",
        {"type": "object", "properties": {
            "path": {"type": "string"}, "label": {"type": "string"}, "reason": {"type": "string"},
        }, "required": ["path", "label"]},
    )
    async def show_file(args: Dict[str, Any]) -> Dict[str, Any]:
        rel = str(args["path"]).lstrip("/")
        marker = f"/pipeline/{project_id}/"
        if marker in rel:  # absolute path from a task result
            rel = rel.split(marker, 1)[1]
        url = f"{files_base}/{rel}"
        emit({"type": "page", "page": "file", "url": url, "label": args["label"], "text": args.get("reason") or ""})
        return _text({"shown": True, "url": url})

    return [
        pipeline_status, set_label_rule, set_deploy_config, inventory_videos, review_clips,
        set_holdout_clips, extract_frames, prelabel_frames, build_dataset, train_model,
        evaluate_model, mark_best_model, export_model, build_calibration, mine_hard_frames,
        wait_for_pipeline_task, cancel_pipeline_task, show_file,
    ]


PIPELINE_TOOL_NAMES = [
    "pipeline_status", "set_label_rule", "set_deploy_config", "inventory_videos", "review_clips",
    "set_holdout_clips", "extract_frames", "prelabel_frames", "build_dataset", "train_model",
    "evaluate_model", "mark_best_model", "export_model", "build_calibration", "mine_hard_frames",
    "wait_for_pipeline_task", "cancel_pipeline_task", "show_file",
]


def pipeline_approval_summary(name: str, tool_input: Dict[str, Any]) -> str:
    reason = tool_input.get("reason") or ""
    if name == "set_label_rule":
        return f"Label rule: {tool_input.get('labelRule', '')[:600]}"
    if name == "train_model":
        if tool_input.get("resumeRun"):
            return f"Resume training {tool_input['resumeRun']}. {reason}"
        return (f"Train on {tool_input.get('set') or 'latest set'} from {tool_input.get('base') or 'previous_best'}, "
                f"{tool_input.get('epochs', 100)} epochs, batch {tool_input.get('batch', 16)}. {reason}")
    if name == "mark_best_model":
        return f"Make {tool_input.get('run')} the current best model. {reason}"
    if name == "build_calibration":
        return f"Build a {tool_input.get('count', 1024)}-image calibration set for {tool_input.get('run') or 'latest run'} (~1.2 GB)."
    return reason
