"""`cv` MCP tools the Claude Code agent uses to drive the Auto-Annotator.

Every tool calls this backend's own REST API, so the agent goes through the
same job queue, validation and GPU locks as the UI does. The Roboflow API key
is injected here from the per-project context and never reaches the model.
"""
from __future__ import annotations

import asyncio
import json
from collections import Counter
from typing import Any, Callable, Dict, List, Optional

import httpx
from claude_agent_sdk import create_sdk_mcp_server, tool

from agent import config as agent_config
from agent import store
from agent.pipeline_tools import (
    PIPELINE_APPROVAL_TOOLS,
    PIPELINE_TOOL_NAMES,
    build_pipeline_tools,
    pipeline_approval_summary,
)

SERVER_NAME = "cv"

# Tools that change review data need a human click.
APPROVAL_TOOLS = {
    f"mcp__{SERVER_NAME}__approve_batch": "Approve batch",
    **{f"mcp__{SERVER_NAME}__{n}": label for n, label in PIPELINE_APPROVAL_TOOLS.items()},
}

# Dashboard pages the agent can send the user to.
PAGE_FILTERS = ("all", "pending", "rejected", "accepted")


def page_url(
    page: str,
    job_id: str = "",
    batch_id: str = "",
    review_filter: str = "",
    item_id: str = "",
) -> str:
    from urllib.parse import urlencode

    path = "/verify/edit" if page == "edit" else "/verify"
    params: Dict[str, str] = {}
    if job_id:
        params["job"] = job_id
    if batch_id:
        params["batch"] = batch_id
    if review_filter in PAGE_FILTERS and review_filter != "all":
        params["filter"] = review_filter
    elif page == "edit":
        params["filter"] = "all"
    if item_id and page == "edit":
        params["item"] = item_id
    return f"{path}?{urlencode(params)}" if params else path

TERMINAL_JOB_STATES = {"completed", "cancelled", "failed"}


def _text(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, str):
        payload = json.dumps(payload, ensure_ascii=False, default=str)
    return {"content": [{"type": "text", "text": payload}]}


def _error(message: str) -> Dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "is_error": True}


def _job_summary(job: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "id", "status", "errorMessage", "projectSlug", "workspaceSlug", "classes",
        "modelId", "modelLabel", "samRefinerId", "shotMode", "outputMode", "prompt",
        "confidenceThreshold", "totalImages", "annotatedCount", "acceptedCount",
        "rejectedCount", "pendingCount", "pushedCount", "checkedBatchesCount",
        "rejectReasonCounts", "lastPushStatus", "lastPushMessage", "createdAtIso",
    )
    out = {k: job.get(k) for k in keys}
    out["batches"] = [
        {k: b.get(k) for k in (
            "batchId", "label", "total", "annotated", "accepted", "rejected",
            "pending", "pushed", "checked",
        )}
        for b in job.get("batches", [])
    ]
    return out


def build_cv_server(
    project_id: str,
    get_api_key: Callable[[], str],
    emit: Callable[[Dict[str, Any]], None],
):
    """Build the in-process MCP server for one built-in Claude Code task."""
    return create_sdk_mcp_server(
        SERVER_NAME, tools=build_cv_tools(project_id, get_api_key, emit)
    )


def build_cv_tools(
    project_id: str,
    get_api_key: Callable[[], str],
    emit: Callable[[Dict[str, Any]], None],
) -> List[Any]:
    """The `cv` tools for one project, independent of the agent that calls them.

    The built-in Claude Code runner wraps them in an in-process SDK server; the
    MCP gateway (agent/gateway.py) serves the same objects over Streamable HTTP
    to Antigravity, the Claude Code CLI, Copilot and any other MCP client.
    """
    base = f"{agent_config.SELF_API_BASE}/api/v1/auto-annotate"

    async def _request(method: str, path: str, **kwargs: Any) -> Any:
        async with httpx.AsyncClient(timeout=120.0) as client:
            res = await client.request(method, f"{base}{path}", **kwargs)
        if res.status_code >= 400:
            try:
                detail = res.json().get("detail", res.text)
            except Exception:
                detail = res.text
            raise RuntimeError(f"{method} {path} -> {res.status_code}: {detail}")
        return res.json()

    def _require_key() -> str:
        key = get_api_key()
        if not key:
            raise RuntimeError(
                "No Roboflow API key is connected. Ask the user to connect Roboflow "
                "in the Agent page (or set ROBOFLOW_API_KEY in backend/.env)."
            )
        return key

    # ---- read-only tools ----------------------------------------------------

    @tool(
        "list_models",
        "List annotation models (VLMs, open-vocabulary detectors, YOLOE, custom "
        "fine-tuned YOLO such as YOLOv8 Hand) and SAM polygon refiners available "
        "on this machine. A detector with non-empty `fixedClasses` only detects "
        "those classes and ignores the prompt.",
        {},
    )
    async def list_models(_args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            cat = await _request("GET", "/models")
        except Exception as exc:
            return _error(str(exc))
        slim = {
            "detectors": [
                {k: d.get(k) for k in (
                    "id", "label", "engine", "available", "supportsFewShot",
                    "supportsPolygon", "fixedClasses", "note",
                )}
                for d in cat.get("detectors", [])
            ],
            "samRefiners": [
                {k: s.get(k) for k in ("id", "label", "available", "note")}
                for s in cat.get("samRefiners", [])
            ],
        }
        return _text(slim)

    @tool(
        "inspect_roboflow_project",
        "Inspect the linked Roboflow project: classes, image counts, batches and "
        "annotation jobs. Arguments override the project's linked slugs.",
        {"projectSlug": str, "workspaceSlug": str},
    )
    async def inspect_roboflow_project(args: Dict[str, Any]) -> Dict[str, Any]:
        project = store.get_project(project_id)
        slug = (args.get("projectSlug") or (project.roboflowProject if project else "")).strip()
        ws = (args.get("workspaceSlug") or (project.roboflowWorkspace if project else "")).strip()
        if not slug:
            return _error("No Roboflow project slug is linked to this project.")
        try:
            info = await _request(
                "POST", "/roboflow/inspect",
                json={"apiKey": _require_key(), "projectSlug": slug, "workspaceSlug": ws or None},
            )
        except Exception as exc:
            return _error(str(exc))
        info.pop("keyWorkspaceSlug", None)
        return _text(info)

    @tool(
        "list_jobs",
        "List auto-annotation jobs (most recent first) with status and counts.",
        {"limit": int},
    )
    async def list_jobs(args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            jobs = await _request("GET", "/jobs")
        except Exception as exc:
            return _error(str(exc))
        limit = int(args.get("limit") or 10)
        return _text([
            {k: j.get(k) for k in (
                "id", "status", "projectSlug", "modelLabel", "totalImages",
                "annotatedCount", "acceptedCount", "rejectedCount", "pendingCount",
                "pushedCount", "createdAtIso",
            )}
            for j in jobs[:limit]
        ])

    @tool(
        "get_job",
        "Get one auto-annotation job: status, counts and per-batch summary.",
        {"jobId": str},
    )
    async def get_job(args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            detail = await _request("GET", f"/jobs/{args['jobId']}")
        except Exception as exc:
            return _error(str(exc))
        return _text(_job_summary(detail["job"]))

    @tool(
        "wait_for_job",
        "Wait until a job finishes (completed / cancelled / failed) or the timeout "
        "passes, then return its summary. Use instead of polling get_job.",
        {"jobId": str, "timeoutSec": int},
    )
    async def wait_for_job(args: Dict[str, Any]) -> Dict[str, Any]:
        job_id = args["jobId"]
        timeout = max(10, min(int(args.get("timeoutSec") or 600), 3600))
        waited = 0
        last_count = -1
        while True:
            try:
                detail = await _request("GET", f"/jobs/{job_id}")
            except Exception as exc:
                return _error(str(exc))
            job = detail["job"]
            if job.get("annotatedCount") != last_count:
                last_count = job.get("annotatedCount", 0)
                emit({
                    "type": "progress",
                    "text": f"{job_id}: {last_count}/{job.get('totalImages', 0)} annotated ({job.get('status')})",
                })
            if job.get("status") in TERMINAL_JOB_STATES or waited >= timeout:
                summary = _job_summary(job)
                summary["timedOut"] = job.get("status") not in TERMINAL_JOB_STATES
                return _text(summary)
            await asyncio.sleep(5)
            waited += 5

    @tool(
        "review_flags",
        "Flag items in a job that need human review: failed inference, no "
        "detections, low-confidence detections (below `minConfidence`, default 0.5), "
        "or labels outside the project's target classes. Returns counts and the "
        "flagged items (up to `limit`).",
        {"jobId": str, "batchId": str, "minConfidence": float, "limit": int},
    )
    async def review_flags(args: Dict[str, Any]) -> Dict[str, Any]:
        params = {}
        if args.get("batchId"):
            params["batch_id"] = args["batchId"]
        try:
            items = await _request("GET", f"/jobs/{args['jobId']}/items", params=params)
        except Exception as exc:
            return _error(str(exc))
        min_conf = float(args.get("minConfidence") or 0.5)
        limit = int(args.get("limit") or 30)
        project = store.get_project(project_id)
        targets = {c.lower() for c in (project.classes if project else [])}

        reasons: Counter[str] = Counter()
        label_counts: Counter[str] = Counter()
        flagged: List[Dict[str, Any]] = []
        flagged_total = 0
        for it in items:
            dets = it.get("detections") or []
            for d in dets:
                label_counts[d.get("label", "?")] += 1
            why: List[str] = []
            if it.get("inferenceStatus") == "failed":
                why.append("inference_failed")
            elif it.get("inferenceStatus") == "completed" and not dets:
                why.append("no_detections")
            low = [d for d in dets if float(d.get("confidence", 1.0)) < min_conf]
            if low:
                why.append("low_confidence")
            if targets and any(d.get("label", "").lower() not in targets for d in dets):
                why.append("off_target_label")
            if why:
                flagged_total += 1
                reasons.update(why)
                if len(flagged) < limit:
                    flagged.append({
                        "itemId": it["id"], "batchId": it["batchId"],
                        "filename": it["filename"], "reasons": why,
                        "reviewStatus": it.get("reviewStatus"),
                        "detections": [
                            {"label": d.get("label"), "confidence": round(float(d.get("confidence", 0)), 3)}
                            for d in dets
                        ],
                    })
        return _text({
            "totalItems": len(items),
            "flaggedCount": flagged_total,
            "shownFlagged": len(flagged),
            "reasonCounts": dict(reasons),
            "labelCounts": dict(label_counts),
            "flagged": flagged,
        })

    # ---- actions ------------------------------------------------------------

    @tool(
        "start_auto_annotate",
        "Create and queue an auto-annotation job on the linked Roboflow project. "
        "Pick `modelId` from list_models. `prompt` is the detection instruction; "
        "`classes` the label names (for a fixed-class model such as "
        "yolov8-hand-detect, use its fixedClasses). fetchScope: unannotated | annotated | batch | "
        "all. outputMode: bbox | polygon | both. Returns the job id.",
        {
            "type": "object",
            "properties": {
                "modelId": {"type": "string"},
                "prompt": {"type": "string"},
                "classes": {"type": "array", "items": {"type": "string"}},
                "maxImages": {"type": "integer", "default": 50},
                "batchSize": {"type": "integer", "default": 50},
                "fetchScope": {"type": "string", "default": "unannotated"},
                "sourceBatchId": {"type": "string"},
                "outputMode": {"type": "string", "default": "bbox"},
                "samRefinerId": {"type": "string", "default": "none"},
                "confidenceThreshold": {"type": "number", "default": 0.25},
                "reason": {"type": "string", "description": "Why this model/prompt was chosen."},
            },
            "required": ["modelId", "prompt", "classes"],
        },
    )
    async def start_auto_annotate(args: Dict[str, Any]) -> Dict[str, Any]:
        project = store.get_project(project_id)
        if not project or not project.roboflowProject:
            return _error("Link a Roboflow project to this agent project first.")
        try:
            form = {
                "apiKey": _require_key(),
                "projectSlug": project.roboflowProject,
                "workspaceSlug": project.roboflowWorkspace,
                "fetchScope": args.get("fetchScope") or "unannotated",
                "sourceBatchId": args.get("sourceBatchId") or "",
                "maxImages": str(int(args.get("maxImages") or 50)),
                "batchSize": str(int(args.get("batchSize") or 50)),
                "modelId": args["modelId"],
                "samRefinerId": args.get("samRefinerId") or "none",
                "shotMode": "zero-shot",
                "outputMode": args.get("outputMode") or "bbox",
                "prompt": args["prompt"],
                "classesJson": json.dumps(args.get("classes") or project.classes),
                "confidenceThreshold": str(float(args.get("confidenceThreshold") or 0.25)),
            }
            # multipart/form-data, matching the UI's submit.
            job = await _request(
                "POST", "/jobs", files={k: (None, v) for k, v in form.items()}
            )
        except Exception as exc:
            return _error(str(exc))
        emit({"type": "job", "jobId": job["id"], "text": f"Started job {job['id']}"})
        emit({
            "type": "page",
            "page": "verify",
            "url": page_url("verify", job_id=job["id"]),
            "label": f"Watch job {job['id']} in Verify",
            "text": "Frames appear here as they are annotated.",
            "jobId": job["id"],
        })
        store.append_run(project_id, {
            "type": "annotation_run_started",
            "jobId": job["id"],
            "modelId": args["modelId"],
            "prompt": args["prompt"],
            "classes": args.get("classes"),
            "maxImages": int(args.get("maxImages") or 50),
            "reason": args.get("reason", ""),
        })
        return _text(_job_summary(job))

    @tool(
        "control_job",
        "Start/resume, pause or cancel an auto-annotation job.",
        {"jobId": str, "action": str},
    )
    async def control_job(args: Dict[str, Any]) -> Dict[str, Any]:
        action = (args.get("action") or "").strip()
        if action not in ("start", "pause", "cancel"):
            return _error("action must be start, pause or cancel.")
        try:
            job = await _request("POST", f"/jobs/{args['jobId']}/{action}")
        except Exception as exc:
            return _error(str(exc))
        return _text(_job_summary(job))

    @tool(
        "approve_batch",
        "Accept all still-pending items in one batch (rejected items stay "
        "rejected). Needs human approval in the dashboard.",
        {"jobId": str, "batchId": str, "reason": str},
    )
    async def approve_batch(args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            res = await _request(
                "POST", f"/jobs/{args['jobId']}/batches/{args['batchId']}/approve",
                json={"acceptPending": True},
            )
        except Exception as exc:
            return _error(str(exc))
        return _text(_job_summary(res["job"]))

    @tool(
        "show_page",
        "Show the user a dashboard page as a button in your output. Use it "
        "whenever your answer points the user at frames to check. page: "
        "'verify' (grid review: accept/reject, approve batches) or 'edit' (the "
        "editor: fix boxes and polygons, SAM Smart Select, AI find). Optional "
        "filter: pending | rejected | accepted. itemId only applies to 'edit'.",
        {
            "type": "object",
            "properties": {
                "page": {"type": "string", "enum": ["verify", "edit"]},
                "jobId": {"type": "string"},
                "batchId": {"type": "string"},
                "filter": {"type": "string"},
                "itemId": {"type": "string"},
                "label": {"type": "string", "description": "Button text, e.g. 'Fix 12 rejected frames'"},
                "reason": {"type": "string", "description": "One line: what the user should do there."},
            },
            "required": ["page", "label"],
        },
    )
    async def show_page(args: Dict[str, Any]) -> Dict[str, Any]:
        page = "edit" if args.get("page") == "edit" else "verify"
        url = page_url(
            page,
            job_id=args.get("jobId") or "",
            batch_id=args.get("batchId") or "",
            review_filter=args.get("filter") or "",
            item_id=args.get("itemId") or "",
        )
        emit({
            "type": "page",
            "page": page,
            "url": url,
            "label": args.get("label") or ("Open editor" if page == "edit" else "Open Verify"),
            "text": args.get("reason") or "",
            "jobId": args.get("jobId") or "",
        })
        return _text({"shown": True, "url": url})

    @tool(
        "record_run",
        "Append an entry to this project's memory (memory/runs.jsonl): what was "
        "done, the outcome and the lesson. Call after every run or decision.",
        {
            "type": "object",
            "properties": {
                "type": {"type": "string", "description": "e.g. annotation_run, review, decision"},
                "jobId": {"type": "string"},
                "summary": {"type": "string"},
                "metrics": {"type": "object"},
                "lesson": {"type": "string"},
            },
            "required": ["type", "summary"],
        },
    )
    async def record_run(args: Dict[str, Any]) -> Dict[str, Any]:
        rec = store.append_run(project_id, dict(args))
        emit({"type": "memory", "text": f"Memory: {args.get('summary', '')[:160]}"})
        return _text({"saved": True, "atIso": rec["atIso"]})

    tools = [
        list_models, inspect_roboflow_project, list_jobs, get_job, wait_for_job,
        review_flags, start_auto_annotate, control_job, approve_batch,
        show_page, record_run,
    ] + build_pipeline_tools(project_id, emit)
    return tools


CORE_TOOL_NAMES = (
    "list_models", "inspect_roboflow_project", "list_jobs", "get_job",
    "wait_for_job", "review_flags", "start_auto_annotate", "control_job",
    "approve_batch", "show_page", "record_run",
)


def tool_names() -> List[str]:
    """Claude Code's fully qualified names (mcp__cv__<tool>) of the cv tools."""
    return [f"mcp__{SERVER_NAME}__{n}" for n in (*CORE_TOOL_NAMES, *PIPELINE_TOOL_NAMES)]


def approval_summary(tool_name: str, tool_input: Dict[str, Any]) -> Optional[str]:
    label = APPROVAL_TOOLS.get(tool_name)
    if not label:
        return None
    short = tool_name.rsplit("__", 1)[-1]
    if short in PIPELINE_APPROVAL_TOOLS:
        return pipeline_approval_summary(short, tool_input)
    return f"{label} {tool_input.get('batchId')} of job {tool_input.get('jobId')}"
