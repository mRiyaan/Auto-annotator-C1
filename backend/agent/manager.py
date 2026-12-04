"""Runs headless Claude Code sessions (via the Claude Agent SDK) for dashboard tasks.

Each dashboard action becomes an AgentTask. Tasks for one project run one at a
time in that project's folder, resuming the project's Claude Code session so
the agent keeps its context between rounds. Events (agent text, tool calls,
approvals, results) are streamed to the UI over SSE and logged to disk.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent import config as agent_config
from agent import store
from agent.schemas import AgentTask, AgentTaskCreate
from agent.tools import (
    APPROVAL_TOOLS,
    SERVER_NAME,
    approval_summary,
    build_cv_server,
    tool_names,
)

log = logging.getLogger("agent")

try:  # The backend still runs if the SDK is not installed.
    import claude_agent_sdk as sdk
    from claude_agent_sdk import (
        AssistantMessage,
        ClaudeAgentOptions,
        ClaudeSDKClient,
        PermissionResultAllow,
        PermissionResultDeny,
        ResultMessage,
        SystemMessage,
        TextBlock,
        ToolResultBlock,
        ToolUseBlock,
        UserMessage,
    )

    SDK_IMPORT_ERROR: Optional[str] = None
except Exception as exc:  # pragma: no cover - depends on environment
    sdk = None  # type: ignore[assignment]
    SDK_IMPORT_ERROR = str(exc)

TERMINAL = {"completed", "failed", "cancelled"}

# Built-in Claude Code tools the agent may use. No Bash, web or subagents:
# all real work goes through the `cv` tools.
BUILTIN_TOOLS = ["Read", "Write", "Edit", "Glob", "Grep"]
READ_TOOLS = {"Read", "Glob", "Grep"}
WRITE_TOOLS = {"Write", "Edit"}

SYSTEM_APPEND = """
You are running inside the Control One Auto-Annotator dashboard as the
project's computer-vision engineer. The user cannot see your terminal; they see
a live log of your messages and tool calls. Keep messages short and concrete.
Only use the `cv` tools for annotation work; you have no shell. Never ask for
or print API keys. Annotations are reviewed and edited inside this dashboard;
nothing is pushed back to Roboflow. Whenever your answer sends the user to
frames (to review, approve or fix), call `cv.show_page` so they get a button
straight to the right Verify view (`verify` for the grid, `edit` for the
editor, with the job, batch and filter set). For pipeline work (label rule,
videos, frames, datasets, training, evaluation, edge export, mining) follow
the vision-pipeline skill and knowledge/playbook.md, and use `cv.show_file`
to show contact sheets, error sheets and reports. When you finish a task, end with
a 2-5 line summary of what you did, what you found, and the recommended next
step.
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _short(value: Any, limit: int = 1200) -> str:
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, default=str)
    return value if len(value) <= limit else value[:limit] + " …"


def _tool_result_text(content: Any) -> str:
    if isinstance(content, list):
        parts = [c.get("text", "") for c in content if isinstance(c, dict)]
        return "\n".join(p for p in parts if p)
    return content if isinstance(content, str) else json.dumps(content, default=str)


def build_prompt(kind: str, message: str, params: Dict[str, Any]) -> tuple[str, str]:
    """Turn a dashboard button into (title, prompt)."""
    note = f"\n\nExtra instruction from the user: {message.strip()}" if message.strip() else ""
    if kind == "plan_annotation":
        return (
            "Plan next annotation run",
            "Plan the next auto-annotation run for this project. Read the project "
            "memory, inspect the Roboflow project and list the available models. "
            "Recommend one model, prompt, output mode, confidence threshold and "
            "image count, with a one-line reason for each. Do NOT start a job."
            + note,
        )
    if kind == "auto_annotate":
        max_images = int(params.get("maxImages") or 50)
        scope = params.get("fetchScope") or "unannotated"
        return (
            f"Auto-annotate {max_images} images",
            f"Run an auto-annotation round on up to {max_images} images "
            f"(fetchScope={scope}). Read memory first, choose the best available "
            "model and prompt for the target classes, start the job, wait for it "
            "to finish, then run review_flags on it. Record the run in memory with "
            "the flag counts, and summarize which batches look clean and which "
            "need human review. Finish with show_page buttons: the Verify grid "
            "for the job, and the editor filtered to the frames that need "
            "fixing." + note,
        )
    if kind == "review":
        job_id = params.get("jobId") or "the most recent job"
        return (
            f"Review {job_id}",
            f"Review auto-annotation job {job_id}. Run review_flags, explain what "
            "needs a human and why, and call approve_batch for batches with no "
            "serious flags (the user approves each one in the dashboard). Record "
            "the review outcome and any lessons in memory. Finish with show_page "
            "buttons for the batches or frames the user still has to check or "
            "fix in the editor." + note,
        )
    if kind == "pipeline":
        return _pipeline_prompt(str(params.get("step") or "next"), params, note)
    title = message.strip().splitlines()[0][:80] if message.strip() else "Chat"
    return title, message.strip() or "Summarize this project's state and memory."


PIPELINE_STEPS: Dict[str, tuple[str, str]] = {
    "next": (
        "Next pipeline step",
        "Call cv.pipeline_status and do the suggested next stage (or the most "
        "useful one if several are open), following the vision-pipeline skill.",
    ),
    "label_rule": (
        "Write the label rule",
        "Draft the label rule and class order with the write-label-rule skill and "
        "submit it with cv.set_label_rule for the user's approval.",
    ),
    "intake": (
        "Video intake",
        "Inventory the videos in {videoDir} with cv.inventory_videos and wait for it. "
        "Then show the contact sheet (show_file), mark clips with review_clips "
        "(exclude broken, duplicate and clearly irrelevant clips with reasons; keep "
        "the rest unless unsure, then leave them pending and list them), and "
        "propose hold-out test clips (different times/cameras) via set_holdout_clips.",
    ),
    "frames": (
        "Extract frames",
        "Extract frames from the kept clips with cv.extract_frames (choose fps from "
        "clip length and motion, playbook §2.3) and wait. Report kept vs skipped "
        "dark / near-duplicate frames per clip.",
    ),
    "prelabel": (
        "Pre-label frames",
        "Pre-label up to {maxFrames} unused frames: choose the model with the "
        "choose-annotation-model skill, call cv.prelabel_frames, wait_for_job, then "
        "review_flags. Finish with show_page buttons to Verify and the editor.",
    ),
    "dataset": (
        "Build dataset",
        "Build the next dataset version with the build-dataset skill and report it.",
    ),
    "train": (
        "Train model",
        "Plan and start a training run with the train-and-evaluate skill "
        "(cv.train_model needs the user's approval), then wait once and report progress.",
    ),
    "evaluate": (
        "Evaluate model",
        "Evaluate the latest run against the current best with the "
        "train-and-evaluate skill, show the error sheet, and recommend whether to "
        "promote it (cv.mark_best_model needs approval).",
    ),
    "edge": (
        "Edge export",
        "Prepare the current best model for the edge device with the edge-export skill.",
    ),
    "mine": (
        "Mine hard frames",
        "Mine hard frames with cv.mine_hard_frames using the current best model, "
        "wait, summarize the reasons, and start the next round with "
        "cv.prelabel_frames(fromMining=true) if there are enough frames.",
    ),
}


def _pipeline_prompt(step: str, params: Dict[str, Any], note: str) -> tuple[str, str]:
    title, text = PIPELINE_STEPS.get(step, PIPELINE_STEPS["next"])
    text = text.format(
        videoDir=params.get("videoDir") or "the folder the user gives (ask if missing)",
        maxFrames=int(params.get("maxFrames") or 200),
    )
    return title, text + note


class AgentManager:
    def __init__(self) -> None:
        self._tasks: Dict[str, AgentTask] = {}
        self._events: Dict[str, List[Dict[str, Any]]] = {}
        self._subs: Dict[str, List[asyncio.Queue]] = {}
        self._runners: Dict[str, asyncio.Task] = {}
        self._clients: Dict[str, Any] = {}
        self._project_locks: Dict[str, asyncio.Lock] = {}
        self._approvals: Dict[str, Dict[str, Any]] = {}
        self._api_keys: Dict[str, str] = {}
        # "<project>:<mcp session>" -> external task id
        self._external: Dict[str, str] = {}
        self._load_history()

    # ---- availability -----------------------------------------------------

    def status(self) -> Dict[str, Any]:
        if sdk is None:
            return {
                "available": False,
                "model": agent_config.AGENT_MODEL,
                "message": f"claude-agent-sdk not installed: {SDK_IMPORT_ERROR}",
            }
        return {
            "available": True,
            "sdkVersion": getattr(sdk, "__version__", None),
            "model": agent_config.AGENT_MODEL,
            "message": "Claude Code agent ready",
        }

    # ---- history ----------------------------------------------------------

    def _meta_path(self, task: AgentTask) -> Path:
        return store.project_dir(task.projectId) / "tasks" / f"{task.id}.json"

    def _save_meta(self, task: AgentTask) -> None:
        try:
            self._meta_path(task).write_text(task.model_dump_json(indent=2), encoding="utf-8")
        except FileNotFoundError:
            pass  # project was deleted

    def _load_history(self) -> None:
        for meta in agent_config.AGENT_PROJECTS_DIR.glob("*/tasks/*.json"):
            try:
                task = AgentTask.model_validate_json(meta.read_text(encoding="utf-8"))
            except Exception:
                continue
            if task.status not in TERMINAL and task.kind == "external":
                task.status = "completed"
                task.finishedAtIso = task.finishedAtIso or task.lastActivityIso or _now_iso()
                self._save_meta(task)
            elif task.status not in TERMINAL:
                task.status = "failed"
                task.errorMessage = "Interrupted by a backend restart."
                task.finishedAtIso = task.finishedAtIso or _now_iso()
                self._save_meta(task)
            self._tasks[task.id] = task

    def list_tasks(self, project_id: str) -> List[AgentTask]:
        out = [t for t in self._tasks.values() if t.projectId == project_id]
        out.sort(key=lambda t: t.createdAtIso, reverse=True)
        return out

    def get_task(self, task_id: str) -> Optional[AgentTask]:
        return self._tasks.get(task_id)

    def get_events(self, task_id: str) -> List[Dict[str, Any]]:
        if task_id in self._events:
            return list(self._events[task_id])
        task = self._tasks.get(task_id)
        return store.read_task_events(task.projectId, task_id) if task else []

    def pending_approvals(self, project_id: str) -> List[Dict[str, Any]]:
        return [
            {k: v for k, v in a.items() if k != "future"}
            for a in self._approvals.values()
            if a["projectId"] == project_id
        ]

    def set_api_key(self, project_id: str, key: Optional[str]) -> None:
        if key and key.strip():
            self._api_keys[project_id] = key.strip()

    def has_api_key(self, project_id: str) -> bool:
        return bool(self._api_keys.get(project_id) or agent_config.ROBOFLOW_API_KEY)

    def clear_history(self, project_id: str, include_memory: bool) -> int:
        """Delete a project's task history and reset its Claude Code session."""
        for t in self.external_sessions(project_id):
            if t.status != "waiting_approval":
                self.end_external(t, "Session closed: history cleared.")
        tasks = [t for t in self._tasks.values() if t.projectId == project_id]
        if any(t.status not in TERMINAL for t in tasks):
            raise RuntimeError("Stop the running agent task before clearing history.")
        for t in tasks:
            self._tasks.pop(t.id, None)
            self._events.pop(t.id, None)
        tasks_dir = store.project_dir(project_id) / "tasks"
        for f in list(tasks_dir.glob("*.json")) + list(tasks_dir.glob("*.jsonl")):
            f.unlink(missing_ok=True)
        store.reset_session(project_id)
        if include_memory:
            store.clear_memory(project_id)
        return len(tasks)

    def forget_project(self, project_id: str) -> None:
        self._api_keys.pop(project_id, None)
        for tid in [t.id for t in self._tasks.values() if t.projectId == project_id]:
            self._tasks.pop(tid, None)
            self._events.pop(tid, None)

    # ---- events -----------------------------------------------------------

    def _emit(self, task: AgentTask, event: Dict[str, Any]) -> None:
        events = self._events.setdefault(task.id, [])
        event = {"seq": len(events), "atIso": _now_iso(), "taskId": task.id, **event}
        events.append(event)
        try:
            store.append_task_event(task.projectId, task.id, event)
        except FileNotFoundError:
            pass
        for q in list(self._subs.get(task.id, [])):
            q.put_nowait(event)

    def _set_status(self, task: AgentTask, status: str, **extra: Any) -> None:
        task.status = status  # type: ignore[assignment]
        for k, v in extra.items():
            setattr(task, k, v)
        if status in TERMINAL:
            task.finishedAtIso = _now_iso()
        self._save_meta(task)
        self._emit(task, {"type": "status", "status": status, "task": task.model_dump()})

    def subscribe(self, task_id: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subs.setdefault(task_id, []).append(q)
        return q

    def unsubscribe(self, task_id: str, q: asyncio.Queue) -> None:
        subs = self._subs.get(task_id, [])
        if q in subs:
            subs.remove(q)

    # ---- submit / cancel --------------------------------------------------

    def submit(self, project_id: str, body: AgentTaskCreate) -> AgentTask:
        if sdk is None:
            raise RuntimeError(f"claude-agent-sdk not installed: {SDK_IMPORT_ERROR}")
        if not store.get_project(project_id):
            raise KeyError(project_id)
        self.set_api_key(project_id, body.roboflowApiKey)
        title, prompt = build_prompt(body.kind, body.message, body.params)
        task = AgentTask(
            id=f"t-{datetime.now().strftime('%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}",
            projectId=project_id,
            kind=body.kind,
            title=title,
            createdAtIso=_now_iso(),
            client="claude-code",
        )
        self._tasks[task.id] = task
        self._events[task.id] = []
        self._save_meta(task)
        self._emit(task, {"type": "user", "text": body.message.strip() or title})
        self._emit(task, {"type": "status", "status": "queued", "task": task.model_dump()})
        self._runners[task.id] = asyncio.get_running_loop().create_task(
            self._run(task, prompt)
        )
        return task

    async def cancel(self, task_id: str) -> Optional[AgentTask]:
        task = self._tasks.get(task_id)
        if not task:
            return None
        if task.status in TERMINAL:
            return task
        if task.kind == "external":
            self.end_external(task, "Disconnected from the dashboard.", status="cancelled")
            return task
        client = self._clients.get(task_id)
        if client is not None:
            try:
                await client.interrupt()
            except Exception:
                pass
        runner = self._runners.get(task_id)
        if runner and not runner.done():
            runner.cancel()
        return task

    def resolve_approval(self, approval_id: str, approve: bool, message: str) -> bool:
        entry = self._approvals.get(approval_id)
        if not entry or entry["future"].done():
            return False
        entry["future"].set_result((approve, message))
        return True

    # ---- permission gate --------------------------------------------------

    def _make_permission_gate(self, task: AgentTask):
        project_root = store.project_dir(task.projectId).resolve()
        writable = [project_root / "memory", project_root / "CLAUDE.md"]

        def _inside(path_str: str, roots: List[Path]) -> bool:
            if not path_str:
                return False
            p = Path(path_str)
            if not p.is_absolute():
                p = project_root / p
            p = p.resolve()
            return any(p == r or r in p.parents for r in roots)

        async def gate(tool_name: str, tool_input: Dict[str, Any], _ctx: Any):
            if tool_name in READ_TOOLS:
                path = tool_input.get("file_path") or tool_input.get("path") or str(project_root)
                if _inside(path, [project_root]):
                    return PermissionResultAllow()
                return PermissionResultDeny(message="Only this project's folder can be read.")

            if tool_name in WRITE_TOOLS:
                if _inside(tool_input.get("file_path", ""), writable):
                    return PermissionResultAllow()
                return PermissionResultDeny(
                    message="You may only edit memory/ files and CLAUDE.md in this project."
                )

            if approval_summary(tool_name, tool_input) is None:
                return PermissionResultDeny(
                    message=f"{tool_name} is not available in the dashboard agent."
                )
            approve, note = await self.request_approval(task, tool_name, tool_input)
            if approve:
                return PermissionResultAllow()
            return PermissionResultDeny(
                message=f"The user declined this action. {note}".strip()
            )

        return gate

    async def request_approval(
        self, task: AgentTask, tool_name: str, tool_input: Dict[str, Any]
    ) -> tuple[bool, str]:
        """Ask the person in the dashboard to approve a tool call; wait for the click.

        Used by the built-in Claude Code gate and by the MCP gateway, so every
        agent goes through the same Approve / Decline card. `tool_name` is the
        fully qualified mcp__cv__<tool> name.
        """
        summary = approval_summary(tool_name, tool_input) or tool_name
        approval_id = f"ap-{uuid.uuid4().hex[:8]}"
        fut: asyncio.Future = asyncio.get_running_loop().create_future()
        self._approvals[approval_id] = {
            "approvalId": approval_id,
            "taskId": task.id,
            "projectId": task.projectId,
            "tool": tool_name,
            "label": APPROVAL_TOOLS.get(tool_name, tool_name),
            "summary": summary,
            "input": tool_input,
            "createdAtIso": _now_iso(),
            "future": fut,
        }
        self._set_status(task, "waiting_approval")
        self._emit(task, {
            "type": "approval_required",
            "approvalId": approval_id,
            "tool": tool_name,
            "summary": summary,
            "input": tool_input,
        })
        try:
            approve, note = await asyncio.wait_for(
                fut, timeout=agent_config.AGENT_APPROVAL_TIMEOUT_SEC
            )
        except asyncio.TimeoutError:
            approve, note = False, "No response in time."
        except asyncio.CancelledError:
            approve, note = False, "The session ended."
        finally:
            self._approvals.pop(approval_id, None)
        self._emit(task, {
            "type": "approval_resolved",
            "approvalId": approval_id,
            "approved": approve,
            "text": note,
        })
        if task.status == "waiting_approval":
            self._set_status(task, "running")
        return approve, note

    # ---- external agents (MCP gateway) -------------------------------------

    def api_key_for(self, project_id: str) -> str:
        return self._api_keys.get(project_id) or agent_config.ROBOFLOW_API_KEY

    def emit(self, task: AgentTask, event: Dict[str, Any]) -> None:
        self._emit(task, event)

    def external_session(self, project_id: str, client: str, session_key: str) -> AgentTask:
        """The activity-log task for one connected MCP client session.

        Each MCP session (Antigravity, Claude Code CLI, Copilot, ...) gets one
        task of kind "external" so its tool calls, approvals and results show in
        the Agent page like a built-in task. A session that was idle longer than
        AGENT_EXTERNAL_IDLE_SEC is closed and a new one starts.
        """
        self.close_idle_external(project_id)
        key = f"{project_id}:{session_key}"
        task_id = self._external.get(key)
        task = self._tasks.get(task_id) if task_id else None
        if task is not None and task.status not in TERMINAL:
            task.lastActivityIso = _now_iso()
            return task
        label = client or "MCP agent"
        task = AgentTask(
            id=f"x-{datetime.now().strftime('%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}",
            projectId=project_id,
            kind="external",
            title=f"{label} session",
            createdAtIso=_now_iso(),
            client=label,
            lastActivityIso=_now_iso(),
        )
        self._tasks[task.id] = task
        self._events[task.id] = []
        self._external[key] = task.id
        self._save_meta(task)
        self._emit(task, {"type": "info", "text": f"{label} connected over MCP."})
        self._set_status(task, "running")
        return task

    def close_idle_external(self, project_id: Optional[str] = None) -> None:
        limit = agent_config.AGENT_EXTERNAL_IDLE_SEC
        now = datetime.now(timezone.utc)
        for task in list(self._tasks.values()):
            if task.kind != "external" or task.status in TERMINAL:
                continue
            if project_id and task.projectId != project_id:
                continue
            if task.status == "waiting_approval":
                continue
            try:
                last = datetime.fromisoformat(task.lastActivityIso or task.createdAtIso)
            except ValueError:
                last = now
            if (now - last).total_seconds() > limit:
                self.end_external(task, "Session idle; closed.")

    def end_external(self, task: AgentTask, note: str, status: str = "completed") -> None:
        for aid in [a for a, v in self._approvals.items() if v["taskId"] == task.id]:
            entry = self._approvals.pop(aid)
            if not entry["future"].done():
                entry["future"].set_result((False, note))
        self._emit(task, {"type": "info", "text": note})
        self._set_status(task, status)

    def external_sessions(self, project_id: str) -> List[AgentTask]:
        self.close_idle_external(project_id)
        return [
            t for t in self.list_tasks(project_id)
            if t.kind == "external" and t.status not in TERMINAL
        ]

    # ---- runner -----------------------------------------------------------

    def _options(self, task: AgentTask, resume: Optional[str]) -> "ClaudeAgentOptions":
        cv_server = build_cv_server(
            task.projectId,
            get_api_key=lambda: self.api_key_for(task.projectId),
            emit=lambda ev: self._emit(task, ev),
        )
        read_only_cv = [n for n in tool_names() if n not in APPROVAL_TOOLS]
        return ClaudeAgentOptions(
            cwd=str(store.project_dir(task.projectId)),
            model=agent_config.AGENT_MODEL,
            system_prompt={"type": "preset", "preset": "claude_code", "append": SYSTEM_APPEND},
            tools=BUILTIN_TOOLS,
            mcp_servers={SERVER_NAME: cv_server},
            allowed_tools=read_only_cv,
            permission_mode="default",
            can_use_tool=self._make_permission_gate(task),
            # Only this project's CLAUDE.md, skills and settings; nothing from
            # the user's global Claude Code config leaks into the agent.
            setting_sources=["project"],
            skills="all",
            resume=resume,
            max_turns=agent_config.AGENT_MAX_TURNS,
            max_budget_usd=agent_config.AGENT_MAX_BUDGET_USD,
            stderr=lambda line: log.debug("claude: %s", line),
        )

    async def _stream_session(self, task: AgentTask, prompt: str, resume: Optional[str]) -> None:
        tool_names_by_id: Dict[str, str] = {}
        async with ClaudeSDKClient(self._options(task, resume)) as client:
            self._clients[task.id] = client
            await client.query(prompt)
            async for msg in client.receive_response():
                if isinstance(msg, AssistantMessage):
                    for block in msg.content:
                        if isinstance(block, TextBlock) and block.text.strip():
                            self._emit(task, {"type": "assistant", "text": block.text})
                        elif isinstance(block, ToolUseBlock):
                            tool_names_by_id[block.id] = block.name
                            self._emit(task, {
                                "type": "tool_call",
                                "toolUseId": block.id,
                                "tool": block.name,
                                "input": block.input,
                            })
                elif isinstance(msg, UserMessage) and isinstance(msg.content, list):
                    for block in msg.content:
                        if isinstance(block, ToolResultBlock):
                            self._emit(task, {
                                "type": "tool_result",
                                "toolUseId": block.tool_use_id,
                                "tool": tool_names_by_id.get(block.tool_use_id, ""),
                                "isError": bool(block.is_error),
                                "text": _short(_tool_result_text(block.content)),
                            })
                elif isinstance(msg, SystemMessage) and msg.subtype == "init":
                    sid = (msg.data or {}).get("session_id")
                    if sid:
                        store.set_session_id(task.projectId, sid)
                elif isinstance(msg, ResultMessage):
                    if msg.session_id:
                        store.set_session_id(task.projectId, msg.session_id)
                    task.costUsd = msg.total_cost_usd
                    task.numTurns = msg.num_turns
                    if msg.is_error:
                        raise RuntimeError(
                            msg.result or "; ".join(msg.errors or []) or msg.subtype
                        )
                    task.resultText = msg.result

    async def _run(self, task: AgentTask, prompt: str) -> None:
        lock = self._project_locks.setdefault(task.projectId, asyncio.Lock())
        try:
            async with lock:
                if task.status == "cancelled":
                    return
                self._set_status(task, "running")
                project = store.get_project(task.projectId)
                if project:
                    store.refresh_workspace(project)
                resume = project.sessionId if project else None
                try:
                    await self._stream_session(task, prompt, resume)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if not resume or task.numTurns:
                        raise
                    # The saved session may be gone (e.g. ~/.claude cleaned up):
                    # start a fresh one; memory files still carry the history.
                    log.warning("resume %s failed (%s); starting a new session", resume, exc)
                    self._emit(task, {"type": "info", "text": "Starting a fresh agent session."})
                    await self._stream_session(task, prompt, None)
            self._set_status(task, "completed")
            if task.resultText:
                self._emit(task, {"type": "result", "text": task.resultText})
        except asyncio.CancelledError:
            self._set_status(task, "cancelled")
        except Exception as exc:
            log.exception("agent task %s failed", task.id)
            self._set_status(task, "failed", errorMessage=str(exc))
            self._emit(task, {"type": "error", "text": str(exc)})
        finally:
            self._clients.pop(task.id, None)
            self._runners.pop(task.id, None)
            for aid in [a for a, v in self._approvals.items() if v["taskId"] == task.id]:
                entry = self._approvals.pop(aid)
                if not entry["future"].done():
                    entry["future"].cancel()


agent_manager = AgentManager()
