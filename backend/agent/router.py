"""REST + SSE API for the Claude Code agent (`/api/v1/agent`)."""
from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from agent import store
from agent.manager import TERMINAL, agent_manager
from agent.schemas import (
    AgentMemoryResponse,
    AgentProject,
    AgentProjectCreate,
    AgentProjectUpdate,
    AgentStatusResponse,
    AgentTask,
    AgentTaskCreate,
    ApprovalDecision,
)

router = APIRouter(prefix="/api/v1/agent", tags=["agent"])


def _project_or_404(project_id: str) -> AgentProject:
    project = store.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail=f"Project '{project_id}' not found.")
    return project


def _task_or_404(task_id: str) -> AgentTask:
    task = agent_manager.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    return task


@router.get("/status", response_model=AgentStatusResponse)
def agent_status() -> AgentStatusResponse:
    return AgentStatusResponse(**agent_manager.status())


# ---- projects --------------------------------------------------------------

@router.get("/projects", response_model=List[AgentProject])
def list_projects() -> List[AgentProject]:
    return store.list_projects()


@router.post("/projects", response_model=AgentProject)
def create_project(body: AgentProjectCreate) -> AgentProject:
    return store.create_project(body)


@router.get("/projects/{project_id}")
def get_project(project_id: str) -> Dict[str, Any]:
    project = _project_or_404(project_id)
    return {
        "project": project,
        "roboflowConnected": agent_manager.has_api_key(project_id),
        "pendingApprovals": agent_manager.pending_approvals(project_id),
    }


@router.patch("/projects/{project_id}", response_model=AgentProject)
def update_project(project_id: str, body: AgentProjectUpdate) -> AgentProject:
    _project_or_404(project_id)
    project = store.update_project(project_id, body)
    assert project is not None
    return project


@router.delete("/projects/{project_id}")
def delete_project(project_id: str) -> Dict[str, Any]:
    _project_or_404(project_id)
    agent_manager.forget_project(project_id)
    return {"deleted": store.delete_project(project_id)}


@router.delete("/projects/{project_id}/history")
def clear_history(project_id: str, memory: bool = False) -> Dict[str, Any]:
    """Delete task history and reset the agent session (and memory if `memory=true`)."""
    _project_or_404(project_id)
    try:
        removed = agent_manager.clear_history(project_id, include_memory=memory)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"removedTasks": removed, "memoryCleared": memory}


@router.post("/projects/{project_id}/roboflow-key")
def set_roboflow_key(project_id: str, body: Dict[str, str]) -> Dict[str, Any]:
    """Hold a Roboflow API key in memory for this project (not persisted)."""
    _project_or_404(project_id)
    agent_manager.set_api_key(project_id, body.get("apiKey", ""))
    return {"roboflowConnected": agent_manager.has_api_key(project_id)}


@router.get("/projects/{project_id}/memory", response_model=AgentMemoryResponse)
def get_memory(project_id: str) -> AgentMemoryResponse:
    _project_or_404(project_id)
    return AgentMemoryResponse(**store.read_memory(project_id))


# ---- tasks -----------------------------------------------------------------

@router.get("/projects/{project_id}/tasks", response_model=List[AgentTask])
def list_tasks(project_id: str) -> List[AgentTask]:
    _project_or_404(project_id)
    return agent_manager.list_tasks(project_id)


@router.post("/projects/{project_id}/tasks", response_model=AgentTask)
async def create_task(project_id: str, body: AgentTaskCreate) -> AgentTask:
    _project_or_404(project_id)
    if body.kind == "chat" and not body.message.strip():
        raise HTTPException(status_code=400, detail="Message is required.")
    try:
        return agent_manager.submit(project_id, body)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/tasks/{task_id}", response_model=AgentTask)
def get_task(task_id: str) -> AgentTask:
    return _task_or_404(task_id)


@router.get("/tasks/{task_id}/events")
def get_task_events(task_id: str) -> List[Dict[str, Any]]:
    _task_or_404(task_id)
    return agent_manager.get_events(task_id)


@router.post("/tasks/{task_id}/cancel", response_model=AgentTask)
async def cancel_task(task_id: str) -> AgentTask:
    _task_or_404(task_id)
    task = await agent_manager.cancel(task_id)
    assert task is not None
    return task


@router.get("/tasks/{task_id}/stream")
async def stream_task(task_id: str) -> StreamingResponse:
    """SSE: replays the task's events so far, then streams new ones live."""
    _task_or_404(task_id)

    async def gen() -> AsyncGenerator[str, None]:
        q = agent_manager.subscribe(task_id)
        try:
            sent = -1
            for ev in agent_manager.get_events(task_id):
                sent = ev.get("seq", sent)
                yield f"data: {json.dumps(ev, default=str)}\n\n"
            task = agent_manager.get_task(task_id)
            if task is None or task.status in TERMINAL:
                return
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if ev.get("seq", 0) <= sent:
                    continue
                yield f"data: {json.dumps(ev, default=str)}\n\n"
                if ev.get("type") == "status" and ev.get("status") in TERMINAL:
                    # Let the trailing result/error event through, then stop.
                    try:
                        while True:
                            tail = await asyncio.wait_for(q.get(), timeout=0.5)
                            yield f"data: {json.dumps(tail, default=str)}\n\n"
                    except asyncio.TimeoutError:
                        pass
                    break
        finally:
            agent_manager.unsubscribe(task_id, q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


# ---- approvals -------------------------------------------------------------

@router.post("/approvals/{approval_id}")
def decide_approval(approval_id: str, body: ApprovalDecision) -> Dict[str, Any]:
    if not agent_manager.resolve_approval(approval_id, body.approve, body.message):
        raise HTTPException(status_code=404, detail="Approval not found or already decided.")
    return {"ok": True, "approved": body.approve}
