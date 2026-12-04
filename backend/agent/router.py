"""REST + SSE API for the Claude Code agent (`/api/v1/agent`)."""
from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncGenerator, Dict, List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse

from agent import store
from agent.manager import TERMINAL, agent_manager
from agent.schemas import (
    AgentMemoryResponse,
    AgentPromptRequest,
    AccessSettingsUpdate,
    AccessTest,
    AccessTokenCreate,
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


@router.get("/projects/{project_id}/connection")
def get_connection(project_id: str) -> Dict[str, Any]:
    """MCP path, project folder and live sessions of outside agents
    (Antigravity, Claude Code CLI, Copilot, ...) for this project."""
    from agent.gateway import connection_info

    project = _project_or_404(project_id)
    if not (store.project_dir(project_id) / "AGENTS.md").exists():
        # Projects made before the gateway: add AGENTS.md and .agents/skills/
        # now, so the folder works when opened in Antigravity / Copilot.
        store.refresh_workspace(project)
    return connection_info(project_id)


# ---- agent access (MCP tokens, addresses) -------------------------------------

def _require_local(request: Request) -> None:
    from agent import access

    if not access.request_is_local(request.scope):
        raise HTTPException(
            status_code=403,
            detail="Agent access can only be managed from the machine running the backend.",
        )


@router.get("/access")
def get_access(request: Request) -> Dict[str, Any]:
    """Addresses this backend is reachable at, token list and access settings."""
    from agent import access

    return access.overview(str(request.base_url), access.request_is_local(request.scope))


@router.patch("/access/settings")
def patch_access_settings(body: AccessSettingsUpdate, request: Request) -> Dict[str, Any]:
    from agent import access

    _require_local(request)
    try:
        return access.update_settings(body.model_dump(exclude_unset=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/access/tokens")
def post_access_token(body: AccessTokenCreate, request: Request) -> Dict[str, Any]:
    """Create an access token. The plain token is returned once and never stored."""
    from agent import access

    _require_local(request)
    for pid in body.projectIds:
        _project_or_404(pid)
    return access.create_token(body.name, body.client, body.projectIds)


@router.delete("/access/tokens/{token_id}")
def delete_access_token(token_id: str, request: Request) -> Dict[str, Any]:
    from agent import access

    _require_local(request)
    if not access.revoke_token(token_id):
        raise HTTPException(status_code=404, detail="Token not found.")
    return {"revoked": True}


@router.post("/access/test")
async def test_access(body: AccessTest, request: Request) -> Dict[str, Any]:
    """Connect to the MCP URL the way an agent would and report what happens."""
    import httpx

    from agent import access

    _require_local(request)
    allowed = {c["url"] for c in access.base_url_candidates(str(request.base_url))}
    base = body.baseUrl.rstrip("/")
    if base not in allowed:
        raise HTTPException(status_code=400, detail="Pick one of the listed addresses.")
    _project_or_404(body.projectId)
    url = f"{base}/mcp/projects/{body.projectId}"
    headers = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
    if body.token:
        headers["Authorization"] = f"Bearer {body.token}"
    payload = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {},
        "clientInfo": {"name": "connection-test", "version": "1"}}}
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            res = await client.post(url, json=payload, headers=headers)
            sid = res.headers.get("mcp-session-id")
            if sid:
                await client.delete(url, headers={**headers, "mcp-session-id": sid})
    except httpx.ConnectError:
        return {"ok": False, "status": None, "message": (
            "Connection refused at this address. The backend listens only on "
            f"{access.bind_info()['host']}; restart it with HOST=0.0.0.0 to accept other devices, "
            "and allow the port in the firewall.")}
    except httpx.HTTPError as exc:
        return {"ok": False, "status": None, "message": f"Could not connect: {exc}"}
    if res.status_code == 200:
        return {"ok": True, "status": 200, "message": "Connected: the MCP server answered initialize."}
    try:
        msg = res.json().get("error") or res.text[:200]
    except Exception:
        msg = res.text[:200]
    return {"ok": False, "status": res.status_code, "message": msg}


@router.post("/projects/{project_id}/prompt")
def get_prompt(project_id: str, body: AgentPromptRequest) -> Dict[str, Any]:
    """A dashboard action as a prompt to paste into an outside agent."""
    from agent.gateway import external_prompt

    _project_or_404(project_id)
    title, text = external_prompt(project_id, body.kind, body.message, body.params)
    return {"title": title, "prompt": text}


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
