"""Agent-agnostic MCP gateway for the `cv` tools (Streamable HTTP).

The built-in Claude Code runner gets the `cv` tools in-process. This gateway
serves the same tools, plus project context, skills and the playbook, at

    http://<backend>/mcp/projects/<project_id>

so any MCP client can drive a project: Google Antigravity, the Claude Code CLI,
GitHub Copilot in VS Code, Codex, Cursor, and so on. Behaviour is the same for
every agent:

- Each call runs in the backend process, through the same job queue, GPU locks
  and Roboflow key handling. The key is never sent to the agent.
- Tools that need approval (approve_batch, set_label_rule, train_model,
  mark_best_model, build_calibration) wait for Approve / Decline on the Agent
  page, exactly like the built-in agent.
- Each MCP session appears in the Agent page's activity log as an "external"
  task, with its tool calls, results, approvals and Verify links.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import re
import uuid
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional

import jsonschema
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings

from agent import access
from agent import config as agent_config
from agent import store
from agent.context_tools import build_context_tools, playbook_section
from agent.manager import PIPELINE_STEPS, agent_manager, build_prompt
from agent.tools import APPROVAL_TOOLS, SERVER_NAME, build_cv_tools

log = logging.getLogger(__name__)

try:  # The SDK's own schema / content conversion, so tools behave identically.
    from claude_agent_sdk import _build_input_schema as _sdk_schema
    from claude_agent_sdk import _convert_tool_content as _sdk_content
except Exception:  # pragma: no cover - SDK internals moved
    _sdk_schema = None
    _sdk_content = None

_PROJECT_RE = re.compile(r"/projects/([A-Za-z0-9_-]+)/?$")

# The external task that tool events of the current call are logged to.
_current_task: contextvars.ContextVar[Any] = contextvars.ContextVar("cv_gateway_task", default=None)

INSTRUCTIONS = """\
Control One Auto-Annotator: computer-vision engineer tools for one project
(auto-annotation, review, and the video → dataset → training → evaluation →
edge-export pipeline).

Start every session with `get_project_context` (goal, classes, pipeline state,
rules), then `list_skills` and `read_skill` for the kind of work you are doing
(vision-pipeline, choose-annotation-model, review-annotations, write-label-rule,
build-dataset, train-and-evaluate, edge-export). `read_memory` before choosing
models or settings; `record_run` / `write_memory_note` after you learn
something. `read_playbook` holds the full method.

All GPU work goes through these tools (they use the backend's job queue). Do not
run models or scripts yourself. Tools that change review data or start long or
irreversible work wait until the user clicks Approve in the dashboard. Use
`show_page` / `show_file` to put buttons and images in front of the user.
"""


# Tools whose result changes what AGENTS.md / CLAUDE.md say.
_CONTEXT_CHANGING = {"set_label_rule", "set_deploy_config", "set_holdout_clips", "mark_best_model"}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---- per-project tool registry --------------------------------------------

_registry: Dict[str, Dict[str, Any]] = {}


def _emit_current(event: Dict[str, Any]) -> None:
    task = _current_task.get()
    if task is not None:
        agent_manager.emit(task, event)


def project_tools(project_id: str) -> Dict[str, Any]:
    tools = _registry.get(project_id)
    if tools is None:
        built = build_context_tools(project_id) + build_cv_tools(
            project_id,
            get_api_key=lambda: agent_manager.api_key_for(project_id),
            emit=_emit_current,
        )
        tools = {t.name: t for t in built}
        _registry[project_id] = tools
    return tools


def _schema(tool_def: Any) -> Dict[str, Any]:
    if _sdk_schema is not None:
        return _sdk_schema(tool_def)
    schema = tool_def.input_schema
    if isinstance(schema, dict) and schema.get("type") == "object":
        return schema
    return {"type": "object", "properties": {}}


def _content(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if _sdk_content is not None:
        return _sdk_content(items)
    return [i for i in items if i.get("type") in ("text", "image")]


def _result_text(result: types.CallToolResult) -> str:
    parts = [c.text for c in result.content if isinstance(c, types.TextContent)]
    text = "\n".join(parts)
    return text if len(text) <= 1200 else text[:1200] + " …"


def _error_result(message: str) -> types.CallToolResult:
    return types.CallToolResult.model_validate(
        {"content": [{"type": "text", "text": message}], "isError": True}
    )


# ---- request context --------------------------------------------------------

def _project_id(ctx: Any) -> str:
    request = getattr(ctx, "request", None)
    path = request.scope.get("path", "") if request is not None else ""
    m = _PROJECT_RE.search(path)
    if not m:
        raise ValueError("Connect to /mcp/projects/<project_id>.")
    return m.group(1)


def friendly_client(name: str) -> str:
    low = (name or "").lower()
    if "antigravity" in low:
        return "Antigravity"
    if "claude" in low:
        return "Claude Code CLI"
    if "visual studio code" in low or "vscode" in low or "copilot" in low:
        return "Copilot (VS Code)"
    if "cursor" in low:
        return "Cursor"
    if "codex" in low:
        return "Codex"
    if "gemini" in low:
        return "Gemini CLI"
    return name or "MCP agent"


def _client_and_session(ctx: Any) -> tuple[str, str]:
    name = ""
    try:
        params = ctx.session.client_params
        info = getattr(params, "client_info", None) or getattr(params, "clientInfo", None)
        if info is not None:
            name = info.name or ""
    except Exception:
        pass
    request = getattr(ctx, "request", None)
    session_id = request.headers.get("mcp-session-id", "") if request is not None else ""
    client = friendly_client(name)
    token = request.scope.get("cv_token") if request is not None else None
    if token and token.get("name") and token.get("id") != "env":
        client = f"{client} · {token['name']}"
    # Handshake-era clients send Mcp-Session-Id; stateless (2026-07-28+) ones
    # don't, so their calls are grouped per client name instead.
    return client, session_id or f"client-{client}"


# ---- MCP handlers -----------------------------------------------------------

async def _list_tools(ctx: Any, _params: Any) -> types.ListToolsResult:
    try:
        tools = project_tools(_project_id(ctx))
    except ValueError:
        tools = project_tools("p-none")  # schema only; calls are refused below
    return types.ListToolsResult(tools=[
        types.Tool(name=t.name, description=t.description, inputSchema=_schema(t))
        for t in tools.values()
    ])


async def _call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
    try:
        project_id = _project_id(ctx)
    except ValueError as exc:
        return _error_result(str(exc))
    if not store.get_project(project_id):
        return _error_result(f"Project {project_id} no longer exists.")
    tool_def = project_tools(project_id).get(params.name)
    if tool_def is None:
        return _error_result(f"Tool '{params.name}' not found")
    args: Dict[str, Any] = dict(params.arguments or {})

    client, session_key = _client_and_session(ctx)
    task = agent_manager.external_session(project_id, client, session_key)
    full_name = f"mcp__{SERVER_NAME}__{params.name}"
    use_id = f"x-{uuid.uuid4().hex[:10]}"
    agent_manager.emit(task, {"type": "tool_call", "toolUseId": use_id, "tool": full_name, "input": args})

    token = _current_task.set(task)
    result: Optional[types.CallToolResult] = None
    try:
        result = await _run_tool(task, tool_def, full_name, args)
        return result
    finally:
        _current_task.reset(token)
        task.lastActivityIso = _now_iso()
        agent_manager.emit(task, {
            "type": "tool_result",
            "toolUseId": use_id,
            "tool": full_name,
            "isError": bool(result.is_error) if result is not None else True,
            "text": _result_text(result) if result is not None else "Cancelled.",
        })


async def _run_tool(task: Any, tool_def: Any, full_name: str, args: Dict[str, Any]) -> types.CallToolResult:
    if full_name in APPROVAL_TOOLS:
        approve, note = await agent_manager.request_approval(task, full_name, args)
        if not approve:
            return _error_result(f"The user declined this action. {note}".strip())
    try:
        jsonschema.validate(instance=args, schema=_schema(tool_def))
    except jsonschema.ValidationError as exc:
        return _error_result(f"Input validation error: {exc.message}")
    try:
        raw = await tool_def.handler(args)
    except Exception as exc:  # reported to the agent, not as a protocol error
        log.exception("gateway tool %s failed", tool_def.name)
        return _error_result(str(exc))
    result = types.CallToolResult.model_validate({
        "content": _content(raw.get("content", [])),
        "isError": bool(raw.get("is_error", False)),
    })
    if tool_def.name in _CONTEXT_CHANGING and not result.is_error:
        # Keep AGENTS.md / CLAUDE.md on disk in step for agents reading files.
        project = store.get_project(task.projectId)
        if project:
            store.write_context_files(project)
    return result


# Prompts: the dashboard's buttons, for clients that support MCP prompts.

def _prompt_specs() -> Dict[str, Dict[str, Any]]:
    specs: Dict[str, Dict[str, Any]] = {
        "plan_annotation": {"kind": "plan_annotation", "title": "Plan the next annotation run", "args": []},
        "auto_annotate": {"kind": "auto_annotate", "title": "Auto-annotate with the best model",
                          "args": ["maxImages", "fetchScope"]},
        "review": {"kind": "review", "title": "Review an annotation job", "args": ["jobId"]},
    }
    for step, (title, _text) in PIPELINE_STEPS.items():
        args = {"intake": ["videoDir"], "prelabel": ["maxFrames"]}.get(step, [])
        specs[f"pipeline_{step}"] = {"kind": "pipeline", "step": step, "title": title, "args": args}
    return specs


def external_prompt(project_id: str, kind: str, message: str, params: Dict[str, Any]) -> tuple[str, str]:
    """A dashboard action as a prompt for an agent connected over MCP."""
    title, body = build_prompt(kind, message, params)
    preamble = (
        f"Use the `{SERVER_NAME}` MCP server (Control One Auto-Annotator, project "
        f"{project_id}). If you have not yet in this session, call "
        "`get_project_context` and read the matching skill with `read_skill` first.\n\n"
    )
    return title, preamble + body


async def _list_prompts(_ctx: Any, _params: Any) -> types.ListPromptsResult:
    return types.ListPromptsResult(prompts=[
        types.Prompt(
            name=name,
            description=spec["title"],
            arguments=[types.PromptArgument(name=a, required=False) for a in spec["args"]],
        )
        for name, spec in _prompt_specs().items()
    ])


async def _get_prompt(ctx: Any, params: types.GetPromptRequestParams) -> types.GetPromptResult:
    spec = _prompt_specs().get(params.name)
    if spec is None:
        raise ValueError(f"Unknown prompt {params.name}")
    args: Dict[str, Any] = dict(params.arguments or {})
    if spec.get("step"):
        args["step"] = spec["step"]
    _title, text = external_prompt(_project_id(ctx), spec["kind"], "", args)
    return types.GetPromptResult(
        description=spec["title"],
        messages=[types.PromptMessage(role="user", content=types.TextContent(type="text", text=text))],
    )


# Resources: AGENTS.md, skills and the playbook, for clients that read them.

async def _list_resources(ctx: Any, _params: Any) -> types.ListResourcesResult:
    items = [
        types.Resource(uri="cv://project/AGENTS.md", name="Project context (AGENTS.md)", mimeType="text/markdown"),
        types.Resource(uri="cv://knowledge/playbook.md", name="Vision pipeline playbook", mimeType="text/markdown"),
    ]
    for s in store.list_skills():
        items.append(types.Resource(
            uri=f"cv://skills/{s['name']}/SKILL.md", name=f"Skill: {s['name']}",
            description=s["description"], mimeType="text/markdown",
        ))
    return types.ListResourcesResult(resources=items)


async def _read_resource(ctx: Any, params: types.ReadResourceRequestParams) -> types.ReadResourceResult:
    uri = str(params.uri)
    text: Optional[str] = None
    if uri == "cv://project/AGENTS.md":
        project = store.get_project(_project_id(ctx))
        text = store.render_agents_md(project) if project else None
    elif uri == "cv://knowledge/playbook.md" and agent_config.KNOWLEDGE_FILE.exists():
        text = agent_config.KNOWLEDGE_FILE.read_text(encoding="utf-8")
    else:
        m = re.fullmatch(r"cv://skills/([A-Za-z0-9_-]+)/SKILL\.md", uri)
        if m:
            text = store.read_skill(m.group(1))
    if text is None:
        raise ValueError(f"Unknown resource {uri}")
    return types.ReadResourceResult(contents=[
        types.TextResourceContents(uri=uri, mimeType="text/markdown", text=text)
    ])


server: Server = Server(
    SERVER_NAME,
    version="1.0.0",
    title="Control One CV engineer",
    instructions=INSTRUCTIONS,
    on_list_tools=_list_tools,
    on_call_tool=_call_tool,
    on_list_prompts=_list_prompts,
    on_get_prompt=_get_prompt,
    on_list_resources=_list_resources,
    on_read_resource=_read_resource,
)

# Host / Origin / token checks are done in asgi_app (agent/access.py) instead of
# a fixed allowed-hosts list, so agents can connect by any address of this
# machine (LAN IP, .local name, tunnel) once they present an access token.
session_manager = StreamableHTTPSessionManager(
    app=server,
    security_settings=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


@contextlib.asynccontextmanager
async def lifespan() -> AsyncIterator[None]:
    async with session_manager.run():
        yield


async def _send_json(send: Any, status: int, payload: Dict[str, Any]) -> None:
    body = json.dumps(payload).encode()
    headers = [(b"content-type", b"application/json")]
    if status == 401:
        headers.append((b"www-authenticate", b'Bearer realm="cv"'))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


async def asgi_app(scope: Dict[str, Any], receive: Any, send: Any) -> None:
    """Mounted at /mcp: checks the project and token, then hands off to MCP."""
    if scope["type"] != "http":
        return
    m = _PROJECT_RE.search(scope.get("path", ""))
    if not m or not store.get_project(m.group(1)):
        await _send_json(send, 404, {
            "error": "Unknown project. Use /mcp/projects/<project_id>; the Agent "
                     "page shows the exact URL for each project.",
        })
        return
    allowed, status, message, token = access.check_mcp_request(scope, m.group(1))
    if not allowed:
        await _send_json(send, status, {"error": message})
        return
    # Read by _client_and_session to label the session in the activity log.
    scope["cv_token"] = token
    await session_manager.handle_request(scope, receive, send)


def mcp_path(project_id: str) -> str:
    return f"/mcp/projects/{project_id}"


def connection_info(project_id: str) -> Dict[str, Any]:
    """Project-specific part of the Connect panel: MCP path, folder, live sessions.

    The address and token are chosen on the page (see /api/v1/agent/access), and
    the page builds each agent's config from them.
    """
    return {
        "mcpPath": mcp_path(project_id),
        "serverName": SERVER_NAME,
        "projectFolder": str(store.project_dir(project_id).resolve()),
        "toolCount": len(project_tools(project_id)),
        "sessions": [t.model_dump() for t in agent_manager.external_sessions(project_id)],
        "skills": store.list_skills(),
        "playbookSections": [
            ln.lstrip("#").strip()
            for ln in (agent_config.KNOWLEDGE_FILE.read_text(encoding="utf-8").splitlines()
                       if agent_config.KNOWLEDGE_FILE.exists() else [])
            if re.match(r"^## ", ln)
        ],
    }


__all__ = [
    "asgi_app", "connection_info", "external_prompt", "lifespan", "playbook_section",
    "project_tools", "server", "session_manager",
]
