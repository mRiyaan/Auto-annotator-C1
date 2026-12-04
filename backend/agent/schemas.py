"""Pydantic models for the Claude Code agent API."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

TaskStatus = Literal[
    "queued", "running", "waiting_approval", "completed", "failed", "cancelled"
]

# Dashboard buttons map to these task kinds; "chat" is the free-form box.
# "external" is the activity of an outside agent connected over MCP.
TaskKind = Literal["chat", "plan_annotation", "auto_annotate", "review", "pipeline", "external"]

# Which agent drives the project. "claude-code" runs inside the backend; the
# others connect to the MCP gateway (/mcp/projects/<id>) from their own app.
AgentClient = Literal["claude-code", "antigravity", "claude-code-cli", "copilot", "other"]


class AgentProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    goal: str = ""
    classes: List[str] = Field(default_factory=list)
    roboflowWorkspace: str = ""
    roboflowProject: str = ""
    agentClient: AgentClient = "claude-code"


class AgentProjectUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    goal: Optional[str] = None
    classes: Optional[List[str]] = None
    roboflowWorkspace: Optional[str] = None
    roboflowProject: Optional[str] = None
    agentClient: Optional[AgentClient] = None


class AgentProject(AgentProjectCreate):
    id: str
    createdAtIso: str
    updatedAtIso: str
    sessionId: Optional[str] = None


class AgentTaskCreate(BaseModel):
    kind: TaskKind = "chat"
    message: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)
    # Held in memory for this project only; never persisted or sent to the model.
    roboflowApiKey: Optional[str] = None


class AgentTask(BaseModel):
    id: str
    projectId: str
    kind: TaskKind
    title: str
    status: TaskStatus = "queued"
    createdAtIso: str
    finishedAtIso: Optional[str] = None
    resultText: Optional[str] = None
    errorMessage: Optional[str] = None
    costUsd: Optional[float] = None
    numTurns: Optional[int] = None
    # Agent that ran the task: "claude-code" (built in) or the MCP client's name.
    client: Optional[str] = None
    lastActivityIso: Optional[str] = None


class AgentPromptRequest(BaseModel):
    kind: TaskKind = "chat"
    message: str = ""
    params: Dict[str, Any] = Field(default_factory=dict)


class ApprovalDecision(BaseModel):
    approve: bool
    message: str = ""


class AgentStatusResponse(BaseModel):
    available: bool
    sdkVersion: Optional[str] = None
    model: str
    message: str = ""


class AgentMemoryResponse(BaseModel):
    runs: List[Dict[str, Any]]
    whatWorked: str
    whatFailed: str


class AccessTokenCreate(BaseModel):
    name: str = Field(default="", max_length=80)
    client: str = "antigravity"
    # Empty: every project.
    projectIds: List[str] = Field(default_factory=list)


class AccessSettingsUpdate(BaseModel):
    requireTokenLocal: Optional[bool] = None
    publicBaseUrl: Optional[str] = Field(default=None, max_length=300)


class AccessTest(BaseModel):
    baseUrl: str
    projectId: str
    token: str = ""
