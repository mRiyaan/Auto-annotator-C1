"""Pydantic models for the Claude Code agent API."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

TaskStatus = Literal[
    "queued", "running", "waiting_approval", "completed", "failed", "cancelled"
]

# Dashboard buttons map to these task kinds; "chat" is the free-form box.
TaskKind = Literal["chat", "plan_annotation", "auto_annotate", "review", "pipeline"]


class AgentProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    goal: str = ""
    classes: List[str] = Field(default_factory=list)
    roboflowWorkspace: str = ""
    roboflowProject: str = ""


class AgentProjectUpdate(BaseModel):
    name: Optional[str] = Field(default=None, min_length=1, max_length=120)
    goal: Optional[str] = None
    classes: Optional[List[str]] = None
    roboflowWorkspace: Optional[str] = None
    roboflowProject: Optional[str] = None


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
