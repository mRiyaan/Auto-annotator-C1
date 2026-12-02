export type AgentTaskStatus =
  | "queued"
  | "running"
  | "waiting_approval"
  | "completed"
  | "failed"
  | "cancelled";

export type AgentTaskKind =
  | "chat"
  | "plan_annotation"
  | "auto_annotate"
  | "review";

export interface AgentProject {
  id: string;
  name: string;
  goal: string;
  classes: string[];
  roboflowWorkspace: string;
  roboflowProject: string;
  createdAtIso: string;
  updatedAtIso: string;
  sessionId?: string | null;
}

export interface AgentProjectInput {
  name: string;
  goal: string;
  classes: string[];
  roboflowWorkspace: string;
  roboflowProject: string;
}

export interface AgentApproval {
  approvalId: string;
  taskId: string;
  tool: string;
  label: string;
  summary: string;
  input: Record<string, unknown>;
  createdAtIso: string;
}

export interface AgentProjectDetail {
  project: AgentProject;
  roboflowConnected: boolean;
  pendingApprovals: AgentApproval[];
}

export interface AgentTask {
  id: string;
  projectId: string;
  kind: AgentTaskKind;
  title: string;
  status: AgentTaskStatus;
  createdAtIso: string;
  finishedAtIso?: string | null;
  resultText?: string | null;
  errorMessage?: string | null;
  costUsd?: number | null;
  numTurns?: number | null;
}

export interface AgentEvent {
  seq: number;
  atIso: string;
  taskId: string;
  type:
    | "user"
    | "status"
    | "assistant"
    | "tool_call"
    | "tool_result"
    | "approval_required"
    | "approval_resolved"
    | "progress"
    | "job"
    | "page"
    | "memory"
    | "info"
    | "result"
    | "error";
  text?: string;
  status?: AgentTaskStatus;
  task?: AgentTask;
  tool?: string;
  toolUseId?: string;
  input?: Record<string, unknown>;
  isError?: boolean;
  approvalId?: string;
  approved?: boolean;
  summary?: string;
  jobId?: string;
  page?: "verify" | "edit";
  url?: string;
  label?: string;
}

export interface AgentStatus {
  available: boolean;
  sdkVersion?: string | null;
  model: string;
  message: string;
}

export interface AgentMemory {
  runs: Array<Record<string, unknown>>;
  whatWorked: string;
  whatFailed: string;
}

export const TERMINAL_TASK_STATES: AgentTaskStatus[] = [
  "completed",
  "failed",
  "cancelled",
];

async function req<T>(
  baseUrl: string,
  path: string,
  init?: RequestInit
): Promise<T> {
  const res = await fetch(`${baseUrl}/api/v1/agent${path}`, {
    ...init,
    headers: {
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
      ...(init?.headers ?? {}),
    },
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) detail = String(body.detail);
    } catch {
      /* keep status text */
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const agentApi = {
  status: (b: string) => req<AgentStatus>(b, "/status"),
  listProjects: (b: string) => req<AgentProject[]>(b, "/projects"),
  createProject: (b: string, body: AgentProjectInput) =>
    req<AgentProject>(b, "/projects", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  getProject: (b: string, id: string) =>
    req<AgentProjectDetail>(b, `/projects/${id}`),
  updateProject: (b: string, id: string, body: Partial<AgentProjectInput>) =>
    req<AgentProject>(b, `/projects/${id}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  deleteProject: (b: string, id: string) =>
    req<{ deleted: boolean }>(b, `/projects/${id}`, { method: "DELETE" }),
  setRoboflowKey: (b: string, id: string, apiKey: string) =>
    req<{ roboflowConnected: boolean }>(b, `/projects/${id}/roboflow-key`, {
      method: "POST",
      body: JSON.stringify({ apiKey }),
    }),
  clearHistory: (b: string, id: string, includeMemory: boolean) =>
    req<{ removedTasks: number; memoryCleared: boolean }>(
      b,
      `/projects/${id}/history?memory=${includeMemory ? "true" : "false"}`,
      { method: "DELETE" }
    ),
  memory: (b: string, id: string) =>
    req<AgentMemory>(b, `/projects/${id}/memory`),
  listTasks: (b: string, id: string) =>
    req<AgentTask[]>(b, `/projects/${id}/tasks`),
  createTask: (
    b: string,
    id: string,
    body: {
      kind: AgentTaskKind;
      message?: string;
      params?: Record<string, unknown>;
      roboflowApiKey?: string;
    }
  ) =>
    req<AgentTask>(b, `/projects/${id}/tasks`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
  cancelTask: (b: string, taskId: string) =>
    req<AgentTask>(b, `/tasks/${taskId}/cancel`, { method: "POST" }),
  decideApproval: (
    b: string,
    approvalId: string,
    approve: boolean,
    message = ""
  ) =>
    req<{ ok: boolean }>(b, `/approvals/${approvalId}`, {
      method: "POST",
      body: JSON.stringify({ approve, message }),
    }),
  streamUrl: (b: string, taskId: string) =>
    `${b}/api/v1/agent/tasks/${taskId}/stream`,
};
