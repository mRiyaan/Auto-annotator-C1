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
  | "review"
  | "pipeline"
  | "external";

/** Which agent drives a project. "claude-code" runs inside the backend; the
 * others connect to the MCP gateway at /mcp/projects/<id>. */
export type AgentClient =
  | "claude-code"
  | "antigravity"
  | "claude-code-cli"
  | "copilot"
  | "other";

export const AGENT_CLIENTS: {
  id: AgentClient;
  label: string;
  hint: string;
  builtIn: boolean;
}[] = [
  {
    id: "claude-code",
    label: "Claude Code",
    hint: "Runs inside this backend. Buttons start tasks directly.",
    builtIn: true,
  },
  {
    id: "antigravity",
    label: "Antigravity",
    hint: "Google Antigravity connects to the cv MCP server.",
    builtIn: false,
  },
  {
    id: "claude-code-cli",
    label: "Claude Code CLI",
    hint: "Your own Claude Code terminal session connects over MCP.",
    builtIn: false,
  },
  {
    id: "copilot",
    label: "Copilot",
    hint: "GitHub Copilot agent mode in VS Code connects over MCP.",
    builtIn: false,
  },
  {
    id: "other",
    label: "Other MCP agent",
    hint: "Codex, Cursor, Gemini CLI or any Streamable HTTP MCP client.",
    builtIn: false,
  },
];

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
  agentClient?: AgentClient;
}

export interface AgentProjectInput {
  name: string;
  goal: string;
  classes: string[];
  roboflowWorkspace: string;
  roboflowProject: string;
  agentClient?: AgentClient;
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
  client?: string | null;
  lastActivityIso?: string | null;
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
    | "pipeline"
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
  page?: "verify" | "edit" | "file";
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
  connection: (b: string, id: string) =>
    req<AgentConnection>(b, `/projects/${id}/connection`),
  access: (b: string) => req<AgentAccess>(b, "/access"),
  createToken: (
    b: string,
    body: { name: string; client: AgentClient; projectIds: string[] }
  ) =>
    req<{ token: string; record: AccessToken }>(b, "/access/tokens", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  revokeToken: (b: string, id: string) =>
    req<{ revoked: boolean }>(b, `/access/tokens/${id}`, { method: "DELETE" }),
  updateAccessSettings: (b: string, body: Partial<AccessSettings>) =>
    req<AccessSettings>(b, "/access/settings", {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
  testAccess: (b: string, body: { baseUrl: string; projectId: string; token: string }) =>
    req<{ ok: boolean; status: number | null; message: string }>(b, "/access/test", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  prompt: (
    b: string,
    id: string,
    body: { kind: AgentTaskKind; message?: string; params?: Record<string, unknown> }
  ) =>
    req<{ title: string; prompt: string }>(b, `/projects/${id}/prompt`, {
      method: "POST",
      body: JSON.stringify(body),
    }),
};

/** Project part of an outside agent's connection (MCP gateway). */
export interface AgentConnection {
  mcpPath: string;
  serverName: string;
  projectFolder: string;
  toolCount: number;
  sessions: AgentTask[];
  skills: { name: string; description: string }[];
  playbookSections: string[];
}

// ---- data → model → edge pipeline ------------------------------------------

export type PipelineStageState = "done" | "next" | "running" | "todo";

export interface PipelineStage {
  key: string;
  label: string;
  help: string;
  state: PipelineStageState;
  done: boolean;
  skipped?: boolean;
  detail: string;
}

export interface PipelineClip {
  clipId: string;
  camera?: string;
  durationSec?: number;
  width?: number;
  height?: number;
  fps?: number;
  problem?: string | null;
  duplicateOf?: string | null;
  thumb?: string | null;
  decision: "keep" | "exclude" | "pending" | "eval_only";
  reason: string;
  holdout: boolean;
  framesExtracted: number;
}

export interface PipelineTask {
  id: string;
  kind: string;
  status: string;
  progress: number;
  stage: string;
  error?: string | null;
  params?: Record<string, unknown>;
  result?: Record<string, unknown> | null;
  live?: Record<string, number>;
  createdAtIso: string;
}

export interface PipelineSet {
  name: string;
  version: number;
  frames: Record<string, number>;
  boxes: Record<string, Record<string, number>>;
  leaksRemoved: number;
  warnings: string[];
  createdAtIso: string;
}

export interface PipelineEval {
  name: string;
  overall?: Record<string, number>;
  delta?: Record<string, number> | null;
  beatsBaseline?: boolean | null;
  regressions?: string[] | null;
  bestF1Threshold?: Record<string, number> | null;
  errorSheet?: string | null;
}

export interface PipelineRun {
  name: string;
  set?: string;
  baseModel?: string;
  fineTune?: boolean;
  hasBest: boolean;
  isCurrentBest: boolean;
  metrics: Record<string, number | string>;
  evals: PipelineEval[];
}

export interface PipelineExport {
  name: string;
  onnx?: string | null;
  agreement?: number | null;
  agreementOk?: boolean | null;
  calibration: string[];
  files: string[];
  hef: boolean;
}

export interface PipelineMeta {
  labelRule: string;
  classOrder: string[];
  holdoutClips: string[];
  deployConf: number;
  deployIou: number;
  imgsz: number;
  currentBestRun?: string | null;
}

export interface PipelineStatus {
  projectId: string;
  dataDir: string;
  meta: PipelineMeta;
  stages: PipelineStage[];
  next: string | null;
  clips: PipelineClip[];
  frames: { total: number; used: number; unused: number; clips: number };
  verify: { jobs: number; accepted: number; rejected: number; pending: number; total: number; jobIds: string[] };
  sets: PipelineSet[];
  runs: PipelineRun[];
  exports: PipelineExport[];
  mined: number;
  tasks: PipelineTask[];
  contactSheet?: string | null;
}

async function preq<T>(baseUrl: string, path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${baseUrl}/api/v1/pipeline${path}`, {
    ...init,
    headers: { ...(init?.body ? { "Content-Type": "application/json" } : {}), ...(init?.headers ?? {}) },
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

export const pipelineApi = {
  status: (b: string, id: string) => preq<PipelineStatus>(b, `/projects/${id}/status`),
  updateSettings: (b: string, id: string, body: Partial<PipelineMeta>) =>
    preq<PipelineMeta>(b, `/projects/${id}/settings`, { method: "PATCH", body: JSON.stringify(body) }),
  reviewClips: (b: string, id: string, clipIds: string[], decision: string, reason = "set in dashboard") =>
    preq(b, `/projects/${id}/clips/review`, {
      method: "POST",
      body: JSON.stringify({ clipIds, decision, reason }),
    }),
  setHoldout: (b: string, id: string, clipIds: string[], holdout: boolean) =>
    preq(b, `/projects/${id}/clips/holdout`, { method: "POST", body: JSON.stringify({ clipIds, holdout }) }),
  cancelTask: (b: string, id: string, taskId: string) =>
    preq(b, `/projects/${id}/tasks/${taskId}/cancel`, { method: "POST" }),
  fileUrl: (b: string, id: string, rel: string) =>
    `${b}/api/v1/pipeline/projects/${id}/files/${rel.split("/").map(encodeURIComponent).join("/")}`,
};

// ---- agent access (MCP tokens, addresses) -----------------------------------

export interface AccessToken {
  id: string;
  name: string;
  client: AgentClient;
  projects: string[];
  prefix: string;
  createdAtIso: string;
  lastUsedIso?: string | null;
  lastUsedFrom?: string | null;
}

export interface AccessSettings {
  requireTokenLocal: boolean;
  publicBaseUrl: string;
}

export interface AccessBaseUrl {
  url: string;
  label: string;
  scope: "local" | "remote";
  reachable: boolean;
}

export interface AgentAccess {
  /** False when this page is opened from another device: view only. */
  canManage: boolean;
  settings: AccessSettings;
  bind: { host: string; port: number; allInterfaces: boolean; localOnly: boolean };
  hostname: string;
  baseUrls: AccessBaseUrl[];
  tokens: AccessToken[];
  envTokenSet: boolean;
  builtInAuth: string;
}
