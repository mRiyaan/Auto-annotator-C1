"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import Link from "next/link";
import {
  Bot,
  Brain,
  Check,
  ChevronRight,
  CircleAlert,
  ClipboardCheck,
  ExternalLink,
  FileText,
  Loader2,
  Plus,
  RefreshCw,
  Send,
  ShieldAlert,
  Sparkles,
  Square,
  PenTool,
  Trash2,
  Wand2,
  Wrench,
  X,
} from "lucide-react";
import { useWorkbench } from "@/lib/workbench-store";
import { useAutoAnnotate } from "@/features/auto-annotate/store";
import {
  AGENT_CLIENTS,
  agentApi,
  TERMINAL_TASK_STATES,
  type AgentClient,
  type AgentEvent,
  type AgentMemory,
  type AgentProject,
  type AgentProjectInput,
  type AgentStatus,
  type AgentTask,
  type AgentTaskKind,
} from "./api";
import { PipelinePanel } from "./PipelinePanel";
import { AgentConnectPanel } from "./AgentConnectPanel";

const LAST_PROJECT_KEY = "c1_agent_last_project_v1";

const BTN =
  "inline-flex items-center justify-center gap-2 rounded-full border border-[#303035] bg-[#141416] px-3.5 py-2 text-xs font-medium text-[#D4D4D8] transition-colors hover:border-white/35 hover:text-white disabled:cursor-not-allowed disabled:opacity-40";
const BTN_PRIMARY =
  "inline-flex items-center justify-center gap-2 rounded-full border border-[#F2853F]/60 bg-[#F2853F]/15 px-3.5 py-2 text-xs font-medium text-[#F2853F] transition-colors hover:bg-[#F2853F]/25 disabled:cursor-not-allowed disabled:opacity-40";
const INPUT =
  "w-full rounded-lg border border-[#303035] bg-[#0F0F12] px-3 py-2 text-sm text-white placeholder:text-[#5A5A60] focus:border-[#F2853F]/60 focus:outline-none";
const LABEL = "mb-1 block text-[11px] font-medium uppercase tracking-wider text-[#8A8A8E]";

const EMPTY_FORM: AgentProjectInput = {
  name: "",
  goal: "",
  classes: [],
  roboflowWorkspace: "",
  roboflowProject: "",
};

function statusTone(status: AgentTask["status"]): string {
  switch (status) {
    case "running":
      return "text-[#F2853F] border-[#F2853F]/40 bg-[#F2853F]/10";
    case "waiting_approval":
      return "text-amber-300 border-amber-300/40 bg-amber-300/10";
    case "completed":
      return "text-emerald-300 border-emerald-300/30 bg-emerald-300/10";
    case "failed":
      return "text-red-300 border-red-300/30 bg-red-300/10";
    default:
      return "text-[#A1A1AA] border-[#303035] bg-[#1A1A1E]";
  }
}

function shortTool(name?: string): string {
  if (!name) return "tool";
  return name.replace(/^mcp__cv__/, "cv.");
}

function timeOf(iso?: string | null): string {
  if (!iso) return "";
  try {
    return new Date(iso).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "";
  }
}

// ---------------------------------------------------------------------------

export function AgentView() {
  const { backendUrl } = useWorkbench();
  const aa = useAutoAnnotate();

  const [status, setStatus] = useState<AgentStatus | null>(null);
  const [statusError, setStatusError] = useState<string | null>(null);
  const [projects, setProjects] = useState<AgentProject[]>([]);
  const [projectId, setProjectId] = useState<string>("");
  const [roboflowConnected, setRoboflowConnected] = useState(false);
  const [form, setForm] = useState<AgentProjectInput>(EMPTY_FORM);
  const [classesText, setClassesText] = useState("");
  const [creating, setCreating] = useState(false);
  const [savingProject, setSavingProject] = useState(false);
  const [keyInput, setKeyInput] = useState("");

  const [tasks, setTasks] = useState<AgentTask[]>([]);
  const [taskId, setTaskId] = useState<string>("");
  const [events, setEvents] = useState<AgentEvent[]>([]);
  const [memory, setMemory] = useState<AgentMemory | null>(null);

  const [chat, setChat] = useState("");
  const [maxImages, setMaxImages] = useState(50);
  const [fetchScope, setFetchScope] = useState("unannotated");
  const [jobId, setJobId] = useState("");
  const [busy, setBusy] = useState(false);
  const [leftTab, setLeftTab] = useState<"pipeline" | "annotate" | "memory">("pipeline");
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const logEndRef = useRef<HTMLDivElement | null>(null);
  const esRef = useRef<EventSource | null>(null);

  const project = useMemo(
    () => projects.find((p) => p.id === projectId) ?? null,
    [projects, projectId]
  );
  const activeTask = useMemo(
    () => tasks.find((t) => t.id === taskId) ?? null,
    [tasks, taskId]
  );
  const agentClient: AgentClient = project?.agentClient ?? "claude-code";
  const external = agentClient !== "claude-code";
  const clientLabel = AGENT_CLIENTS.find((c) => c.id === agentClient)?.label ?? "your agent";
  const isActive = !!activeTask && !TERMINAL_TASK_STATES.includes(activeTask.status);
  const anyActive = tasks.some((t) => !TERMINAL_TASK_STATES.includes(t.status));
  const recentJobs = aa.jobs.slice(0, 15);

  // ---- loading ------------------------------------------------------------

  const loadProjects = useCallback(async () => {
    try {
      const [st, list] = await Promise.all([
        agentApi.status(backendUrl),
        agentApi.listProjects(backendUrl),
      ]);
      setStatus(st);
      setStatusError(null);
      setProjects(list);
      setProjectId((cur) => {
        if (cur && list.some((p) => p.id === cur)) return cur;
        const saved =
          typeof window !== "undefined" ? window.localStorage.getItem(LAST_PROJECT_KEY) : null;
        if (saved && list.some((p) => p.id === saved)) return saved;
        return list[0]?.id ?? "";
      });
    } catch (e) {
      setStatusError(e instanceof Error ? e.message : String(e));
    }
  }, [backendUrl]);

  const loadProjectState = useCallback(
    async (pid: string) => {
      if (!pid) return;
      try {
        const [detail, list, mem] = await Promise.all([
          agentApi.getProject(backendUrl, pid),
          agentApi.listTasks(backendUrl, pid),
          agentApi.memory(backendUrl, pid),
        ]);
        setRoboflowConnected(detail.roboflowConnected);
        setTasks(list);
        setMemory(mem);
        setTaskId((cur) => (cur && list.some((t) => t.id === cur) ? cur : list[0]?.id ?? ""));
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    },
    [backendUrl]
  );

  useEffect(() => {
    void loadProjects();
  }, [loadProjects]);

  useEffect(() => {
    if (!projectId) {
      setTasks([]);
      setTaskId("");
      setEvents([]);
      setMemory(null);
      return;
    }
    window.localStorage.setItem(LAST_PROJECT_KEY, projectId);
    setTaskId("");
    setEvents([]);
    void loadProjectState(projectId);
  }, [projectId, loadProjectState]);

  useEffect(() => {
    if (project) {
      setForm({
        name: project.name,
        goal: project.goal,
        classes: project.classes,
        roboflowWorkspace: project.roboflowWorkspace,
        roboflowProject: project.roboflowProject,
      });
      setClassesText(project.classes.join(", "));
    }
  }, [project]);

  // ---- live stream of the selected task --------------------------------------

  useEffect(() => {
    esRef.current?.close();
    esRef.current = null;
    setEvents([]);
    if (!taskId) return;
    const es = new EventSource(agentApi.streamUrl(backendUrl, taskId));
    esRef.current = es;
    es.onmessage = (msg) => {
      let ev: AgentEvent;
      try {
        ev = JSON.parse(msg.data) as AgentEvent;
      } catch {
        return;
      }
      setEvents((prev) => (prev.some((p) => p.seq === ev.seq) ? prev : [...prev, ev]));
      if (ev.type === "status" && ev.task) {
        const t = ev.task;
        setTasks((prev) => prev.map((p) => (p.id === t.id ? t : p)));
        if (TERMINAL_TASK_STATES.includes(t.status) && projectId) {
          void agentApi.memory(backendUrl, projectId).then(setMemory).catch(() => {});
          void aa.refreshJobs();
        }
      }
      if (ev.type === "job") void aa.refreshJobs();
    };
    es.onerror = () => {
      // The server closes the stream when the task ends; don't reconnect then.
      es.close();
    };
    return () => es.close();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [taskId, backendUrl]);

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [events.length]);

  // ---- actions --------------------------------------------------------------

  const parseClasses = (txt: string) =>
    txt
      .split(",")
      .map((c) => c.trim())
      .filter(Boolean);

  const createProject = async () => {
    setBusy(true);
    setError(null);
    try {
      const p = await agentApi.createProject(backendUrl, {
        ...form,
        classes: parseClasses(classesText),
      });
      setCreating(false);
      await loadProjects();
      setProjectId(p.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const saveProject = async () => {
    if (!project) return;
    setSavingProject(true);
    setError(null);
    try {
      const p = await agentApi.updateProject(backendUrl, project.id, {
        ...form,
        classes: parseClasses(classesText),
      });
      setProjects((prev) => prev.map((x) => (x.id === p.id ? p : x)));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSavingProject(false);
    }
  };

  const connectRoboflow = async (key: string) => {
    if (!project || !key.trim()) return;
    try {
      const res = await agentApi.setRoboflowKey(backendUrl, project.id, key.trim());
      setRoboflowConnected(res.roboflowConnected);
      setKeyInput("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const selectClient = async (client: AgentClient) => {
    if (!project || client === agentClient) return;
    setError(null);
    setNotice(null);
    try {
      const p = await agentApi.updateProject(backendUrl, project.id, { agentClient: client });
      if (p.agentClient !== client) {
        // An older backend drops the unknown field and keeps the old agent.
        setError("Could not switch agents: The backend is running code from before the MCP gateway. Restart it (stop uvicorn and start it again from backend/), then reload this page.");
        return;
      }
      setProjects((prev) => prev.map((x) => (x.id === p.id ? p : x)));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  // A new external MCP session (e.g. Antigravity's first tool call) shows up
  // in the task list and opens in the activity log.
  const knownSessions = useRef<string>("");
  const onSessions = useCallback(
    (sessions: AgentTask[]) => {
      const ids = sessions.map((s) => s.id).sort().join(",");
      if (ids === knownSessions.current) return;
      const fresh = sessions.find((s) => !knownSessions.current.split(",").includes(s.id));
      knownSessions.current = ids;
      if (!projectId) return;
      void agentApi.listTasks(backendUrl, projectId).then((list) => {
        setTasks(list);
        if (fresh) setTaskId(fresh.id);
      });
    },
    [backendUrl, projectId]
  );

  /** With an external agent, a dashboard action becomes a prompt to paste there. */
  const copyPrompt = async (
    kind: AgentTaskKind,
    message: string,
    params: Record<string, unknown>
  ) => {
    if (!project) return;
    if (!roboflowConnected && aa.apiKey) {
      // The cv tools use the key held by the backend; the agent never sees it.
      const res = await agentApi.setRoboflowKey(backendUrl, project.id, aa.apiKey);
      setRoboflowConnected(res.roboflowConnected);
    }
    const { title, prompt } = await agentApi.prompt(backendUrl, project.id, { kind, message, params });
    try {
      await navigator.clipboard.writeText(prompt);
      setNotice(`“${title}” prompt copied. Paste it into ${clientLabel}; its activity shows up here.`);
    } catch {
      window.prompt(`Copy this prompt into ${clientLabel}:`, prompt);
    }
    if (kind === "chat") setChat("");
  };

  const runTask = async (
    kind: AgentTaskKind,
    message = "",
    params: Record<string, unknown> = {}
  ) => {
    if (!project) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    if (external) {
      try {
        await copyPrompt(kind, message, params);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setBusy(false);
      }
      return;
    }
    try {
      const task = await agentApi.createTask(backendUrl, project.id, {
        kind,
        message,
        params,
        // Lets the agent use the key already entered on the Auto-Annotate page.
        roboflowApiKey: !roboflowConnected && aa.apiKey ? aa.apiKey : undefined,
      });
      if (!roboflowConnected && aa.apiKey) setRoboflowConnected(true);
      setTasks((prev) => [task, ...prev]);
      setTaskId(task.id);
      if (kind === "chat") setChat("");
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const clearHistory = async () => {
    if (!project) return;
    const includeMemory = window.confirm(
      "Clear this project's agent history?\n\nThis deletes all task logs and starts a fresh agent session.\n\nPress OK to ALSO clear the project memory (runs, what worked, what failed), or Cancel to choose history only."
    );
    if (!includeMemory && !window.confirm("Clear task history only and keep the project memory?")) {
      return;
    }
    setError(null);
    try {
      await agentApi.clearHistory(backendUrl, project.id, includeMemory);
      setTasks([]);
      setTaskId("");
      setEvents([]);
      await loadProjectState(project.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const decide = async (approvalId: string, approve: boolean) => {
    try {
      await agentApi.decideApproval(backendUrl, approvalId, approve);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const cancelActive = async () => {
    if (!activeTask) return;
    try {
      await agentApi.cancelTask(backendUrl, activeTask.id);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const resolvedApprovals = useMemo(() => {
    const m = new Map<string, boolean>();
    for (const e of events) {
      if (e.type === "approval_resolved" && e.approvalId) m.set(e.approvalId, !!e.approved);
    }
    return m;
  }, [events]);

  // ---- render -----------------------------------------------------------------

  const agentReady = !!status?.available;
  const canRun = (external || agentReady) && !!project && !busy;

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-end justify-between gap-4 border-b border-[#1E1E22] pb-5">
        <div>
          <p className="c1-kicker">01 / CV-ENGINEER AGENT · ANY MCP AGENT</p>
          <h1 className="mt-1.5 text-2xl font-semibold tracking-tight text-white">
            CV-Engineer Agent
          </h1>
          <p className="mt-1 max-w-3xl text-sm text-[#A1A1AA]">
            Claude Code, Antigravity or any MCP agent runs the vision pipeline for you, from video intake
            and pre-labelling through dataset build, training, evaluation and edge export,
            following the project playbook. It links you to the frames to check in Verify
            &amp; Edit, and anything long or irreversible waits for your approval.
          </p>
        </div>
        <div className="flex items-center gap-2.5">
          <span
            className={`inline-flex items-center gap-2 rounded-full border px-3 py-1.5 text-xs ${
              agentReady || external
                ? "border-emerald-300/30 bg-emerald-300/10 text-emerald-300"
                : "border-red-300/30 bg-red-300/10 text-red-300"
            }`}
          >
            <Bot className="h-3.5 w-3.5" />
            {statusError
              ? "Backend unreachable"
              : external
                ? `${clientLabel} · cv MCP server`
                : agentReady
                ? `Agent ready · ${status?.model}`
                : status?.message ?? "Checking…"}
          </span>
          <button type="button" className={BTN} onClick={() => void loadProjects()}>
            <RefreshCw className="h-3.5 w-3.5" />
            Refresh
          </button>
        </div>
      </div>

      {error && (
        <div className="flex items-start justify-between gap-3 rounded-lg border border-red-400/30 bg-red-400/10 px-4 py-3 text-sm text-red-200">
          <span className="flex items-start gap-2">
            <CircleAlert className="mt-0.5 h-4 w-4 shrink-0" />
            {error}
          </span>
          <button type="button" onClick={() => setError(null)} aria-label="Dismiss">
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      {notice && (
        <div className="flex items-start justify-between gap-3 rounded-lg border border-emerald-300/30 bg-emerald-300/10 px-4 py-3 text-sm text-emerald-200">
          <span className="flex items-start gap-2">
            <Check className="mt-0.5 h-4 w-4 shrink-0" />
            {notice}
          </span>
          <button type="button" onClick={() => setNotice(null)} aria-label="Dismiss">
            <X className="h-4 w-4" />
          </button>
        </div>
      )}

      {project && !creating && (
        <AgentConnectPanel
          backendUrl={backendUrl}
          projectId={project.id}
          client={agentClient}
          builtInReady={agentReady}
          onSelect={(c) => void selectClient(c)}
          onSessions={onSessions}
        />
      )}

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left column */}
        <div className="space-y-6 xl:col-span-4">
          {/* Project */}
          <section className="c1-card p-5">
            <div className="mb-4 flex items-center justify-between">
              <div>
                <p className="c1-kicker">Project</p>
                <h2 className="mt-1 text-base font-medium text-white">
                  {creating ? "New project" : project?.name ?? "No project yet"}
                </h2>
              </div>
              {!creating && (
                <button
                  type="button"
                  className={BTN}
                  onClick={() => {
                    setCreating(true);
                    setForm({
                      ...EMPTY_FORM,
                      roboflowWorkspace: aa.workspaceSlug,
                      roboflowProject: aa.projectSlug,
                    });
                    setClassesText("");
                  }}
                >
                  <Plus className="h-3.5 w-3.5" />
                  New
                </button>
              )}
            </div>

            {!creating && projects.length > 1 && (
              <select
                className={`${INPUT} mb-4`}
                value={projectId}
                onChange={(e) => setProjectId(e.target.value)}
              >
                {projects.map((p) => (
                  <option key={p.id} value={p.id}>
                    {p.name}
                  </option>
                ))}
              </select>
            )}

            {(creating || project) && (
              <div className="space-y-3">
                <div>
                  <label className={LABEL}>Name</label>
                  <input
                    className={INPUT}
                    value={form.name}
                    onChange={(e) => setForm({ ...form, name: e.target.value })}
                    placeholder="Site safety PPE"
                  />
                </div>
                <div>
                  <label className={LABEL}>Goal</label>
                  <textarea
                    className={`${INPUT} min-h-[64px]`}
                    value={form.goal}
                    onChange={(e) => setForm({ ...form, goal: e.target.value })}
                    placeholder="Detect helmets and vests on construction workers, mAP50 ≥ 0.85"
                  />
                </div>
                <div>
                  <label className={LABEL}>Target classes (comma-separated)</label>
                  <input
                    className={INPUT}
                    value={classesText}
                    onChange={(e) => setClassesText(e.target.value)}
                    placeholder="helmet, vest, person"
                  />
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div>
                    <label className={LABEL}>Roboflow workspace</label>
                    <input
                      className={INPUT}
                      value={form.roboflowWorkspace}
                      onChange={(e) => setForm({ ...form, roboflowWorkspace: e.target.value })}
                    />
                  </div>
                  <div>
                    <label className={LABEL}>Roboflow project</label>
                    <input
                      className={INPUT}
                      value={form.roboflowProject}
                      onChange={(e) => setForm({ ...form, roboflowProject: e.target.value })}
                    />
                  </div>
                </div>
                <div className="flex justify-end gap-2 pt-1">
                  {creating ? (
                    <>
                      {projects.length > 0 && (
                        <button type="button" className={BTN} onClick={() => setCreating(false)}>
                          Cancel
                        </button>
                      )}
                      <button
                        type="button"
                        className={BTN_PRIMARY}
                        disabled={!form.name.trim() || busy}
                        onClick={() => void createProject()}
                      >
                        Create project
                      </button>
                    </>
                  ) : (
                    <button
                      type="button"
                      className={BTN}
                      disabled={savingProject}
                      onClick={() => void saveProject()}
                    >
                      {savingProject ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Check className="h-3.5 w-3.5" />}
                      Save
                    </button>
                  )}
                </div>
              </div>
            )}

            {!creating && !project && (
              <button
                type="button"
                className={`${BTN_PRIMARY} w-full`}
                onClick={() => {
                  setCreating(true);
                  setForm({
                    ...EMPTY_FORM,
                    roboflowWorkspace: aa.workspaceSlug,
                    roboflowProject: aa.projectSlug,
                  });
                }}
              >
                <Plus className="h-3.5 w-3.5" />
                Create your first agent project
              </button>
            )}
          </section>

          {/* Roboflow key */}
          {project && !creating && (
            <section className="c1-card p-5">
              <p className="c1-kicker">Roboflow connection</p>
              {roboflowConnected ? (
                <p className="mt-2 flex items-center gap-2 text-sm text-emerald-300">
                  <Check className="h-4 w-4" />
                  Connected. The key stays in backend memory and is never shown to the agent.
                </p>
              ) : (
                <div className="mt-3 space-y-2">
                  {aa.apiKey ? (
                    <button
                      type="button"
                      className={`${BTN} w-full`}
                      onClick={() => void connectRoboflow(aa.apiKey)}
                    >
                      Use the key from Auto-Annotate
                    </button>
                  ) : null}
                  <div className="flex gap-2">
                    <input
                      type="password"
                      className={INPUT}
                      value={keyInput}
                      onChange={(e) => setKeyInput(e.target.value)}
                      placeholder="Roboflow private API key"
                    />
                    <button
                      type="button"
                      className={BTN}
                      disabled={!keyInput.trim()}
                      onClick={() => void connectRoboflow(keyInput)}
                    >
                      Connect
                    </button>
                  </div>
                  <p className="text-xs text-[#8A8A8E]">
                    Needed for annotate and push actions. Not saved to disk; reconnect after a
                    backend restart, or set ROBOFLOW_API_KEY in backend/.env.
                  </p>
                </div>
              )}
            </section>
          )}

          {/* Left tabs */}
          {project && !creating && (
            <div className="flex gap-1 rounded-full border border-[#1E1E22] bg-[#0D0D10] p-1">
              {(
                [
                  ["pipeline", "Pipeline"],
                  ["annotate", "Annotate"],
                  ["memory", "Memory"],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  onClick={() => setLeftTab(key)}
                  className={`flex-1 rounded-full px-3 py-1.5 text-xs font-medium transition-colors ${
                    leftTab === key ? "bg-[#F2853F]/15 text-[#F2853F]" : "text-[#8A8A8E] hover:text-white"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          )}

          {/* Pipeline (KNOWLEDGE.md) */}
          {project && !creating && leftTab === "pipeline" && (
            <PipelinePanel
              backendUrl={backendUrl}
              projectId={project.id}
              canRun={canRun}
              onRunStep={(step, params = {}) => void runTask("pipeline", "", { step, ...params })}
            />
          )}

          {/* Actions */}
          {project && !creating && leftTab === "annotate" && (
            <section className="c1-card space-y-4 p-5">
              <p className="c1-kicker">Agent actions</p>

              <button
                type="button"
                className={`${BTN} w-full justify-start`}
                disabled={!canRun}
                onClick={() => void runTask("plan_annotation")}
              >
                <Brain className="h-3.5 w-3.5" />
                Plan the next annotation run
              </button>

              <div className="c1-inset space-y-2 rounded-lg p-3">
                <div className="grid grid-cols-2 gap-2">
                  <div>
                    <label className={LABEL}>Images</label>
                    <input
                      type="number"
                      min={1}
                      max={1000}
                      className={INPUT}
                      value={maxImages}
                      onChange={(e) => setMaxImages(Math.max(1, Number(e.target.value) || 1))}
                    />
                  </div>
                  <div>
                    <label className={LABEL}>Source</label>
                    <select
                      className={INPUT}
                      value={fetchScope}
                      onChange={(e) => setFetchScope(e.target.value)}
                    >
                      <option value="unannotated">Unannotated</option>
                      <option value="annotated">Annotated</option>
                      <option value="all">All images</option>
                    </select>
                  </div>
                </div>
                <button
                  type="button"
                  className={`${BTN_PRIMARY} w-full`}
                  disabled={!canRun}
                  onClick={() => void runTask("auto_annotate", "", { maxImages, fetchScope })}
                >
                  <Wand2 className="h-3.5 w-3.5" />
                  Auto-annotate with the best model
                </button>
              </div>

              <div className="c1-inset space-y-2 rounded-lg p-3">
                <label className={LABEL}>Job</label>
                <select className={INPUT} value={jobId} onChange={(e) => setJobId(e.target.value)}>
                  <option value="">Most recent job</option>
                  {recentJobs.map((j) => (
                    <option key={j.id} value={j.id}>
                      {j.id} · {j.projectSlug} · {j.status}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className={`${BTN} w-full`}
                  disabled={!canRun}
                  onClick={() => void runTask("review", "", jobId ? { jobId } : {})}
                >
                  <ClipboardCheck className="h-3.5 w-3.5" />
                  Review and approve clean batches
                </button>
                <Link
                  href={jobId ? `/verify?job=${encodeURIComponent(jobId)}` : "/verify"}
                  className={`${BTN} w-full`}
                >
                  <PenTool className="h-3.5 w-3.5" />
                  Open in Verify &amp; Edit
                </Link>
              </div>
            </section>
          )}

          {/* Memory */}
          {project && !creating && memory && leftTab === "memory" && (
            <section className="c1-card p-5">
              <div className="mb-3 flex items-center justify-between">
                <p className="c1-kicker">Project memory</p>
                <span className="text-xs text-[#8A8A8E]">{memory.runs.length} entries</span>
              </div>
              <details className="mb-2" open={memory.runs.length > 0}>
                <summary className="cursor-pointer text-sm text-white">Recent runs</summary>
                <ul className="mt-2 max-h-56 space-y-2 overflow-y-auto pr-1">
                  {memory.runs
                    .slice(-12)
                    .reverse()
                    .map((r, i) => (
                      <li key={i} className="c1-inset rounded-md px-3 py-2 text-xs text-[#D4D4D8]">
                        <span className="font-mono text-[#F2853F]">{String(r.type ?? "run")}</span>{" "}
                        <span className="text-[#8A8A8E]">{timeOf(String(r.atIso ?? ""))}</span>
                        <div className="mt-0.5">
                          {String(r.summary ?? r.reason ?? r.jobId ?? "")}
                        </div>
                      </li>
                    ))}
                  {memory.runs.length === 0 && (
                    <li className="text-xs text-[#8A8A8E]">Nothing recorded yet.</li>
                  )}
                </ul>
              </details>
              <details className="mb-2">
                <summary className="cursor-pointer text-sm text-white">What worked</summary>
                <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap text-xs text-[#A1A1AA]">
                  {memory.whatWorked}
                </pre>
              </details>
              <details>
                <summary className="cursor-pointer text-sm text-white">What failed</summary>
                <pre className="mt-2 max-h-48 overflow-auto whitespace-pre-wrap text-xs text-[#A1A1AA]">
                  {memory.whatFailed}
                </pre>
              </details>
            </section>
          )}
        </div>

        {/* Right column: agent panel */}
        <div className="xl:col-span-8">
          <section className="c1-card flex h-[calc(100vh-220px)] min-h-[560px] flex-col">
            {/* Task tabs */}
            <div className="flex items-center gap-2 border-b border-[#1E1E22] px-4 py-3">
              <div className="flex min-w-0 flex-1 items-center gap-2 overflow-x-auto">
              {tasks.length === 0 && (
                <span className="text-xs text-[#8A8A8E]">
                  No agent tasks yet. Use an action on the left or send a message below.
                </span>
              )}
              {tasks.slice(0, 20).map((t) => (
                <button
                  key={t.id}
                  type="button"
                  onClick={() => setTaskId(t.id)}
                  className={`shrink-0 rounded-full border px-3 py-1 text-xs transition-colors ${
                    t.id === taskId ? "border-white/40 text-white" : "border-[#26262a] text-[#A1A1AA] hover:text-white"
                  }`}
                  title={`${t.title} · ${t.status}`}
                >
                  <span
                    className={`mr-1.5 inline-block h-1.5 w-1.5 rounded-full align-middle ${
                      t.status === "running"
                        ? "animate-pulse bg-[#F2853F]"
                        : t.status === "waiting_approval"
                          ? "animate-pulse bg-amber-300"
                          : t.status === "completed"
                            ? "bg-emerald-400"
                            : t.status === "failed"
                              ? "bg-red-400"
                              : "bg-[#5A5A60]"
                    }`}
                  />
                  {t.title.length > 32 ? `${t.title.slice(0, 32)}…` : t.title}
                </button>
              ))}
              </div>
              {project && tasks.length > 0 && (
                <button
                  type="button"
                  className={`${BTN} shrink-0`}
                  disabled={anyActive}
                  title={anyActive ? "Stop the running task first" : "Delete task logs and reset the agent session"}
                  onClick={() => void clearHistory()}
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Clear history
                </button>
              )}
            </div>

            {/* Active task header */}
            {activeTask && (
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#1E1E22] px-5 py-3">
                <div className="min-w-0">
                  <p className="truncate text-sm font-medium text-white">{activeTask.title}</p>
                  <p className="text-xs text-[#8A8A8E]">
                    {activeTask.id} · started {timeOf(activeTask.createdAtIso)}
                    {activeTask.numTurns != null && ` · ${activeTask.numTurns} turns`}
                    {activeTask.costUsd != null && ` · $${activeTask.costUsd.toFixed(2)}`}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <span className={`rounded-full border px-2.5 py-1 text-xs ${statusTone(activeTask.status)}`}>
                    {activeTask.status.replace("_", " ")}
                  </span>
                  {isActive && (
                    <button type="button" className={BTN} onClick={() => void cancelActive()}>
                      <Square className="h-3 w-3" />
                      Stop
                    </button>
                  )}
                </div>
              </div>
            )}

            {/* Event log */}
            <div className="flex-1 space-y-3 overflow-y-auto px-5 py-4">
              {events.map((ev) => (
                <EventRow
                  key={`${ev.taskId}-${ev.seq}`}
                  ev={ev}
                  resolved={ev.approvalId ? resolvedApprovals.get(ev.approvalId) : undefined}
                  onDecide={decide}
                />
              ))}
              {isActive && activeTask?.status === "running" && (
                <div className="flex items-center gap-2 text-xs text-[#8A8A8E]">
                  {activeTask.kind === "external" ? (
                    <>
                      <span className="h-2 w-2 rounded-full bg-emerald-400" />
                      Connected over MCP. New tool calls from {activeTask.client ?? "the agent"} appear
                      here; Stop ends this session in the log.
                    </>
                  ) : (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      Agent is working…
                    </>
                  )}
                </div>
              )}
              <div ref={logEndRef} />
            </div>

            {/* Chat box */}
            <form
              className="flex items-end gap-2 border-t border-[#1E1E22] p-4"
              onSubmit={(e) => {
                e.preventDefault();
                if (chat.trim()) void runTask("chat", chat);
              }}
            >
              <textarea
                className={`${INPUT} max-h-40 min-h-[44px] resize-y`}
                value={chat}
                onChange={(e) => setChat(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    if (chat.trim() && canRun) void runTask("chat", chat);
                  }
                }}
                placeholder={
                  project
                    ? external
                      ? `Write an instruction: Send copies it as a prompt for ${clientLabel}`
                      : anyActive
                        ? "Queued after the running task…"
                        : "Ask the agent something, or give it an instruction"
                    : "Create a project first"
                }
                disabled={!project}
              />
              <button
                type="submit"
                className={BTN_PRIMARY}
                disabled={!canRun || !chat.trim()}
                aria-label="Send"
              >
                {busy ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
              </button>
            </form>
          </section>
        </div>
      </div>
    </div>
  );
}

// ---------------------------------------------------------------------------

function EventRow({
  ev,
  resolved,
  onDecide,
}: {
  ev: AgentEvent;
  resolved?: boolean;
  onDecide: (approvalId: string, approve: boolean) => void;
}) {
  switch (ev.type) {
    case "user":
      return (
        <div className="flex justify-end">
          <div className="max-w-[80%] rounded-2xl rounded-br-sm bg-[#F2853F]/15 px-4 py-2.5 text-sm text-white">
            {ev.text}
          </div>
        </div>
      );
    case "assistant":
    case "result":
      if (ev.type === "result") return null; // same text as the final assistant message
      return (
        <div className="flex gap-3">
          <Sparkles className="mt-1 h-4 w-4 shrink-0 text-[#F2853F]" />
          <div className="whitespace-pre-wrap text-sm leading-relaxed text-[#E4E4E7]">{ev.text}</div>
        </div>
      );
    case "tool_call":
      return (
        <details className="group ml-7 rounded-lg border border-[#26262a] bg-[#101013]">
          <summary className="flex cursor-pointer list-none items-center gap-2 px-3 py-2 text-xs text-[#A1A1AA]">
            <ChevronRight className="h-3 w-3 transition-transform group-open:rotate-90" />
            <Wrench className="h-3 w-3" />
            <span className="font-mono text-[#D4D4D8]">{shortTool(ev.tool)}</span>
          </summary>
          <pre className="overflow-x-auto border-t border-[#1E1E22] px-3 py-2 text-[11px] text-[#A1A1AA]">
            {JSON.stringify(ev.input ?? {}, null, 2)}
          </pre>
        </details>
      );
    case "tool_result":
      return (
        <details className="group ml-7 rounded-lg border border-[#1E1E22] bg-[#0D0D10]">
          <summary
            className={`flex cursor-pointer list-none items-center gap-2 px-3 py-1.5 text-[11px] ${
              ev.isError ? "text-red-300" : "text-[#8A8A8E]"
            }`}
          >
            <ChevronRight className="h-3 w-3 transition-transform group-open:rotate-90" />
            {ev.isError ? "error from" : "result of"}{" "}
            <span className="font-mono">{shortTool(ev.tool)}</span>
            <span className="truncate opacity-70">{(ev.text ?? "").slice(0, 90)}</span>
          </summary>
          <pre className="max-h-72 overflow-auto whitespace-pre-wrap border-t border-[#1E1E22] px-3 py-2 text-[11px] text-[#A1A1AA]">
            {ev.text}
          </pre>
        </details>
      );
    case "approval_required":
      return (
        <div className="ml-7 rounded-lg border border-amber-300/40 bg-amber-300/5 p-4">
          <p className="flex items-center gap-2 text-sm font-medium text-amber-200">
            <ShieldAlert className="h-4 w-4" />
            Approval needed
          </p>
          <p className="mt-1 text-sm text-[#E4E4E7]">{ev.summary}</p>
          {typeof ev.input?.reason === "string" && ev.input.reason && (
            <p className="mt-1 text-xs text-[#A1A1AA]">Agent&apos;s reason: {ev.input.reason}</p>
          )}
          {resolved === undefined ? (
            <div className="mt-3 flex gap-2">
              <button
                type="button"
                className={BTN_PRIMARY}
                onClick={() => ev.approvalId && onDecide(ev.approvalId, true)}
              >
                <Check className="h-3.5 w-3.5" />
                Approve
              </button>
              <button
                type="button"
                className={BTN}
                onClick={() => ev.approvalId && onDecide(ev.approvalId, false)}
              >
                <X className="h-3.5 w-3.5" />
                Decline
              </button>
            </div>
          ) : (
            <p className={`mt-2 text-xs ${resolved ? "text-emerald-300" : "text-red-300"}`}>
              {resolved ? "Approved" : "Declined"}
            </p>
          )}
        </div>
      );
    case "page":
      if (!ev.url) return null;
      if (ev.page === "file") {
        return (
          <div className="ml-7 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#303035] bg-[#141416] px-4 py-3">
            <div className="min-w-0">
              <p className="flex items-center gap-2 text-sm font-medium text-white">
                <FileText className="h-4 w-4 text-[#F2853F]" />
                {ev.label}
              </p>
              {ev.text && <p className="mt-0.5 text-xs text-[#A1A1AA]">{ev.text}</p>}
            </div>
            <a href={ev.url} target="_blank" rel="noreferrer" className={BTN}>
              Open file
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>
        );
      }
      return (
        <div className="ml-7 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#F2853F]/35 bg-[#F2853F]/[0.06] px-4 py-3">
          <div className="min-w-0">
            <p className="flex items-center gap-2 text-sm font-medium text-white">
              {ev.page === "edit" ? (
                <PenTool className="h-4 w-4 text-[#F2853F]" />
              ) : (
                <ClipboardCheck className="h-4 w-4 text-[#F2853F]" />
              )}
              {ev.label}
            </p>
            {ev.text && <p className="mt-0.5 text-xs text-[#A1A1AA]">{ev.text}</p>}
          </div>
          <Link href={ev.url} className={BTN_PRIMARY}>
            {ev.page === "edit" ? "Open editor" : "Open Verify"}
            <ExternalLink className="h-3.5 w-3.5" />
          </Link>
        </div>
      );
    case "progress":
    case "pipeline":
    case "job":
    case "memory":
    case "info":
      return (
        <p className="ml-7 font-mono text-[11px] text-[#8A8A8E]">
          {ev.type === "memory" ? "◆ " : "› "}
          {ev.text}
        </p>
      );
    case "error":
      return (
        <div className="ml-7 flex items-start gap-2 rounded-lg border border-red-400/30 bg-red-400/10 px-3 py-2 text-sm text-red-200">
          <CircleAlert className="mt-0.5 h-4 w-4 shrink-0" />
          {ev.text}
        </div>
      );
    default:
      return null;
  }
}
