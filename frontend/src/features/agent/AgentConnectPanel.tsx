"use client";

import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  BookOpen,
  Check,
  ChevronDown,
  ChevronRight,
  CircleAlert,
  Copy,
  Download,
  FolderOpen,
  KeyRound,
  Laptop,
  Loader2,
  Network,
  Plug,
  ShieldCheck,
  Sparkles,
  Trash2,
  Wifi,
} from "lucide-react";
import {
  AGENT_CLIENTS,
  agentApi,
  type AccessBaseUrl,
  type AccessToken,
  type AgentAccess,
  type AgentClient,
  type AgentConnection,
  type AgentTask,
} from "./api";
import { AgentConnectGuide } from "./AgentConnectGuide";

const BTN =
  "inline-flex items-center justify-center gap-2 rounded-full border border-[#303035] bg-[#141416] px-3 py-1.5 text-xs font-medium text-[#D4D4D8] transition-colors hover:border-white/35 hover:text-white disabled:cursor-not-allowed disabled:opacity-40";
const BTN_PRIMARY =
  "inline-flex items-center justify-center gap-2 rounded-full border border-[#F2853F]/60 bg-[#F2853F]/15 px-3 py-1.5 text-xs font-medium text-[#F2853F] transition-colors hover:bg-[#F2853F]/25 disabled:cursor-not-allowed disabled:opacity-40";
const INPUT =
  "w-full rounded-lg border border-[#303035] bg-[#0F0F12] px-3 py-1.5 text-xs text-white placeholder:text-[#5A5A60] focus:border-[#F2853F]/60 focus:outline-none";
const PREFS_KEY = "c1_agent_connect_v1";
const TOKEN_PLACEHOLDER = "<ACCESS_TOKEN>";

type Where = "this" | "other";
type ExternalClient = Exclude<AgentClient, "claude-code">;

interface Prefs {
  where: Partial<Record<ExternalClient, Where>>;
  baseUrl?: string;
  tokenInUrl?: boolean;
}

function loadPrefs(): Prefs {
  if (typeof window === "undefined") return { where: {} };
  try {
    return { where: {}, ...JSON.parse(window.localStorage.getItem(PREFS_KEY) || "{}") };
  } catch {
    return { where: {} };
  }
}

function ago(iso?: string | null): string {
  if (!iso) return "never";
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return "just now";
  if (s < 3600) return `${Math.round(s / 60)} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
}

export interface AgentSnippet {
  title: string;
  where: string;
  text: string;
  download?: string;
}

/** Build each agent's MCP config from the chosen address and token. */
export function buildSnippets(
  client: ExternalClient,
  url: string,
  token: string | null,
  tokenInUrl: boolean
): AgentSnippet[] {
  const bearer = token ? { Authorization: `Bearer ${token}` } : undefined;
  if (client === "antigravity") {
    const server: Record<string, unknown> =
      token && tokenInUrl
        ? { serverUrl: `${url}?token=${token}` }
        : { serverUrl: url, ...(bearer ? { headers: bearer } : {}) };
    return [
      {
        title: "mcp_config.json",
        where:
          "In Antigravity: agent panel … menu → MCP Servers → Manage MCP Servers → View raw config, and merge this in (the file is ~/.gemini/config/mcp_config.json, or .agents/mcp_config.json in a workspace; older builds: ~/.gemini/antigravity/mcp_config.json). Save, then press Refresh in the MCP server list.",
        text: JSON.stringify({ mcpServers: { cv: server } }, null, 2),
        download: "mcp_config.json",
      },
    ];
  }
  if (client === "claude-code-cli") {
    const json = JSON.stringify({ type: "http", url, ...(bearer ? { headers: bearer } : {}) });
    return [
      {
        title: "Terminal (recommended)",
        where:
          "Run once on the device where you use Claude Code. --scope user makes cv available in every folder; drop it to add cv to the current project only. Then start claude and type /mcp: cv should show “connected”.",
        text: `claude mcp add-json cv '${json}' --scope user`,
      },
      {
        title: "Same thing with --header",
        where: "Alternative form (some older Claude Code versions handle add-json better).",
        text: `claude mcp add --transport http cv ${url}${
          token ? ` --header "Authorization: Bearer ${token}"` : ""
        } --scope user`,
      },
    ];
  }
  if (client === "copilot") {
    const server: Record<string, unknown> = { type: "http", url };
    const cfg: Record<string, unknown> = { servers: { cv: server } };
    if (token) {
      // VS Code asks for the token once and stores it in its secret storage.
      server.headers = { Authorization: "Bearer ${input:cv-token}" };
      cfg.inputs = [
        { type: "promptString", id: "cv-token", description: "Control One access token", password: true },
      ];
    }
    return [
      {
        title: ".vscode/mcp.json",
        where:
          "Put this in .vscode/mcp.json of the workspace you open in VS Code, click Start above the cv entry, paste the token when VS Code asks, then enable the cv tools in Copilot agent mode.",
        text: JSON.stringify(cfg, null, 2),
        download: "mcp.json",
      },
    ];
  }
  return [
    {
      title: "Generic MCP config",
      where:
        "Add a Streamable HTTP MCP server named cv with this URL and header to your agent's config (the key for the URL varies: url, serverUrl, httpUrl).",
      text: JSON.stringify(
        { mcpServers: { cv: { type: "http", url, ...(bearer ? { headers: bearer } : {}) } } },
        null,
        2
      ),
    },
  ];
}

function CopyButton({ text, label = "Copy" }: { text: string; label?: string }) {
  const [done, setDone] = useState(false);
  return (
    <button
      type="button"
      className={BTN}
      onClick={() => {
        void navigator.clipboard?.writeText(text).then(() => {
          setDone(true);
          setTimeout(() => setDone(false), 1500);
        });
      }}
    >
      {done ? <Check className="h-3.5 w-3.5 text-emerald-300" /> : <Copy className="h-3.5 w-3.5" />}
      {done ? "Copied" : label}
    </button>
  );
}

function download(name: string, text: string) {
  const blob = new Blob([text + "\n"], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  URL.revokeObjectURL(a.href);
}

function Step({
  n,
  icon,
  title,
  children,
}: {
  n: number;
  icon: React.ReactNode;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <li className="rounded-lg border border-[#1E1E22] bg-[#0D0D10] p-4">
      <p className="mb-2 flex items-center gap-2 text-sm font-medium text-white">
        <span className="text-[#F2853F]">{icon}</span>
        {n}. {title}
      </p>
      <div className="space-y-2 text-xs text-[#A1A1AA]">{children}</div>
    </li>
  );
}

function Callout({ tone, children }: { tone: "warn" | "info" | "ok"; children: React.ReactNode }) {
  const cls =
    tone === "warn"
      ? "border-amber-300/30 bg-amber-300/10 text-amber-100"
      : tone === "ok"
        ? "border-emerald-300/30 bg-emerald-300/10 text-emerald-100"
        : "border-sky-300/30 bg-sky-300/10 text-sky-100";
  return <div className={`rounded-lg border px-3 py-2 text-xs ${cls}`}>{children}</div>;
}

function Code({ text }: { text: string }) {
  return (
    <code className="rounded bg-black/40 px-1.5 py-0.5 font-mono text-[11px] text-[#E4E4E7]">{text}</code>
  );
}

export function AgentConnectPanel({
  backendUrl,
  projectId,
  client,
  builtInReady,
  onSelect,
  onSessions,
}: {
  backendUrl: string;
  projectId: string;
  client: AgentClient;
  builtInReady: boolean;
  onSelect: (client: AgentClient) => void;
  /** Called when the set of live external sessions changes. */
  onSessions: (sessions: AgentTask[]) => void;
}) {
  const [conn, setConn] = useState<AgentConnection | null>(null);
  const [access, setAccess] = useState<AgentAccess | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState(true);
  const [guideOpen, setGuideOpen] = useState(false);
  const [prefs, setPrefs] = useState<Prefs>({ where: {} });

  // Token flow (the plain token only lives in this page's memory).
  const [issued, setIssued] = useState<{ token: string; record: AccessToken } | null>(null);
  const [pasted, setPasted] = useState("");
  const [tokenName, setTokenName] = useState("");
  const [tokenScope, setTokenScope] = useState<"project" | "all">("project");
  const [creating, setCreating] = useState(false);
  const [publicUrl, setPublicUrl] = useState("");
  const [test, setTest] = useState<{ ok: boolean; message: string } | null>(null);
  const [testing, setTesting] = useState(false);

  const external = client !== "claude-code";
  const ext = client as ExternalClient;
  const meta = AGENT_CLIENTS.find((c) => c.id === client) ?? AGENT_CLIENTS[0];

  useEffect(() => setPrefs(loadPrefs()), []);
  const savePrefs = (p: Prefs) => {
    setPrefs(p);
    window.localStorage.setItem(PREFS_KEY, JSON.stringify(p));
  };

  const load = useCallback(async () => {
    try {
      const [c, a] = await Promise.all([
        agentApi.connection(backendUrl, projectId),
        agentApi.access(backendUrl),
      ]);
      setConn(c);
      setAccess(a);
      setError(null);
      onSessions(c.sessions);
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      // FastAPI's generic 404 means these routes are missing on the backend.
      setError(
        msg === "Not Found"
          ? "The backend is running code from before the MCP gateway. Restart it (stop uvicorn and start it again from backend/), then reload this page."
          : msg
      );
      setConn(null);
    }
  }, [backendUrl, projectId, onSessions]);

  useEffect(() => {
    void load();
    if (!external) return;
    const timer = setInterval(() => void load(), 5000);
    return () => clearInterval(timer);
  }, [load, external]);

  useEffect(() => {
    if (access) setPublicUrl(access.settings.publicBaseUrl);
  }, [access?.settings.publicBaseUrl]); // eslint-disable-line react-hooks/exhaustive-deps

  const sessions = conn?.sessions ?? [];
  const connected = sessions.length > 0;
  useEffect(() => {
    if (connected) setOpen(false);
  }, [connected]);

  const where: Where = prefs.where[ext] ?? "this";
  const localBase = useMemo<AccessBaseUrl | undefined>(
    () => access?.baseUrls.find((b) => b.scope === "local"),
    [access]
  );
  const remoteBases = useMemo(() => access?.baseUrls.filter((b) => b.scope === "remote") ?? [], [access]);
  const remoteBase =
    remoteBases.find((b) => b.url === prefs.baseUrl) ?? remoteBases.find((b) => b.reachable) ?? remoteBases[0];
  const base = where === "this" ? localBase : remoteBase;
  const url = base && conn ? `${base.url}${conn.mcpPath}` : "";

  const tokenNeeded = where === "other" || !!access?.settings.requireTokenLocal;
  const token = issued?.token || pasted.trim() || null;
  const snippetToken = tokenNeeded ? token ?? TOKEN_PLACEHOLDER : token;
  const snippets = url ? buildSnippets(ext, url, snippetToken, !!prefs.tokenInUrl) : [];

  useEffect(() => {
    setIssued(null);
    setTest(null);
    setTokenName("");
  }, [client, where]);

  const defaultTokenName = `${meta.label} on ${where === "this" ? access?.hostname ?? "this computer" : "my other device"}`;

  const createToken = async () => {
    setCreating(true);
    setError(null);
    try {
      const res = await agentApi.createToken(backendUrl, {
        name: tokenName.trim() || defaultTokenName,
        client: ext,
        projectIds: tokenScope === "project" ? [projectId] : [],
      });
      setIssued(res);
      setTest(null);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setCreating(false);
    }
  };

  const revoke = async (id: string) => {
    if (!window.confirm("Revoke this token? Agents using it lose access immediately.")) return;
    try {
      await agentApi.revokeToken(backendUrl, id);
      if (issued?.record.id === id) setIssued(null);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const saveSettings = async (changes: { requireTokenLocal?: boolean; publicBaseUrl?: string }) => {
    try {
      await agentApi.updateAccessSettings(backendUrl, changes);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const runTest = async () => {
    if (!base) return;
    setTesting(true);
    setTest(null);
    try {
      const r = await agentApi.testAccess(backendUrl, {
        baseUrl: base.url,
        projectId,
        token: tokenNeeded ? token ?? "" : token ?? "",
      });
      setTest(r);
    } catch (e) {
      setTest({ ok: false, message: e instanceof Error ? e.message : String(e) });
    } finally {
      setTesting(false);
    }
  };

  const scopeLabel = (t: AccessToken) =>
    t.projects.includes("*")
      ? "All projects"
      : t.projects.includes(projectId)
        ? t.projects.length === 1
          ? "This project"
          : `This + ${t.projects.length - 1} more`
        : `${t.projects.length} other project${t.projects.length === 1 ? "" : "s"}`;

  return (
    <section className="c1-card p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <p className="c1-kicker">Connect your agent</p>
          <p className="mt-1 text-sm text-[#A1A1AA]">
            Every agent uses the same <span className="font-mono text-[#D4D4D8]">cv</span> MCP tools,
            skills and playbook. Approvals and the activity log stay on this page.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex flex-wrap gap-1 rounded-full border border-[#1E1E22] bg-[#0D0D10] p-1">
            {AGENT_CLIENTS.map((c) => (
              <button
                key={c.id}
                type="button"
                title={c.hint}
                onClick={() => onSelect(c.id)}
                className={`rounded-full px-3 py-1.5 text-xs font-medium transition-colors ${
                  client === c.id ? "bg-[#F2853F]/15 text-[#F2853F]" : "text-[#8A8A8E] hover:text-white"
                }`}
              >
                {c.label}
              </button>
            ))}
          </div>
          <button type="button" className={BTN} onClick={() => setGuideOpen((v) => !v)}>
            <BookOpen className="h-3.5 w-3.5" />
            {guideOpen ? "Hide manual" : "Manual"}
          </button>
        </div>
      </div>

      {error && (
        <p className="mt-3 rounded-lg border border-red-400/30 bg-red-400/10 px-3 py-2 text-xs text-red-200">
          {error}
        </p>
      )}

      {/* Built-in Claude Code */}
      {!external && (
        <div className="mt-4 space-y-1.5 text-xs text-[#8A8A8E]">
          <p className="flex items-center gap-2">
            <Sparkles className="h-3.5 w-3.5 text-[#F2853F]" />
            {builtInReady
              ? "Claude Code runs headless in this backend: the buttons below start tasks directly."
              : "The built-in Claude Code runner is not available on this backend. Pick an external agent instead."}
          </p>
          <p className="flex items-center gap-2">
            <ShieldCheck className="h-3.5 w-3.5 text-emerald-300" />
            Signs in to Claude with {access?.builtInAuth === "ANTHROPIC_API_KEY"
              ? "ANTHROPIC_API_KEY from backend/.env"
              : "this machine's Claude Code login (run claude, then /login)"}
            . Its cv tools run in-process, so no MCP token is needed.
          </p>
        </div>
      )}

      {/* External agents */}
      {external && conn && access && (
        <div className="mt-4 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#1E1E22] bg-[#0D0D10] px-4 py-3">
            <div className="flex items-center gap-2.5 text-sm">
              <span
                className={`h-2 w-2 rounded-full ${connected ? "bg-emerald-400" : "animate-pulse bg-[#F2853F]"}`}
              />
              {connected ? (
                <span className="text-emerald-300">
                  {sessions
                    .map((s) => `${s.client ?? meta.label} connected · last call ${ago(s.lastActivityIso)}`)
                    .join(" · ")}
                </span>
              ) : (
                <span className="text-[#D4D4D8]">Waiting for {meta.label} to call a cv tool…</span>
              )}
            </div>
            <button type="button" className={BTN} onClick={() => setOpen((v) => !v)}>
              {open ? <ChevronDown className="h-3.5 w-3.5" /> : <ChevronRight className="h-3.5 w-3.5" />}
              Setup
            </button>
          </div>

          {open && (
            <ol className="grid grid-cols-1 gap-3 xl:grid-cols-2">
              {/* 1. Where */}
              <Step n={1} icon={<Network className="h-3.5 w-3.5" />} title={`Where does ${meta.label} run?`}>
                <div className="flex gap-1 rounded-full border border-[#1E1E22] bg-[#0A0A0C] p-1">
                  {(
                    [
                      ["this", "On this computer", <Laptop key="l" className="h-3.5 w-3.5" />],
                      ["other", "On another device", <Wifi key="w" className="h-3.5 w-3.5" />],
                    ] as const
                  ).map(([key, label, icon]) => (
                    <button
                      key={key}
                      type="button"
                      onClick={() => savePrefs({ ...prefs, where: { ...prefs.where, [ext]: key } })}
                      className={`flex flex-1 items-center justify-center gap-1.5 rounded-full px-3 py-1.5 text-xs font-medium ${
                        where === key ? "bg-[#F2853F]/15 text-[#F2853F]" : "text-[#8A8A8E] hover:text-white"
                      }`}
                    >
                      {icon}
                      {label}
                    </button>
                  ))}
                </div>

                {where === "this" ? (
                  <p>
                    The agent reaches the backend at <Code text={localBase?.url ?? ""} />.{" "}
                    {access.settings.requireTokenLocal
                      ? "A token is required here too (setting below)."
                      : "No token is needed on this computer."}
                  </p>
                ) : (
                  <>
                    <label className="block text-[11px] uppercase tracking-wider text-[#8A8A8E]">
                      Address the other device uses
                    </label>
                    <select
                      className={INPUT}
                      value={remoteBase?.url ?? ""}
                      onChange={(e) => savePrefs({ ...prefs, baseUrl: e.target.value })}
                    >
                      {remoteBases.map((b) => (
                        <option key={b.url} value={b.url}>
                          {b.url} · {b.label}
                        </option>
                      ))}
                    </select>
                    {access.bind.localOnly && (
                      <Callout tone="warn">
                        The backend listens only on this computer ({access.bind.host}), so other devices
                        cannot reach it yet. Restart it with{" "}
                        <Code text={`HOST=0.0.0.0 ./backend/run_backend.sh`} /> and allow port{" "}
                        {access.bind.port} in the firewall (Linux: <Code text={`sudo ufw allow ${access.bind.port}/tcp`} />).
                      </Callout>
                    )}
                    <div className="flex items-center gap-2">
                      <input
                        className={INPUT}
                        value={publicUrl}
                        onChange={(e) => setPublicUrl(e.target.value)}
                        placeholder="Optional public URL: https://cv.example.com or a tunnel / Tailscale name"
                        disabled={!access.canManage}
                      />
                      <button
                        type="button"
                        className={BTN}
                        disabled={!access.canManage || publicUrl.trim() === access.settings.publicBaseUrl}
                        onClick={() => void saveSettings({ publicBaseUrl: publicUrl.trim() })}
                      >
                        Save
                      </button>
                    </div>
                  </>
                )}
              </Step>

              {/* 2. Token */}
              <Step n={2} icon={<KeyRound className="h-3.5 w-3.5" />} title="Access token">
                {!tokenNeeded && !token && (
                  <p>
                    Not needed for an agent on this computer. Create one anyway if you also want to use
                    this config elsewhere.
                  </p>
                )}
                {!access.canManage && (
                  <Callout tone="info">
                    This page is open on another device, so it cannot create tokens. Create one on the
                    machine running the backend, or paste a token you already have below.
                  </Callout>
                )}

                {issued ? (
                  <Callout tone="ok">
                    <p className="mb-1.5 font-medium">
                      Token for “{issued.record.name}”. Copy it now: it is stored only as a hash and is
                      not shown again. It is already filled into step 3.
                    </p>
                    <div className="flex items-center gap-2">
                      <code className="min-w-0 flex-1 truncate rounded bg-black/40 px-2 py-1 font-mono text-[11px]">
                        {issued.token}
                      </code>
                      <CopyButton text={issued.token} />
                    </div>
                  </Callout>
                ) : (
                  access.canManage && (
                    <div className="space-y-2">
                      <input
                        className={INPUT}
                        value={tokenName}
                        onChange={(e) => setTokenName(e.target.value)}
                        placeholder={defaultTokenName}
                      />
                      <div className="flex items-center gap-2">
                        <select
                          className={INPUT}
                          value={tokenScope}
                          onChange={(e) => setTokenScope(e.target.value as "project" | "all")}
                        >
                          <option value="project">Only this project</option>
                          <option value="all">All projects</option>
                        </select>
                        <button
                          type="button"
                          className={`${BTN_PRIMARY} shrink-0`}
                          disabled={creating}
                          onClick={() => void createToken()}
                        >
                          {creating ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <KeyRound className="h-3.5 w-3.5" />}
                          Create token
                        </button>
                      </div>
                    </div>
                  )
                )}
                {!issued && (
                  <input
                    className={INPUT}
                    type="password"
                    value={pasted}
                    onChange={(e) => setPasted(e.target.value)}
                    placeholder="…or paste an existing token to fill it into the config"
                  />
                )}

                {access.tokens.length > 0 && (
                  <div className="mt-1 divide-y divide-[#1E1E22] rounded-lg border border-[#1E1E22]">
                    {access.tokens.map((t) => (
                      <div key={t.id} className="flex items-center justify-between gap-2 px-3 py-2">
                        <div className="min-w-0">
                          <p className="truncate text-[#D4D4D8]">
                            {t.name} <span className="font-mono text-[#5A5A60]">{t.prefix}…</span>
                          </p>
                          <p className="text-[11px] text-[#5A5A60]">
                            {scopeLabel(t)} · used {ago(t.lastUsedIso)}
                            {t.lastUsedFrom ? ` from ${t.lastUsedFrom}` : ""}
                          </p>
                        </div>
                        {access.canManage && (
                          <button
                            type="button"
                            className={BTN}
                            title="Revoke"
                            onClick={() => void revoke(t.id)}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        )}
                      </div>
                    ))}
                  </div>
                )}
                {access.canManage && (
                  <label className="flex items-center gap-2 pt-1">
                    <input
                      type="checkbox"
                      checked={access.settings.requireTokenLocal}
                      onChange={(e) => void saveSettings({ requireTokenLocal: e.target.checked })}
                    />
                    Require a token for agents on this computer too
                  </label>
                )}
              </Step>

              {/* 3. Config */}
              <Step n={3} icon={<Plug className="h-3.5 w-3.5" />} title={`Add the cv server to ${meta.label}`}>
                {tokenNeeded && !token && (
                  <Callout tone="warn">
                    Create or paste a token in step 2; until then the config shows {TOKEN_PLACEHOLDER}.
                  </Callout>
                )}
                {snippets.map((s) => (
                  <div key={s.title} className="space-y-1.5">
                    <p className="text-[11px] font-medium uppercase tracking-wider text-[#8A8A8E]">{s.title}</p>
                    <p>{s.where}</p>
                    <div className="relative">
                      <pre className="max-h-56 overflow-auto whitespace-pre-wrap break-all rounded-lg border border-[#1E1E22] bg-[#0A0A0C] p-3 pr-28 font-mono text-[11px] leading-relaxed text-[#D4D4D8]">
                        {s.text}
                      </pre>
                      <div className="absolute right-2 top-2 flex gap-1">
                        {s.download && (
                          <button
                            type="button"
                            className={BTN}
                            title={`Download ${s.download}`}
                            onClick={() => download(s.download!, s.text)}
                          >
                            <Download className="h-3.5 w-3.5" />
                          </button>
                        )}
                        <CopyButton text={s.text} />
                      </div>
                    </div>
                  </div>
                ))}
                {ext === "antigravity" && token && (
                  <label className="flex items-start gap-2">
                    <input
                      type="checkbox"
                      className="mt-0.5"
                      checked={!!prefs.tokenInUrl}
                      onChange={(e) => savePrefs({ ...prefs, tokenInUrl: e.target.checked })}
                    />
                    <span>
                      Put the token in the URL instead of a header. Use this only if Antigravity reports 401
                      with a correct token (some builds don&apos;t send custom headers); the backend hides it
                      in its logs.
                    </span>
                  </label>
                )}
                <p className="text-[11px] text-[#5A5A60]">
                  Streamable HTTP · {conn.toolCount} tools · {url}
                </p>
              </Step>

              {/* 4. Test */}
              <Step n={4} icon={<ShieldCheck className="h-3.5 w-3.5" />} title="Test, then start working">
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    className={BTN}
                    disabled={!access.canManage || testing || !base}
                    onClick={() => void runTest()}
                  >
                    {testing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <ShieldCheck className="h-3.5 w-3.5" />}
                    Test this address{tokenNeeded ? " + token" : ""}
                  </button>
                  {test && (
                    <span className={test.ok ? "text-emerald-300" : "text-red-300"}>
                      {test.ok ? <Check className="mr-1 inline h-3.5 w-3.5" /> : <CircleAlert className="mr-1 inline h-3.5 w-3.5" />}
                      {test.message}
                    </span>
                  )}
                </div>
                <p>
                  The backend connects to {base?.url ?? "the address"} the way an agent would. A pass here
                  means the address, token and project are right; on another device, a firewall or VPN can
                  still block it.
                </p>
                <p>
                  Then ask {meta.label}: <Code text="Call get_project_context and tell me the next pipeline step" />.
                  The dot above turns green and its tool calls appear in the activity log. Buttons on this
                  page copy their prompt for you to paste into {meta.label}.
                </p>
                {where === "this" && (
                  <div className="space-y-1.5 pt-1">
                    <p className="flex items-center gap-1.5 text-[#D4D4D8]">
                      <FolderOpen className="h-3.5 w-3.5 text-[#F2853F]" />
                      Optional: open the project folder as the workspace for AGENTS.md and .agents/skills/.
                    </p>
                    <div className="flex items-center gap-2">
                      <code className="min-w-0 flex-1 truncate rounded-lg border border-[#1E1E22] bg-[#0A0A0C] px-3 py-1.5 font-mono text-[11px] text-[#D4D4D8]">
                        {conn.projectFolder}
                      </code>
                      <CopyButton text={conn.projectFolder} label="Copy path" />
                    </div>
                  </div>
                )}
              </Step>
            </ol>
          )}
        </div>
      )}

      {guideOpen && (
        <div className="mt-4">
          <AgentConnectGuide
            port={access?.bind.port ?? 8000}
            hostname={access?.hostname ?? "this-computer"}
            mcpPath={conn?.mcpPath ?? `/mcp/projects/${projectId}`}
          />
        </div>
      )}
    </section>
  );
}
