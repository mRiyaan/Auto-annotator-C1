"use client";

import React, { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import {
  Check,
  ChevronRight,
  CircleAlert,
  Cpu,
  Download,
  FileText,
  Film,
  Loader2,
  Play,
  RefreshCw,
  Square,
  Trophy,
} from "lucide-react";
import {
  pipelineApi,
  type PipelineClip,
  type PipelineStage,
  type PipelineStatus,
  type PipelineTask,
} from "./api";

const BTN =
  "inline-flex items-center justify-center gap-1.5 rounded-full border border-[#303035] bg-[#141416] px-3 py-1.5 text-xs font-medium text-[#D4D4D8] transition-colors hover:border-white/35 hover:text-white disabled:cursor-not-allowed disabled:opacity-40";
const BTN_PRIMARY =
  "inline-flex items-center justify-center gap-1.5 rounded-full border border-[#F2853F]/60 bg-[#F2853F]/15 px-3 py-1.5 text-xs font-medium text-[#F2853F] transition-colors hover:bg-[#F2853F]/25 disabled:cursor-not-allowed disabled:opacity-40";
const INPUT =
  "w-full rounded-lg border border-[#303035] bg-[#0F0F12] px-3 py-2 text-sm text-white placeholder:text-[#5A5A60] focus:border-[#F2853F]/60 focus:outline-none";
const LABEL = "mb-1 block text-[11px] font-medium uppercase tracking-wider text-[#8A8A8E]";

const STEP_BUTTON: Record<string, string> = {
  label_rule: "Draft with agent",
  intake: "Inventory with agent",
  frames: "Extract with agent",
  prelabel: "Pre-label with agent",
  verify: "Review with agent",
  dataset: "Build set with agent",
  train: "Train with agent",
  evaluate: "Evaluate with agent",
  edge: "Export with agent",
  mine: "Mine with agent",
};

const ACTIVE = new Set(["queued", "running"]);

function stateDot(state: PipelineStage["state"]): string {
  switch (state) {
    case "done":
      return "bg-emerald-400";
    case "running":
      return "bg-[#F2853F] animate-pulse";
    case "next":
      return "bg-[#F2853F]";
    default:
      return "bg-[#3A3A40]";
  }
}

function fmt(v: unknown, digits = 3): string {
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(digits);
  if (typeof v === "string" && v !== "" && !Number.isNaN(Number(v))) return Number(v).toFixed(digits);
  return v == null ? "–" : String(v);
}

function signed(v?: number): string {
  if (typeof v !== "number") return "";
  return `${v >= 0 ? "+" : ""}${v.toFixed(3)}`;
}

export function PipelinePanel({
  backendUrl,
  projectId,
  canRun,
  onRunStep,
}: {
  backendUrl: string;
  projectId: string;
  canRun: boolean;
  onRunStep: (step: string, params?: Record<string, unknown>) => void;
}) {
  const [data, setData] = useState<PipelineStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<string>("");
  const [rule, setRule] = useState("");
  const [classOrder, setClassOrder] = useState("");
  const [conf, setConf] = useState(0.35);
  const [iou, setIou] = useState(0.45);
  const [imgsz, setImgsz] = useState(640);
  const [videoDir, setVideoDir] = useState("");
  const [maxFrames, setMaxFrames] = useState(200);
  const [saving, setSaving] = useState(false);

  const load = useCallback(async () => {
    try {
      const s = await pipelineApi.status(backendUrl, projectId);
      setData(s);
      setError(null);
      return s;
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      return null;
    }
  }, [backendUrl, projectId]);

  // Initial load + fill the editable settings once per project.
  useEffect(() => {
    let alive = true;
    setData(null);
    void load().then((s) => {
      if (!alive || !s) return;
      setRule(s.meta.labelRule);
      setClassOrder(s.meta.classOrder.join(", "));
      setConf(s.meta.deployConf);
      setIou(s.meta.deployIou);
      setImgsz(s.meta.imgsz);
      setOpen(s.next ?? "");
    });
    return () => {
      alive = false;
    };
  }, [load]);

  const running = (data?.tasks ?? []).some((t) => ACTIVE.has(t.status));
  useEffect(() => {
    const id = window.setInterval(() => void load(), running ? 3000 : 15000);
    return () => window.clearInterval(id);
  }, [load, running]);

  const file = (rel?: string | null) => (rel ? pipelineApi.fileUrl(backendUrl, projectId, rel) : "#");

  const saveSettings = async () => {
    setSaving(true);
    try {
      await pipelineApi.updateSettings(backendUrl, projectId, {
        labelRule: rule,
        classOrder: classOrder.split(",").map((c) => c.trim()).filter(Boolean),
        deployConf: conf,
        deployIou: iou,
        imgsz,
      });
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSaving(false);
    }
  };

  const setDecision = async (clip: PipelineClip, decision: string) => {
    try {
      await pipelineApi.reviewClips(backendUrl, projectId, [clip.clipId], decision);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const toggleHoldout = async (clip: PipelineClip) => {
    try {
      await pipelineApi.setHoldout(backendUrl, projectId, [clip.clipId], !clip.holdout);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const cancel = async (t: PipelineTask) => {
    try {
      await pipelineApi.cancelTask(backendUrl, projectId, t.id);
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const stepParams = (key: string): Record<string, unknown> => {
    if (key === "intake") return { videoDir };
    if (key === "prelabel") return { maxFrames };
    return {};
  };

  if (!data) {
    return (
      <section className="c1-card p-5">
        <p className="c1-kicker">Pipeline</p>
        <p className="mt-3 flex items-center gap-2 text-sm text-[#8A8A8E]">
          {error ? <CircleAlert className="h-4 w-4 text-red-300" /> : <Loader2 className="h-4 w-4 animate-spin" />}
          {error ?? "Loading pipeline…"}
        </p>
      </section>
    );
  }

  const activeTasks = data.tasks.filter((t) => ACTIVE.has(t.status));
  const recentTasks = data.tasks.filter((t) => !ACTIVE.has(t.status)).slice(0, 5);

  return (
    <section className="c1-card space-y-4 p-5">
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="c1-kicker">Data → model → edge</p>
          <h2 className="mt-1 text-base font-medium text-white">Pipeline</h2>
          <p className="mt-0.5 text-xs text-[#8A8A8E]">
            From KNOWLEDGE.md. Each stage runs as an agent task; long steps ask for approval.
          </p>
        </div>
        <button type="button" className={BTN} onClick={() => void load()} aria-label="Refresh pipeline">
          <RefreshCw className="h-3.5 w-3.5" />
        </button>
      </div>

      {error && (
        <p className="flex items-start gap-2 rounded-lg border border-red-400/30 bg-red-400/10 px-3 py-2 text-xs text-red-200">
          <CircleAlert className="mt-0.5 h-3.5 w-3.5 shrink-0" />
          {error}
        </p>
      )}

      <button
        type="button"
        className={`${BTN_PRIMARY} w-full py-2`}
        disabled={!canRun}
        onClick={() => onRunStep("next")}
      >
        <Play className="h-3.5 w-3.5" />
        Do the next step
        {data.next ? ` · ${data.stages.find((s) => s.key === data.next)?.label}` : ""}
      </button>

      {/* Live pipeline tasks */}
      {activeTasks.map((t) => (
        <div key={t.id} className="c1-inset space-y-2 rounded-lg p-3">
          <div className="flex items-center justify-between gap-2 text-xs">
            <span className="flex items-center gap-1.5 font-medium text-white">
              <Cpu className="h-3.5 w-3.5 text-[#F2853F]" />
              {t.kind}
            </span>
            <button type="button" className={BTN} onClick={() => void cancel(t)}>
              <Square className="h-3 w-3" />
              Stop
            </button>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-[#1E1E22]">
            <div className="h-full bg-[#F2853F] transition-all" style={{ width: `${t.progress}%` }} />
          </div>
          <p className="text-[11px] text-[#A1A1AA]">
            {t.stage} · {Math.round(t.progress)}%
          </p>
          {t.live && (
            <p className="font-mono text-[11px] text-[#8A8A8E]">
              {Object.entries(t.live)
                .filter(([k]) => ["mAP50", "mAP50-95", "precision", "recall"].includes(k))
                .map(([k, v]) => `${k} ${fmt(v)}`)
                .join(" · ")}
            </p>
          )}
        </div>
      ))}

      {/* Stages */}
      <ol className="space-y-1.5">
        {data.stages.map((s, i) => {
          const isOpen = open === s.key;
          return (
            <li key={s.key} className="rounded-lg border border-[#1E1E22] bg-[#0D0D10]">
              <button
                type="button"
                className="flex w-full items-start gap-2.5 px-3 py-2 text-left"
                onClick={() => setOpen(isOpen ? "" : s.key)}
              >
                <span className={`mt-1.5 h-2 w-2 shrink-0 rounded-full ${stateDot(s.state)}`} />
                <span className="min-w-0 flex-1">
                  <span className="flex items-center gap-2 text-sm text-white">
                    <span className="font-mono text-[10px] text-[#5A5A60]">{String(i + 1).padStart(2, "0")}</span>
                    {s.label}
                    {s.state === "next" && (
                      <span className="rounded-full bg-[#F2853F]/15 px-1.5 py-0.5 text-[10px] text-[#F2853F]">next</span>
                    )}
                    {s.skipped && <span className="text-[10px] text-[#5A5A60]">skipped</span>}
                  </span>
                  <span className="block truncate text-[11px] text-[#8A8A8E]">{s.detail}</span>
                </span>
                <ChevronRight
                  className={`mt-1 h-3.5 w-3.5 shrink-0 text-[#5A5A60] transition-transform ${isOpen ? "rotate-90" : ""}`}
                />
              </button>
              {isOpen && (
                <div className="space-y-3 border-t border-[#1E1E22] px-3 py-3">
                  <p className="text-[11px] text-[#A1A1AA]">{s.help}</p>
                  <StageBody
                    stageKey={s.key}
                    data={data}
                    file={file}
                    rule={rule}
                    setRule={setRule}
                    classOrder={classOrder}
                    setClassOrder={setClassOrder}
                    conf={conf}
                    setConf={setConf}
                    iou={iou}
                    setIou={setIou}
                    imgsz={imgsz}
                    setImgsz={setImgsz}
                    saving={saving}
                    onSave={() => void saveSettings()}
                    videoDir={videoDir}
                    setVideoDir={setVideoDir}
                    maxFrames={maxFrames}
                    setMaxFrames={setMaxFrames}
                    onDecision={(c, d) => void setDecision(c, d)}
                    onHoldout={(c) => void toggleHoldout(c)}
                  />
                  <button
                    type="button"
                    className={`${s.state === "next" ? BTN_PRIMARY : BTN} w-full`}
                    disabled={!canRun || (s.key === "intake" && !videoDir.trim() && !data.clips.length)}
                    onClick={() => onRunStep(s.key, stepParams(s.key))}
                  >
                    <Play className="h-3 w-3" />
                    {STEP_BUTTON[s.key] ?? "Run with agent"}
                  </button>
                </div>
              )}
            </li>
          );
        })}
      </ol>

      {recentTasks.length > 0 && (
        <details>
          <summary className="cursor-pointer text-xs text-[#8A8A8E]">Recent pipeline tasks</summary>
          <ul className="mt-2 space-y-1">
            {recentTasks.map((t) => (
              <li key={t.id} className="flex items-center justify-between gap-2 text-[11px]">
                <span className="font-mono text-[#A1A1AA]">{t.kind}</span>
                <span
                  className={
                    t.status === "completed" ? "text-emerald-300" : t.status === "cancelled" ? "text-[#8A8A8E]" : "text-red-300"
                  }
                  title={t.error ?? ""}
                >
                  {t.status}
                </span>
              </li>
            ))}
          </ul>
        </details>
      )}
      <p className="truncate font-mono text-[10px] text-[#5A5A60]" title={data.dataDir}>
        {data.dataDir}
      </p>
    </section>
  );
}

function StageBody(props: {
  stageKey: string;
  data: PipelineStatus;
  file: (rel?: string | null) => string;
  rule: string;
  setRule: (v: string) => void;
  classOrder: string;
  setClassOrder: (v: string) => void;
  conf: number;
  setConf: (v: number) => void;
  iou: number;
  setIou: (v: number) => void;
  imgsz: number;
  setImgsz: (v: number) => void;
  saving: boolean;
  onSave: () => void;
  videoDir: string;
  setVideoDir: (v: string) => void;
  maxFrames: number;
  setMaxFrames: (v: number) => void;
  onDecision: (c: PipelineClip, d: string) => void;
  onHoldout: (c: PipelineClip) => void;
}) {
  const { data, file } = props;
  switch (props.stageKey) {
    case "label_rule":
      return (
        <div className="space-y-2">
          <div>
            <label className={LABEL}>Label rule</label>
            <textarea
              className={`${INPUT} min-h-[96px] text-xs`}
              value={props.rule}
              onChange={(e) => props.setRule(e.target.value)}
              placeholder="What gets a box: partial, occluded, wrong-place objects, look-alikes…"
            />
          </div>
          <div>
            <label className={LABEL}>Class order (index → name)</label>
            <input className={INPUT} value={props.classOrder} onChange={(e) => props.setClassOrder(e.target.value)} />
          </div>
          <div className="grid grid-cols-3 gap-2">
            <div>
              <label className={LABEL}>Deploy conf</label>
              <input type="number" step={0.05} className={INPUT} value={props.conf}
                onChange={(e) => props.setConf(Number(e.target.value))} />
            </div>
            <div>
              <label className={LABEL}>NMS IoU</label>
              <input type="number" step={0.05} className={INPUT} value={props.iou}
                onChange={(e) => props.setIou(Number(e.target.value))} />
            </div>
            <div>
              <label className={LABEL}>Size</label>
              <input type="number" step={32} className={INPUT} value={props.imgsz}
                onChange={(e) => props.setImgsz(Number(e.target.value))} />
            </div>
          </div>
          <button type="button" className={`${BTN} w-full`} disabled={props.saving} onClick={props.onSave}>
            {props.saving ? <Loader2 className="h-3 w-3 animate-spin" /> : <Check className="h-3 w-3" />}
            Save my rule and settings
          </button>
        </div>
      );
    case "intake":
      return (
        <div className="space-y-2">
          <div>
            <label className={LABEL}>Video folder (on this machine)</label>
            <input className={INPUT} value={props.videoDir} placeholder="/home/user/videos/site-a"
              onChange={(e) => props.setVideoDir(e.target.value)} />
          </div>
          {data.contactSheet && (
            <a href={file(data.contactSheet)} target="_blank" rel="noreferrer" className="block">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={file(data.contactSheet)} alt="Contact sheet" className="w-full rounded-md border border-[#1E1E22]" />
            </a>
          )}
          {data.clips.length > 0 && (
            <ul className="max-h-72 space-y-1 overflow-y-auto pr-1">
              {data.clips.map((c) => (
                <li key={c.clipId} className="flex items-center gap-2 rounded-md bg-[#101013] px-2 py-1.5">
                  {c.thumb ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img src={file(c.thumb)} alt="" className="h-8 w-14 shrink-0 rounded object-cover" />
                  ) : (
                    <Film className="h-8 w-14 shrink-0 p-2 text-[#3A3A40]" />
                  )}
                  <span className="min-w-0 flex-1">
                    <span className="block truncate font-mono text-[11px] text-white" title={c.clipId}>{c.clipId}</span>
                    <span className="block truncate text-[10px] text-[#8A8A8E]" title={c.reason || c.problem || ""}>
                      {c.durationSec ? `${Math.round(c.durationSec)}s` : ""}
                      {c.framesExtracted ? ` · ${c.framesExtracted} frames` : ""}
                      {c.reason ? ` · ${c.reason}` : c.problem ? ` · ${c.problem}` : ""}
                    </span>
                  </span>
                  <select
                    className="rounded-md border border-[#303035] bg-[#0F0F12] px-1.5 py-1 text-[11px] text-white"
                    value={c.decision}
                    onChange={(e) => props.onDecision(c, e.target.value)}
                  >
                    <option value="pending">pending</option>
                    <option value="keep">keep</option>
                    <option value="exclude">exclude</option>
                    <option value="eval_only">eval only</option>
                  </select>
                  <label className="flex items-center gap-1 text-[10px] text-[#A1A1AA]" title="Hold-out test clip">
                    <input type="checkbox" checked={c.holdout} onChange={() => props.onHoldout(c)} />
                    test
                  </label>
                </li>
              ))}
            </ul>
          )}
        </div>
      );
    case "frames":
      return (
        <p className="text-xs text-[#D4D4D8]">
          {data.frames.total} frames from {data.frames.clips} clips · {data.frames.unused} not yet pre-labelled
        </p>
      );
    case "prelabel":
      return (
        <div>
          <label className={LABEL}>Frames to pre-label</label>
          <input type="number" min={1} className={INPUT} value={props.maxFrames}
            onChange={(e) => props.setMaxFrames(Math.max(1, Number(e.target.value) || 1))} />
          {data.mined > 0 && (
            <p className="mt-1 text-[11px] text-[#8A8A8E]">{data.mined} mined hard frames are waiting for the next round.</p>
          )}
        </div>
      );
    case "verify":
      return (
        <div className="space-y-1.5">
          <p className="text-xs text-[#D4D4D8]">
            {data.verify.accepted} accepted · {data.verify.rejected} to fix · {data.verify.pending} to review
          </p>
          <div className="flex flex-wrap gap-1.5">
            {data.verify.jobIds.slice(-4).map((j) => (
              <Link key={j} href={`/verify?job=${encodeURIComponent(j)}`} className={BTN}>
                {j}
              </Link>
            ))}
          </div>
        </div>
      );
    case "dataset":
      return (
        <ul className="space-y-1.5">
          {data.sets.slice(-3).reverse().map((s) => (
            <li key={s.name} className="rounded-md bg-[#101013] px-2.5 py-2 text-[11px]">
              <div className="flex items-center justify-between">
                <span className="font-mono text-white">{s.name}</span>
                <a className="text-[#F2853F]" href={file(`sets/${s.name}/set.json`)} target="_blank" rel="noreferrer">
                  set.json
                </a>
              </div>
              <p className="text-[#A1A1AA]">
                {Object.entries(s.frames).map(([k, v]) => `${k} ${v}`).join(" · ")} · leaks dropped {s.leaksRemoved}
              </p>
              {s.warnings.map((w, i) => (
                <p key={i} className="mt-0.5 text-amber-200/90">⚠ {w}</p>
              ))}
            </li>
          ))}
          {!data.sets.length && <li className="text-[11px] text-[#8A8A8E]">No set built yet.</li>}
        </ul>
      );
    case "train":
    case "evaluate":
      return (
        <ul className="space-y-1.5">
          {data.runs.slice(-3).reverse().map((r) => (
            <li key={r.name} className="rounded-md bg-[#101013] px-2.5 py-2 text-[11px]">
              <div className="flex items-center justify-between">
                <span className="flex items-center gap-1.5 font-mono text-white">
                  {r.name}
                  {r.isCurrentBest && <Trophy className="h-3 w-3 text-amber-300" />}
                </span>
                <span className="text-[#8A8A8E]">
                  {r.set} · {r.fineTune ? "fine-tune" : "from"} {r.baseModel}
                </span>
              </div>
              <p className="text-[#A1A1AA]">
                epoch {fmt(r.metrics["epoch"], 0)} · mAP50 {fmt(r.metrics["metrics/mAP50(B)"])} · mAP50-95{" "}
                {fmt(r.metrics["metrics/mAP50-95(B)"])}
              </p>
              {r.evals.map((e) => (
                <div key={e.name} className="mt-1 border-t border-[#1E1E22] pt-1">
                  <p className="text-[#D4D4D8]">
                    eval: F1 {fmt(e.overall?.f1)} (P {fmt(e.overall?.precision)} / R {fmt(e.overall?.recall)})
                    {e.delta ? ` · ΔF1 ${signed(e.delta.f1)}` : ""}
                    {e.beatsBaseline === true && <span className="text-emerald-300"> · beats current</span>}
                    {e.beatsBaseline === false && <span className="text-red-300"> · does not beat current</span>}
                  </p>
                  {e.bestF1Threshold && (
                    <p className="text-[#8A8A8E]">best F1 at conf {fmt(e.bestF1Threshold.conf, 2)}</p>
                  )}
                  {(e.regressions ?? []).map((g, i) => (
                    <p key={i} className="text-amber-200/90">⚠ {g}</p>
                  ))}
                  {e.errorSheet && (
                    <a className="text-[#F2853F]" href={file(e.errorSheet)} target="_blank" rel="noreferrer">
                      error sheet
                    </a>
                  )}
                </div>
              ))}
            </li>
          ))}
          {!data.runs.length && <li className="text-[11px] text-[#8A8A8E]">No training run yet.</li>}
        </ul>
      );
    case "edge":
      return (
        <ul className="space-y-1.5">
          {data.exports.slice(-2).reverse().map((x) => (
            <li key={x.name} className="rounded-md bg-[#101013] px-2.5 py-2 text-[11px]">
              <div className="flex items-center justify-between">
                <span className="font-mono text-white">{x.name}</span>
                {typeof x.agreement === "number" && (
                  <span className={x.agreementOk ? "text-emerald-300" : "text-red-300"}>
                    ONNX ≈ .pt {Math.round(x.agreement * 100)}%
                  </span>
                )}
              </div>
              <div className="mt-1 flex flex-wrap gap-x-3 gap-y-1">
                {x.onnx && (
                  <a className="inline-flex items-center gap-1 text-[#F2853F]" href={file(x.onnx)}>
                    <Download className="h-3 w-3" />
                    onnx
                  </a>
                )}
                {x.files.map((f) => (
                  <a key={f} className="inline-flex items-center gap-1 text-[#D4D4D8] hover:text-white"
                    href={file(`exports/${x.name}/${f}`)} target="_blank" rel="noreferrer">
                    <FileText className="h-3 w-3" />
                    {f}
                  </a>
                ))}
              </div>
              <p className="mt-1 text-[#8A8A8E]">
                {x.calibration.length ? "calibration set ready" : "no calibration set yet"} ·{" "}
                {x.hef ? "HEF present" : "compile on the Hailo host with compile.sh"}
              </p>
            </li>
          ))}
          {!data.exports.length && <li className="text-[11px] text-[#8A8A8E]">No export yet.</li>}
        </ul>
      );
    case "mine":
      return <p className="text-xs text-[#D4D4D8]">{data.mined} hard frames in the latest mining run.</p>;
    default:
      return null;
  }
}
