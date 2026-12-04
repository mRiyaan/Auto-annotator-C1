# 07 — CV-Engineer Agent (Claude Code, Antigravity or any MCP agent, `/agent`)

The `/agent` page (the app's home page) runs a computer-vision engineer agent
for each project. Pick the agent at the top of the page: the built-in
**headless Claude Code session**, or an outside agent such as **Google
Antigravity**, your own **Claude Code CLI** or **Copilot** connected to the
same `cv` tools over MCP (see [Use any MCP agent](#use-any-mcp-agent)). Each button (or chat message) becomes
an agent task. The agent picks the model, starts auto-annotation, reviews the
results, records what it learned, and gives you buttons straight to the frames
to check in **Verify & Edit**. People approve and fix; they don't write prompts.
Nothing is pushed back to Roboflow: review and edits stay in the app.

The sidebar shows the MVP pages (Agent, Verify & Edit); the earlier workbench
pages are under **More tools**.

## How it works

```
/agent UI ──POST /api/v1/agent/projects/{id}/tasks──► AgentManager (one task at a time per project)
                                                         │  claude-agent-sdk → Claude Code CLI
                                                         │  cwd = backend/storage/agent/projects/<id>/
                                                         ▼
                                             `cv` MCP tools (in-process)
                                                         │  call this backend's own REST API
                                                         ▼
                                  /api/v1/auto-annotate/* (existing job queue + GPU locks)
/agent UI ◄──SSE /api/v1/agent/tasks/{id}/stream── agent text, tool calls, approvals, results
```

- **Tools** (`backend/agent/tools.py`): `list_models`, `inspect_roboflow_project`,
  `list_jobs`, `get_job`, `wait_for_job`, `review_flags`, `start_auto_annotate`,
  `control_job`, `approve_batch`*, `show_page`, `record_run`.
  `approve_batch` pauses the agent until someone clicks **Approve** in the page.
  `show_page` puts a button in the agent log that opens `/verify` (grid, with
  job / batch / filter set) or `/verify/edit` (the editor, optionally on one frame).
- **Models.** `list_models` includes the custom **YOLOv8 Hand** detector
  (`yolov8-hand-detect`, fixed class `hand`). The `choose-annotation-model`
  skill prefers it whenever the project's classes include `hand`. Bundled
  skills are copied into each project again before every task, so updates
  reach existing projects.
- **No shell.** The agent only has the `cv` tools plus Read/Write/Edit/Glob/Grep,
  limited to its project folder (writes only to `memory/` and `CLAUDE.md`).
  All GPU work goes through the existing queue, so it never competes for VRAM.
- **Session continuity.** Each project keeps one Claude Code session id and
  resumes it, so the agent remembers earlier tasks. If the session is lost it
  starts a fresh one; the memory files still carry the history.

## Use any MCP agent

The `cv` tools are not tied to Claude Code. The backend serves them, together
with the project context, skills and playbook, as a **Streamable HTTP MCP
server** per project:

```
http://<backend>/mcp/projects/<project_id>
```

```
Antigravity / Claude Code CLI / Copilot / Codex / Cursor …
        │  MCP (Streamable HTTP)
        ▼
/mcp/projects/<id>  ── agent/gateway.py ──► same cv tools as the built-in agent
        │                                     (agent/tools.py, pipeline_tools.py)
        ├─ approvals ─► Approve / Decline cards on /agent (AgentManager.request_approval)
        └─ events ────► "<client> session" task in the activity log (SSE)
```

1. On `/agent`, choose **Antigravity** (or Claude Code CLI / Copilot / Other) in
   **Connect your agent**. The choice is saved per project.
2. Copy the config shown there into the agent:
   - Antigravity: `mcp_config.json` → `{"mcpServers": {"cv": {"serverUrl": "<url>"}}}`
   - Claude Code CLI: `claude mcp add --transport http cv <url>`
   - Copilot (VS Code): `.vscode/mcp.json` → `{"servers": {"cv": {"type": "http", "url": "<url>"}}}`
3. Optional: open the project folder in the agent. It holds `AGENTS.md` and
   `.agents/skills/`, which Antigravity, Copilot and Codex load by themselves.
4. Work in the agent, or click a button on `/agent`: with an outside agent the
   buttons copy the task's prompt to paste into it. The same prompts are MCP
   prompts (`plan_annotation`, `auto_annotate`, `review`, `pipeline_<step>`).

Whatever the agent:
- Its tool calls, results, Verify links and images appear in the activity log
  as a "<client> session" task. **Stop** ends the session in the log; idle
  sessions close after `AGENT_EXTERNAL_IDLE_SEC`.
- `approve_batch`, `set_label_rule`, `train_model`, `mark_best_model` and
  `build_calibration` wait for Approve on `/agent`.
- The Roboflow key stays in the backend and is never sent to the agent.
- Extra tools give it what the built-in agent reads from disk:
  `get_project_context` (AGENTS.md), `list_skills` / `read_skill`,
  `read_playbook`, `read_memory`, `write_memory_note`. The skills and playbook
  are also MCP resources (`cv://skills/<name>/SKILL.md`, `cv://knowledge/playbook.md`).

### Authentication and other devices

The Agent page has the whole flow and a manual (**Connect your agent → Manual**).
In short:

- **Two sign-ins.** The agent signs in to its own account (Antigravity: Google;
  Claude Code: Claude account or API key; Copilot: GitHub). Separately, it
  presents an **access token** for this app's `cv` tools.
- **Access tokens** (`agent/access.py`) are created, listed and revoked in the
  UI (step 2). Each has a name, an agent and a scope (one project or all),
  and shows when and from which IP it was last used. Only the SHA-256 hash is
  stored, in `storage/agent/access_tokens.json`, and the token is shown once.
  Agents send it as `Authorization: Bearer c1mcp_…`, as `X-API-Key`, or, as a
  last resort for clients that drop headers, `?token=` (redacted from the log).
- **Rules:** a valid token works from any device and any address. Without a
  token only an agent on the backend machine (loopback address and Host) gets
  in, unless "Require a token for agents on this computer too" is on. Browser
  origins from other sites are refused. Tokens and settings can only be
  managed from the backend machine.
- **No fixed addresses.** The page lists the addresses this backend is
  reachable at, read from its network interfaces (LAN, VPN such as
  Tailscale, `<hostname>.local`), plus an optional **public URL** (tunnel,
  reverse proxy, DNS name) saved in the UI. Agents on other devices need the
  backend started with `HOST=0.0.0.0` and the port open in the firewall. The
  page warns when it is bound to 127.0.0.1 only.
- **Test** (step 4) makes the backend connect to the chosen address with the
  token, the way an agent would, and reports refused, 401, 403 or OK.
- Built-in Claude Code needs no token: it signs in with the backend machine's
  Claude Code login (or `ANTHROPIC_API_KEY`) and calls the tools in-process.
- OAuth is not offered on purpose: Antigravity's OAuth sign-in is unreliable
  today, and Claude Code ignores a static header when a server advertises
  OAuth. Bearer tokens work in both.

### Skills (`.agents/skills/`)

The CV-engineer skills live once, in the agent-neutral layout at the repo root:

```
.agents/skills/
  vision-pipeline/SKILL.md        choose-annotation-model/SKILL.md
  write-label-rule/SKILL.md       review-annotations/SKILL.md
  build-dataset/SKILL.md          train-and-evaluate/SKILL.md
  edge-export/SKILL.md
```

Each project gets the same files in `.claude/skills/<name>/SKILL.md` (Claude
Code) and `.agents/skills/<name>/SKILL.md` (Antigravity, Copilot, Codex and
others), refreshed before every task. The MCP server serves them as well. Edit
skills in `.agents/skills/` only.

## Data → model → edge pipeline (Pipeline tab)

The agent runs the workflow from [`KNOWLEDGE.md`](../KNOWLEDGE.md) (copied into
every project as `knowledge/playbook.md` before each task, together with the
`vision-pipeline`, `write-label-rule`, `build-dataset`, `train-and-evaluate` and
`edge-export` skills). The **Pipeline** tab on the Agent page shows each stage's
state, its results and a button that runs it as an agent task; **Do the next
step** runs whatever is next.

| Stage | What runs (backend `pipeline/`) | Approval |
|---|---|---|
| Label rule | Rule + fixed class order, written into CLAUDE.md | yes |
| Video intake | ffprobe inventory, quick hash, broken / duplicate flags, contact sheet, `clip_review.json` (keep / exclude / eval only), hold-out clips | |
| Frames | Sample at N fps, dHash thinning (>10 bits), dark-frame skip, frame index + ledger | |
| Pre-label | An auto-annotate job made of unused local frames → shows up in Verify & Edit | |
| Verify & fix | Existing Verify grid and editor | batch approval |
| Dataset | `set_vN`: accepted frames only, YOLO labels by class name, split by clip / 10-min window / batch, hold-out clips → test, train frames within 10 dHash bits of val/test dropped, per-source val yamls, `index.csv`, ledger copy | |
| Train | Ultralytics YOLO in a detached worker (pid, log, `save_period`, resume); fine-tune from the current best (AdamW 1e-4, freeze 10) or COCO yolov8s | yes |
| Evaluate | At the deployed conf / NMS IoU: mAP, P/R/F1, per class / source / clip, threshold sweep, FP/FN buckets, error contact sheet, comparison with the current best | promote: yes |
| Edge export | ONNX (opset 11, simplified, fixed size, batch 1) + ONNX≈.pt check, `classes.txt`, Hailo `.alls`, `compile.sh` (parse → HAR → compile, resumable), `emu_check.py`, `deploy.sh` (md5, parse-hef, backup, health check, rollback) | calibration set: yes |
| Mine failures | Weak detections, track gaps and count flips on unused frames → next pre-label round | |

- GPU steps run one at a time in `python -m pipeline.worker`; the auto-annotate
  queue waits while one runs. A backend restart re-attaches to a running
  training worker.
- Every data operation is appended to `CLEANUP_LOG.md`; nothing is deleted.
- Files live in `PIPELINE_DATA_DIR/<project>/` (default
  `backend/storage/pipeline/`): `inventory/`, `data/frames/`, `sets/set_vN/`,
  `runs/run_vN/`, `exports/model_vN/`, `mining/`, `ledger/`. Point
  `PIPELINE_DATA_DIR` at bulk storage; video is read only from
  `PIPELINE_VIDEO_ROOTS` (default: your home folder).
- The Hailo SDK is not installed here, so compile / deploy are generated scripts
  the user runs on the compile host; the agent never touches a device.

## Project folder (`backend/storage/agent/projects/<id>/`)

| Path | Contents |
|---|---|
| `CLAUDE.md` / `AGENTS.md` | Goal, target classes, Roboflow link, pipeline state, working rules (regenerated on save and before each task) |
| `memory/runs.jsonl` | Every run, review and decision (append-only) |
| `memory/what-worked.md` / `what-failed.md` | Durable lessons the agent writes |
| `.claude/skills/` and `.agents/skills/` | CV-engineer skills, refreshed from the repo's `.agents/skills/` before every task |
| `knowledge/playbook.md` | Copy of `KNOWLEDGE.md`, refreshed before every task |
| `tasks/<task>.json` / `.jsonl` | Task metadata and full event log |

## Using it

1. Open **CV-Engineer Agent** in the sidebar and create a project (goal,
   classes, Roboflow workspace/project; the slugs prefill from Auto-Annotate).
2. Connect Roboflow: reuse the key from Auto-Annotate or paste one. The key is
   held in backend memory only and is never passed to the model. For a fixed
   key, set `ROBOFLOW_API_KEY` in `backend/.env`.
3. Use the actions: **Plan the next annotation run**, **Auto-annotate with the
   best model**, **Review and approve clean batches**. Or type an instruction
   in the chat box. **Clear history** (top of the agent panel) deletes task logs
   and resets the session, optionally with the memory.
4. Watch the live log on the right; expand a tool call to see its input and
   result. Click the page buttons the agent adds to jump to the frames.

## Verify & Edit

- `/verify`: the batch grid. Accept / reject, approve batches, filter by
  status, reason and batch, export the accepted frames as a local ZIP.
- `/verify/edit`: the full editor from Annotate Manually (boxes, polygons,
  drag, SAM 2.1 Smart Select, Find Objects with AI including the YOLOv8 Hand
  batch scan and the ViT reference pool, undo/redo, Save & Accept)
  on the same job. Open it with **Edit Frames** / **Edit Rejected**, or **Edit
  this frame (E)** in the lightbox.

## Configuration (`backend/.env`)

| Variable | Default | |
|---|---|---|
| `CLAUDE_AGENT_MODEL` | `claude-opus-5-5` | Model for agent sessions |
| `CLAUDE_AGENT_MAX_TURNS` | `60` | Turn limit per task |
| `CLAUDE_AGENT_MAX_BUDGET_USD` | `5.0` | Cost limit per task |
| `CLAUDE_AGENT_APPROVAL_TIMEOUT_SEC` | `1800` | Unanswered approvals are declined after this |
| `ROBOFLOW_API_KEY` | unset | Optional server-side key |
| `ANTHROPIC_API_KEY` | unset | Use for shared/team deployments; otherwise the machine's Claude Code login is used |
| `PIPELINE_DATA_DIR` | `backend/storage/pipeline` | Frames, sets, runs, exports |
| `PIPELINE_VIDEO_ROOTS` | home folder | Where raw video may be read from |
| `PIPELINE_DEPLOY_CONF` / `_IOU` / `PIPELINE_IMGSZ` | `0.35` / `0.45` / `640` | Defaults for the deployed config (editable per project) |
| `AGENT_MCP_TOKEN` | unset | Optional fixed token valid for every project (scripts/CI); normally create tokens in the UI |
| `HOST` | `127.0.0.1` | Set `0.0.0.0` so agents on other devices can reach the backend |
| `AGENT_EXTERNAL_IDLE_SEC` | `1800` | An outside agent's session closes in the log after this much idle time |
| `AGENT_SKILLS_DIR` | `<repo>/.agents/skills` | Source of the bundled skills |

## Not built yet

Side-by-side comparison videos, CLIP-based slice evaluation, on-device HEF vs
`.pt` comparison, and the multi-reviewer assignment from the playbook's verify
page (§4).
