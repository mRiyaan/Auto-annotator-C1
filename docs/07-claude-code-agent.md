# 07 — CV-Engineer Agent (Claude Code backend, `/agent`)

The `/agent` page (the app's home page) runs a **headless Claude Code session**
as the project's computer-vision engineer. Each button (or chat message) becomes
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

## Project folder (`backend/storage/agent/projects/<id>/`)

| Path | Contents |
|---|---|
| `CLAUDE.md` | Goal, target classes, Roboflow link, working rules (regenerated on save) |
| `memory/runs.jsonl` | Every run, review and decision (append-only) |
| `memory/what-worked.md` / `what-failed.md` | Durable lessons the agent writes |
| `.claude/skills/` | CV-engineer skills, copied from `backend/agent/skills/` on create |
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
| `CLAUDE_AGENT_MAX_TURNS` | `40` | Turn limit per task |
| `CLAUDE_AGENT_MAX_BUDGET_USD` | `5.0` | Cost limit per task |
| `CLAUDE_AGENT_APPROVAL_TIMEOUT_SEC` | `1800` | Unanswered approvals are declined after this |
| `ROBOFLOW_API_KEY` | unset | Optional server-side key |
| `ANTHROPIC_API_KEY` | unset | Use for shared/team deployments; otherwise the machine's Claude Code login is used |

## Not built yet (next steps from the concept doc)

Train / evaluate tools (ultralytics), failure mining, one-click rework rounds,
dataset-split and training-config skills, and the Train / Results screens.
