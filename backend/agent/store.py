"""Agent projects: one folder per project holding its context, memory and skills.

Layout of storage/agent/projects/<project_id>/:
    project.json            project settings + Claude Code session id
    CLAUDE.md               project context Claude Code reads on every task
    AGENTS.md               the same context for other agents (Antigravity, Copilot, Codex, ...)
    memory/runs.jsonl       every annotation run / decision (append-only)
    memory/what-worked.md   best models, prompts, thresholds for this data
    memory/what-failed.md   weak classes, hard scenes, mistakes to avoid
    .claude/skills/         CV-engineer skills for Claude Code (copied from <repo>/.agents/skills)
    .agents/skills/         the same skills in the agent-neutral location
    knowledge/playbook.md   copy of KNOWLEDGE.md
    tasks/<task_id>.jsonl   event log of each agent task (for replay in the UI)
"""
from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent import config as agent_config
from agent.schemas import AgentProject, AgentProjectCreate, AgentProjectUpdate

_LOCK = threading.Lock()
_ID_RE = re.compile(r"^[a-zA-Z0-9_-]+$")

MEMORY_FILES = ("runs.jsonl", "what-worked.md", "what-failed.md")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def validate_id(value: str) -> str:
    if not value or not _ID_RE.match(value):
        raise ValueError("Invalid id.")
    return value


def project_dir(project_id: str) -> Path:
    return agent_config.AGENT_PROJECTS_DIR / validate_id(project_id)


def _project_file(project_id: str) -> Path:
    return project_dir(project_id) / "project.json"


def _write_project(project: AgentProject) -> None:
    path = _project_file(project.id)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(project.model_dump_json(indent=2), encoding="utf-8")
    tmp.replace(path)


# Where each agent family looks for workspace skills.
SKILL_DIRS = (Path(".claude") / "skills", Path(".agents") / "skills")


def render_claude_md(project: AgentProject, skills_dir: str = ".claude/skills") -> str:
    classes = ", ".join(project.classes) if project.classes else "(not set yet)"
    rf = (
        f"{project.roboflowWorkspace or '(default workspace)'} / {project.roboflowProject}"
        if project.roboflowProject
        else "(not linked yet)"
    )
    return f"""# Project: {project.name}

You are the computer-vision engineer for this project, working through the
Control One Auto-Annotator backend. People use a dashboard; each of their
clicks arrives here as a task. Do the work with the `cv` tools, explain your
reasoning briefly, and record what you learn in memory.

## Goal
{project.goal or "(not set yet)"}

## Target classes
{classes}

## Roboflow
Workspace / project: {rf}
The Roboflow API key is injected by the backend; never ask for it or print it.

## Pipeline (KNOWLEDGE.md)
{_pipeline_section(project)}

## How to work
- Read `memory/what-worked.md`, `memory/what-failed.md` and the tail of
  `memory/runs.jsonl` before making a decision, so each round starts where the
  last one ended.
- Use the skills in `{skills_dir}/` for model choice, review and pipeline
  decisions. Without this folder open, the same files come from the MCP tools
  `cv.get_project_context`, `cv.list_skills` / `cv.read_skill`, `cv.read_playbook`,
  `cv.read_memory` and `cv.write_memory_note`.
- Every GPU action goes through the `cv` tools (they use the backend's job
  queue). Never try to run models or shell commands yourself.
- Approving a batch requires human approval; the dashboard asks the user.
- Review and edits happen in this dashboard (Verify & Edit); nothing is pushed
  back to Roboflow. Use `cv.show_page` to send the user to the frames to check.
- After each run, call `cv.record_run` with what you did and the outcome, and
  update `what-worked.md` / `what-failed.md` when you learn something durable.
- Bounding boxes are integer [xmin, ymin, xmax, ymax] normalized to 0..1000.
- For pipeline work follow `knowledge/playbook.md` and the `vision-pipeline`
  skill: label rule first; people verify, models pre-label; split by time and
  source; evaluate the way you deploy; never delete (the backend moves and
  logs); ask before long or irreversible steps (those tools need approval).
"""


def _pipeline_section(project: AgentProject) -> str:
    try:
        from pipeline import paths as ppaths

        meta = ppaths.meta(project.id)
    except Exception:
        return "(pipeline unavailable)"
    rule = meta.get("labelRule") or "(not written yet: write it before any annotation round)"
    order = ", ".join(f"{i}: {c}" for i, c in enumerate(meta.get("classOrder") or [])) or "(not set)"
    best = meta.get("currentBestRun") or "(none yet)"
    holdout = ", ".join(meta.get("holdoutClips") or []) or "(none)"
    return (
        f"Stages: label rule → video intake → frames → pre-label → Verify & fix → "
        f"dataset (set_vN) → train (run_vN) → evaluate → edge export (model_vN) → "
        f"mine failures → next round. Use `cv.pipeline_status` to see where we are.\n\n"
        f"**Label rule:** {rule}\n\n"
        f"**Class order:** {order}\n\n"
        f"**Deployed config:** conf {meta.get('deployConf')}, NMS IoU {meta.get('deployIou')}, "
        f"imgsz {meta.get('imgsz')}, letterbox with black bars\n\n"
        f"**Current best model:** {best}  ·  **Hold-out clips:** {holdout}\n\n"
        f"The playbook is `knowledge/playbook.md` (read the relevant section before a stage)."
    )


def _init_workspace(project: AgentProject) -> None:
    root = project_dir(project.id)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    (root / "tasks").mkdir(parents=True, exist_ok=True)
    mem = root / "memory"
    if not (mem / "runs.jsonl").exists():
        (mem / "runs.jsonl").write_text("", encoding="utf-8")
    if not (mem / "what-worked.md").exists():
        (mem / "what-worked.md").write_text(
            "# What worked\n\nNothing recorded yet.\n", encoding="utf-8"
        )
    if not (mem / "what-failed.md").exists():
        (mem / "what-failed.md").write_text(
            "# What failed\n\nNothing recorded yet.\n", encoding="utf-8"
        )
    sync_skills(project.id)
    sync_knowledge(project.id)
    write_context_files(project)


def render_agents_md(project: AgentProject) -> str:
    return render_claude_md(project, skills_dir=".agents/skills")


def write_context_files(project: AgentProject) -> None:
    """CLAUDE.md for Claude Code, AGENTS.md for every other agent."""
    root = project_dir(project.id)
    (root / "CLAUDE.md").write_text(render_claude_md(project), encoding="utf-8")
    (root / "AGENTS.md").write_text(render_agents_md(project), encoding="utf-8")


def sync_knowledge(project_id: str) -> None:
    src = agent_config.KNOWLEDGE_FILE
    if src.exists():
        dest = project_dir(project_id) / "knowledge" / "playbook.md"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)


def refresh_workspace(project: AgentProject) -> None:
    """Rewrite CLAUDE.md / AGENTS.md, refresh skills and the playbook before each task."""
    sync_skills(project.id)
    sync_knowledge(project.id)
    write_context_files(project)


def sync_skills(project_id: str) -> None:
    """Copy the bundled CV-engineer skills into the project.

    They go to .claude/skills/ (Claude Code) and .agents/skills/ (Antigravity,
    Copilot, Codex and other agents), with the same <name>/SKILL.md nesting.
    Bundled skills are refreshed on every call so projects pick up updates; the
    agent cannot write to these folders, and extra project-only skills are kept.
    """
    src_root = agent_config.SKILLS_TEMPLATE_DIR
    if not src_root.exists():
        return
    for rel in SKILL_DIRS:
        dest_root = project_dir(project_id) / rel
        dest_root.mkdir(parents=True, exist_ok=True)
        for skill in src_root.iterdir():
            if skill.is_dir() and (skill / "SKILL.md").exists():
                shutil.copytree(skill, dest_root / skill.name, dirs_exist_ok=True)


def list_skills() -> List[Dict[str, str]]:
    """Name + description of each bundled skill (from its SKILL.md front matter)."""
    out: List[Dict[str, str]] = []
    root = agent_config.SKILLS_TEMPLATE_DIR
    if not root.exists():
        return out
    for skill_md in sorted(root.glob("*/SKILL.md")):
        meta = {"name": skill_md.parent.name, "description": ""}
        text = skill_md.read_text(encoding="utf-8")
        if text.startswith("---"):
            for line in text.split("---", 2)[1].splitlines():
                key, _, value = line.partition(":")
                if key.strip() in ("name", "description"):
                    meta[key.strip()] = value.strip()
        out.append(meta)
    return out


def read_skill(name: str) -> Optional[str]:
    try:
        validate_id(name)
    except ValueError:
        return None
    path = agent_config.SKILLS_TEMPLATE_DIR / name / "SKILL.md"
    return path.read_text(encoding="utf-8") if path.exists() else None


def create_project(body: AgentProjectCreate) -> AgentProject:
    now = _now_iso()
    project = AgentProject(
        id=f"p-{uuid.uuid4().hex[:10]}",
        createdAtIso=now,
        updatedAtIso=now,
        **body.model_dump(),
    )
    with _LOCK:
        project_dir(project.id).mkdir(parents=True, exist_ok=True)
        _write_project(project)
        _init_workspace(project)
    return project


def get_project(project_id: str) -> Optional[AgentProject]:
    try:
        path = _project_file(project_id)
    except ValueError:
        return None
    if not path.exists():
        return None
    return AgentProject.model_validate_json(path.read_text(encoding="utf-8"))


def list_projects() -> List[AgentProject]:
    out: List[AgentProject] = []
    for path in agent_config.AGENT_PROJECTS_DIR.glob("*/project.json"):
        try:
            out.append(AgentProject.model_validate_json(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    out.sort(key=lambda p: p.updatedAtIso, reverse=True)
    return out


def update_project(project_id: str, body: AgentProjectUpdate) -> Optional[AgentProject]:
    with _LOCK:
        project = get_project(project_id)
        if not project:
            return None
        changes = body.model_dump(exclude_unset=True)
        project = project.model_copy(update={**changes, "updatedAtIso": _now_iso()})
        _write_project(project)
        write_context_files(project)
    return project


def set_session_id(project_id: str, session_id: str) -> None:
    with _LOCK:
        project = get_project(project_id)
        if not project or project.sessionId == session_id:
            return
        project = project.model_copy(
            update={"sessionId": session_id, "updatedAtIso": _now_iso()}
        )
        _write_project(project)


def reset_session(project_id: str) -> None:
    with _LOCK:
        project = get_project(project_id)
        if not project:
            return
        _write_project(
            project.model_copy(update={"sessionId": None, "updatedAtIso": _now_iso()})
        )


def clear_memory(project_id: str) -> None:
    mem = project_dir(project_id) / "memory"
    with _LOCK:
        (mem / "runs.jsonl").write_text("", encoding="utf-8")
        (mem / "what-worked.md").write_text(
            "# What worked\n\nNothing recorded yet.\n", encoding="utf-8"
        )
        (mem / "what-failed.md").write_text(
            "# What failed\n\nNothing recorded yet.\n", encoding="utf-8"
        )


def delete_project(project_id: str) -> bool:
    with _LOCK:
        root = project_dir(project_id)
        if not root.exists():
            return False
        shutil.rmtree(root)
    return True


def append_run(project_id: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    record = {"atIso": _now_iso(), **entry}
    path = project_dir(project_id) / "memory" / "runs.jsonl"
    with _LOCK, path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def read_memory(project_id: str) -> Dict[str, Any]:
    mem = project_dir(project_id) / "memory"
    runs: List[Dict[str, Any]] = []
    runs_path = mem / "runs.jsonl"
    if runs_path.exists():
        for line in runs_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                runs.append(json.loads(line))
            except json.JSONDecodeError:
                continue

    def _read(name: str) -> str:
        p = mem / name
        return p.read_text(encoding="utf-8") if p.exists() else ""

    return {
        "runs": runs,
        "whatWorked": _read("what-worked.md"),
        "whatFailed": _read("what-failed.md"),
    }


MEMORY_NOTE_FILES = {"what-worked": "what-worked.md", "what-failed": "what-failed.md"}


def append_memory_note(project_id: str, which: str, text: str) -> str:
    """Append a bullet to memory/what-worked.md or what-failed.md."""
    name = MEMORY_NOTE_FILES.get(which)
    if not name:
        raise ValueError(f"file must be one of {sorted(MEMORY_NOTE_FILES)}")
    text = " ".join(text.split())
    if not text:
        raise ValueError("text is empty")
    path = project_dir(project_id) / "memory" / name
    with _LOCK:
        current = path.read_text(encoding="utf-8") if path.exists() else ""
        if "Nothing recorded yet." in current:
            current = current.replace("Nothing recorded yet.\n", "")
        if current and not current.endswith("\n"):
            current += "\n"
        path.write_text(f"{current}- {_now_iso()[:10]}: {text}\n", encoding="utf-8")
    return name


# ---- task event logs -------------------------------------------------------

def task_log_path(project_id: str, task_id: str) -> Path:
    return project_dir(project_id) / "tasks" / f"{validate_id(task_id)}.jsonl"


def append_task_event(project_id: str, task_id: str, event: Dict[str, Any]) -> None:
    path = task_log_path(project_id, task_id)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")


def read_task_events(project_id: str, task_id: str) -> List[Dict[str, Any]]:
    path = task_log_path(project_id, task_id)
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events
