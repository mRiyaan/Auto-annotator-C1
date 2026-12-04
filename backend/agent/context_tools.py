"""`cv` tools that hand an outside agent the project's context over MCP.

The built-in Claude Code runner works inside the project folder and reads
CLAUDE.md, skills, the playbook and memory from disk. An agent connected
through the MCP gateway (Antigravity, the Claude Code CLI, Copilot, ...) may
run anywhere, so these tools serve the same files: AGENTS.md, the skills in
`.agents/skills/<name>/SKILL.md`, knowledge/playbook.md and memory/.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from claude_agent_sdk import tool

from agent import config as agent_config
from agent import store

CONTEXT_TOOL_NAMES = (
    "get_project_context",
    "list_skills",
    "read_skill",
    "read_playbook",
    "read_memory",
    "write_memory_note",
)


def _text(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, str):
        payload = json.dumps(payload, ensure_ascii=False, default=str)
    return {"content": [{"type": "text", "text": payload}]}


def _error(message: str) -> Dict[str, Any]:
    return {"content": [{"type": "text", "text": message}], "is_error": True}


def playbook_section(text: str, section: str) -> str:
    """Return the playbook section whose heading starts with or contains `section`."""
    section = section.strip().lstrip("§").strip()
    if not section:
        return text
    lines = text.splitlines()
    heads = [(i, ln) for i, ln in enumerate(lines) if re.match(r"^#{2,3} ", ln)]
    for idx, (i, ln) in enumerate(heads):
        title = ln.lstrip("#").strip()
        if title.startswith(f"{section}.") or title.startswith(f"{section} ") or (
            not section[0].isdigit() and section.lower() in title.lower()
        ):
            level = len(ln) - len(ln.lstrip("#"))
            end = len(lines)
            for j, other in heads[idx + 1:]:
                if len(other) - len(other.lstrip("#")) <= level:
                    end = j
                    break
            return "\n".join(lines[i:end]).strip()
    return ""


def build_context_tools(project_id: str) -> List[Any]:
    @tool(
        "get_project_context",
        "Read this project's AGENTS.md: goal, target classes, Roboflow link, the "
        "current pipeline state (label rule, class order, deployed config, best "
        "model) and the working rules. Call this first in every new session.",
        {},
    )
    async def get_project_context(_args: Dict[str, Any]) -> Dict[str, Any]:
        project = store.get_project(project_id)
        if not project:
            return _error(f"Project {project_id} not found.")
        store.refresh_workspace(project)
        folder = store.project_dir(project_id).resolve()
        return _text(
            store.render_agents_md(project)
            + f"\n\n---\nProject folder (if your agent can open it): {folder}\n"
            "Skills: call `list_skills` / `read_skill`. Playbook: `read_playbook`. "
            "Memory: `read_memory` / `write_memory_note` / `record_run`.\n"
        )

    @tool(
        "list_skills",
        "List the CV-engineer skills (name + when to use it). Read the matching "
        "skill with read_skill before doing that kind of work.",
        {},
    )
    async def list_skills(_args: Dict[str, Any]) -> Dict[str, Any]:
        return _text(store.list_skills())

    @tool(
        "read_skill",
        "Read one skill's SKILL.md (step-by-step instructions), e.g. "
        "vision-pipeline, choose-annotation-model, review-annotations.",
        {
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Skill name from list_skills"}},
            "required": ["name"],
        },
    )
    async def read_skill(args: Dict[str, Any]) -> Dict[str, Any]:
        text = store.read_skill(str(args.get("name", "")).strip())
        if text is None:
            names = ", ".join(s["name"] for s in store.list_skills())
            return _error(f"No skill named {args.get('name')!r}. Available: {names}")
        return _text(text)

    @tool(
        "read_playbook",
        "Read the vision data → model → edge playbook (KNOWLEDGE.md). Pass a "
        "section number such as '2.3' or '7', or a word from a heading such as "
        "'Evaluation'; leave it empty for the whole playbook.",
        {
            "type": "object",
            "properties": {"section": {"type": "string"}},
        },
    )
    async def read_playbook(args: Dict[str, Any]) -> Dict[str, Any]:
        src = agent_config.KNOWLEDGE_FILE
        if not src.exists():
            return _error("The playbook (KNOWLEDGE.md) is not installed on this backend.")
        text = src.read_text(encoding="utf-8")
        section = str(args.get("section") or "")
        out = playbook_section(text, section)
        if not out:
            heads = [ln.lstrip("#").strip() for ln in text.splitlines() if re.match(r"^#{2,3} ", ln)]
            return _error(f"No section {section!r}. Headings: " + "; ".join(heads))
        return _text(out)

    @tool(
        "read_memory",
        "Read the project's memory: what-worked.md, what-failed.md and the last "
        "`runs` entries of runs.jsonl. Read it before choosing models or settings.",
        {
            "type": "object",
            "properties": {"runs": {"type": "integer", "minimum": 0, "maximum": 200}},
        },
    )
    async def read_memory(args: Dict[str, Any]) -> Dict[str, Any]:
        mem = store.read_memory(project_id)
        n = int(args.get("runs", 20) or 0)
        return _text({
            "whatWorked": mem["whatWorked"],
            "whatFailed": mem["whatFailed"],
            "recentRuns": mem["runs"][-n:] if n else [],
            "totalRuns": len(mem["runs"]),
        })

    @tool(
        "write_memory_note",
        "Add a durable lesson to memory: file 'what-worked' (models, prompts, "
        "thresholds that worked) or 'what-failed' (weak classes, hard scenes, "
        "mistakes). One sentence per note. Use record_run for per-run logs.",
        {
            "type": "object",
            "properties": {
                "file": {"type": "string", "enum": ["what-worked", "what-failed"]},
                "text": {"type": "string"},
            },
            "required": ["file", "text"],
        },
    )
    async def write_memory_note(args: Dict[str, Any]) -> Dict[str, Any]:
        try:
            name = store.append_memory_note(project_id, str(args.get("file")), str(args.get("text", "")))
        except ValueError as exc:
            return _error(str(exc))
        return _text({"saved": True, "file": f"memory/{name}"})

    return [get_project_context, list_skills, read_skill, read_playbook, read_memory, write_memory_note]
