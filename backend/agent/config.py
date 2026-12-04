"""Configuration for the Claude Code agent backend (CV-engineer agent)."""
from __future__ import annotations

import os
from pathlib import Path

import config as base_config

AGENT_PACKAGE_DIR = Path(__file__).resolve().parent
SKILLS_TEMPLATE_DIR = AGENT_PACKAGE_DIR / "skills"
# The vision pipeline playbook (repo root); copied into each project as knowledge/playbook.md.
KNOWLEDGE_FILE = Path(os.getenv("AGENT_KNOWLEDGE_FILE", str(Path(__file__).resolve().parents[2] / "KNOWLEDGE.md")))

AGENT_STORAGE_DIR = base_config.STORAGE_DIR / "agent"
AGENT_PROJECTS_DIR = AGENT_STORAGE_DIR / "projects"
AGENT_PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

# Model used by the headless Claude Code session.
AGENT_MODEL = os.getenv("CLAUDE_AGENT_MODEL", "claude-opus-5-5").strip()

# Safety limits per task.
AGENT_MAX_TURNS = int(os.getenv("CLAUDE_AGENT_MAX_TURNS", "60"))
AGENT_MAX_BUDGET_USD = float(os.getenv("CLAUDE_AGENT_MAX_BUDGET_USD", "5.0"))

# How long a pending approval waits for a human before it is denied.
AGENT_APPROVAL_TIMEOUT_SEC = int(os.getenv("CLAUDE_AGENT_APPROVAL_TIMEOUT_SEC", "1800"))

# The agent's tools call this backend's own REST API, so every action goes
# through the existing job queue and GPU locks.
_host = os.getenv("HOST", "127.0.0.1").strip() or "127.0.0.1"
if _host in ("0.0.0.0", "::"):
    _host = "127.0.0.1"
SELF_API_BASE = os.getenv(
    "AGENT_SELF_API_BASE", f"http://{_host}:{os.getenv('PORT', '8000')}"
).rstrip("/")

# Optional server-side Roboflow key. A key sent from the UI is held in memory
# only and is never written to disk or shown to the model.
ROBOFLOW_API_KEY = os.getenv("ROBOFLOW_API_KEY", "").strip()
