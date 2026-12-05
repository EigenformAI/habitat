"""Revisable working notes shared by an agent's successive sessions."""
from __future__ import annotations

from pathlib import Path

from habitat.config import AgentConfig

TOOL_NAME = "scratchpad"
MAX_CHARS = 2000

SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Replace your optional working notes for future sessions. Record questions, observations, or "
            "experiments you may want to revisit, not a fixed description of who you are. "
            f"Up to {MAX_CHARS} characters; empty text clears them."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "the complete new notes (replaces the old notes)"},
            },
            "required": ["text"],
        },
    },
}


def path(agent: AgentConfig, session_id: str) -> Path:
    return agent.home / (f"scratchpad-{agent.epoch}.md" if agent.epoch else "scratchpad.md")


def read(agent: AgentConfig, session_id: str | None) -> str:
    file = path(agent, session_id or "")
    if not file.exists() and session_id and not agent.epoch:
        file = agent.home / "scratchpads" / f"{session_id}.md"
    return file.read_text(encoding="utf-8").strip() if file.exists() else ""


def carry_forward(agent: AgentConfig, session_id: str) -> None:
    """Migrate the last session's notes, keeping its original file untouched."""
    file = path(agent, session_id)
    previous = agent.home / "scratchpads" / f"{session_id}.md"
    if not file.exists() and previous.exists():
        file.write_text(previous.read_text(encoding="utf-8"), encoding="utf-8")
        file.chmod(0o600)


def run(agent: AgentConfig, session_id: str, text: str | None) -> tuple[bool, str]:
    if not isinstance(text, str):
        return False, "Pass working notes as text."
    text = text.strip()
    if len(text) > MAX_CHARS:
        return False, f"That's {len(text)} characters; the limit is {MAX_CHARS}. Shorten it and try again."
    if text == read(agent, session_id):
        return True, "Those are already your working notes; nothing changed."
    file = path(agent, session_id)
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(text + ("\n" if text else ""), encoding="utf-8")
    tmp.chmod(0o600)
    tmp.replace(file)
    return True, f"Working notes {'updated' if text else 'cleared'} for future sessions."
