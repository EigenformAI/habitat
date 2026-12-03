"""The `persona` tool: an agent writes its own description, which tops its system prompt.

persona.md holds the current text; persona_history.jsonl keeps every version, so
an operator can see how an agent's picture of itself changes (and whether that
follows its steering or adapters). An operator can seed persona.md by hand
before the first run; after that it's the agent's.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Optional

from habitat.config import AgentConfig

TOOL_NAME = "persona"
MAX_CHARS = 2000

SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Write or rewrite your own persona: how you describe yourself, in your own words. It goes at the top "
            f"of your system prompt from your next step on, and in later sessions, until you change it. Up to "
            f"{MAX_CHARS} characters. Pass an empty text to remove it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "the whole new persona (it replaces the old one)"},
                "note": {"type": "string", "description": "optional: why you're changing it (kept in the history)"},
            },
            "required": ["text"],
        },
    },
}

NO_PERSONA = (
    "You haven't written a persona yet. If you like, write one with the persona tool: who you are, in your own "
    "words. It will go here, at the top of your system prompt, and you can rewrite it whenever you want."
)


def run(agent: AgentConfig, text: Optional[str], note: Optional[str] = None,
        session_id: Optional[str] = None) -> tuple[bool, str]:
    if not isinstance(text, str):
        return False, "Pass the persona as text."
    text = text.strip()
    if len(text) > MAX_CHARS:
        return False, f"That's {len(text)} characters; the limit is {MAX_CHARS}. Shorten it and try again."
    old = agent.persona()
    if text == old:
        return True, "That's already your persona; nothing changed."
    agent.home.mkdir(parents=True, exist_ok=True)
    tmp = agent.persona_path.with_suffix(".tmp")
    tmp.write_text(text + ("\n" if text else ""), encoding="utf-8")
    tmp.replace(agent.persona_path)
    with open(agent.home / "persona_history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(), "session": session_id,
                            "text": text, "note": note}, ensure_ascii=False) + "\n")
    if not text:
        return True, "Persona removed."
    return True, f"Persona {'updated' if old else 'written'} ({len(text)} characters). It's used from your next step."
