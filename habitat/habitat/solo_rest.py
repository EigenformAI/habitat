"""Allow an agent to rest; pause exact repeated blocks without manufacturing activity."""
from __future__ import annotations

import json
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

from habitat.config import AgentConfig

TOOL_NAME = "rest"
SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Optional: stop waking for 15 minutes to 12 hours when you have nothing you want to do "
            "right now. Your checkpoint and private notes remain unchanged."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "minutes": {"type": "integer", "description": "15 to 720 minutes"},
                "reason": {"type": "string", "description": "optional private reason, up to 200 characters"},
            },
            "required": ["minutes"],
        },
    },
}


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def path(agent: AgentConfig) -> Path:
    return agent.home / f"solo-rest-{agent.epoch}.json"


def seconds_remaining(agent: AgentConfig) -> float:
    file = path(agent)
    if not file.exists():
        return 0.0
    until = datetime.fromisoformat(json.loads(file.read_text(encoding="utf-8"))["until_utc"])
    return max(0.0, (until - now_utc()).total_seconds())


def pause(agent: AgentConfig, session, minutes: int, reason: str, source: str) -> str:
    until = now_utc() + timedelta(minutes=minutes)
    file = path(agent)
    if file.exists():
        previous = json.loads(file.read_text(encoding="utf-8"))
        existing = datetime.fromisoformat(previous["until_utc"])
        if existing > until:
            return previous["until_utc"]
    record = {"until_utc": until.isoformat(), "created_utc": now_utc().isoformat(),
              "session_id": session.id, "wake": session.wakes,
              "source": source, "reason": reason}
    temp = file.with_suffix(f".{secrets.token_hex(4)}.tmp")
    with temp.open("x", encoding="utf-8") as out:
        json.dump(record, out)
    temp.chmod(0o600)
    temp.replace(file)
    return record["until_utc"]


def run(agent: AgentConfig, session, args: dict) -> tuple[bool, str]:
    if not isinstance(args, dict):
        return False, "Pass rest arguments as an object."
    minutes, reason = args.get("minutes"), args.get("reason", "")
    if type(minutes) is not int or not 15 <= minutes <= 720:
        return False, "Choose a rest of 15 to 720 minutes."
    if not isinstance(reason, str) or len(reason) > 200:
        return False, "Give a reason of at most 200 characters, or leave it out."
    until = pause(agent, session, minutes, reason, "agent")
    return True, f"No new private blocks are scheduled before {until}. Your state is preserved."


def repeating_without_new_evidence(rows: list[dict], turns: int) -> bool:
    """Only exact repeated blocks without new comparisons or creation count as a loop."""
    completed = [row["block"] for row in rows if row["kind"] == "journal"]
    if len(completed) < 3:
        return False
    signatures = []
    for block in completed[-3:]:
        selected = [row for row in rows if row.get("block") == block]
        core = [row["raw_output"].strip() for row in selected if row["kind"] == "solo"]
        if len(core) != turns:
            return False
        if any(call["name"] == "create" and call["ok"]
               for row in selected for call in row.get("modulo_calls", [])):
            return False
        if any(tool.get("new") or
               (tool["name"] == "bench" and tool["ok"] and tool.get("action") == "compare")
               for row in selected for tool in row.get("tools", [])):
            return False
        signatures.append(core)
    return signatures[0] == signatures[1] == signatures[2]
