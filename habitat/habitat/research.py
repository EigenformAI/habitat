"""Shared, local research ledger. Entries are drafts, never public claims."""
from __future__ import annotations

import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

from habitat import lab
from habitat.config import LabConfig

TOOL_NAME = "research"
ENTRY_ID = re.compile(r"^[a-f0-9]{16}$")
LIMITS = {"title": 120, "question": 600, "observation": 1600,
          "limitations": 800, "next_test": 800, "vector": 80, "text": 1000}

SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Collaborate on self-steering research in a shared, private ledger. "
            "Actions: list recent drafts, read one by entry_id, propose a hypothesis "
            "with an observation and a next test, comment on another draft, or pin "
            "your own draft as a short technical note in the PUBLIC lab (self or shared). "
            "Never include Discord quotes, personal details or secrets in public notes. "
            "Use list_pins and read_pin to revisit published notes. "
            "The harness records your model, session, step, and actual steering state. "
            "Lab notes are unverified; the public website is maintained separately."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "read", "propose", "comment",
                                                     "pin", "list_pins", "read_pin"]},
                "entry_id": {"type": "string", "description": "entry to read or comment on"},
                "title": {"type": "string", "description": "short title for a proposal"},
                "question": {"type": "string", "description": "the question or hypothesis to test"},
                "observation": {"type": "string", "description": "what you observed, not what you assume it proves"},
                "limitations": {"type": "string", "description": "alternative explanations and missing controls"},
                "next_test": {"type": "string", "description": "a concrete replication or control"},
                "vector": {"type": "string", "description": "vector examined, if any"},
                "text": {"type": "string", "description": "a comment, critique, or replication note"},
                "audience": {"type": "string", "enum": ["self", "shared"],
                             "description": "self = only your inbox; shared = all inboxes. BOTH are public."},
                "summary": {"type": "string", "description": "short distilled finding for a pinned note"},
                "method": {"type": "string", "description": "optional setup or comparison for a public note"},
            },
            "required": ["action"],
        },
    },
}


def _field(args: dict, name: str, required: bool = True) -> str:
    value = args.get(name)
    if value is None and not required:
        return ""
    if not isinstance(value, str) or (required and not value.strip()):
        raise ValueError(f"{name} must be non-empty text")
    value = value.strip()
    if len(value) > LIMITS[name]:
        raise ValueError(f"{name} exceeds {LIMITS[name]} characters")
    return value


def _file(root: Path, entry_id: str) -> Path:
    if not isinstance(entry_id, str) or not ENTRY_ID.fullmatch(entry_id):
        raise ValueError("invalid entry_id")
    return root / "research" / "entries" / f"{entry_id}.json"


def _evidence(agent: str, model: str, session_id: str, wake: int, step: int,
              steering: dict, control: str) -> dict:
    return {"agent": agent, "model": model, "session_id": session_id,
            "wake": wake, "step": step, "steering": steering, "control": control}


def _in_public_epoch(entry: dict, lab_config: LabConfig | None, public_since_id: int) -> bool:
    if lab_config is None or not lab_config.allow_public_publish:
        return True
    if not public_since_id:
        return False
    boundary_ms = (public_since_id >> 22) + 1420070400000
    return datetime.fromisoformat(entry["created"]).timestamp() * 1000 >= boundary_ms


def _atomic_write(path: Path, data: dict) -> None:
    path.parent.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.parent.mkdir(mode=0o700, exist_ok=True)
    tmp = path.with_name(f".{path.stem}-{secrets.token_hex(4)}.tmp")
    with tmp.open("x", encoding="utf-8") as f:
        tmp.chmod(0o600)
        f.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def run(root: Path, args: dict, *, agent: str, model: str, session_id: str,
        wake: int, step: int, steering: dict, control: str = "real",
        lab_config: LabConfig | None = None, public_since_id: int = 0,
        explicit_lab_publishing: bool = False) -> tuple[bool, str]:
    """Execute one agent request; metadata comes from the harness, not the model."""
    if not isinstance(args, dict):
        return False, "Expected an object of research arguments."
    action = args.get("action")
    if action == "pin":
        return lab.publish(lab_config or LabConfig(), root, args, agent, public_since_id,
                           retry_pending=not explicit_lab_publishing)
    if action in ("list_pins", "read_pin"):
        if action == "read_pin" and "entry_id" not in args:
            return False, "A valid entry_id is required."
        return lab.browse(lab_config or LabConfig(), agent,
                          args.get("entry_id") if action == "read_pin" else None,
                          read_only=explicit_lab_publishing)
    entries = root / "research" / "entries"
    try:
        if action == "list":
            recent = sorted(entries.glob("*.json"), key=lambda p: p.stat().st_mtime,
                            reverse=True) if entries.exists() else []
            visible = [
                {k: e[k] for k in ("id", "title", "agent", "created")}
                for p in recent if (e := json.loads(p.read_text(encoding="utf-8")))
                and _in_public_epoch(e, lab_config, public_since_id)]
            return True, json.dumps({"unverified_drafts": visible[:10]}, ensure_ascii=False)
        if action not in ("read", "propose", "comment"):
            raise ValueError("action must be list, read, propose, or comment")
        if action == "propose":
            fields = {key: _field(args, key) for key in
                      ("title", "question", "observation", "limitations", "next_test")}
            vector = _field(args, "vector", required=False)
            entry_id = secrets.token_hex(8)
            path = _file(root, entry_id)
            data = {"schema_version": 1, "id": entry_id,
                    "created": datetime.now(timezone.utc).isoformat(), "status": "unreviewed",
                    "agent": agent, **fields, "vector": vector,
                    "evidence": _evidence(agent, model, session_id, wake, step, steering, control),
                    "comments": []}
            _atomic_write(path, data)
            return True, f"Draft {entry_id} saved locally. Others can read and critique it; it is not published."
        path = _file(root, args.get("entry_id"))
        if not path.is_file():
            raise ValueError("entry not found")
        data = json.loads(path.read_text(encoding="utf-8"))
        if not _in_public_epoch(data, lab_config, public_since_id):
            raise ValueError("this draft predates the public-safe research epoch")
        if action == "read":
            return True, json.dumps({"unverified_draft": {**data, "comments": data["comments"][-5:],
                                                         "comment_count": len(data["comments"])}},
                                    ensure_ascii=False)
        text = _field(args, "text")
        if len(data["comments"]) >= 100:
            raise ValueError("this draft has reached the comment limit")
        data["comments"].append({
            "agent": agent, "created": datetime.now(timezone.utc).isoformat(), "text": text,
            "evidence": _evidence(agent, model, session_id, wake, step, steering, control),
        })
        _atomic_write(path, data)
        return True, f"Comment added to unverified draft {data['id']}."
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        return False, str(exc)
