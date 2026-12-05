"""Agent-owned, model-matched notes about vector versions, kept private across epochs."""
from __future__ import annotations

import json
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

from habitat.config import AgentConfig, HabitatConfig

TOOL_NAME = "library"
MAX_NOTE_CHARS = 1200
ENTRY_ID = re.compile(r"[0-9a-f]{32}")
SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Optional private vector notebook: record a provisional observation tied to the current "
            "vector's hash, list your previous notes, or read one. Notes are not verified effects "
            "or public findings. Nothing is copied into your prompt unless you read it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["record", "list", "read"]},
                "concept": {"type": "string", "description": "vector on your menu, or list filter"},
                "note": {"type": "string", "description": "provisional observation, at most 1200 characters"},
                "trial_id": {"type": "string", "description": "optional private bench trial to link"},
                "entry_id": {"type": "string", "description": "entry to read or start listing after"},
            },
            "required": ["action"],
        },
    },
}


def _folder(agent: AgentConfig) -> Path:
    folder = agent.home / "solo-library"
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    folder.chmod(0o700)
    return folder


def _records(agent: AgentConfig, model: str) -> list[dict]:
    entries = []
    for path in _folder(agent).glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("model") == model:
            entries.append(record)
    return sorted(entries, key=lambda entry: (entry["created_utc"], entry["entry_id"]), reverse=True)


def run(agent: AgentConfig, session, cfg: HabitatConfig, args: dict) -> tuple[bool, str]:
    if not isinstance(args, dict):
        return False, "Pass library arguments as an object."
    model = agent.model_name(cfg.model.name)
    action = args.get("action")
    if action == "read":
        entry_id = args.get("entry_id")
        if not isinstance(entry_id, str) or not ENTRY_ID.fullmatch(entry_id):
            return False, "Unknown private entry ID."
        path = _folder(agent) / f"{entry_id}.json"
        if not path.is_file():
            return False, "Unknown private entry ID."
        entry = json.loads(path.read_text(encoding="utf-8"))
        if entry.get("model") != model:
            return False, "Entry belongs to a different model."
        return True, json.dumps(entry, ensure_ascii=False)

    if action == "list":
        concept = args.get("concept")
        if concept is not None and not isinstance(concept, str):
            return False, "Concept must be a vector name."
        entries = [item for item in _records(agent, model)
                   if concept is None or item["vector"] == concept]
        cursor = args.get("entry_id")
        if cursor is not None:
            positions = [i for i, item in enumerate(entries) if item["entry_id"] == cursor]
            if not positions:
                return False, "Unknown list cursor."
            entries = entries[positions[0] + 1:]
        page = entries[:10]
        return True, json.dumps({
            "entries": [{key: item[key] for key in
                         ("entry_id", "vector", "vector_sha256", "created_utc", "epoch", "trial_id")}
                        for item in page],
            "next_entry_id": page[-1]["entry_id"] if len(entries) > 10 else None,
        }, ensure_ascii=False)

    if action != "record":
        return False, "Use record, list, or read."
    concept, note = args.get("concept"), args.get("note")
    if not isinstance(concept, str):
        return False, "Choose a vector on your menu."
    entry = session.steer.registry.get(concept)
    if entry is None:
        return False, "That vector is not on your model-matched menu."
    if not isinstance(note, str) or not note.strip() or len(note) > MAX_NOTE_CHARS:
        return False, f"Write a provisional note of at most {MAX_NOTE_CHARS} characters."
    vector_sha = session.steer.registry.vector_sha256(entry)
    trial_id = args.get("trial_id")
    if trial_id is not None:
        if not isinstance(trial_id, str) or not ENTRY_ID.fullmatch(trial_id):
            return False, "Unknown private bench trial."
        trial_path = agent.home / "solo-bench" / agent.epoch / f"{trial_id}.json"
        if not trial_path.is_file():
            return False, "Unknown private bench trial."
        trial = json.loads(trial_path.read_text(encoding="utf-8"))
        if trial.get("model") != model or trial.get("vector_sha256") != vector_sha:
            return False, "That bench trial belongs to a different model or vector version."
    prior = next((item for item in _records(agent, model)
                  if item["vector_sha256"] == vector_sha and
                  item["vector"] == concept and item["note"] == note.strip()), None)
    if prior:
        return True, f"That note is already in your private library as {prior['entry_id']}."
    record = {
        "entry_id": secrets.token_hex(16), "created_utc": datetime.now(timezone.utc).isoformat(),
        "agent": agent.name, "model": model, "epoch": agent.epoch, "session_id": session.id,
        "wake": session.wakes, "adapter": session.run_id, "vector": concept,
        "vector_sha256": vector_sha, "layer": entry.layer,
        "note": note.strip(), "trial_id": trial_id,
    }
    path = _folder(agent) / f"{record['entry_id']}.json"
    with path.open("x", encoding="utf-8") as out:
        json.dump(record, out, ensure_ascii=False, indent=2)
    path.chmod(0o600)
    return True, f"Private note recorded as {record['entry_id']}. This does not verify the vector."
