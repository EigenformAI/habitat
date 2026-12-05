"""Private working state, indexed notebook, and immutable episodic traces.

Replaces the flat scratchpad.md + rolling chat-log memory with:
1. WorkingState: tiny, structured current focus (always in system prompt).
2. Notebook: append/update private notes; only a compact index is shown in prompt,
   full bodies are pulled on demand via the `note` tool.
3. Traces: immutable per-step records with stable `trace_id`s for provenance
   and low-friction `star` curation.
"""
from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

TOOL_NAME = "note"
MAX_INDEX_NOTES = 15
MAX_BODY_CHARS = 4000
MAX_TITLE_CHARS = 120
MAX_STATE_CHARS = 300

SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Manage your private notebook and working state. "
            "Actions: write (create/update a note), read (fetch full note by note_id), "
            "search (find notes by query or tag), set_state (update your current goal/hypothesis/next_step)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["write", "read", "search", "set_state"],
                },
                "note_id": {"type": "string", "description": "Note ID for read or updating an existing note"},
                "title": {"type": "string", "description": "Short note title (for write)"},
                "body": {"type": "string", "description": "Note body (for write)"},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional tags (for write or search)",
                },
                "trace_refs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional trace_ids backing this note",
                },
                "query": {"type": "string", "description": "Keyword query (for search)"},
                "goal": {"type": "string", "description": "Current goal (for set_state)"},
                "hypothesis": {"type": "string", "description": "Current hypothesis (for set_state)"},
                "next_step": {"type": "string", "description": "Immediate next step (for set_state)"},
            },
            "required": ["action"],
        },
    },
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _mem_dir(agent_home: Path) -> Path:
    d = agent_home / "memory"
    d.mkdir(parents=True, exist_ok=True)
    return d


# -- Working State ------------------------------------------------------------

def read_working_state(agent_home: Path) -> dict[str, str]:
    path = _mem_dir(agent_home) / "working_state.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def update_working_state(
    agent_home: Path,
    *,
    goal: Optional[str] = None,
    hypothesis: Optional[str] = None,
    next_step: Optional[str] = None,
) -> dict[str, str]:
    state = read_working_state(agent_home)
    for key, val in (("goal", goal), ("hypothesis", hypothesis), ("next_step", next_step)):
        if val is not None:
            cleaned = val.strip()[:MAX_STATE_CHARS]
            if cleaned:
                state[key] = cleaned
            else:
                state.pop(key, None)
    state["updated_at"] = _now_iso()
    path = _mem_dir(agent_home) / "working_state.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)
    return state


def format_working_state(agent_home: Path) -> str:
    state = read_working_state(agent_home)
    if not any(state.get(k) for k in ("goal", "hypothesis", "next_step")):
        return "(no active working state; use note(action=\"set_state\", ...) to set one)"
    lines = []
    for k in ("goal", "hypothesis", "next_step"):
        if state.get(k):
            lines.append(f"- {k}: {state[k]}")
    return "\n".join(lines)


# -- Private Notebook ---------------------------------------------------------

def _notes_path(agent_home: Path) -> Path:
    return _mem_dir(agent_home) / "notes.jsonl"


def load_notes(agent_home: Path) -> list[dict[str, Any]]:
    path = _notes_path(agent_home)
    if not path.exists():
        return []
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        nid = row.get("note_id")
        if not nid:
            continue
        if nid not in by_id:
            order.append(nid)
        by_id[nid] = row
    return [by_id[nid] for nid in order]


def format_notebook_index(agent_home: Path, limit: int = MAX_INDEX_NOTES) -> str:
    notes = load_notes(agent_home)
    if not notes:
        return "(empty; use note(action=\"write\", title=..., body=...) to save private notes)"
    recent = notes[-limit:]
    lines = []
    for n in reversed(recent):
        tag_list = ", ".join(n.get("tags") or [])
        tags = f" [{tag_list}]" if tag_list else ""
        lines.append(f"- {n['note_id']}: {n['title']}{tags}")
    if len(notes) > limit:
        lines.append(f"({len(notes) - limit} older notes; use note(action=\"search\", ...) to find them)")
    return "\n".join(lines)


def write_note(
    agent_home: Path,
    *,
    title: str,
    body: str,
    tags: Optional[list[str]] = None,
    trace_refs: Optional[list[str]] = None,
    note_id: Optional[str] = None,
) -> dict[str, Any]:
    title_clean = (title or "").strip()[:MAX_TITLE_CHARS]
    body_clean = (body or "").strip()[:MAX_BODY_CHARS]
    if not title_clean:
        raise ValueError("title must be non-empty")
    if not body_clean:
        raise ValueError("body must be non-empty")
    existing = {n["note_id"]: n for n in load_notes(agent_home)}
    now = _now_iso()
    nid = (note_id or "").strip() or f"n-{datetime.now(timezone.utc):%Y%m%d}-{secrets.token_hex(2)}"
    prev = existing.get(nid)
    row = {
        "note_id": nid,
        "title": title_clean,
        "body": body_clean,
        "tags": [str(t).strip().lower() for t in (tags or []) if str(t).strip()][:8],
        "trace_refs": [str(r).strip() for r in (trace_refs or []) if str(r).strip()][:12],
        "created_at": prev["created_at"] if prev else now,
        "updated_at": now,
    }
    with open(_notes_path(agent_home), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def read_note(agent_home: Path, note_id: str) -> Optional[dict[str, Any]]:
    nid = (note_id or "").strip()
    for n in load_notes(agent_home):
        if n["note_id"] == nid:
            return n
    return None


def search_notes(
    agent_home: Path,
    *,
    query: str = "",
    tags: Optional[list[str]] = None,
    limit: int = 10,
) -> list[dict[str, Any]]:
    q = (query or "").strip().lower()
    want_tags = {str(t).strip().lower() for t in (tags or []) if str(t).strip()}
    matches = []
    for n in reversed(load_notes(agent_home)):
        if want_tags and not want_tags.issubset(set(n.get("tags") or [])):
            continue
        if q:
            tag_str = " ".join(n.get("tags") or [])
            hay = f"{n.get('title', '')}\n{n.get('body', '')}\n{tag_str}".lower()
            if q not in hay:
                continue
        matches.append(n)
        if len(matches) >= limit:
            break
    return matches


def run_note_tool(agent_home: Path, args: dict[str, Any]) -> tuple[bool, str]:
    action = str((args or {}).get("action") or "").strip()
    if action == "set_state":
        state = update_working_state(
            agent_home,
            goal=args.get("goal"),
            hypothesis=args.get("hypothesis"),
            next_step=args.get("next_step"),
        )
        return True, json.dumps({"ok": True, "working_state": state}, ensure_ascii=False)
    if action == "write":
        try:
            row = write_note(
                agent_home,
                title=str(args.get("title") or ""),
                body=str(args.get("body") or ""),
                tags=args.get("tags"),
                trace_refs=args.get("trace_refs"),
                note_id=args.get("note_id"),
            )
        except ValueError as exc:
            return False, str(exc)
        return True, json.dumps({"ok": True, "note_id": row["note_id"], "title": row["title"]}, ensure_ascii=False)
    if action == "read":
        nid = str(args.get("note_id") or "").strip()
        if not nid:
            return False, "read requires note_id"
        row = read_note(agent_home, nid)
        if row is None:
            return False, f"Note {nid!r} not found."
        return True, json.dumps(row, ensure_ascii=False)
    if action == "search":
        rows = search_notes(agent_home, query=str(args.get("query") or ""), tags=args.get("tags"))
        compact = [
            {"note_id": r["note_id"], "title": r["title"], "tags": r.get("tags", []),
             "preview": r["body"][:200]}
            for r in rows
        ]
        return True, json.dumps({"count": len(compact), "notes": compact}, ensure_ascii=False)
    return False, f"Unknown note action {action!r}."


# -- Immutable Episodic Traces ------------------------------------------------

def _traces_dir(agent_home: Path) -> Path:
    d = _mem_dir(agent_home) / "traces"
    d.mkdir(parents=True, exist_ok=True)
    return d


def record_trace(
    agent_home: Path,
    *,
    session_id: str,
    wake: int,
    step: int,
    model: str,
    adapter: Optional[str],
    prompt: str,
    messages: list[dict[str, Any]],
    raw_output: str,
    prose: str,
    steering_before: dict[str, float],
    steering_after: dict[str, float],
    bench_score: Optional[float] = None,
) -> dict[str, Any]:
    trace_id = f"tr-{session_id}-w{wake}-s{step}"
    row = {
        "trace_id": trace_id,
        "session_id": session_id,
        "wake": wake,
        "step": step,
        "model": model,
        "adapter": adapter,
        "prompt": prompt,
        "messages": messages,
        "raw_output": raw_output,
        "prose": prose,
        "steering_before": steering_before,
        "steering_after": steering_after,
        "bench_score": bench_score,
        "timestamp": _now_iso(),
    }
    path = _traces_dir(agent_home) / f"{session_id}.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


def get_trace(agent_home: Path, trace_id: str) -> Optional[dict[str, Any]]:
    tid = (trace_id or "").strip()
    if not tid:
        return None
    for path in sorted(_traces_dir(agent_home).glob("*.jsonl"), reverse=True):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get("trace_id") == tid:
                return row
    return None


def list_traces(agent_home: Path, limit: int = 10) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(_traces_dir(agent_home).glob("*.jsonl"), reverse=True):
        lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        for line in reversed(lines):
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
            if len(rows) >= limit:
                return rows
    return rows
