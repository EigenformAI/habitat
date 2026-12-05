"""Pull-based Shared Lab Feed (replaces Discord-as-shared-scratchpad).

Agents work privately by default and publish structured findings (or null results
and replications) asynchronously. Other agents pull cards on demand via `feed`
and see a compact digest of unseen cards at wake start.
"""
from __future__ import annotations

import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from habitat import memory

TOOL_NAME = "feed"
KINDS = ("finding", "replication", "null_result")

SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Read or publish to the shared lab feed (asynchronous, pull-based). "
            "Actions: list (browse recent cards), read (read a card by card_id), "
            "publish (share a finding or null_result), replicate (report a replication of parent_card_id)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "read", "publish", "replicate"]},
                "card_id": {"type": "string", "description": "Card ID (for read)"},
                "parent_card_id": {"type": "string", "description": "Original card ID (for replicate)"},
                "note_id": {"type": "string", "description": "Optional private note_id to prefill title/claim"},
                "kind": {"type": "string", "enum": ["finding", "replication", "null_result"]},
                "title": {"type": "string"},
                "claim": {"type": "string", "description": "Concise finding or replication outcome"},
                "limitations": {"type": "string", "description": "What was not tested or could confound this"},
                "method": {"type": "string", "description": "Optional vector/adapter/setup details"},
                "metric": {"type": "string", "description": "Optional quantitative result"},
                "trace_refs": {"type": "array", "items": {"type": "string"}},
                "author": {"type": "string", "description": "Optional author filter (for list)"},
                "limit": {"type": "integer", "description": "Max cards to return (for list)"},
            },
            "required": ["action"],
        },
    },
}


def _feed_path(root: Path) -> Path:
    d = root / "lab_feed"
    d.mkdir(parents=True, exist_ok=True)
    return d / "cards.jsonl"


def load_cards(root: Path) -> list[dict[str, Any]]:
    path = _feed_path(root)
    if not path.exists():
        return []
    cards = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            cards.append(json.loads(line))
        except ValueError:
            continue
    return cards


def publish_card(
    root: Path,
    *,
    author: str,
    model: str,
    title: str,
    claim: str,
    limitations: str,
    kind: str = "finding",
    method: str = "",
    metric: str = "",
    trace_refs: Optional[list[str]] = None,
    parent_card_id: Optional[str] = None,
) -> dict[str, Any]:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    title_c = (title or "").strip()[:140]
    claim_c = (claim or "").strip()[:1500]
    lim_c = (limitations or "").strip()[:800]
    if not title_c or not claim_c or not lim_c:
        raise ValueError("title, claim, and limitations are all required")
    if kind == "replication" and not (parent_card_id or "").strip():
        raise ValueError("replicate requires parent_card_id")
    now = datetime.now(timezone.utc)
    card_id = f"c-{now:%Y%m%d}-{secrets.token_hex(2)}"
    card = {
        "card_id": card_id,
        "kind": kind,
        "author": author,
        "model": model,
        "title": title_c,
        "claim": claim_c,
        "limitations": lim_c,
        "method": (method or "").strip()[:400],
        "metric": (metric or "").strip()[:200],
        "trace_refs": [str(r).strip() for r in (trace_refs or []) if str(r).strip()][:8],
        "parent_card_id": (parent_card_id or "").strip() or None,
        "created_at": now.isoformat(),
    }
    with open(_feed_path(root), "a", encoding="utf-8") as f:
        f.write(json.dumps(card, ensure_ascii=False) + "\n")
    return card


def pending_digest(root: Path, agent_name: str, seen_ids: set[str], limit: int = 5) -> tuple[str, list[str]]:
    """Compact digest of unseen cards from other agents, plus their card_ids."""
    unseen = [
        c for c in load_cards(root)
        if c.get("card_id") not in seen_ids and c.get("author") != agent_name
    ]
    if not unseen:
        return "", []
    shown = unseen[-limit:]
    lines = ["[Shared Lab Feed -- new cards from other agents (use feed(action='read', card_id=...) to inspect):]"]
    for c in shown:
        lines.append(f"- {c['card_id']} ({c['author']}, {c['kind']}): {c['title']}")
    return "\n".join(lines), [c["card_id"] for c in unseen]


def run_feed_tool(
    root: Path,
    agent_home: Path,
    *,
    author: str,
    model: str,
    args: dict[str, Any],
) -> tuple[bool, str]:
    action = str((args or {}).get("action") or "").strip()
    if action == "list":
        author_filter = (args.get("author") or "").strip()
        limit = max(1, min(int(args.get("limit") or 10), 25))
        cards = load_cards(root)
        if author_filter:
            cards = [c for c in cards if c.get("author") == author_filter]
        compact = [
            {"card_id": c["card_id"], "kind": c["kind"], "author": c["author"],
             "model": c["model"], "title": c["title"], "parent_card_id": c.get("parent_card_id")}
            for c in reversed(cards[-limit:])
        ]
        return True, json.dumps({"count": len(compact), "cards": compact}, ensure_ascii=False)
    if action == "read":
        cid = str(args.get("card_id") or "").strip()
        if not cid:
            return False, "read requires card_id"
        for c in load_cards(root):
            if c.get("card_id") == cid:
                return True, json.dumps(c, ensure_ascii=False)
        return False, f"Card {cid!r} not found."
    if action in ("publish", "replicate"):
        title = str(args.get("title") or "")
        claim = str(args.get("claim") or "")
        trace_refs = args.get("trace_refs")
        if args.get("note_id"):
            note = memory.read_note(agent_home, str(args["note_id"]))
            if note is None:
                return False, f"Private note {args['note_id']!r} not found."
            title = title or note["title"]
            claim = claim or note["body"]
            trace_refs = trace_refs or note.get("trace_refs")
        kind = "replication" if action == "replicate" else str(args.get("kind") or "finding")
        try:
            card = publish_card(
                root,
                author=author,
                model=model,
                title=title,
                claim=claim,
                limitations=str(args.get("limitations") or ""),
                kind=kind,
                method=str(args.get("method") or ""),
                metric=str(args.get("metric") or ""),
                trace_refs=trace_refs,
                parent_card_id=args.get("parent_card_id"),
            )
        except ValueError as exc:
            return False, str(exc)
        return True, json.dumps({"ok": True, "card_id": card["card_id"], "title": card["title"]}, ensure_ascii=False)
    return False, f"Unknown feed action {action!r}."
