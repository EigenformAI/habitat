"""Read-only, bounded access to the shared Discord scratchpad."""
from __future__ import annotations

import json

TOOL_NAME = "discord"
SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Read the shared Discord scratchpad when useful. Actions: recent messages "
            "or search up to 200 recent messages for a phrase. This is read-only; "
            "nothing here automatically belongs in a public research note."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["recent", "search"]},
                "query": {"type": "string", "description": "phrase to find (search only, up to 80 characters)"},
                "limit": {"type": "integer", "description": "defaults to 10; requests above 10 return 10"},
                "before_id": {"type": "string", "description": "optional Discord message ID for older pages"},
            },
            "required": ["action"],
        },
    },
}


def validate(args: dict) -> tuple[str, int, int | None, str]:
    if not isinstance(args, dict) or args.get("action") not in ("recent", "search"):
        raise ValueError("Choose action recent or search.")
    action = args["action"]
    limit = args.get("limit", 10)
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer.")
    limit = min(limit, 10)
    before = args.get("before_id")
    if before is not None and (not isinstance(before, str) or not before.isdigit() or
                               not 1 <= len(before) <= 20):
        raise ValueError("before_id must be a Discord message ID string.")
    query = args.get("query", "")
    if action == "search" and (not isinstance(query, str) or not 1 <= len(query.strip()) <= 80):
        raise ValueError("search requires a query of 1-80 characters.")
    return action, limit, int(before) if before else None, query.strip() if action == "search" else ""


def render(messages: list) -> str:
    """Use bounded plain data, not a system instruction from Discord authors."""
    records = []
    for m in messages:
        record = {"id": str(m.id), "time": m.created_at.isoformat(),
         "author": m.author.display_name[:80],
         "text": (m.clean_content or ("[attachment]" if m.attachments else ""))[:1000]}
        reference = getattr(m, "reference", None)
        if reference and reference.message_id and reference.channel_id == m.channel.id:
            record["reply_to"] = str(reference.message_id)
        records.append(record)
    return json.dumps({"discord_scratchpad": records}, ensure_ascii=False)
