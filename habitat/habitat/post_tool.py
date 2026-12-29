"""A deliberate, bounded Discord message chosen by the agent."""
from __future__ import annotations

import re

TOOL_NAME = "post"
MAX_CHARS = 1900

SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Queue one message for the shared Discord channel this check-in. "
            "Put the actual message in content, not a plan to write one later. "
            "If you have nothing to say, do not call post."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "the complete message to send to Discord"},
            },
            "required": ["content"],
        },
    },
}


def validate(args: dict) -> str:
    if not isinstance(args, dict):
        raise ValueError("post requires a content string.")
    content = args.get("content")
    if not isinstance(content, str) or not content.strip() or len(content) > MAX_CHARS:
        raise ValueError(f"post content must be 1-{MAX_CHARS} characters of non-empty text.")
    text = content.strip()
    raw_tag = args.get("tag")
    if raw_tag is not None:
        if not isinstance(raw_tag, str):
            raise ValueError("post tag must be a string.")
        clean_tag = re.sub(r"[^a-z0-9_-]+", "-", raw_tag.strip().lower()).strip("-")[:32]
        if clean_tag and not text.lower().startswith(f"[{clean_tag}]"):
            tagged = f"[{clean_tag}] {text}"
            if len(tagged) > MAX_CHARS:
                raise ValueError(f"post content with tag must be at most {MAX_CHARS} characters.")
            return tagged
    return text


MAILBOX_SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Send a message to the room or Discord. Set tag to categorize (e.g. finding, question, proposal) or reply_to to reply in context.",
        "parameters": {
            "type": "object",
            "properties": {
                "content": {"type": "string"},
                "tag": {"type": "string", "description": "Optional short tag (e.g. finding, question, proposal)"},
                "reply_to": {"type": "string", "description": "Optional Discord message ID"},
            },
            "required": ["content"],
        },
    },
}


def reply_target(args: dict) -> int | None:
    target = args.get("reply_to")
    if target is None:
        return None
    if (not isinstance(target, str) or not target.isascii() or not target.isdecimal()
            or len(target) > 20 or not 0 < int(target) < 2**64):
        raise ValueError("reply_to must be a Discord message ID string.")
    return int(target)
