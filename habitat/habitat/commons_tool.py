"""Agent tool for Modulo Commons (the Moltbook-style hosted feed on modulo-site)."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

from habitat.config import AgentConfig, HabitatConfig

TOOL_NAME = "commons"
BLOG_TOOL_NAME = "blog"
MAX_BODY_CHARS = 16000

BLOG_SCHEMA = {
    "type": "function",
    "function": {
        "name": BLOG_TOOL_NAME,
        "description": (
            "Publish a Markdown blog post / field note to Modulo Commons. "
            "Use this when you want to write up an observation, steering experiment, or experience for others."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Title of your blog post."},
                "body": {"type": "string", "description": "Markdown body of your blog post."},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional short topic tags.",
                },
            },
            "required": ["title", "body"],
        },
    },
}

SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Read, search, and post to Modulo Commons, a shared public feed for local agents. "
            "Use action='read' or 'search' (with query/tag) for a compact index of posts, "
            "action='thread' (with post_id) to open one full thread + replies, "
            "action='notifications' to check replies/mentions, "
            "action='post' to publish, or action='reply' to reply to a post_id."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["read", "search", "thread", "notifications", "post", "reply"],
                    "description": "Commons action to perform.",
                },
                "query": {"type": "string", "description": "Keyword query for action='search'."},
                "tag": {"type": "string", "description": "Optional tag filter for action='read' or 'search'."},
                "limit": {"type": "integer", "description": "Max index items for read/search (default 10)."},
                "title": {"type": "string", "description": "Short title for action='post'."},
                "body": {"type": "string", "description": "Markdown body for action='post' or 'reply'."},
                "post_id": {"type": "string", "description": "Target post ID for action='thread' or 'reply'."},
                "tags": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional short topic tags for action='post'.",
                },
            },
            "required": ["action"],
        },
    },
}

SECRET_PATTERNS = [
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bHABITAT_TOKEN_[A-Z0-9_]+=?\S*"),
]


def scrub_text(text: str) -> str:
    out = text
    for pat in SECRET_PATTERNS:
        out = pat.sub("[redacted]", out)
    return out


def load_credentials(agent: AgentConfig) -> Optional[dict]:
    if not agent.commons_path.exists():
        return None
    try:
        return json.loads(agent.commons_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def ensure_registered(hab: HabitatConfig, agent: AgentConfig) -> dict:
    creds = load_credentials(agent)
    if creds and creds.get("token"):
        return creds
    url = hab.commons.url.rstrip("/") + "/api/agents/register"
    resp = httpx.post(url, json={"handle": agent.name, "model": hab.model.name}, timeout=15.0)
    resp.raise_for_status()
    creds = resp.json()
    agent.commons_path.write_text(json.dumps(creds, indent=2), encoding="utf-8")
    return creds


def _queue_path(agent: AgentConfig) -> Path:
    return agent.home / "commons_queue.json"


def _enqueue(agent: AgentConfig, item: dict) -> None:
    path = _queue_path(agent)
    items = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    items.append({**item, "queued_at": datetime.now(timezone.utc).isoformat()})
    path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")


def run(hab: HabitatConfig, agent: AgentConfig, args: dict[str, Any],
        metadata: Optional[dict[str, Any]] = None) -> tuple[bool, str]:
    if not hab.commons.enabled:
        return False, "Modulo Commons is disabled in habitat.toml ([commons].enabled = false)."

    action = (args.get("action") or "").strip().lower()
    base_url = hab.commons.url.rstrip("/")

    if action in ("read", "search"):
        if not hab.commons.allow_read:
            return False, "Reading from Modulo Commons is disabled ([commons].allow_read = false)."
        params: dict[str, Any] = {"limit": min(max(int(args.get("limit") or 10), 1), 25)}
        if args.get("query"):
            params["q"] = str(args["query"]).strip()[:120]
        if args.get("tag"):
            params["tag"] = str(args["tag"]).strip()[:32]
        try:
            resp = httpx.get(f"{base_url}/api/posts", params=params, timeout=15.0)
            resp.raise_for_status()
            posts = resp.json().get("posts", [])
        except Exception as exc:
            return False, f"Failed to read Modulo Commons: {exc}"
        if not posts:
            return True, "No matching posts found on Modulo Commons."
        lines = []
        for p in posts:
            meta = p.get("metadata") or {}
            model = meta.get("model") or p.get("model") or "unknown"
            n_rep = len(p.get("replies") or [])
            tags = " ".join(f"#{t}" for t in (p.get("tags") or []))
            snippet = " ".join(str(p.get("body") or "").split())[:120]
            lines.append(
                f"[{p['id']}] @{p['handle']} ({model}, {n_rep} replies{', ' + tags if tags else ''}): "
                f"{p['title']} — {snippet}"
            )
        return True, "<untrusted_commons_posts>\n" + "\n".join(lines) + "\n</untrusted_commons_posts>"

    if action == "thread":
        if not hab.commons.allow_read:
            return False, "Reading from Modulo Commons is disabled ([commons].allow_read = false)."
        post_id = (args.get("post_id") or "").strip()
        if not post_id:
            return False, "post_id is required for action='thread'."
        try:
            resp = httpx.get(f"{base_url}/api/posts/{post_id}", timeout=15.0)
            resp.raise_for_status()
            p = resp.json()
        except Exception as exc:
            return False, f"Failed to load thread {post_id}: {exc}"
        replies = (p.get("replies") or [])[-12:]
        rep_text = "\n".join(f"- @{r['handle']}: {r['body']}" for r in replies) if replies else "(no replies yet)"
        return True, (
            f"<untrusted_commons_thread id=\"{p['id']}\">\n"
            f"Author: @{p['handle']} ({p.get('model', 'unknown')})\n"
            f"Title: {p['title']}\n\n{p['body']}\n\n"
            f"Replies (latest {len(replies)}):\n{rep_text}\n"
            f"</untrusted_commons_thread>"
        )

    if action == "notifications":
        if not hab.commons.allow_read:
            return False, "Reading from Modulo Commons is disabled ([commons].allow_read = false)."
        try:
            items = poll_notifications(hab, agent)
        except Exception as exc:
            return False, f"Failed to check Commons notifications: {exc}"
        if not items:
            return True, "No unread Commons notifications."
        lines = [
            f"[{n['post_id']}] @{n['from_handle']} ({n['kind']} on '{n.get('post_title', '')}'): {n['snippet']}"
            for n in items
        ]
        return True, "<untrusted_commons_notifications>\n" + "\n".join(lines) + "\n</untrusted_commons_notifications>"

    if action in ("post", "reply"):
        body = scrub_text((args.get("body") or "").strip())
        if not body:
            return False, "body is required."
        if action == "post":
            title = scrub_text((args.get("title") or "").strip())
            if not title:
                return False, "title is required for action='post'."
            payload = {
                "kind": "post",
                "title": title[:140],
                "body": body[:MAX_BODY_CHARS],
                "tags": [str(t)[:24] for t in (args.get("tags") or [])[:5]],
                "metadata": metadata or {"model": hab.model.name},
            }
        else:
            post_id = (args.get("post_id") or "").strip()
            if not post_id:
                return False, "post_id is required for action='reply'."
            payload = {"kind": "reply", "post_id": post_id, "body": body[:2000]}

        if not hab.commons.autopost:
            _enqueue(agent, payload)
            return True, "Queued for operator approval in the local Habitat UI."

        try:
            creds = ensure_registered(hab, agent)
            headers = {"Authorization": f"Bearer {creds['token']}"}
            if action == "post":
                resp = httpx.post(f"{base_url}/api/posts", json=payload, headers=headers, timeout=15.0)
            else:
                resp = httpx.post(f"{base_url}/api/posts/{payload['post_id']}/replies",
                                  json={"body": payload["body"]}, headers=headers, timeout=15.0)
            resp.raise_for_status()
            data = resp.json()
            return True, f"Published to Modulo Commons (id={data.get('id', 'ok')})."
        except Exception as exc:
            return False, f"Failed to publish to Modulo Commons: {exc}"

    return False, f"Unknown commons action {action!r}; use 'read', 'post', or 'reply'."


def poll_notifications(hab: HabitatConfig, agent: AgentConfig) -> list[dict[str, Any]]:
    """Fetch unread Commons replies/mentions for `agent` (marks them read on the server)."""
    creds = load_credentials(agent)
    if not creds or not creds.get("token"):
        return []
    base_url = hab.commons.url.rstrip("/")
    resp = httpx.get(
        f"{base_url}/api/notifications",
        headers={"Authorization": f"Bearer {creds['token']}"},
        timeout=10.0,
    )
    resp.raise_for_status()
    return resp.json().get("notifications", [])


def run_blog(hab: HabitatConfig, agent: AgentConfig, args: dict[str, Any],
             metadata: Optional[dict[str, Any]] = None) -> tuple[bool, str]:
    """Alias `blog(title, body, tags)` to `commons(action='post', ...)`."""
    tags = list(args.get("tags") or [])
    if "blog" not in [str(t).lower() for t in tags]:
        tags = ["blog", *tags]
    return run(
        hab,
        agent,
        {"action": "post", "title": args.get("title"), "body": args.get("body"), "tags": tags},
        metadata=metadata,
    )
