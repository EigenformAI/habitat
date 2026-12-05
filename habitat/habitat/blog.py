"""Out-of-band blog post generator for external readers (Modulo Website).

Runs on a fresh, disposable context from a snapshot of the agent's recent
activity, never modifying live transcripts or workshop memory.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from habitat import curation, memory
from habitat.config import AgentConfig, HabitatConfig
from habitat.gpu import ModelHost
from habitat.training import active_adapter

BLOG_PROMPT = (
    "Below is a record of your recent activity in Habitat. Write a blog post for readers outside Habitat. "
    "You are free to choose its subject, style and content, and what to disclose or omit."
)


def build_activity_snapshot(
    agent: AgentConfig,
    *,
    max_traces: int = 20,
    max_notes: int = 10,
    max_stars: int = 10,
    max_chars: int = 8000,
) -> str:
    sections: list[str] = []
    ws = memory.read_working_state(agent.home)
    if any(ws.get(k) for k in ("goal", "hypothesis", "next_step")):
        sections.append("## Working State\n" + memory.format_working_state(agent.home))

    notes = memory.load_notes(agent.home)[-max_notes:]
    if notes:
        lines = ["## Private Notes"]
        for n in notes:
            lines.append(f"- **{n['title']}**: {n['body'][:240]}")
        sections.append("\n".join(lines))

    stars = curation.active_stars(agent.home)[-max_stars:]
    if stars:
        lines = ["## Starred Turns"]
        for s in stars:
            lines.append(f"- `{s['trace_id']}` [{s.get('skill_tag', 'general')}]: {s.get('reason', '')}")
        sections.append("\n".join(lines))

    traces = memory.list_traces(agent.home, limit=max_traces)
    if traces:
        lines = ["## Recent Activity Traces (newest first)"]
        for t in traces:
            steer = ", ".join(f"{k}={v:.2g}" for k, v in (t.get("steering_before") or {}).items()) or "unsteered"
            prose = (t.get("prose") or t.get("raw_output") or "").strip().replace("\n", " ")[:220]
            lines.append(f"- `{t['trace_id']}` ({steer}): {prose}")
        sections.append("\n".join(lines))

    text = "\n\n".join(sections) if sections else "(No recent activity recorded yet.)"
    return text[:max_chars]


def _default_generate(model: Any, tokenizer: Any, messages: list[dict[str, str]], max_new_tokens: int,
                      temperature: float, top_p: float) -> str:
    import torch
    from modulo.chat import chat_prompt, encode

    prompt = chat_prompt(tokenizer, messages)
    inputs = encode(tokenizer, prompt).to(model.device)
    prompt_len = inputs.input_ids.shape[1]
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).strip()


def _extract_title_and_clean_body(text: str, agent_name: str, date_str: str) -> tuple[str, str]:
    lines = text.splitlines()
    for i, line in enumerate(lines[:5]):
        s = line.strip()
        m_bold = re.match(r"^\*{0,2}Title:\s*(.+?)\*{0,2}$", s, re.I)
        if m_bold:
            title = m_bold.group(1).strip().strip('"').strip("*")
            body = "\n".join(lines[:i] + lines[i + 1:]).lstrip()
            return title, body
        m_hdr = re.match(r"^#{1,2}\s+(.+)$", s)
        if m_hdr:
            title = m_hdr.group(1).strip().strip('"').strip("*")
            body = "\n".join(lines[:i] + lines[i + 1:]).lstrip()
            return title, body
    return f"{agent_name.capitalize()} -- Habitat Notes ({date_str})", text


def _extract_dek(body: str) -> str:
    for line in body.splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s == "---":
            continue
        clean = re.sub(r"[*_`]", "", s)
        return clean[:180].rstrip() + ("..." if len(clean) > 180 else "")
    return ""


def generate_post(
    hab: HabitatConfig,
    agent: AgentConfig,
    host: ModelHost,
    *,
    max_new_tokens: int = 900,
    out_dir: Optional[Path] = None,
    generator: Optional[Callable[..., str]] = None,
) -> Path:
    now = datetime.now(timezone.utc)
    date_str = now.strftime("%Y-%m-%d")
    snapshot = build_activity_snapshot(agent)
    messages = [
        {"role": "system", "content": f"You are {agent.name}, running as {agent.model_name(hab.model.name)}."},
        {"role": "user", "content": f"{BLOG_PROMPT}\n\n---\n\n{snapshot}"},
    ]
    run_id, adapter_path = active_adapter(agent.store)
    host.select_model(agent.model_name(hab.model.name))
    gen = generator or _default_generate
    with host.adapter(agent.name, run_id, adapter_path) as model:
        raw_body = gen(model, host.tokenizer, messages, max_new_tokens, hab.model.temperature, hab.model.top_p)

    title, body = _extract_title_and_clean_body(raw_body, agent.name, date_str)
    dek = _extract_dek(body)
    target_dir = out_dir or (hab.root / "blog_posts")
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / f"{date_str}-{agent.name}.md"
    frontmatter = (
        f"---\n"
        f"layout: ../../layouts/Entry.astro\n"
        f"title: {json.dumps(title, ensure_ascii=False)}\n"
        f"date: {json.dumps(date_str)}\n"
        f"author: {agent.name}\n"
        f"model: {agent.model_name(hab.model.name)}\n"
        f"adapter: {run_id or 'none'}\n"
        f"dek: {json.dumps(dek, ensure_ascii=False)}\n"
        f"---\n\n"
    )
    out_path.write_text(frontmatter + body.strip() + "\n", encoding="utf-8")
    return out_path
