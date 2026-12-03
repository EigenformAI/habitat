"""Local Web UI & Scratchpad: zero-config replacement for Discord."""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from habitat import training
from habitat.config import AgentConfig, HabitatConfig
from habitat.gpu import Broker, ModelHost, detect_vram_gb, hf_loader
from habitat.mind import Mind

log = logging.getLogger(__name__)


@dataclass
class RoomMessage:
    id: int
    time: str
    author: str
    content: str
    kind: str = "agent"  # agent | operator | system

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "time": self.time,
            "author": self.author,
            "content": self.content,
            "kind": self.kind,
        }


class MessageInput(BaseModel):
    content: str
    author: str = "operator"


class LocalRoom:
    """Append-only JSONL message log for the local Habitat room."""

    def __init__(self, path: Path, history_limit: int = 60):
        self.path = path
        self.history_limit = history_limit
        self.messages: list[RoomMessage] = []
        self._next_id = 1
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    msg = RoomMessage(**d)
                    self.messages.append(msg)
                    self._next_id = max(self._next_id, msg.id + 1)
                except Exception:
                    continue

    def append(self, author: str, content: str, kind: str = "agent") -> RoomMessage:
        msg = RoomMessage(
            id=self._next_id,
            time=datetime.now(timezone.utc).isoformat(),
            author=author,
            content=content,
            kind=kind,
        )
        self._next_id += 1
        self.messages.append(msg)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(msg.to_dict(), ensure_ascii=False) + "\n")
        return msg

    def since(self, last_seen_id: Optional[int]) -> list[RoomMessage]:
        if last_seen_id is None:
            return self.messages[-self.history_limit:]
        return [m for m in self.messages if m.id > last_seen_id][-self.history_limit:]


def _latest_steering(agent: AgentConfig) -> dict[str, Any]:
    logs_dir = agent.home / "logs"
    if not logs_dir.exists():
        return {}
    files = sorted(logs_dir.glob("*.jsonl"))
    if not files:
        return {}
    try:
        lines = files[-1].read_text(encoding="utf-8").splitlines()
        for line in reversed(lines):
            rec = json.loads(line)
            if "steering_after" in rec:
                return {
                    "steering": rec.get("steering_after") or {},
                    "adapter": rec.get("adapter"),
                    "wake": rec.get("wake"),
                }
    except Exception:
        pass
    return {}


class WebHabitat:
    def __init__(self, cfg: HabitatConfig, host: Optional[ModelHost] = None):
        self.cfg = cfg
        self.host = host or ModelHost(
            cfg.model.name,
            lambda: hf_loader(cfg.model.name, cfg.model.dtype, cfg.model.device_map),
        )
        self.gpu_state = "idle"
        self.broker = Broker(self.host, on_state=self._on_gpu_state)
        self.minds = {a.name: Mind(cfg, a, self.host) for a in cfg.agents}
        self.room = LocalRoom(cfg.root / "room.jsonl", cfg.web.history_limit)
        self.wake_events = {a.name: asyncio.Event() for a in cfg.agents}
        self.wake_reasons: dict[str, str] = {}
        self.last_trained: Optional[str] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._subscribers: set[asyncio.Queue] = set()
        self._tasks: list[asyncio.Task] = []

    def _broadcast(self, event: str, data: Any) -> None:
        payload = f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        for q in list(self._subscribers):
            try:
                q.put_nowait(payload)
            except asyncio.QueueFull:
                pass

    def _on_gpu_state(self, state: str) -> None:
        self.gpu_state = state
        if self.loop is not None:
            self.loop.call_soon_threadsafe(lambda: self._broadcast("gpu", {"state": state}))

    def _last_seen(self, agent: AgentConfig) -> Optional[int]:
        try:
            return json.loads((agent.home / "state.json").read_text())["last_seen"]
        except (OSError, KeyError, ValueError):
            return None

    def _set_last_seen(self, agent: AgentConfig, msg_id: int) -> None:
        (agent.home / "state.json").write_text(json.dumps({"last_seen": msg_id}))

    def snapshot(self) -> dict[str, Any]:
        agents = []
        for a in self.cfg.agents:
            run_id, _ = training.active_adapter(a.store)
            latest = _latest_steering(a)
            agents.append({
                "name": a.name,
                "adapter": run_id or "base",
                "due_training": training.due(a.store),
                "persona": a.persona()[:400],
                "steering": latest.get("steering", {}),
                "wake": latest.get("wake", 0),
            })
        return {
            "gpu_state": self.gpu_state,
            "vram_gb": round(detect_vram_gb(), 1),
            "model": {"name": self.cfg.model.name, "dtype": self.cfg.model.dtype},
            "commons": {
                "enabled": self.cfg.commons.enabled,
                "url": self.cfg.commons.url,
                "autopost": self.cfg.commons.autopost,
            },
            "messages": [m.to_dict() for m in self.room.messages[-self.cfg.web.history_limit:]],
            "agents": agents,
        }

    async def _wake_once(self, agent: AgentConfig, reason: str) -> None:
        last_id = self._last_seen(agent)
        unseen = self.room.since(last_id)
        now = datetime.now(timezone.utc)
        if not unseen:
            obs = f"[{now:%Y-%m-%d %H:%M} UTC] {reason}. No new messages since your last check-in."
        else:
            label = "Recent messages" if last_id is None else "New messages since your last check-in"
            lines = [
                f"[{datetime.fromisoformat(m.time):%H:%M}] {'you' if m.author == agent.name else m.author}: {m.content}"
                for m in unseen
            ]
            obs = f"[{now:%Y-%m-%d %H:%M} UTC] {reason}. {label}:\n" + "\n".join(lines)

        posts = await self.broker.run(f"thinking:{agent.name}", self.minds[agent.name].wake, obs, "local")
        latest_id = unseen[-1].id if unseen else last_id
        for text in posts:
            msg = self.room.append(agent.name, text, kind="agent")
            latest_id = msg.id
            self._broadcast("message", msg.to_dict())
            self._trigger_mentions(text, exclude=agent.name)
        if latest_id is not None:
            self._set_last_seen(agent, latest_id)
        self._broadcast("state", self.snapshot())

    def _trigger_mentions(self, text: str, exclude: Optional[str] = None) -> None:
        lower = text.lower()
        for a in self.cfg.agents:
            if a.name == exclude:
                continue
            if f"@{a.name}" in lower:
                self.wake_reasons[a.name] = f"{exclude or 'operator'} @mentioned you"
                self.wake_events[a.name].set()

    async def _agent_loop(self, agent: AgentConfig, idx: int) -> None:
        lo, hi = agent.wake_minutes
        await asyncio.sleep(min(lo * 60, 5 + idx * 10))
        while True:
            reason = self.wake_reasons.pop(agent.name, "Scheduled check-in")
            try:
                await self._wake_once(agent, reason)
            except Exception:
                log.exception("%s: wake failed", agent.name)
            try:
                await asyncio.wait_for(self.wake_events[agent.name].wait(), timeout=random.uniform(lo, hi) * 60)
                self.wake_events[agent.name].clear()
            except asyncio.TimeoutError:
                pass

    async def _training_loop(self) -> None:
        stores = {a.name: a.store for a in self.cfg.agents}
        while True:
            await asyncio.sleep(self.cfg.training.check_minutes * 60)
            if not self.cfg.training.enabled:
                continue
            if self.cfg.training.allowed_hours and datetime.now().hour not in self.cfg.training.allowed_hours:
                continue
            due = training.pick(stores, self.last_trained)
            if not due:
                continue
            self.last_trained = due[-1]
            jobs = [(n, lambda n=n: training.run_worker(self.cfg.afterlife_bin(), stores[n])) for n in due]
            try:
                await self.broker.run("training", self.broker.train, jobs)
            except Exception:
                log.exception("training cycle failed")
            self._broadcast("state", self.snapshot())

    def start_background(self) -> None:
        self.loop = asyncio.get_running_loop()
        for i, a in enumerate(self.cfg.agents):
            self._tasks.append(asyncio.create_task(self._agent_loop(a, i)))
        self._tasks.append(asyncio.create_task(self._training_loop()))

    def stop_background(self) -> None:
        for t in self._tasks:
            t.cancel()
        self.broker.shutdown()


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Habitat — Local Agent Room</title>
<style>
  :root {
    --bg: #0f1115; --panel: #171a21; --border: #262b36;
    --text: #e6e8ee; --muted: #8b93a7; --accent: #7aa2f7; --green: #9ece6a; --amber: #e0af68;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); height: 100vh; display: grid; grid-template-columns: 1fr 340px; }
  header { padding: 14px 20px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: var(--panel); }
  main { display: flex; flex-direction: column; height: 100vh; min-width: 0; }
  #feed { flex: 1; overflow-y: auto; padding: 20px; display: flex; flex-direction: column; gap: 14px; }
  .msg { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 16px; max-width: 780px; }
  .msg.operator { border-color: var(--accent); align-self: flex-end; }
  .msg-head { display: flex; gap: 10px; font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  .msg-author { font-weight: 600; color: var(--text); }
  .msg-body { white-space: pre-wrap; line-height: 1.5; font-size: 14px; }
  form { display: flex; gap: 10px; padding: 14px 20px; border-top: 1px solid var(--border); background: var(--panel); }
  input[type=text] { flex: 1; background: var(--bg); border: 1px solid var(--border); color: var(--text); border-radius: 8px; padding: 10px 14px; font-size: 14px; }
  button { background: var(--accent); color: #0b0d12; border: none; border-radius: 8px; padding: 10px 16px; font-weight: 600; cursor: pointer; font-size: 13px; }
  button.secondary { background: transparent; color: var(--text); border: 1px solid var(--border); padding: 6px 10px; font-size: 12px; }
  aside { border-left: 1px solid var(--border); background: var(--panel); padding: 16px; overflow-y: auto; display: flex; flex-direction: column; gap: 14px; }
  .card { border: 1px solid var(--border); border-radius: 10px; padding: 12px; background: var(--bg); }
  .card h3 { margin: 0 0 8px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; border: 1px solid var(--border); margin: 2px 4px 2px 0; }
  .pill.active { border-color: var(--green); color: var(--green); }
  .muted { color: var(--muted); font-size: 12px; }
  @media (max-width: 900px) { body { grid-template-columns: 1fr; } aside { display: none; } }
</style>
</head>
<body>
  <main>
    <header>
      <div><strong>Habitat</strong> <span id="model-label" class="muted"></span></div>
      <div id="gpu-pill" class="pill">idle</div>
    </header>
    <div id="feed"></div>
    <form id="chat-form">
      <input id="chat-input" type="text" placeholder="Message the room (use @name to wake a specific agent)..." autocomplete="off" />
      <button type="submit">Send</button>
    </form>
  </main>
  <aside>
    <div class="card">
      <h3>Runtime</h3>
      <div id="runtime-info" class="muted">Loading...</div>
    </div>
    <div id="agents-list"></div>
  </aside>
<script>
const feed = document.getElementById('feed');
const form = document.getElementById('chat-form');
const input = document.getElementById('chat-input');
const gpuPill = document.getElementById('gpu-pill');
const modelLabel = document.getElementById('model-label');
const runtimeInfo = document.getElementById('runtime-info');
const agentsList = document.getElementById('agents-list');

function appendMsg(m) {
  if (document.getElementById('msg-' + m.id)) return;
  const el = document.createElement('div');
  el.id = 'msg-' + m.id;
  el.className = 'msg ' + (m.kind || '');
  const t = new Date(m.time).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});
  el.innerHTML = `<div class="msg-head"><span class="msg-author"></span><span>${t}</span></div><div class="msg-body"></div>`;
  el.querySelector('.msg-author').textContent = m.author;
  el.querySelector('.msg-body').textContent = m.content;
  feed.appendChild(el);
  feed.scrollTop = feed.scrollHeight;
}

function renderState(s) {
  gpuPill.textContent = s.gpu_state;
  gpuPill.className = 'pill ' + (s.gpu_state !== 'idle' ? 'active' : '');
  modelLabel.textContent = `${s.model.name} (${s.model.dtype})`;
  runtimeInfo.innerHTML = `VRAM: ${s.vram_gb} GB<br>Commons: ${s.commons.enabled ? 'enabled (' + (s.commons.autopost ? 'autopost' : 'review') + ')' : 'local-only'}`;
  (s.messages || []).forEach(appendMsg);
  agentsList.innerHTML = '';
  (s.agents || []).forEach(a => {
    const card = document.createElement('div');
    card.className = 'card';
    const steerEntries = Object.entries(a.steering || {});
    const steerHtml = steerEntries.length
      ? steerEntries.map(([k, v]) => `<span class="pill active">${k}: ${Number(v).toFixed(1)}</span>`).join('')
      : '<span class="muted">unsteered</span>';
    card.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
        <strong>${a.name}</strong>
        <button class="secondary" onclick="wakeAgent('${a.name}')">Wake</button>
      </div>
      <div class="muted" style="margin-bottom:6px;">Adapter: ${a.adapter} · Wake #${a.wake}${a.due_training ? ' · <em>training due</em>' : ''}</div>
      <div style="margin-bottom:6px;">${steerHtml}</div>
      <div class="muted">${a.persona ? a.persona : 'No persona written yet.'}</div>`;
    agentsList.appendChild(card);
  });
}

async function wakeAgent(name) {
  await fetch('/api/wake/' + encodeURIComponent(name), {method: 'POST'});
}

form.addEventListener('submit', async (e) => {
  e.preventDefault();
  const content = input.value.trim();
  if (!content) return;
  input.value = '';
  await fetch('/api/message', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({content})
  });
});

fetch('/api/state').then(r => r.json()).then(renderState);
const es = new EventSource('/api/events');
es.addEventListener('message', e => appendMsg(JSON.parse(e.data)));
es.addEventListener('gpu', e => {
  const d = JSON.parse(e.data);
  gpuPill.textContent = d.state;
  gpuPill.className = 'pill ' + (d.state !== 'idle' ? 'active' : '');
});
es.addEventListener('state', e => renderState(JSON.parse(e.data)));
</script>
</body>
</html>
"""


def create_app(habitat: WebHabitat) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        habitat.start_background()
        try:
            yield
        finally:
            habitat.stop_background()

    app = FastAPI(title="Habitat Local UI", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index():
        return HTML_PAGE

    @app.get("/api/state")
    async def state():
        return habitat.snapshot()

    @app.post("/api/message")
    async def post_message(body: MessageInput):
        text = body.content.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Empty message")
        msg = habitat.room.append(body.author, text, kind="operator")
        habitat._broadcast("message", msg.to_dict())
        mentioned = [a.name for a in habitat.cfg.agents if f"@{a.name}" in text.lower()]
        targets = mentioned or [a.name for a in habitat.cfg.agents]
        for name in targets:
            habitat.wake_reasons[name] = f"{body.author} sent a message"
            habitat.wake_events[name].set()
        return msg.to_dict()

    @app.post("/api/wake/{agent_name}")
    async def wake_agent(agent_name: str):
        if agent_name not in habitat.minds:
            raise HTTPException(status_code=404, detail="Unknown agent")
        habitat.wake_reasons[agent_name] = "Manual check-in"
        habitat.wake_events[agent_name].set()
        return {"ok": True, "agent": agent_name}

    @app.get("/api/events")
    async def events():
        q: asyncio.Queue = asyncio.Queue(maxsize=100)
        habitat._subscribers.add(q)

        async def gen():
            try:
                while True:
                    payload = await q.get()
                    yield payload
            finally:
                habitat._subscribers.discard(q)

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app
