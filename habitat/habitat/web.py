"""Local Web UI & Scratchpad: zero-config replacement for Discord."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
import random
import re
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from habitat import commons_tool, curation, memory, state_view, training
from habitat.config import AgentConfig, HabitatConfig
from habitat.gpu import Broker, ModelHost, detect_vram_gb, hf_loader
from habitat.research_block import ResearchMind

log = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"
CONSISTENCY_RE = re.compile(r"([0-9]+\.[0-9]+)")


@dataclass
class RoomMessage:
    id: int
    time: str
    author: str
    content: str
    kind: str = "agent"  # agent | operator | system

    targets: Optional[list[str]] = None
    reply_to: Optional[int] = None
    client_id: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


class MessageInput(BaseModel):
    content: str
    author: str = "operator"
    client_id: Optional[str] = None


class LocalRoom:
    """Append-only JSONL message log for the local Habitat room."""

    def __init__(self, path: Path, history_limit: int = 60):
        self.path = path
        self.history_limit = history_limit
        self.messages: list[RoomMessage] = []
        self.lock = threading.RLock()
        self._next_id = 1
        if path.exists():
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    d = json.loads(line)
                    msg = RoomMessage(**d)
                    self.messages.append(msg)
                    self._next_id = max(self._next_id, msg.id + 1)
                except Exception:
                    continue

    def append(self, author: str, content: str, kind: str = "agent", **links) -> RoomMessage:
        # The operator submits on the event loop and the broker posts from its worker.
        with self.lock:
            msg = RoomMessage(self._next_id, datetime.now(timezone.utc).isoformat(),
                              author, content, kind, **links)
            record = json.dumps(msg.to_dict(), ensure_ascii=False).encode("utf-8") + b"\n"
            with self.path.open("a+b") as stream:
                if stream.tell():
                    stream.seek(-1, os.SEEK_END)
                    if stream.read(1) != b"\n":
                        record = b"\n" + record
                stream.write(record)
                stream.flush()
                os.fsync(stream.fileno())
            self._next_id += 1
            self.messages.append(msg)
            return msg

    def since(self, last_seen_id: Optional[int]) -> list[RoomMessage]:
        if last_seen_id is None:
            return self.messages[-self.history_limit:]
        return [m for m in self.messages if m.id > last_seen_id][-self.history_limit:]


def _agent_telemetry(agent: AgentConfig) -> dict[str, Any]:
    return state_view.project_agent_state(agent)


class _YieldResearch(BaseException):
    """Unwind generation before a partial turn reaches any tool or transcript."""


class WebHabitat:
    def __init__(self, cfg: HabitatConfig, host: Optional[ModelHost] = None):
        self.stopping = threading.Event()
        self.stage = "idle"
        self.active_reply = None
        self.tokens = 0
        self._started_at = time.monotonic()
        self._reply_task: Optional[asyncio.Task] = None
        self.cfg = cfg
        self.host = host or ModelHost(
            cfg.model.name,
            loader_factory=self._load_model,
        )
        self.gpu_state = "idle"
        self.broker = Broker(self.host, on_state=self._on_gpu_state)
        self.minds = {a.name: self._new_mind(a) for a in cfg.agents}
        self.room = LocalRoom(cfg.root / "room.jsonl", cfg.web.history_limit)
        self.wake_events = {a.name: asyncio.Event() for a in cfg.agents}
        self.wake_reasons: dict[str, str] = {}
        self.last_trained: Optional[str] = None
        self.last_error: Optional[str] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self._subscribers: set[asyncio.Queue] = set()
        self._tasks: list[asyncio.Task] = []
        self._pending_replies: deque[tuple[str, str, str, int]] = deque()
        self._replied_msgs: dict[tuple[str, int], str] = {}
        self.last_wake_info: dict[str, dict[str, str]] = {}

        self._failed: dict[tuple[str, int], int] = {}
        self._queued_at: dict[tuple[str, int], float] = {}
        self._restore_replies()

    def _restore_replies(self):
        # The operator record is the durable enqueue. Only a linked, committed reply completes it.
        self._failures_path = self.cfg.root / "reply-attempts.json"
        if self._failures_path.exists():
            for name, mid, count in json.loads(self._failures_path.read_text(encoding="utf-8")):
                self._failed[name, mid] = count
        for msg in self.room.messages:
            if msg.kind == "agent" and msg.reply_to is not None:
                self._replied_msgs[msg.author, msg.reply_to] = " ".join(msg.content.split())[:200]
        for msg in self.room.messages:
            if msg.kind != "operator":
                continue
            for name in msg.targets or ():
                key = name, msg.id
                if name in self.minds and key not in self._replied_msgs and self._failed.get(key, 0) < 2:
                    self._enqueue(name, msg)

    def _save_attempts(self):
        path = self._failures_path
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps([[*key, count] for key, count in self._failed.items()]), encoding="utf-8")
        temp.replace(path)

    def _enqueue(self, name, msg):
        with self.room.lock:
            self._queued_at[name, msg.id] = time.monotonic()
            self._pending_replies.append((name, msg.author, msg.content, msg.id))

    def progress(self):
        now = time.monotonic()
        with self.room.lock:
            waiting = [{"name": name, "id": mid, "seconds": int(now - queued)}
                       for (name, mid), queued in self._queued_at.items() if (name, mid) != self.active_reply]
            failed = [{"name": name, "id": mid} for (name, mid), count in self._failed.items()
                      if count >= 2 and (name, mid) not in self._replied_msgs and name in self.minds]
            return dict(stage=self.stage, active=self.active_reply, tokens=self.tokens,
                        seconds=int(now - self._started_at), waiting=waiting, failed=failed)

    def _notify(self):
        if self.loop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self._broadcast, "progress", self.progress())

    def _stage(self, stage):
        elapsed = time.monotonic() - self._started_at
        if self.stage != "idle":
            log.info("inference stage=%s seconds=%.2f decode_steps=%d", self.stage, elapsed, self.tokens)
        self._started_at = time.monotonic()
        self.stage, self.tokens = stage, 0
        self._notify()

    def _load_model(self, name):
        if self.stopping.is_set():
            raise asyncio.CancelledError
        previous = self.stage
        self._stage("loading")
        try:
            model, tokenizer = hf_loader(name, self.cfg.model.dtype, self.cfg.model.device_map)
            if self.stopping.is_set():
                raise asyncio.CancelledError
            # Decoder hooks let a long prompt yield between layers on slower CPUs.
            decoder = getattr(model, "model", None)
            for layer in getattr(decoder, "layers", ()):
                layer.register_forward_pre_hook(self._checkpoint)
            model.register_forward_pre_hook(self._before_forward)
            return model, tokenizer
        finally:
            self._stage(previous)

    def _checkpoint(self, model, inputs):
        # Unwind only inside inference. Never interrupt a store write or tool.
        if self.stopping.is_set():
            raise asyncio.CancelledError
        if self.stage == "research" and self._pending_replies:
            raise _YieldResearch()

    def _before_forward(self, model, inputs):
        self._checkpoint(model, inputs)
        if self.tokens == 1:
            log.info("inference stage=%s first_decode_s=%.3f", self.stage,
                     time.monotonic() - self._started_at)
        self.tokens += 1

    def _schedule_replies(self):
        if self.stopping.is_set() or not self._pending_replies:
            return
        if self._reply_task is None or self._reply_task.done():
            self._reply_task = asyncio.create_task(self._reply_job())

    async def _reply_job(self):
        try:
            await self.broker.run("reply", self._drain_quick_replies)
        except Exception as error:
            log.error("reply worker failed: %s", type(error).__name__)
            self.last_error = "Reply worker stopped. Retry from the room."
        finally:
            self._reply_task = None
            if self._pending_replies and not self.stopping.is_set() and self.loop:
                self.loop.call_later(1, self._schedule_replies)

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
        with self.room.lock:
            path = agent.home / "state.json"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"last_seen": msg_id}))
            tmp.replace(path)

    def snapshot(self) -> dict[str, Any]:
        agents = []
        for a in self.cfg.agents:
            run_id, _ = training.active_adapter(a.store)
            tel = _agent_telemetry(a)
            mind = self.minds[a.name]
            ws = memory.read_working_state(a.home) if a.memory_v2 else {}
            wake_info = self.last_wake_info.get(a.name, {})
            agents.append({
                "name": a.name,
                "adapter": run_id or "base",
                "due_training": training.due(a.store),
                "persona": a.persona()[:400],
                "instructions": mind.instructions[:400],
                "block_mode": getattr(mind, "_active_mode", None),
                "working_state": {k: str(v)[:200] for k, v in ws.items() if v},
                "wake_reason": wake_info.get("reason"),
                "last_wake_at": wake_info.get("at"),
                "steering": tel["steering"],
                "wake": tel["wake"],
                "turn": tel["turn"],
                "budget": tel["budget"],
                "last_turn_at": tel["last_turn_at"],
                "last_report": tel["last_report"],
                "pending_trial": tel["pending_trial"],
                "block_digests": tel["block_digests"],
                "starred_count": tel["starred_count"],
                "recent_bench": tel["recent_bench"],
                "created_vectors": tel["created_vectors"],
                "recent_calls": tel["recent_calls"],
            })
        return {
            "gpu_state": self.gpu_state,
            "vram_gb": round(detect_vram_gb(), 1),
            "last_error": self.last_error,
            "model": {"name": self.cfg.model.name, "dtype": self.cfg.model.dtype},
            "commons": {
                "enabled": self.cfg.commons.enabled,
                "url": self.cfg.commons.url,
                "autopost": self.cfg.commons.autopost,
                "allow_read": self.cfg.commons.allow_read,
            },
            "inference": self.progress(),
            "messages": [m.to_dict() for m in self.room.messages[-self.cfg.web.history_limit:]],
            "agents": agents,
        }

    def _new_mind(self, agent: AgentConfig) -> ResearchMind:
        return ResearchMind(
            self.cfg,
            agent,
            self.host,
            discord_reader=None,
            discord_poster=lambda content, reply_to=None: self._post_room(agent, content),
            discord_mentions=lambda: self._room_mentions(agent),
        )

    def _post_room(self, agent: AgentConfig, content: str, reply_to: Optional[int] = None) -> tuple[bool, str]:
        msg = self.room.append(agent.name, content, kind="agent", reply_to=reply_to)
        try:
            with self.room.lock:
                self._set_last_seen(agent, max(msg.id, self._last_seen(agent) or 0))
        except OSError:
            log.warning("Room cursor could not be written for message %d", msg.id)
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._broadcast, "message", msg.to_dict())
            self.loop.call_soon_threadsafe(self._trigger_mentions, content, agent.name)
            self.loop.call_soon_threadsafe(lambda: self._broadcast("state", self.snapshot()))
        return True, f"Posted to room (message #{msg.id})."

    def _room_mentions(self, agent: AgentConfig) -> tuple[str, Any]:
        last_id = self._last_seen(agent)
        unseen_all = self.room.since(last_id)
        unseen = [m for m in unseen_all if m.author != agent.name]
        lines = []
        for m in unseen[-5:]:
            line = f"[{datetime.fromisoformat(m.time):%H:%M}] {m.author}: {m.content}"
            if (agent.name, m.id) in self._replied_msgs:
                replied = self._replied_msgs[(agent.name, m.id)]
                line += f' (you replied in break room: "{replied}" — act on it only if you want to)'
            lines.append(line)
        if self.cfg.commons.enabled and self.cfg.commons.allow_read:
            try:
                notes = commons_tool.poll_notifications(self.cfg, agent)
                if notes:
                    summary = "; ".join(f"@{n['from_handle']} {n['kind']} on [{n['post_id']}]" for n in notes[:5])
                    lines.append(commons_tool.untrusted_text(
                        "notifications", f"[Commons inbox] {len(notes)} new notification(s): {summary}."
                    ))
            except Exception:
                pass
        if not lines:
            if unseen_all:
                self._set_last_seen(agent, unseen_all[-1].id)
            return "", None
        latest_id = unseen_all[-1].id if unseen_all else last_id
        acknowledge = (lambda: self._set_last_seen(agent, latest_id)) if latest_id is not None else None
        return "\n".join(lines), acknowledge

    def _drain_quick_replies(self) -> None:
        previous = self.stage
        while self._pending_replies and not self.stopping.is_set():
            name, author, content, msg_id = self._pending_replies.popleft()
            key = name, msg_id
            if key in self._replied_msgs or name not in self.minds:
                continue
            recent = "\n".join(f"{m.author}: {m.content}" for m in self.room.messages[-6:] if m.id != msg_id)
            self.active_reply = key
            self._stage("reply")
            log.info("reply id=%d wait_s=%.2f attempt=%d", msg_id,
                     time.monotonic() - self._queued_at.get(key, time.monotonic()), self._failed.get(key, 0)+1)
            try:
                reply = self.minds[name].quick_reply(author, content, recent)
                if not reply or not reply.strip():
                    raise ValueError("Empty reply")
                if self.stopping.is_set():
                    return
                agent = self.cfg.agent(name)
                self._post_room(agent, reply, reply_to=msg_id)
                with self.room.lock:
                    self._replied_msgs[key] = " ".join(reply.split())[:200]
                    self._queued_at.pop(key, None)
                    if self._failed.pop(key, None):
                        self._save_attempts()
            except Exception as error:
                log.warning("reply id=%d failed type=%s", msg_id, type(error).__name__)
                if key in self._replied_msgs:
                    continue
                with self.room.lock:
                    self._failed[key] = self._failed.get(key, 0) + 1
                    if self._failed[key] == 1:
                        self._pending_replies.append((name, author, content, msg_id))
                    else:
                        self._queued_at.pop(key, None)
                    self._save_attempts()
            finally:
                self.active_reply = None
                self._stage(previous)

    def _between_turns(self) -> None:
        self._drain_quick_replies()
        self.tokens = 0
        if self.loop is not None:
            self.loop.call_soon_threadsafe(lambda: self._broadcast("state", self.snapshot()))

    async def _wake_once(self, agent: AgentConfig, reason: str) -> None:
        self.last_wake_info[agent.name] = {"reason": reason, "at": datetime.now(timezone.utc).isoformat()}
        turns = 8 if self.cfg.model.lite else 25
        def work():
            self._drain_quick_replies()
            if self.stopping.is_set():
                return
            self._stage("research")
            try:
                self.minds[agent.name].block(turns, stopping=self.stopping.is_set, between_turns=self._between_turns)
            except _YieldResearch:
                # Resume on a fresh wake without executing tools from partial output.
                if self.loop:
                    self.loop.call_soon_threadsafe(self.wake_events[agent.name].set)
            finally:
                self._stage("idle")
                self._drain_quick_replies()

        await self.broker.run(f"research:{agent.name}", work)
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
                self.last_error = None
            except Exception as exc:
                self.last_error = f"{agent.name}: {type(exc).__name__}. Check the runtime and available memory."
                log.error("wake failed: %s", type(exc).__name__)
                self._broadcast("state", self.snapshot())
            mind = self.minds[agent.name]
            if getattr(mind, "_skip_cooldown", False):
                mind._skip_cooldown = False
                self.wake_reasons.setdefault(agent.name, f"Mode switch ({mind._next_mode})")
                continue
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
            for a in self.cfg.agents:
                if not a.memory_v2:
                    continue
                try:
                    curation.prepare_consolidation_batch(a.home, a.store, method="asft")
                except Exception:
                    log.exception("%s: failed to prepare consolidation batch", a.name)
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
        self.stopping.clear()
        self._schedule_replies()
        for i, a in enumerate(self.cfg.agents):
            self._tasks.append(asyncio.create_task(self._agent_loop(a, i)))
        self._tasks.append(asyncio.create_task(self._training_loop()))

    def stop_background(self) -> None:
        self.stopping.set()
        if self._reply_task:
            self._reply_task.cancel()
        for t in self._tasks:
            t.cancel()
        started = time.monotonic()
        self.broker.shutdown()
        log.info("shutdown broker_join_s=%.3f", time.monotonic()-started)
        self.loop = None


def create_app(habitat: WebHabitat) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        habitat.start_background()
        try:
            yield
        finally:
            habitat.stop_background()

    app = FastAPI(title="Habitat Local UI", lifespan=lifespan)
    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/state")
    async def state():
        return habitat.snapshot()

    @app.post("/api/message")
    async def post_message(body: MessageInput):
        text = body.content.strip()
        if not text:
            raise HTTPException(status_code=400, detail="Empty message")
        if body.client_id is not None:
            if not re.fullmatch(r"[A-Za-z0-9-]{1,64}", body.client_id):
                raise HTTPException(status_code=400, detail="Invalid dispatch ID")
            for saved in reversed(habitat.room.messages):
                if saved.client_id == body.client_id:
                    if (saved.content, saved.author) != (text, body.author):
                        raise HTTPException(status_code=409, detail="Dispatch ID already used")
                    return saved.to_dict()
        mentioned = [a.name for a in habitat.cfg.agents if f"@{a.name}" in text.lower()]
        targets = mentioned or [a.name for a in habitat.cfg.agents]
        reply_targets = mentioned or [habitat.cfg.agents[0].name]
        msg = habitat.room.append(body.author, text, kind="operator", targets=reply_targets, client_id=body.client_id)
        habitat._broadcast("message", msg.to_dict())
        for name in reply_targets:
            habitat._enqueue(name, msg)
        habitat._notify()
        habitat._schedule_replies()
        for name in targets:
            habitat.wake_reasons[name] = f"{body.author} sent a message"
            habitat.wake_events[name].set()
        return msg.to_dict()

    @app.post("/api/retry/{msg_id}/{name}")
    async def retry(msg_id: int, name: str):
        key = name, msg_id
        with habitat.room.lock:
            if key in habitat._replied_msgs or key in habitat._queued_at:
                return {"ok": True}
            if habitat._failed.get(key, 0) < 2 or name not in habitat.minds:
                raise HTTPException(status_code=404, detail="No failed reply")
            msg = next((m for m in habitat.room.messages if m.id == msg_id and name in (m.targets or [])), None)
            if msg is None:
                raise HTTPException(status_code=404, detail="Message unavailable")
            del habitat._failed[key]
            habitat._save_attempts()
            habitat._enqueue(name, msg)
        habitat._notify()
        habitat._schedule_replies()
        return {"ok": True}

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
                # Flush headers/open event immediately so the browser doesn't wait for the first wake.
                yield ": connected\n\n"
                while True:
                    try:
                        yield await asyncio.wait_for(q.get(), timeout=2)
                    except asyncio.TimeoutError:
                        yield f"event: progress\ndata: {json.dumps(habitat.progress())}\n\n"
            finally:
                habitat._subscribers.discard(q)

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app
