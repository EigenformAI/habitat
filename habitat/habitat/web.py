"""Local Web UI & Scratchpad: zero-config replacement for Discord."""
from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from habitat import commons_tool, memory, training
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


def _raw_call_args(raw_output: str, tool_name: str | None) -> dict[str, Any]:
    if not raw_output or not tool_name:
        return {}
    cleaned = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL)
    for line in cleaned.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("name") == tool_name and isinstance(obj.get("arguments"), dict):
            return obj["arguments"]
    return {}


def _format_call_summary(name: str | None, args: dict[str, Any], action: str | None) -> str:
    bits: list[str] = []
    act = action or args.get("action")
    if act:
        bits.append(str(act))
    if args.get("concept"):
        s = f" @ {args['strength']}" if args.get("strength") is not None else ""
        bits.append(f"{args['concept']}{s}")
    elif args.get("guess"):
        bits.append(f"guess={args['guess']}")
    elif args.get("tool"):
        bits.append(f"tool={args['tool']}")
    elif args.get("vector"):
        bits.append(f"vector={args['vector']}")
    elif args.get("minutes") is not None and name == "rest":
        bits.append(f"{args['minutes']}m")
    return " · ".join(bits)


def _prose_snippet(raw_output: str) -> str:
    if not raw_output:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip() and not ln.strip().startswith("{")]
    text = " ".join(lines).strip()
    return (text[:117] + "...") if len(text) > 120 else text


def _agent_telemetry(agent: AgentConfig) -> dict[str, Any]:
    out: dict[str, Any] = {
        "steering": {},
        "adapter": None,
        "wake": 0,
        "turn": 0,
        "budget": 0,
        "last_turn_at": None,
        "last_snippet": "",
        "last_report": "",
        "starred_count": 0,
        "recent_bench": [],
        "created_vectors": [],
        "recent_calls": [],
    }
    solo_dir = agent.home / "solo-logs" / agent.epoch
    logs_dir = agent.home / "logs"
    files = sorted(solo_dir.glob("*.jsonl")) if solo_dir.exists() else []
    if not files and logs_dir.exists():
        files = sorted(logs_dir.glob("*.jsonl"))
    if not files:
        return out
    try:
        lines = files[-1].read_text(encoding="utf-8").splitlines()
        created: dict[str, dict[str, Any]] = {}
        calls: list[dict[str, Any]] = []
        trials: dict[str, dict[str, Any]] = {}
        benches: list[dict[str, Any]] = []
        starred = 0
        for line in lines:
            if not line.strip():
                continue
            rec = json.loads(line)
            if "steering_after" in rec:
                out["steering"] = rec.get("steering_after") or {}
                out["adapter"] = rec.get("adapter")
                out["wake"] = rec.get("wake", rec.get("block", 0))
            if rec.get("turn"):
                out["turn"] = rec.get("turn", 0)
                out["budget"] = rec.get("budget", 0)
                out["last_turn_at"] = rec.get("time")
            raw_out = str(rec.get("raw_output") or "")
            if snip := _prose_snippet(raw_out):
                out["last_snippet"] = snip
            wake_num = rec.get("wake", rec.get("block", 0))
            for c in (rec.get("modulo_calls") or []) + (rec.get("afterlife_calls") or []) + (rec.get("tools") or []):
                name = c.get("name")
                args = c.get("arguments") or _raw_call_args(raw_out, name)
                action = c.get("action") or args.get("action")
                ok = bool(c.get("ok"))
                msg = str(c.get("message") or "")
                summary = msg[:240] if msg else _format_call_summary(name, args, action)
                calls.append({
                    "wake": wake_num,
                    "name": name,
                    "arguments": args,
                    "ok": ok,
                    "message": summary,
                })
                if name == "post" and ok and args.get("content"):
                    out["last_report"] = str(args["content"]).strip()[:240]
                elif name == "commons" and ok and args.get("action") == "post":
                    title = str(args.get("title") or "").strip()
                    body = str(args.get("body") or "").strip()
                    rep = f"[Commons] {title}: {body}" if title else f"[Commons] {body}"
                    out["last_report"] = rep[:240]
                if name == "star" and ok and args.get("action") == "star":
                    starred += 1
                elif name == "bench" and ok:
                    try:
                        payload = json.loads(msg) if msg.startswith("{") else {}
                    except ValueError:
                        payload = {}
                    action = args.get("action")
                    if action == "compare" and payload.get("trial_id"):
                        trials[str(payload["trial_id"])] = {
                            "concept": args.get("concept"),
                            "strength": args.get("strength"),
                        }
                        if payload.get("tie"):
                            benches.append({
                                "wake": wake_num,
                                "concept": args.get("concept"),
                                "strength": args.get("strength"),
                                "outcome": "tie",
                            })
                    elif action == "assess":
                        info = trials.get(str(args.get("trial_id") or ""), {})
                        cmap = payload.get("condition_map") or {}
                        guess = args.get("guess")
                        hit = bool(guess and cmap.get(guess) == "real")
                        benches.append({
                            "wake": wake_num,
                            "concept": info.get("concept") or "bench",
                            "strength": info.get("strength"),
                            "outcome": "hit" if hit else ("none" if guess == "none" else "miss"),
                        })
                elif name == "create" and ok:
                    m = CONSISTENCY_RE.search(msg)
                    vname = str(args.get("name") or args.get("concept") or "custom")
                    created[vname] = {
                        "name": vname,
                        "more": str(args.get("more") or "")[:90],
                        "less": str(args.get("less") or "")[:90],
                        "consistency": float(m.group(1)) if m else None,
                    }
        out["starred_count"] = starred
        out["recent_bench"] = benches[-5:]
        out["created_vectors"] = list(created.values())[-6:]
        out["recent_calls"] = calls[-8:]
    except Exception:
        pass
    return out


class WebHabitat:
    def __init__(self, cfg: HabitatConfig, host: Optional[ModelHost] = None):
        self.cfg = cfg
        self.host = host or ModelHost(
            cfg.model.name,
            loader_factory=lambda name: hf_loader(name, cfg.model.dtype, cfg.model.device_map),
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
        self._replied_msg_ids: set[int] = set()
        self.last_wake_info: dict[str, dict[str, str]] = {}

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
                "last_snippet": tel["last_snippet"],
                "last_report": tel["last_report"],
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

    def _post_room(self, agent: AgentConfig, content: str) -> tuple[bool, str]:
        msg = self.room.append(agent.name, content, kind="agent")
        self._set_last_seen(agent, msg.id)
        if self.loop is not None:
            self.loop.call_soon_threadsafe(self._broadcast, "message", msg.to_dict())
            self.loop.call_soon_threadsafe(self._trigger_mentions, content, agent.name)
            self.loop.call_soon_threadsafe(lambda: self._broadcast("state", self.snapshot()))
        return True, f"Posted to room (message #{msg.id})."

    def _room_mentions(self, agent: AgentConfig) -> tuple[str, Any]:
        last_id = self._last_seen(agent)
        unseen_all = self.room.since(last_id)
        unseen = [m for m in unseen_all if m.author != agent.name]
        lines = [
            f"[{datetime.fromisoformat(m.time):%H:%M}] {m.author}: {m.content}"
            + (" [already briefly acknowledged — act on any request if needed]"
               if m.id in self._replied_msg_ids else "")
            for m in unseen[-5:]
        ]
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
        while self._pending_replies:
            agent_name, author, content, msg_id = self._pending_replies.popleft()
            agent = next((a for a in self.cfg.agents if a.name == agent_name), None)
            if agent is None:
                continue
            recent = "\n".join(
                f"{m.author}: {m.content}"
                for m in self.room.messages[-6:]
                if m.id != msg_id
            )
            try:
                reply = self.minds[agent_name].quick_reply(author, content, recent)
            except Exception:
                log.exception("%s: quick_reply failed", agent_name)
                continue
            if reply:
                self._replied_msg_ids.add(msg_id)
                self._post_room(agent, reply)

    def _between_turns(self) -> None:
        self._drain_quick_replies()
        if self.loop is not None:
            self.loop.call_soon_threadsafe(lambda: self._broadcast("state", self.snapshot()))

    async def _wake_once(self, agent: AgentConfig, reason: str) -> None:
        self.last_wake_info[agent.name] = {"reason": reason, "at": datetime.now(timezone.utc).isoformat()}
        turns = 8 if self.cfg.model.lite else 25
        await self.broker.run(
            f"research:{agent.name}",
            lambda: self.minds[agent.name].block(turns, between_turns=self._between_turns),
        )
        self._drain_quick_replies()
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
                self.last_error = f"{agent.name}: {type(exc).__name__}: {exc}"
                log.exception("%s: wake failed", agent.name)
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
        msg = habitat.room.append(body.author, text, kind="operator")
        habitat._broadcast("message", msg.to_dict())
        mentioned = [a.name for a in habitat.cfg.agents if f"@{a.name}" in text.lower()]
        targets = mentioned or [a.name for a in habitat.cfg.agents]
        reply_targets = mentioned or [habitat.cfg.agents[0].name]
        for name in reply_targets:
            habitat._pending_replies.append((name, body.author, text, msg.id))
        for name in targets:
            habitat.wake_reasons[name] = f"{body.author} sent a message"
            habitat.wake_events[name].set()
        if habitat.broker.state == "idle":
            asyncio.create_task(habitat.broker.run("reply", habitat._drain_quick_replies))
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
                # Flush headers/open event immediately so the browser doesn't wait for the first wake.
                yield ": connected\n\n"
                while True:
                    payload = await q.get()
                    yield payload
            finally:
                habitat._subscribers.discard(q)

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app
