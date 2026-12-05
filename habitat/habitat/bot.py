"""The Discord side: one bot account per agent, check-in schedules, mentions, and the training timer."""
from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

from habitat import discord_tool, training
from habitat.config import AgentConfig, HabitatConfig
from habitat.gpu import Broker, ModelHost, hf_loader
from habitat.mind import Mind

log = logging.getLogger(__name__)
DISCORD_LIMIT = 2000


@dataclass
class Seen:
    time: datetime
    author: str
    content: str
    is_self: bool = False


def format_observation(reason: str, seen: list[Seen], now: datetime, fresh: bool) -> str:
    head = f"[{now:%Y-%m-%d %H:%M} UTC] {reason}."
    if not seen:
        return head + " No new messages since your last check-in."
    label = "Recent messages" if fresh else "New messages since your last check-in"
    lines = [f"[{m.time:%H:%M}] {'you' if m.is_self else m.author}: {m.content}" for m in seen]
    return f"{head} {label}:\n" + "\n".join(lines)


def format_notice(reason: str, seen: list[Seen], now: datetime) -> str:
    """A notification, not an unsolicited copy of the shared scratchpad."""
    head = f"[{now:%Y-%m-%d %H:%M} UTC] {reason}."
    count = len(seen)
    if not count:
        return head + " No new channel messages. You can query Discord when useful."
    return (f"{head} {count} new channel message{'s' if count != 1 else ''} "
            "since your last check-in. Use the discord tool if they are relevant.")


def chunks(text: str, limit: int = DISCORD_LIMIT) -> list[str]:
    out = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        cut = cut if cut > limit // 2 else limit
        out.append(text[:cut])
        text = text[cut:].lstrip("\n")
    return out + ([text] if text else [])


class Habitat:
    def __init__(self, cfg: HabitatConfig, host: Optional[ModelHost] = None):
        import discord
        self.discord = discord
        self.cfg = cfg
        self.host = host or ModelHost(
            cfg.model.name,
            loader_factory=lambda name: hf_loader(name, cfg.model.dtype, cfg.model.device_map),
        )
        self.broker = Broker(self.host, on_state=self._on_gpu_state)
        self.minds = {a.name: Mind(cfg, a, self.host,
                                  discord_reader=lambda args, a=a: self._query_discord(a, args))
                      for a in cfg.agents}
        self.clients: dict[str, discord.Client] = {}
        self.wake_events = {a.name: asyncio.Event() for a in cfg.agents}
        self.wake_reasons: dict[str, str] = {}
        self.mention_times = {a.name: deque() for a in cfg.agents}
        self.last_trained: Optional[str] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        intents = discord.Intents.default()
        intents.message_content = True  # privileged: enable it for each bot in the developer portal
        for a in cfg.agents:
            client = discord.Client(intents=intents)
            client.event(self._on_message_for(a))
            self.clients[a.name] = client

    # -- state ------------------------------------------------------------------

    def _state_path(self, agent: AgentConfig):
        return agent.home / (f"state-{agent.epoch}.json" if agent.epoch else "state.json")

    def _last_seen(self, agent: AgentConfig) -> Optional[int]:
        try:
            return json.loads(self._state_path(agent).read_text())["last_seen"]
        except (OSError, KeyError, ValueError):
            return None

    def _set_last_seen(self, agent: AgentConfig, message_id: int) -> None:
        self._state_path(agent).write_text(json.dumps({"last_seen": message_id}))

    def _anchor_new_epochs(self) -> None:
        # Anchor at startup, not at the first wake: messages arriving while bots
        # wait for their schedules must still be visible.
        anchor = self.discord.utils.time_snowflake(datetime.now(timezone.utc))
        for agent in self.cfg.agents:
            if agent.epoch and self._last_seen(agent) is None:
                self._set_last_seen(agent, anchor)

    def _bot_ids(self) -> set[int]:
        return {c.user.id for c in self.clients.values() if c.user}

    # -- discord events -----------------------------------------------------------

    def _on_message_for(self, agent: AgentConfig):
        async def on_message(message):
            client = self.clients[agent.name]
            if message.channel.id != self.cfg.discord.channel_id or message.author.id == client.user.id:
                return
            if client.user not in message.mentions:
                return
            if not self.cfg.discord.include_humans and message.author.id not in (
                    self._bot_ids() | set(self.cfg.discord.operator_ids)):
                return
            times, now = self.mention_times[agent.name], time.monotonic()
            while times and now - times[0] > 3600:
                times.popleft()
            if times and now - times[-1] < self.cfg.discord.mention_cooldown_minutes * 60:
                return
            if len(times) >= self.cfg.discord.max_mention_wakes_per_hour:
                return
            times.append(now)
            self.wake_reasons[agent.name] = f"{message.author.display_name} @mentioned you"
            self.wake_events[agent.name].set()
        on_message.__name__ = "on_message"
        return on_message

    def _on_gpu_state(self, state: str) -> None:
        if self.loop is not None:
            self.loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._show_state(state)))

    async def _show_state(self, state: str) -> None:
        d = self.discord
        if state.startswith("training"):
            who = state.partition(":")[2] or "someone"
            activity, status = d.CustomActivity(name=f"💤 GPU busy: {who} is training"), d.Status.idle
        else:
            activity, status = None, d.Status.online
        for client in self.clients.values():
            if client.is_ready():
                try:
                    await client.change_presence(status=status, activity=activity)
                except Exception:  # noqa: BLE001 - cosmetic
                    log.debug("presence update failed", exc_info=True)

    # -- check-ins ------------------------------------------------------------------

    async def _channel(self, agent: AgentConfig):
        client = self.clients[agent.name]
        cid = self.cfg.discord.channel_id
        return client.get_channel(cid) or await client.fetch_channel(cid)

    async def _fetch(self, agent: AgentConfig, fresh: bool) -> tuple[list[Seen], Optional[int]]:
        channel = await self._channel(agent)
        limit, last = self.cfg.discord.history_limit, self._last_seen(agent)
        if self.cfg.discord.public_since_id:
            last = max(last or 0, self.cfg.discord.public_since_id)
        if last is not None:
            msgs = [m async for m in channel.history(limit=limit, after=self.discord.Object(last), oldest_first=True)]
        else:
            msgs = list(reversed([m async for m in channel.history(limit=limit)]))
        me = self.clients[agent.name].user.id
        allowed = self._bot_ids() | set(self.cfg.discord.operator_ids)
        seen = []
        for m in msgs:
            if m.author.id == me and last is not None:
                continue  # already in the conversation as the agent's own turns
            if not self.cfg.discord.include_humans and m.author.id not in allowed:
                continue
            text = m.clean_content or ("[attachment]" if m.attachments else "")
            if text:
                seen.append(Seen(m.created_at, m.author.display_name, text, m.author.id == me))
        return seen, (msgs[-1].id if msgs else last)

    def _query_discord(self, agent: AgentConfig, args: dict) -> tuple[bool, str]:
        try:
            action, limit, before, query = discord_tool.validate(args)
        except ValueError as exc:
            return False, str(exc)
        if self.loop is None:
            return False, "Discord scratchpad is not connected."
        future = asyncio.run_coroutine_threadsafe(
            self._query_discord_async(agent, action, limit, before, query), self.loop)
        try:
            return True, future.result(timeout=25)
        except Exception:  # noqa: BLE001 - Discord outages must not stop inference
            future.cancel()
            log.warning("%s: Discord scratchpad query failed", agent.name, exc_info=True)
            return False, "Discord scratchpad query failed; try again later."

    async def _query_discord_async(self, agent: AgentConfig, action: str, limit: int,
                                   before: Optional[int], query: str) -> str:
        channel = await self._channel(agent)
        scan = 200 if action == "search" else limit
        boundary = self.discord.Object(before) if before is not None else None
        messages = [m async for m in channel.history(limit=scan, before=boundary)]
        allowed = self._bot_ids() | set(self.cfg.discord.operator_ids)
        matches = []
        last_scanned = None
        for m in messages:
            if m.id < self.cfg.discord.public_since_id:
                last_scanned = None
                break
            last_scanned = m
            if not self.cfg.discord.include_humans and m.author.id not in allowed:
                continue
            if action == "search" and query.casefold() not in (m.clean_content or "").casefold():
                continue
            matches.append(m)
            if len(matches) == limit:
                break
        result = json.loads(discord_tool.render(list(reversed(matches))))
        result["next_before_id"] = str(last_scanned.id) if last_scanned else None
        return json.dumps(result, ensure_ascii=False)

    async def check_in(self, agent: AgentConfig, reason: str) -> None:
        mind = self.minds[agent.name]
        fresh = mind.session_expired() and not mind.has_continuity() and self._last_seen(agent) is None
        seen, newest = await self._fetch(agent, fresh)
        channel = await self._channel(agent)
        obs = format_notice(reason, seen, datetime.now(timezone.utc))
        posts = await self.broker.run(f"thinking:{agent.name}", mind.wake, obs, channel.name)
        if newest is not None:
            self._set_last_seen(agent, newest)
        for post in posts:
            for part in chunks(post):
                await channel.send(part, allowed_mentions=self.discord.AllowedMentions(everyone=False, roles=False))

    async def _schedule(self, agent: AgentConfig) -> None:
        lo, hi = agent.wake_minutes
        await asyncio.sleep(random.uniform(0, lo) * 60)  # stagger first check-ins
        reason = "Your first check-in"
        while True:
            try:
                await self.check_in(agent, reason)
            except Exception:  # noqa: BLE001 - keep the agent alive through one bad check-in
                log.exception("%s: check-in failed", agent.name)
            event = self.wake_events[agent.name]
            try:
                await asyncio.wait_for(event.wait(), timeout=random.uniform(lo, hi) * 60)
                reason = self.wake_reasons.pop(agent.name, "You were woken")
            except asyncio.TimeoutError:
                reason = "Scheduled check-in"
            event.clear()

    # -- training -------------------------------------------------------------------

    def _train_due(self) -> list[tuple[str, dict]]:
        """On the GPU thread: run every due agent's worker, round-robin, with the model unloaded."""
        stores = {a.name: a.store for a in self.cfg.agents}
        names = training.pick(stores, self.last_trained)
        if not names:
            return []
        self.last_trained = names[-1]
        bin_ = self.cfg.afterlife_bin()
        results = self.broker.train([(n, lambda n=n: training.run_worker(bin_, stores[n], self.cfg.training.gpu))
                                     for n in names])
        return list(zip(names, results))

    def training_allowed_now(self) -> bool:
        hours = self.cfg.training.allowed_hours
        return self.cfg.training.enabled and (not hours or datetime.now().hour in hours)

    async def _training_timer(self) -> None:
        while True:
            await asyncio.sleep(self.cfg.training.check_minutes * 60)
            if not self.training_allowed_now():
                continue
            try:
                done = await self.broker.run("training", self._train_due)
            except Exception:  # noqa: BLE001
                log.exception("training check failed")
                continue
            for name, result in done:
                await self._announce_training(self.cfg.agent(name), result)

    async def _announce_training(self, agent: AgentConfig, result: dict) -> None:
        runs = [r for r in result.get("processed", []) if isinstance(r, dict) and not r.get("waiting")]
        ok = result.get("ok") and all(r.get("ok", True) for r in runs)
        log.info("%s training: %s", agent.name, json.dumps(result)[:2000])
        note = "finished; check `afterlife status`" if ok else "ended with an error (see `afterlife status`)"
        try:
            channel = await self._channel(agent)
            await channel.send(f"*[habitat] {agent.name}'s training run {note}.*")
        except Exception:  # noqa: BLE001
            log.exception("couldn't announce training")

    # -- main -----------------------------------------------------------------------

    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        tokens = {a.name: a.token() for a in self.cfg.agents}
        starters = [asyncio.create_task(self.clients[n].start(t)) for n, t in tokens.items()]
        await asyncio.gather(*(c.wait_until_ready() for c in self.clients.values()))
        log.info("all %d agents connected", len(self.clients))
        self._anchor_new_epochs()
        tasks = [asyncio.create_task(self._schedule(a)) for a in self.cfg.agents]
        tasks.append(asyncio.create_task(self._training_timer()))
        try:
            await asyncio.gather(*starters, *tasks)
        finally:
            for c in self.clients.values():
                await c.close()
            self.broker.shutdown()
