"""Schedule private research blocks with on-demand Discord access."""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import random
import signal
import threading
import time
from difflib import SequenceMatcher
from typing import Optional

from habitat import discord_tool, solo_rest
from habitat.bot import Habitat
from habitat.config import MAILBOX_DEFAULT_TURNS, AgentConfig, ConfigError, HabitatConfig
from habitat.gpu import ModelHost
from habitat.research_block import ResearchMind

log = logging.getLogger(__name__)


def validate(cfg: HabitatConfig) -> None:
    from afterlife.store import Store

    if cfg.lab.allow_public_publish and not (cfg.lab.repo and cfg.lab.remote and cfg.discord.public_since_id):
        raise ConfigError("public lab publishing requires a repo, remote and Discord history boundary")
    model = cfg.model
    if (type(model.mailbox_context_tokens) is not int
            or min(model.context_tokens, model.mailbox_context_tokens) <= model.max_new_tokens):
        raise ConfigError("[model]: mailbox context must leave room for input after max_new_tokens")
    if not cfg.discord.channel_id:
        raise ConfigError("mailbox mode requires [discord].channel_id")
    if cfg.training.enabled and not all(a.memory_v2 for a in cfg.agents):
        raise ConfigError("mailbox mode requires memory_v2 = true on all agents to enable Afterlife training")
    if not cfg.agents:
        raise ConfigError("no [[agents]] in habitat.toml")
    for agent in cfg.agents:
        if not agent.epoch:
            raise ConfigError(f"{agent.name}: mailbox mode requires a named epoch")
        if not agent.store.is_dir():
            raise ConfigError(f"{agent.name}: model-specific Afterlife store is missing")
        if Store(agent.store).config().serve_model != agent.model_name(cfg.model.name):
            raise ConfigError(f"{agent.name}: Afterlife store belongs to a different model")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise ConfigError("mailbox mode requires HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1")


class MailboxHabitat(Habitat):
    def __init__(self, cfg: HabitatConfig, turns: int = MAILBOX_DEFAULT_TURNS, host: Optional[ModelHost] = None):
        if turns < 1:
            raise ConfigError("research block length must be positive")
        super().__init__(cfg, host=host)
        self.turns = turns
        self.minds = {a.name: self._new_mind(a) for a in cfg.agents}
        self.stop_requested = threading.Event()  # read on the GPU thread
        self.stopping = asyncio.Event()

    def _new_mind(self, agent: AgentConfig) -> ResearchMind:
        return ResearchMind(
            self.cfg, agent, self.host,
            discord_reader=lambda args: self._query_discord(agent, args),
            discord_poster=lambda content, reply_to=None: self._post(agent, content, reply_to),
            discord_mentions=lambda: self._mentions(agent),
        )

    def _on_message_for(self, agent: AgentConfig):
        async def on_message(_message):
            return  # scheduled turns fetch mentions, including while this client was offline
        return on_message

    async def _scan_mentions(self, agent: AgentConfig, cursor: int | None):
        client = self.clients[agent.name]
        channel = await self._channel(agent)
        cfg = self.cfg.discord
        after = max(cursor or 0, cfg.public_since_id)
        options = {"after": self.discord.Object(after)} if after else {}
        latest = cursor
        matches = []
        async for message in channel.history(limit=min(cfg.history_limit, 100),
                                             oldest_first=bool(after), **options):
            if message.id <= after:
                continue
            latest = max(latest or 0, message.id)
            if message.author.id == client.user.id or client.user not in message.mentions:
                continue
            if not cfg.include_humans and message.author.id not in (
                    self._bot_ids() | set(cfg.operator_ids)):
                continue
            matches.append(message)
            if after and len(matches) == 3:
                break
        matches.sort(key=lambda message: message.id)
        return matches[-3:], latest

    def _mentions(self, agent: AgentConfig):
        if self.loop is None:
            return "", None
        path = agent.home / f"discord-mentions-{agent.epoch}.json"
        try:
            cursor = json.loads(path.read_text())
        except FileNotFoundError:
            cursor = None
        future = asyncio.run_coroutine_threadsafe(self._scan_mentions(agent, cursor), self.loop)
        try:
            messages, latest = future.result(timeout=10)
        except Exception:
            future.cancel()
            log.warning("%s: Discord mention check failed", agent.name, exc_info=True)
            return "", None

        def acknowledge():
            if latest != cursor:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(latest))
                tmp.replace(path)

        return discord_tool.render(messages) if messages else "", acknowledge

    def request_stop(self) -> None:
        if not self.stop_requested.is_set():
            log.info("stop requested; finishing the current turn")
        self.stop_requested.set()
        self.stopping.set()

    async def _send(self, agent: AgentConfig, content: str, reply_to: int | None = None) -> None:
        channel = await self._channel(agent)
        mentions = self.discord.AllowedMentions(everyone=False, roles=False)
        if reply_to is None:
            await channel.send(content, allowed_mentions=mentions)
        else:
            reference = channel.get_partial_message(reply_to).to_reference(fail_if_not_exists=True)
            await channel.send(content, reference=reference, mention_author=True, allowed_mentions=mentions)

    def _post(self, agent: AgentConfig, content: str, reply_to: int | None = None) -> tuple[bool, str]:
        if self.loop is None:
            return False, "Discord is not connected."
        if reply_to is not None and reply_to < self.cfg.discord.public_since_id:
            return False, "Choose a reply target within the configured Discord history boundary."
        path = agent.home / f"discord-posts-{agent.epoch}.json"
        try:
            recent = json.loads(path.read_text())
        except FileNotFoundError:
            recent = []
        normalized = " ".join(content.casefold().split())
        for previous in reversed(recent):
            if previous["reply_to"] != reply_to:
                continue
            prior = " ".join(previous["content"].casefold().split())
            if normalized == prior or (min(len(normalized), len(prior)) >= 80 and
                                       SequenceMatcher(None, prior, normalized).ratio() >= 0.85):
                return False, ("You already sent a similar Discord message. Add a new result or question "
                               "if there is anything to add. Earlier message: " + previous["content"][:350])
        send = self._send(agent, content) if reply_to is None else self._send(agent, content, reply_to)
        future = asyncio.run_coroutine_threadsafe(send, self.loop)
        try:
            future.result(timeout=25)
        except concurrent.futures.TimeoutError:
            future.cancel()
            return False, "Discord delivery unconfirmed. Check recent messages before retrying."
        except Exception:
            log.exception("%s: Discord post failed", agent.name)
            return False, "Discord post failed."
        recent.append({"content": content, "reply_to": reply_to})
        try:
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(recent[-12:], ensure_ascii=False))
            tmp.replace(path)
        except OSError:
            log.exception("%s: could not checkpoint the sent Discord post", agent.name)
        return True, "Posted to the shared Discord scratchpad."

    def _run_block(self, name: str) -> None:
        if self.stop_requested.is_set():
            return
        started = time.monotonic()
        try:
            mind = self.minds[name]
            mind.block(self.turns, stopping=self.stop_requested.is_set)
        except Exception:
            log.exception("%s: block failed; prior checkpoints remain", name)
            self.minds[name] = self._new_mind(self.cfg.agent(name))
            self.host.unload()
            return
        if mind.session is not None:
            log.info("%s: block %d finished in %.1fs", name, mind.session.wakes, time.monotonic() - started)

    async def block(self, agent: AgentConfig) -> None:
        await self.broker.run(f"thinking:{agent.name}", self._run_block, agent.name)

    async def _sleep(self, seconds: float) -> bool:
        """True if a stop was requested before the time was up."""
        try:
            await asyncio.wait_for(self.stopping.wait(), timeout=max(0.0, seconds))
            return True
        except asyncio.TimeoutError:
            return False

    async def _schedule(self, agent: AgentConfig, index: int = 0) -> None:
        rng = random.SystemRandom()
        delay = max(index * 30, solo_rest.seconds_remaining(agent))
        while not await self._sleep(delay):
            try:
                await self.block(agent)
            except Exception:  # noqa: BLE001 - a Discord outage must not end the run
                log.exception("%s: research block failed", agent.name)
            delay = max(rng.uniform(*agent.wake_minutes) * 60, solo_rest.seconds_remaining(agent))

    async def run(self) -> None:
        self.loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            self.loop.add_signal_handler(sig, self.request_stop)
        tokens = {a.name: a.token() for a in self.cfg.agents}
        starters = [asyncio.create_task(self.clients[n].start(t)) for n, t in tokens.items()]
        try:
            ready = asyncio.gather(*(c.wait_until_ready() for c in self.clients.values()))
            stopping = asyncio.create_task(self.stopping.wait())
            try:
                done, _ = await asyncio.wait(
                    {ready, stopping, *starters}, return_when=asyncio.FIRST_COMPLETED)
                if stopping in done:
                    log.info("stop requested while connecting")
                    return
                for starter in starters:
                    if starter in done:
                        starter.result()
                        raise RuntimeError("A Discord client closed before the research run started.")
                await ready
            finally:
                for task in (ready, stopping):
                    task.cancel()
                await asyncio.gather(ready, stopping, return_exceptions=True)
            log.info("all %d agents connected; research blocks enabled", len(self.clients))
            await asyncio.gather(*(self._schedule(a, i) for i, a in enumerate(self.cfg.agents)))
        finally:
            try:
                await asyncio.gather(*(c.close() for c in self.clients.values()))
            finally:
                for starter in starters:
                    starter.cancel()
                await asyncio.gather(*starters, return_exceptions=True)
                await self.broker.run("unloading", self.host.unload)
                self.broker.shutdown()
                log.info("stopped; model unloaded")


def run(cfg: HabitatConfig, turns: int = MAILBOX_DEFAULT_TURNS) -> None:
    validate(cfg)
    for agent in cfg.agents:
        agent.token()  # fail now, not after loading anything
    asyncio.run(MailboxHabitat(cfg, turns).run())
