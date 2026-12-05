"""Run private self-turn blocks serially on one GPU, without Discord or Git."""
from __future__ import annotations

import logging
import os
import random
import signal
import threading
import time

from habitat.config import ConfigError, HabitatConfig
from habitat.gpu import ModelHost, hf_loader
from habitat.solo import SoloMind
from habitat import solo_rest

log = logging.getLogger(__name__)
MISTRAL_PILOT_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"


def _wait_for_due(stop: threading.Event, seconds: float) -> bool:
    return stop.wait(max(0, seconds))


def validate(cfg: HabitatConfig) -> None:
    from afterlife.store import Store

    if cfg.lab.repo or cfg.lab.remote or cfg.lab.allow_public_publish:
        raise ConfigError("solo mode requires public lab publishing to be disabled")
    if cfg.discord.channel_id:
        raise ConfigError("solo mode requires [discord].channel_id = 0")
    if cfg.training.enabled:
        raise ConfigError("solo mode does not run automatic Afterlife training")
    names = {a.name for a in cfg.agents}
    if names not in ({"ash", "birch", "elm"}, {"cedar"}):
        raise ConfigError("solo mode requires Ash/Birch/Elm or a separate Cedar pilot")
    for agent in cfg.agents:
        if not agent.epoch:
            raise ConfigError(f"{agent.name}: solo mode requires a named private epoch")
        if agent.name == "cedar":
            if agent.seed_steering_from_epoch:
                raise ConfigError("Cedar must start without a prior steering seed")
            if agent.model_name(cfg.model.name) != MISTRAL_PILOT_MODEL:
                raise ConfigError("Cedar requires its model-matched Mistral pilot checkpoint")
        elif not agent.seed_steering_from_epoch:
            raise ConfigError(f"{agent.name}: solo mode requires a steering-only seed")
        if agent.session_hours < 168:
            raise ConfigError(f"{agent.name}: solo session must cover the initial week")
        if not agent.store.is_dir():
            raise ConfigError(f"{agent.name}: model-specific Afterlife store is missing")
        if Store(agent.store).config().serve_model != agent.model_name(cfg.model.name):
            raise ConfigError(f"{agent.name}: Afterlife store belongs to a different model")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise ConfigError("solo mode requires HF_HUB_OFFLINE=1 and TRANSFORMERS_OFFLINE=1")


def run(cfg: HabitatConfig, turns: int = 8, once: bool = False,
        excluded: set[str] | None = None) -> None:
    validate(cfg)
    if not 1 <= turns <= 12:
        raise ConfigError("solo block length must be 1-12 turns")
    excluded = excluded or set()
    configured = {a.name for a in cfg.agents}
    if not excluded <= configured or excluded == configured:
        raise ConfigError("solo exclusions must name configured agents and leave at least one running")
    names = [a.name for a in cfg.agents if a.name not in excluded]
    host = ModelHost(cfg.model.name, loader_factory=lambda name: hf_loader(
        name, cfg.model.dtype, cfg.model.device_map))
    minds = {name: SoloMind(cfg, cfg.agent(name), host) for name in names}
    rng = random.SystemRandom()
    due = {name: time.monotonic() + max(index * 30, solo_rest.seconds_remaining(cfg.agent(name)))
           for index, name in enumerate(names)}
    stop = threading.Event()
    previous_sigint = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, lambda _signum, _frame: stop.set())
    try:
        while not stop.is_set():
            name = min(due, key=due.get)
            if _wait_for_due(stop, due[name] - time.monotonic()):
                break
            agent = cfg.agent(name)
            try:
                minds[name].block(turns)
            except Exception:
                log.exception("%s: private solo block failed; prior checkpoints remain", name)
                minds[name] = SoloMind(cfg, agent, host)
                host.unload()
                if once:
                    raise
            else:
                log.info("%s: private block %d complete; no Discord or public output",
                         name, minds[name].session.wakes)
            due[name] = time.monotonic() + max(rng.uniform(*agent.wake_minutes) * 60,
                                               solo_rest.seconds_remaining(agent))
            if once and all(mind.session is not None for mind in minds.values()):
                return
    finally:
        try:
            host.unload()
        finally:
            signal.signal(signal.SIGINT, previous_sigint)
