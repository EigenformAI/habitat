"""habitat init | run | chat AGENT | train-now | status"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from habitat import config as config_mod
from habitat.config import ConfigError, HabitatConfig

# Afterlife trains on Unsloth's 4-bit copy and the habitat serves the full-precision original.
TRAIN_CHECKPOINTS = {"Qwen/Qwen3-8B": "unsloth/Qwen3-8B-unsloth-bnb-4bit"}
# Defaults for a shared GPU, written into each new store's config.toml.
STORE_DEFAULTS = {"min_minutes_between_runs": "120", "max_run_minutes": "60"}



def _load(args) -> HabitatConfig:
    return config_mod.load(Path(args.config))


def _afterlife(store: Path, *argv: str) -> dict:
    proc = subprocess.run([sys.executable, "-m", "afterlife.cli", "--json", "--home", str(store), *argv],
                          capture_output=True, text=True)
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "error": (proc.stderr or proc.stdout).strip()}


def _set_store_defaults(config_toml: Path) -> None:
    text = config_toml.read_text(encoding="utf-8")
    for key, value in STORE_DEFAULTS.items():
        text = re.sub(rf"(?m)^{key}\s*=.*$", f"{key} = {value}", text)
    config_toml.write_text(text, encoding="utf-8")


def cmd_init(args) -> int:
    cfg = _load(args)
    train_model = TRAIN_CHECKPOINTS.get(cfg.model.name)
    for agent in cfg.agents:
        agent.home.mkdir(parents=True, exist_ok=True)
        agent.transcripts.mkdir(exist_ok=True)
        if (agent.store / "config.toml").exists():
            print(f"{agent.name}: store exists at {agent.store}")
            continue
        argv = ["init", "--serve-model", cfg.model.name] + (["--model", train_model] if train_model else [])
        result = _afterlife(agent.store, *argv)
        if not result.get("ok"):
            print(f"{agent.name}: afterlife init failed: {result.get('error')}", file=sys.stderr)
            return 1
        _set_store_defaults(agent.store / "config.toml")
        print(f"{agent.name}: created {agent.store} (edit its config.toml for training limits)")
    if not train_model:
        print(f"note: set [model].base_model in each store's config.toml to a trainable copy of {cfg.model.name}")
    return 0


def cmd_run(args) -> int:
    from habitat.bot import Habitat
    cfg = _load(args)
    if not cfg.discord.channel_id:
        raise ConfigError("[discord].channel_id is not set")
    if not cfg.agents:
        raise ConfigError("no [[agents]] in habitat.toml")
    for a in cfg.agents:
        a.token()  # fail now, not after loading anything
    try:
        asyncio.run(Habitat(cfg).run())
    except KeyboardInterrupt:
        pass
    return 0


def cmd_chat(args) -> int:
    """Talk to one agent in the terminal: no Discord, same mind, tools and stores."""
    from habitat.gpu import ModelHost, hf_loader
    from habitat.mind import Mind
    cfg = _load(args)
    if args.model:
        cfg.model.name = args.model
    if args.device_map:
        cfg.model.device_map = args.device_map
    agent = cfg.agent(args.agent)
    host = ModelHost(cfg.model.name, lambda: hf_loader(cfg.model.name, cfg.model.dtype, cfg.model.device_map))
    mind = Mind(cfg, agent, host)
    print(f"Talking to {agent.name} as 'operator'. Empty line = a check-in with no new messages. Ctrl-D to end.")
    while True:
        try:
            line = input("> ")
        except EOFError:
            break
        now = datetime.now(timezone.utc)
        obs = (f"[{now:%Y-%m-%d %H:%M} UTC] Scheduled check-in. "
               + (f"New messages since your last check-in:\n[{now:%H:%M}] operator: {line}" if line.strip()
                  else "No new messages since your last check-in."))
        for post in mind.wake(obs, "terminal"):
            print(f"{agent.name}: {post}")
    if mind.session is not None and args.debrief:
        mind.end_session()
    print(f"transcript: {mind.transcript_path or '(none)'}")
    return 0


def cmd_train_now(args) -> int:
    """Run due training for every agent (or one) now. Don't use it while `habitat run` is up."""
    from habitat import training
    cfg = _load(args)
    agents = [cfg.agent(args.agent)] if args.agent else cfg.agents
    stores = {a.name: a.store for a in agents}
    names = training.pick(stores, None)
    if not names:
        print("nothing due")
    for name in names:
        print(f"{name}: training...", flush=True)
        print(json.dumps(training.run_worker(cfg.afterlife_bin(), stores[name]), indent=2))
    return 0


def cmd_status(args) -> int:
    from habitat import training
    cfg = _load(args)
    for a in cfg.agents:
        st = _afterlife(a.store, "status")
        run_id, _ = training.active_adapter(a.store)
        sessions = sorted(a.transcripts.glob(f"{a.name}-*.json")) if a.transcripts.exists() else []
        print(f"{a.name}: adapter={run_id or 'base'} due={training.due(a.store)} "
              f"sessions={len(sessions)} store_ok={st.get('ok')}")
        if args.verbose:
            print(json.dumps(st, indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="habitat")
    p.add_argument("--config", default="habitat.toml")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("init", help="create each agent's directory and Afterlife store").set_defaults(fn=cmd_init)
    sub.add_parser("run", help="connect every agent to Discord").set_defaults(fn=cmd_run)
    sp = sub.add_parser("chat", help="talk to one agent in the terminal (no Discord)")
    sp.add_argument("agent")
    sp.add_argument("--model", help="override [model].name, e.g. a small model for a CPU test")
    sp.add_argument("--device-map", help="override [model].device_map (e.g. cpu)")
    sp.add_argument("--debrief", action="store_true", help="end the session with its debrief turn on exit")
    sp.set_defaults(fn=cmd_chat)
    sp = sub.add_parser("train-now", help="run due training now (only while `run` is stopped)")
    sp.add_argument("agent", nargs="?")
    sp.set_defaults(fn=cmd_train_now)
    sub.add_parser("status", help="each agent's adapter, pending training and sessions").set_defaults(fn=cmd_status)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        return args.fn(args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
