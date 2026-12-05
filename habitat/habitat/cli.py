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

# Afterlife trains on Unsloth's 4-bit copy; 4-bit checkpoints can also be served directly.
TRAIN_CHECKPOINTS = {
    "Qwen/Qwen3-32B-AWQ": "unsloth/Qwen3-32B-unsloth-bnb-4bit",
    "unsloth/Qwen3-32B-unsloth-bnb-4bit": "unsloth/Qwen3-32B-unsloth-bnb-4bit",
    "Qwen/Qwen3-32B": "unsloth/Qwen3-32B-unsloth-bnb-4bit",
    "Qwen/Qwen3-8B": "unsloth/Qwen3-8B-unsloth-bnb-4bit",
    "meta-llama/Llama-3.1-8B-Instruct": "unsloth/Llama-3.1-8B-Instruct-bnb-4bit",
    "unsloth/Llama-3.1-8B-Instruct-bnb-4bit": "unsloth/Llama-3.1-8B-Instruct-bnb-4bit",
}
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


def _write_auto_config(
    config_path: Path,
    model_name: Optional[str] = None,
    dtype: Optional[str] = None,
    agents: Optional[list[str]] = None,
) -> dict:
    from habitat.gpu import detect_vram_gb, infer_dtype, recommend_profile
    vram = detect_vram_gb()
    prof = recommend_profile(vram)
    chosen_name = model_name or prof["name"]
    chosen_dtype = dtype or (prof["dtype"] if chosen_name == prof["name"] else infer_dtype(chosen_name, vram))
    agent_names = agents or ["ash", "birch"]
    agent_blocks = "\n".join(
        f'[[agents]]\nname = "{name}"\nwake_minutes = [20, 45]\nsession_hours = 24\n'
        for name in agent_names
    )
    toml = (
        f'# Generated for {vram:.1f} GB VRAM (tier: {prof["tier"]})\n\n'
        f'[model]\n'
        f'name = "{chosen_name}"\n'
        f'dtype = "{chosen_dtype}"\n'
        f'device_map = "cuda"\n'
        f'max_new_tokens = {prof["max_new_tokens"]}\n'
        f'temperature = 0.7\n'
        f'context_tokens = {prof["context_tokens"]}\n'
        f'include_community = false\n\n'
        f'[training]\n'
        f'enabled = true\n'
        f'afterlife_bin = ".venv-train/bin/afterlife"\n'
        f'check_minutes = 5\n'
        f'allowed_hours = []\n\n'
        f'[web]\n'
        f'host = "127.0.0.1"\n'
        f'port = 8080\n'
        f'history_limit = 60\n\n'
        f'[commons]\n'
        f'enabled = false\n'
        f'url = "http://127.0.0.1:4322"\n'
        f'autopost = true\n'
        f'allow_read = true\n\n'
        f'{agent_blocks}'
    )
    config_path.write_text(toml, encoding="utf-8")
    print(f"wrote {config_path} (VRAM={vram:.1f} GB -> {chosen_name} [{chosen_dtype}], agents={', '.join(agent_names)})")
    return prof


def _prompt_interactive_config(config_path: Path) -> dict:
    from habitat.config import NAME_RE
    from habitat.gpu import detect_vram_gb, discover_cached_models, infer_dtype, recommend_profile

    vram = detect_vram_gb()
    prof = recommend_profile(vram)
    cached = discover_cached_models()

    print(f"\nDetected GPU VRAM: {vram:.1f} GB (recommended: {prof['name']} [{prof['dtype']}])")
    options: list[tuple[str, str]] = []
    for m in cached:
        options.append((m, f"{m} [cached locally]"))
    if prof["name"] not in cached:
        options.append((prof["name"], f"{prof['name']} [download recommended]"))
    options.append(("__custom__", "Enter a custom HuggingFace model ID"))

    print("\nChoose a model:")
    for i, (_, label) in enumerate(options, 1):
        print(f"  {i}) {label}")
    raw_choice = input(f"Selection [1]: ").strip() or "1"
    try:
        idx = max(1, min(len(options), int(raw_choice))) - 1
    except ValueError:
        idx = 0

    chosen_model = options[idx][0]
    if chosen_model == "__custom__":
        chosen_model = input("HuggingFace model ID: ").strip() or prof["name"]
    chosen_dtype = infer_dtype(chosen_model, vram)

    raw_count = input("\nHow many agents? (1-3) [2]: ").strip() or "2"
    try:
        count = max(1, min(3, int(raw_count)))
    except ValueError:
        count = 2

    defaults = ["ash", "birch", "elm"]
    agents: list[str] = []
    for i in range(count):
        while True:
            name = (input(f"Agent {i + 1} name [{defaults[i]}]: ").strip() or defaults[i]).lower()
            if not NAME_RE.match(name):
                print("  Use lowercase letters, digits, '-' or '_' (starting with a letter).")
                continue
            if name in agents:
                print("  Agent names must be unique.")
                continue
            agents.append(name)
            break

    return _write_auto_config(config_path, model_name=chosen_model, dtype=chosen_dtype, agents=agents)


def cmd_init(args) -> int:
    config_path = Path(args.config)
    prof = None
    if getattr(args, "interactive", False) and not config_path.exists():
        prof = _prompt_interactive_config(config_path)
    elif getattr(args, "auto", False) and not config_path.exists():
        prof = _write_auto_config(config_path)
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
        if prof and prof.get("eval_probe_max_new_tokens"):
            cfg_file = agent.store / "config.toml"
            text = re.sub(
                r"(?m)^probe_max_new_tokens\s*=.*$",
                f"probe_max_new_tokens = {prof['eval_probe_max_new_tokens']}",
                cfg_file.read_text(encoding="utf-8"),
            )
            cfg_file.write_text(text, encoding="utf-8")
        print(f"{agent.name}: created {agent.store} (edit its config.toml for training limits)")
    if not train_model:
        print(f"note: set [model].base_model in each store's config.toml to a trainable copy of {cfg.model.name}")
    return 0


def cmd_up(args) -> int:
    """Start the local web UI and agent loop (no Discord needed)."""
    import uvicorn
    from habitat.web import WebHabitat, create_app
    cfg = _load(args)
    if not cfg.agents:
        raise ConfigError("no [[agents]] in habitat.toml")
    fh = logging.FileHandler(cfg.root / "habitat.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(fh)
    host = args.host or cfg.web.host
    port = args.port or cfg.web.port
    hab = WebHabitat(cfg)
    app = create_app(hab)
    print(f"Habitat UI running at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")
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


def _ensure_triton_libcuda() -> None:
    """On NixOS (/sbin/ldconfig missing), point Triton at /run/opengl-driver/lib."""
    import os
    if "TRITON_LIBCUDA_PATH" not in os.environ and not Path("/sbin/ldconfig").exists():
        nix_lib = Path("/run/opengl-driver/lib")
        if (nix_lib / "libcuda.so.1").exists():
            os.environ["TRITON_LIBCUDA_PATH"] = str(nix_lib)


def main(argv=None) -> int:
    _ensure_triton_libcuda()
    p = argparse.ArgumentParser(prog="habitat")
    p.add_argument("--config", default="habitat.toml")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    sp = sub.add_parser("init", help="create each agent's directory and Afterlife store")
    sp.add_argument("--auto", action="store_true", help="auto-detect GPU VRAM and write habitat.toml if missing")
    sp.add_argument("-i", "--interactive", action="store_true", help="interactively pick model and 1-3 agents")
    sp.set_defaults(fn=cmd_init)
    sp = sub.add_parser("up", help="start the local Habitat web UI (no Discord required)")
    sp.add_argument("--host", help="override [web].host")
    sp.add_argument("--port", type=int, help="override [web].port")
    sp.set_defaults(fn=cmd_up)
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
