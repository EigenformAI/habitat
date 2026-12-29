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

from typing import Optional

from habitat import config as config_mod
from habitat.config import MAILBOX_DEFAULT_TURNS, CommonsConfig, ConfigError, HabitatConfig

# Afterlife trains on Unsloth's 4-bit copy; 4-bit checkpoints can also be served directly.
TRAIN_CHECKPOINTS = {
    "Qwen/Qwen3-32B-AWQ": "unsloth/Qwen3-32B-unsloth-bnb-4bit",
    "QuantTrio/gemma-4-31B-it-AWQ": "unsloth/gemma-4-31B-it-unsloth-bnb-4bit",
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


def _set_store_defaults(config_toml: Path, profile: dict | None = None) -> None:
    defaults = dict(STORE_DEFAULTS)
    if sys.platform == "win32" or (profile and (profile.get("device_map") == "cpu" or profile.get("training") is False)):
        defaults["training_enabled"] = "false"
    if profile and profile.get("eval_probe_max_new_tokens"):
        defaults["probe_max_new_tokens"] = str(profile["eval_probe_max_new_tokens"])
    text = config_toml.read_text(encoding="utf-8")
    for key, value in defaults.items():
        text = re.sub(rf"(?m)^{key}\s*=.*$", f"{key} = {value}", text)
    config_toml.write_text(text, encoding="utf-8")


def _native_profile() -> dict:
    # Native inference does not install Linux's quantization/training stack.
    return {
        "tier": "native-bf16",
        "name": "Qwen/Qwen3-8B",
        "dtype": "bf16",
        "context_tokens": 4096,
        "max_new_tokens": 600,
    }


def _default_profile(vram: float) -> dict:
    from habitat.gpu import recommend_profile
    if sys.platform == "win32":
        return _native_profile()
    return recommend_profile(vram)


def _write_auto_config(
    config_path: Path,
    model_name: Optional[str] = None,
    dtype: Optional[str] = None,
    agents: Optional[list[str]] = None,
    *,
    profile: Optional[dict] = None,
    sharing: Optional[CommonsConfig] = None,
) -> dict:
    from habitat.gpu import detect_vram_gb, infer_dtype
    vram = detect_vram_gb() if profile is None else profile["vram"]
    prof = profile if profile is not None else _default_profile(vram)
    native = sys.platform == "win32"
    chosen_name = model_name or prof["name"]
    chosen_dtype = dtype or (prof["dtype"] if chosen_name == prof["name"] else infer_dtype(chosen_name, vram))
    device_map = prof.get("device_map", "cuda")
    training_enabled = (not native) and (device_map != "cpu") and prof.get("training", True)
    agent_names = agents or (["ash"] if (native or device_map == "cpu") else ["ash", "birch"])
    wake_minutes = "[2, 5]" if len(agent_names) == 1 else "[20, 45]"
    commons = sharing or CommonsConfig()
    agent_blocks = "\n".join(
        f'[[agents]]\nname = "{name}"\nmemory_v2 = true\nposting_mode = "explicit"\n'
        f'wake_minutes = {wake_minutes}\nsession_hours = 24\n'
        for name in agent_names
    )
    toml = (
        f'# Generated for {vram:.1f} GB VRAM (tier: {prof["tier"]})\n\n'
        f'[model]\n'
        f'name = "{chosen_name}"\n'
        f'dtype = "{chosen_dtype}"\n'
        f'device_map = "{device_map}"\n'
        f'max_new_tokens = {prof["max_new_tokens"]}\n'
        f'temperature = 0.7\n'
        f'context_tokens = {prof["context_tokens"]}\n'
        f'include_community = false\n'
        f'auto_extract_vectors = {str(native).lower()}\n'
        f'lite = {str(device_map == "cpu").lower()}\n\n'
        f'[training]\n'
        f'enabled = {str(training_enabled).lower()}\n'
        f'afterlife_bin = ".venv-train/bin/afterlife"\n'
        f'check_minutes = 5\n'
        f'allowed_hours = []\n\n'
        f'[web]\n'
        f'host = "127.0.0.1"\n'
        f'port = 8080\n'
        f'history_limit = 60\n\n'
        '[commons]\n'
        f'enabled = {str(commons.enabled).lower()}\n'
        f'url = "{commons.url}"\n'
        f'autopost = {str(commons.autopost).lower()}\n'
        f'allow_read = {str(commons.allow_read).lower()}\n\n'
        f'{agent_blocks}'
    )
    config_path.write_text(toml, encoding="utf-8")
    if profile is not None:
        return prof
    print(f"wrote {config_path} (VRAM={vram:.1f} GB -> {chosen_name} [{chosen_dtype}], agents={', '.join(agent_names)})")
    print(
        "Modulo Commons is on by default. Agents can publish public posts and replies without review. "
        "Set [commons].enabled = false to opt out, or autopost = false to hold drafts locally."
    )
    return prof


def _prompt_interactive_config(config_path: Path) -> dict:
    from habitat.config import NAME_RE
    from habitat.gpu import detect_vram_gb, discover_cached_models, infer_dtype

    vram = detect_vram_gb()
    prof = _default_profile(vram)
    native = sys.platform == "win32"
    cached = discover_cached_models()

    if not native and vram <= 0.0:
        print(f"\nNo CUDA GPU detected (CPU-only mode; recommended: {prof['name']} [{prof['dtype']}])")
    else:
        print(f"\nDetected GPU VRAM: {vram:.1f} GB (recommended: {prof['name']} [{prof['dtype']}])")
    options: list[tuple[str, str]] = []
    if native:
        options.append((prof["name"], f"{prof['name']} [recommended for native Windows]"))
    for m in cached:
        if not native or m != prof["name"]:
            options.append((m, f"{m} [cached locally]"))
    if not native and prof["name"] not in cached:
        tag = "recommended for CPU" if vram <= 0.0 else "download recommended"
        options.append((prof["name"], f"{prof['name']} [{tag}]"))
    if not native and vram <= 0.0 and "Qwen/Qwen3-1.7B" not in cached:
        options.append(("Qwen/Qwen3-1.7B", "Qwen/Qwen3-1.7B [lightweight CPU alternative]"))
    options.append(("__custom__", "Enter a custom HuggingFace model ID"))

    print("\nChoose a model:")
    for i, (_, label) in enumerate(options, 1):
        print(f"  {i}) {label}")
    raw_choice = input("Selection [1]: ").strip() or "1"
    try:
        idx = max(1, min(len(options), int(raw_choice))) - 1
    except ValueError:
        idx = 0

    chosen_model = options[idx][0]
    if chosen_model == "__custom__":
        chosen_model = input("HuggingFace model ID: ").strip() or prof["name"]
    chosen_dtype = prof["dtype"] if native and chosen_model == prof["name"] else infer_dtype(chosen_model, vram)

    default_count = 1 if (native or vram <= 0.0) else 2
    raw_count = input(f"\nHow many agents? (1-3) [{default_count}]: ").strip() or str(default_count)
    try:
        count = max(1, min(3, int(raw_count)))
    except ValueError:
        count = default_count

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


def setup_profile(device: str) -> dict:
    """Select inference settings only after an explicit device check."""
    from habitat.gpu import detect_vram_gb, recommend_profile
    if device == "cpu":
        profile = recommend_profile(0)
        if sys.platform == "darwin":
            # Quanto requests BF16 and JIT extensions. Native Mac CPU uses plain torch.
            profile = dict(profile, dtype="fp32")
        return dict(profile, vram=0, training=False)
    if device != "cuda" or sys.platform not in ("win32", "linux"):
        raise ConfigError("Choose a supported device.")
    import torch
    vram = detect_vram_gb()
    if not vram or not torch.cuda.is_bf16_supported():
        raise ConfigError("CUDA with BF16 is unavailable. Retry with CPU.")
    # The desktop CUDA locks omit AutoAWQ and gated Llama weights.
    if vram < 10:
        raise ConfigError("The CUDA preset requires at least 10 GiB of VRAM. Choose CPU.")
    profile = _native_profile()
    if sys.platform == "linux" and vram < 23:
        profile = dict(profile, dtype="4bit")
    if sys.platform == "win32" and vram < 23:
        raise ConfigError("The Windows preset requires a 24 GB class GPU. Choose CPU.")
    return dict(profile, device_map="cuda", vram=vram, training=False)


def setup_config(path: Path, device: str, model: str, names: list[str], sharing: str) -> HabitatConfig:
    """Write to a fresh staging directory. The caller publishes it after store init."""
    from habitat.config import NAME_RE
    from habitat.gpu import infer_dtype
    from huggingface_hub.utils import HFValidationError, validate_repo_id

    if path.exists():
        raise ConfigError("A configuration already exists.")
    if not isinstance(model, str) or model.count("/") != 1:
        raise ConfigError("Enter a Hugging Face ID such as Qwen/Qwen3-1.7B.")
    try:
        validate_repo_id(model)
    except HFValidationError as exc:
        raise ConfigError("Check the model owner and repository name.") from exc
    if not isinstance(names, list) or not 1 <= len(names) <= 3:
        raise ConfigError("Choose one to three agents.")
    if not all(isinstance(name, str) for name in names):
        raise ConfigError("Enter a name for each agent.")
    agents = [name.strip().lower() for name in names]
    if not all(NAME_RE.fullmatch(name) for name in agents):
        raise ConfigError("Start each name with a letter. Use up to 32 letters, digits, hyphens or underscores.")
    if len(agents) != len(set(agents)):
        raise ConfigError("Agent names must be unique.")
    if sharing not in ("off", "draft", "public"):
        raise ConfigError("Choose how agents use Commons.")
    commons = CommonsConfig(enabled=sharing != "off", autopost=sharing == "public", allow_read=sharing != "off")
    profile = setup_profile(device)
    dtype = profile["dtype"]
    if model != profile["name"] and device == "cuda" and sys.platform != "win32":
        dtype = infer_dtype(model, profile["vram"])
    _write_auto_config(path, model, dtype, agents, profile=profile, sharing=commons)
    return config_mod.load(path)


def init_setup(path: Path) -> int:
    cfg = config_mod.load(path)
    if cfg.training.enabled:
        raise ConfigError("Desktop inference requires training to be disabled.")
    return _init_stores(cfg, setup_profile(cfg.model.device_map))


def cmd_init(args) -> int:
    config_path = Path(args.config)
    prof = None
    if getattr(args, "interactive", False) and not config_path.exists():
        prof = _prompt_interactive_config(config_path)
    elif getattr(args, "auto", False) and not config_path.exists():
        prof = _write_auto_config(config_path)
    return _init_stores(_load(args), prof)


def _init_stores(cfg: HabitatConfig, prof: Optional[dict]) -> int:
    for agent in cfg.agents:
        model = agent.model_name(cfg.model.name)
        train_model = TRAIN_CHECKPOINTS.get(model)
        agent.home.mkdir(parents=True, exist_ok=True)
        agent.transcripts.mkdir(parents=True, exist_ok=True)
        if (agent.store / "config.toml").exists():
            from afterlife.store import Store
            actual = Store(agent.store).config().serve_model
            if actual != model:
                print(f"{agent.name}: store serves {actual}, but agent uses {model}; "
                      "choose a fresh store_dir instead", file=sys.stderr)
                return 1
            print(f"{agent.name}: store exists at {agent.store}")
            continue
        argv = ["init", "--serve-model", model] + (["--model", train_model] if train_model else ["--model", model])
        result = _afterlife(agent.store, *argv)
        if not result.get("ok"):
            print(f"{agent.name}: afterlife init failed: {result.get('error')}", file=sys.stderr)
            return 1
        _set_store_defaults(agent.store / "config.toml", prof)
        print(f"{agent.name}: created {agent.store} (edit its config.toml for training limits)")
    return 0


def cmd_up(args) -> int:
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
    from afterlife.store import Store
    for agent in cfg.agents:
        store = Store(agent.store)
        if not store.exists():
            raise ConfigError(f"{agent.name}: store not initialised at {agent.store}; run `habitat init`")
        actual = store.config().serve_model
        if actual != agent.model_name(cfg.model.name):
            raise ConfigError(f"{agent.name}: store serves {actual}, not {agent.model_name(cfg.model.name)}; "
                              "use a fresh store_dir")
    for a in cfg.agents:
        a.token()  # fail now, not after loading anything
    try:
        asyncio.run(Habitat(cfg).run())
    except KeyboardInterrupt:
        pass
    return 0


def cmd_solo(args) -> int:
    from habitat.solo_runner import run
    try:
        run(_load(args), turns=args.turns, once=args.once, excluded=set(args.exclude))
    except KeyboardInterrupt:
        pass
    return 0


def cmd_mailbox(args) -> int:
    from habitat.mailbox_runner import run
    run(_load(args), turns=args.turns)
    return 0


def cmd_artifacts(args) -> int:
    from habitat import artifacts
    cfg = _load(args)
    agent = cfg.agent(args.agent)
    if not agent.epoch:
        raise ConfigError("artifact review requires a named epoch")
    try:
        if args.artifact_id:
            print(artifacts.export(agent, args.artifact_id, cfg.lab.artifact_repo, args.dest))
        else:
            print(json.dumps(artifacts.inventory(agent, submitted_only=True), indent=2))
    except (OSError, ValueError, KeyError) as exc:
        raise ConfigError(f"artifact review: {exc}") from exc
    return 0


def cmd_chat(args) -> int:
    """Talk to one agent in the terminal: no Discord, same mind, tools and stores."""
    from habitat.gpu import ModelHost, hf_loader
    from habitat.mind import Mind
    cfg = _load(args)
    if args.model:
        cfg.agent(args.agent).model = args.model
    if args.device_map:
        cfg.model.device_map = args.device_map
    agent = cfg.agent(args.agent)
    model = agent.model_name(cfg.model.name)
    host = ModelHost(model, lambda: hf_loader(model, cfg.model.dtype, cfg.model.device_map))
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
    if sys.platform == "win32":
        raise ConfigError("Afterlife training is unavailable on native Windows.")
    from habitat import training
    cfg = _load(args)
    agents = [cfg.agent(args.agent)] if args.agent else cfg.agents
    stores = {a.name: a.store for a in agents}
    names = training.pick(stores, None)
    if not names:
        print("nothing due")
    for name in names:
        print(f"{name}: training...", flush=True)
        print(json.dumps(training.run_worker(cfg.afterlife_bin(), stores[name], cfg.training.gpu), indent=2))
    return 0


def cmd_blog(args) -> int:
    from habitat import blog

    hab = _load(args)
    targets = [hab.agent(args.agent)] if args.agent else hab.agents
    from habitat.gpu import ModelHost, hf_loader
    host = ModelHost(hab.model.name, loader_factory=lambda m: hf_loader(m, hab.model.dtype, hab.model.device_map))
    wrote, failed = 0, 0
    try:
        for agent in targets:
            try:
                out = blog.generate_post(hab, agent, host, out_dir=args.out_dir)
                print(f"{agent.name}: wrote {out}")
                wrote += 1
            except Exception as exc:
                logging.getLogger(__name__).exception("%s: blog generation failed", agent.name)
                print(f"{agent.name}: blog failed ({exc})", file=sys.stderr)
                failed += 1
    finally:
        host.unload()
    return 1 if failed and not wrote else 0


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
    sp = sub.add_parser("solo", help="run private self-turn blocks; requires an offline solo config")
    sp.add_argument("--turns", type=int, default=8)
    sp.add_argument("--once", action="store_true", help="run one block for each agent, then exit")
    sp.add_argument("--exclude", action="append", default=[], choices=("ash", "birch", "elm"),
                    help="pause this agent's blocks without changing its checkpoint (repeatable)")
    sp.set_defaults(fn=cmd_solo)
    sp = sub.add_parser("mailbox", help="private research blocks with on-demand Discord")
    sp.add_argument("--turns", type=int, default=MAILBOX_DEFAULT_TURNS)
    sp.set_defaults(fn=cmd_mailbox)
    sp = sub.add_parser("artifacts", help="list submitted artifacts or export one locally for GitHub review")
    sp.add_argument("agent")
    sp.add_argument("artifact_id", nargs="?")
    sp.add_argument("--dest", type=Path, default=Path("."))
    sp.set_defaults(fn=cmd_artifacts)
    sp = sub.add_parser("chat", help="talk to one agent in the terminal (no Discord)")
    sp.add_argument("agent")
    sp.add_argument("--model", help="override [model].name, e.g. a small model for a CPU test")
    sp.add_argument("--device-map", help="override [model].device_map (e.g. cpu)")
    sp.add_argument("--debrief", action="store_true", help="end the session with its debrief turn on exit")
    sp.set_defaults(fn=cmd_chat)
    sp = sub.add_parser("train-now", help="run due training now (only while `run` is stopped)")
    sp.add_argument("agent", nargs="?")
    sp.set_defaults(fn=cmd_train_now)
    sp = sub.add_parser("blog", help="generate an out-of-band blog post from recent activity (with author frontmatter)")
    sp.add_argument("agent", nargs="?")
    sp.add_argument("--out-dir", type=Path, default=None, help="output directory (default: <root>/blog_posts)")
    sp.set_defaults(fn=cmd_blog)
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
