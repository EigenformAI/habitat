"""Private, line-delimited control pipe between the desktop host and Habitat."""
import contextlib
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from habitat import cli, config, gpu
from habitat.config import ConfigError

DATA = Path.cwd()
ROOM = DATA / "room"
CONFIG = "habitat.toml"
wire = sys.stdout


def send(**message):
    print(json.dumps(message), file=wire, flush=True)


def check_runtime(device):
    import torch
    import transformers
    import peft
    import modulo.agent
    import afterlife.store
    import habitat.web

    if device == "cpu" and sys.platform != "darwin":
        import optimum.quanto
    profile = cli.setup_profile(device)
    if device == "cuda" and sys.platform == "linux":
        import bitsandbytes
    probe = torch.ones((2, 2), device=device)
    if (probe @ probe).sum().item() != 8:
        raise config.ConfigError("The tensor check failed. Repair the runtime.")
    if sys.platform == "darwin":
        profile["mps_detected"] = torch.backends.mps.is_available()
    return profile


def check_stores(cfg):
    from afterlife.store import Store
    if not cfg.agents or cfg.training.enabled:
        raise config.ConfigError("Check the existing agents and disable training before retrying.")
    for agent in cfg.agents:
        if not agent.store.resolve().is_relative_to(cfg.root):
            raise config.ConfigError("The agent store is outside this room.")
        store = Store(agent.store)
        if not store.exists():
            raise config.ConfigError(f"{agent.name} has an incomplete store. Restore its backup and retry.")
        saved = store.config()
        if saved.serve_model != agent.model_name(cfg.model.name):
            raise config.ConfigError(f"The model for {agent.name} differs from its store. Restore the matching configuration.")
        if saved.operator.training_enabled:
            raise config.ConfigError(f"Disable training in the store for {agent.name} before launch.")


def describe(cfg):
    return dict(model=cfg.model.name, names=[a.name for a in cfg.agents],
                device=cfg.model.device_map, dtype=cfg.model.dtype, context=cfg.model.context_tokens,
                sharing="off" if not cfg.commons.enabled else "public" if cfg.commons.autopost else "draft")


def config_id(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inspect(device):
    if ROOM.exists():
        cfg = config.load(ROOM / CONFIG)
        check_stores(cfg)
        if cfg.model.device_map not in ("cpu", "cuda"):
            raise config.ConfigError("The saved device is outside this runtime. Restore a compatible profile.")
        if cfg.model.device_map == device:
            check_runtime(device)
        saved = ROOM / ".reviewed"
        current = config_id(ROOM / CONFIG)
        changed = not saved.is_file() or saved.read_text(encoding="ascii") != current
        return {"existing": describe(cfg), "confirm": changed, "device": cfg.model.device_map}
    profile = check_runtime(device)
    return dict(profile=profile, cached=gpu.discover_cached_models(),
                light="Qwen/Qwen3-1.7B" if device == "cpu" else None)


def prepare_model(model):
    from huggingface_hub import HfApi, snapshot_download, try_to_load_from_cache
    from tqdm.auto import tqdm

    class Progress(tqdm):
        def update(self, n=1):
            super().update(n)
            if self.total:
                send(stage="weights", done=self.n, total=self.total)

    send(stage="weights")
    try:
        info = HfApi().model_info(model, token=False, files_metadata=True, timeout=20)
        weights = [f for f in info.siblings if f.rfilename.endswith(".safetensors")]
        if not weights:
            raise config.ConfigError("Choose a model with Safetensors weights.")
        missing = sum(file.size or 0 for file in weights
                      if not isinstance(try_to_load_from_cache(model, file.rfilename, revision=info.sha), str))
        if missing > shutil.disk_usage(DATA).free:
            raise config.ConfigError(f"Free space for {missing / 2**30:.1f} GiB of missing weights, then retry.")
        # The offline loader resolves the default branch via the Hub's cached main ref.
        snapshot = snapshot_download(model, revision="main", token=False, tqdm_class=Progress, max_workers=2,
                                     allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken"])
        if Path(snapshot).name != info.sha:
            raise config.ConfigError("The model changed during download. Retry to check the new weights.")
    except config.ConfigError:
        raise
    except Exception as exc:
        raise config.ConfigError("Check the model ID, public access, disk space and connection. Retry to reuse cached files.") from exc


def setup(action, device, settings):
    if action == "inspect":
        return inspect(device)
    if action == "serve":
        cfg = config.load(ROOM / CONFIG)
        check_stores(cfg)
        if cfg.model.device_map != device or settings != describe(cfg):
            raise config.ConfigError("The configuration changed. Review it before opening the room.")
        check_runtime(device)
        # Persist review only after the exact settings shown to the user match.
        marker = ROOM / ".reviewed"
        key = config_id(ROOM / CONFIG)
        if not marker.is_file() or marker.read_text(encoding="ascii") != key:
            (ROOM / ".confirming").write_text(key, encoding="ascii")
            (ROOM / ".confirming").replace(marker)
        from server import serve
        return serve(cfg, send)
    if action not in ("review", "create") or ROOM.exists():
        raise config.ConfigError("Check the existing room before continuing.")
    with tempfile.TemporaryDirectory(prefix="setup-", dir=DATA) as temp:
        stage = Path(temp)
        path = stage / CONFIG
        cfg = cli.setup_config(path, device, settings["model"], settings["names"], settings["sharing"])
        if "awq" in cfg.model.name.lower():
            raise ConfigError("This runtime omits AutoAWQ. Choose a compatible Safetensors model.")
        summary = describe(cfg)
        if action == "review":
            return summary
        if settings != summary:
            raise config.ConfigError("Review the current model and sharing settings first.")
        prepare_model(cfg.model.name)
        send(stage="stores")
        if cli.init_setup(path):
            raise config.ConfigError("Agent store initialization failed. Check free space and retry.")
        check_stores(config.load(path))
        if ROOM.exists():
            raise config.ConfigError("A room already exists. Restart Habitat to review it.")
        (stage / ".reviewed").write_text(config_id(path), encoding="ascii")
        stage.rename(ROOM)
        return summary


if __name__ == "__main__":
    with contextlib.redirect_stdout(sys.stderr):
        try:
            request = json.loads(sys.stdin.readline())
            result = setup(sys.argv[1], sys.argv[2], request)
            send(result=result)
        except (config.ConfigError, KeyError, TypeError, ValueError) as error:
            if not isinstance(error, config.ConfigError):
                error = config.ConfigError("Check the values and configuration, then retry.")
            send(error=str(error))
            sys.exit(1)
        except Exception as error:
            send(error=f"{type(error).__name__}. Check the runtime and configuration, then retry.")
            sys.exit(1)
