"""Private, line-delimited control pipe between the desktop host and Habitat."""
import contextlib
import hashlib
import json
import re
import secrets
import os
import shutil
import sys
import tempfile
from pathlib import Path

from habitat import cli, config, gpu
import memory_budget as budget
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
    if device == "cpu":
        import psutil
        physical = psutil.cpu_count(logical=False)
        if physical:
            torch.set_num_threads(min(physical, torch.get_num_threads()))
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


def room_path(key):
    if key == "room":
        if ROOM.is_symlink():
            raise config.ConfigError("Select the original local folder for this room.")
        return ROOM
    if not isinstance(key, str) or not re.fullmatch(r"room-[0-9a-f]{16}", key):
        raise config.ConfigError("Choose a room from this computer.")
    result = DATA / key
    if result.is_symlink():
        raise config.ConfigError("Choose a room stored in the Habitat data folder.")
    return result


def saved_rooms():
    return [p.name for p in [ROOM, *sorted(DATA.glob("room-*"))]
            if (p == ROOM or re.fullmatch(r"room-[0-9a-f]{16}", p.name)) and (p / CONFIG).is_file()]


def inspect(device, settings=None):
    settings = settings or {}
    marker = DATA / ".active-room"
    current = marker.read_text(encoding="ascii") if marker.is_file() else "room"
    selected = settings.get("room") or current
    path = room_path(selected)
    if not settings.get("separate") and path.exists():
        cfg = config.load(path / CONFIG)
        check_stores(cfg)
        if cfg.model.device_map not in ("cpu", "cuda"):
            raise config.ConfigError("The saved device is outside this runtime. Restore a compatible profile.")
        if cfg.model.device_map == device:
            check_runtime(device)
        saved = path / ".reviewed"
        actual = config_id(path / CONFIG)
        changed = not saved.is_file() or saved.read_text(encoding="ascii") != actual
        existing = describe(cfg)
        existing["room"] = selected
        fit = budget.estimate(cfg.model.name, cfg.model.dtype, cfg.model.device_map,
                              cfg.model.context_tokens, len(cfg.agents), budget.hardware(device))
        return dict(existing=existing, confirm=changed or selected != current, device=cfg.model.device_map,
                    estimate=fit, rooms=saved_rooms())
    if (selected != current or current != "room") and not settings.get("separate"):
        raise config.ConfigError("That room is missing. Check its backup and try again.")
    profile = check_runtime(device)
    machine = budget.hardware(device)
    original = profile["name"]
    preferred = budget.recommendation(profile, machine)
    options = {}
    cached = gpu.discover_cached_models()
    light = budget.SMALL
    for model in {original, preferred, light, *cached} - {None}:
        options[model] = budget.estimate(model, profile["dtype"], device, profile["context_tokens"], 1, machine)
    return dict(profile=profile, cached=cached, light=light, recommended=preferred, estimates=options,
                hardware=machine, rooms=saved_rooms())


def complete_snapshot(model):
    path = budget.cached_snapshot(model)
    if not path:
        return False
    # A ref or a single shard can exist after an interrupted download.
    try:
        if not any((path / name).is_file() for name in ("tokenizer.json", "tokenizer.model")):
            return False
        index = path / "model.safetensors.index.json"
        if index.exists():
            manifest = json.loads(index.read_text(encoding="utf-8"))
            shards = {path / name for name in manifest["weight_map"].values()}
        else:
            shards = {path / "model.safetensors"}
        return bool(shards) and all(
            shard.parent == path and valid_shard(shard) for shard in shards
        )
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        return False


def valid_shard(shard):
    """Check the container length before reusing an already linked cache blob."""
    try:
        with shard.open("rb") as f:
            header = int.from_bytes(f.read(8), "little")
            if not 0 < header <= 100_000_000:
                return False
            tensors = json.loads(f.read(header))
            end = max(t["data_offsets"][1] for k, t in tensors.items() if k != "__metadata__")
            if 8 + header + end != shard.stat().st_size:
                return False
        return True
    except (OSError, KeyError, TypeError, ValueError, AttributeError, IndexError):
        return False


def prepare_model(model):
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download, try_to_load_from_cache
    from tqdm.auto import tqdm

    class Progress(tqdm):
        def update(self, n=1):
            super().update(n)
            if self.total:
                send(stage="weights", done=self.n, total=self.total)

    send(stage="weights")
    if complete_snapshot(model):
        send(stage="weights", done=1, total=1)
        return
    try:
        info = HfApi().model_info(model, token=False, files_metadata=True, timeout=20)
        weights = [f for f in info.siblings if f.rfilename.endswith(".safetensors")]
        if not weights:
            raise config.ConfigError("Choose a model with Safetensors weights.")
        missing = 0
        damaged = []
        for file in weights:
            cached = try_to_load_from_cache(model, file.rfilename, revision=info.sha)
            if isinstance(cached, str):
                shard = Path(cached)
                if valid_shard(shard) and (file.size is None or shard.stat().st_size == file.size):
                    continue
                damaged.append(file.rfilename)
            missing += file.size or 0
        if missing > shutil.disk_usage(DATA).free:
            raise config.ConfigError(f"Free space for {missing / 2**30:.1f} GiB of missing weights, then retry.")
        # Normal downloads reuse complete links, including truncated blobs.
        # Repair only the failed files and pin them to the checked revision.
        for filename in damaged:
            hf_hub_download(model, filename, revision=info.sha, token=False, force_download=True)
        # The offline loader resolves the default branch via the Hub's cached main ref.
        snapshot = snapshot_download(model, revision="main", token=False, tqdm_class=Progress, max_workers=2,
                                     allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken"])
        if Path(snapshot).name != info.sha:
            raise config.ConfigError("The model changed during download. Retry to check the new weights.")
        if not complete_snapshot(model):
            raise config.ConfigError("The checkpoint is incomplete. Check the tokenizer and Safetensors files, then retry.")
    except config.ConfigError:
        raise
    except Exception as exc:
        raise config.ConfigError("Check the model ID, public access, disk space and connection. Retry to reuse cached files.") from exc


def setup(action, device, settings):
    if action == "inspect":
        return inspect(device, settings)
    if action in ("serve", "restore"):
        settings = settings or {}
        selected = settings.get("room") or "room"
        root = room_path(selected)
        cfg = config.load(root / CONFIG)
        check_stores(cfg)
        if cfg.model.device_map != device or {k: v for k, v in settings.items() if k not in ("room", "estimate")} != describe(cfg):
            raise config.ConfigError("The configuration changed. Review it before opening the room.")
        check_runtime(device)
        if action == "restore":
            # Only fetch the exact model of the validated, selected store.
            prepare_model(cfg.model.name)
            return describe(cfg)
        # Persist review only after the exact settings shown to the user match.
        marker = root / ".reviewed"
        key = config_id(root / CONFIG)
        if not marker.is_file() or marker.read_text(encoding="ascii") != key:
            (root / ".confirming").write_text(key, encoding="ascii")
            (root / ".confirming").replace(marker)
        if selected != "room" or (DATA / ".active-room").exists():
            (DATA / ".choosing").write_text(selected, encoding="ascii")
            (DATA / ".choosing").replace(DATA / ".active-room")
        from server import serve
        return serve(cfg, send)
    separate = settings.get("separate") is True
    if action not in ("review", "create") or (ROOM.exists() and not separate):
        raise config.ConfigError("Check the existing room before continuing.")
    with tempfile.TemporaryDirectory(prefix="setup-", dir=DATA) as temp:
        stage = Path(temp)
        path = stage / CONFIG
        cfg = cli.setup_config(path, device, settings["model"], settings["names"], settings["sharing"])
        if "awq" in cfg.model.name.lower():
            raise config.ConfigError("This runtime omits AutoAWQ. Choose a compatible Safetensors model.")
        summary = describe(cfg)
        if separate:
            summary["separate"] = True
        if action == "review":
            estimate = budget.estimate(cfg.model.name, cfg.model.dtype, device, cfg.model.context_tokens,
                                       len(cfg.agents), budget.hardware(device))
            return dict(summary, estimate=estimate)
        if {k: v for k, v in settings.items() if k != "estimate"} != summary:
            raise config.ConfigError("Review the current model and sharing settings first.")
        prepare_model(cfg.model.name)
        send(stage="stores")
        if cli.init_setup(path):
            raise config.ConfigError("Agent store initialization failed. Check free space and retry.")
        check_stores(config.load(path))
        destination = room_path("room-" + secrets.token_hex(8)) if separate else ROOM
        if destination.exists():
            raise config.ConfigError("A room already exists. Restart Habitat to review it.")
        (stage / ".reviewed").write_text(config_id(path), encoding="ascii")
        stage.rename(destination)
        if separate:
            summary.pop("separate")
            summary["room"] = destination.name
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
