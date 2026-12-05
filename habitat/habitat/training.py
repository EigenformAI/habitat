"""Deciding when an agent's Afterlife requests can train, and running the worker for them.

Each agent has its own Afterlife store. Afterlife's own worker lock is per
store, so this module (driven by the Broker, one job at a time) is what stops
two agents' runs, or a run and inference, from sharing the GPU.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from afterlife.store import Store
from afterlife.worker import _last_run_at  # same cooldown rule the worker applies

log = logging.getLogger(__name__)


def due(store_root: Path, now: Optional[datetime] = None) -> bool:
    """Whether the store has a pending request the worker would start now.

    Checked before unloading the model, so a request waiting out the
    operator's min_minutes_between_runs doesn't cost a reload every check.
    """
    now = now or datetime.now(timezone.utc)
    store = Store(store_root)
    if not store.exists():
        return False
    config = store.config()
    if not config.operator.training_enabled:
        return False
    pending = [r for r in store.requests() if r.get("status") == "pending"]
    if not pending:
        return False
    gap = config.operator.min_minutes_between_runs
    last = _last_run_at(store)
    return not (gap and last is not None and (now - last).total_seconds() < gap * 60)


def pick(stores: dict[str, Path], after: Optional[str], now: Optional[datetime] = None) -> list[str]:
    """Agents with due requests, round-robin starting after the last one trained."""
    names = list(stores)
    if after in names:
        i = names.index(after) + 1
        names = names[i:] + names[:i]
    return [n for n in names if due(stores[n], now)]


def run_worker(afterlife_bin: Path, store_root: Path, gpu: Optional[int] = None) -> dict[str, Any]:
    """Run `afterlife worker` once on one store (blocking). Afterlife's own max_run_minutes is the watchdog."""
    cmd = [str(afterlife_bin), "--json", "--home", str(store_root), "worker"]
    log.info("training: %s", " ".join(cmd))
    env = {**os.environ, "AFTERLIFE_HOME": str(store_root)}
    if gpu is not None:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    try:
        result = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        result = {"ok": False, "error": (proc.stderr or proc.stdout).strip()[-2000:] or f"exit {proc.returncode}"}
    result["returncode"] = proc.returncode
    return result


def active_adapter(store_root: Path) -> tuple[Optional[str], Optional[Path]]:
    """(run_id, adapter dir) of the store's active adapter, or (None, None) for the base model."""
    store = Store(store_root)
    if not store.exists():
        return None, None
    run_id = store.active().get("run_id")
    if not run_id:
        return None, None
    path = store.run_dir(run_id) / "adapter"
    if not (path / "adapter_config.json").exists():
        log.warning("%s: active run %s has no adapter at %s; using base", store_root, run_id, path)
        return None, None
    return run_id, path
