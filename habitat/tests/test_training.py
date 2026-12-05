import json
import os
from datetime import datetime, timedelta, timezone

from conftest import EXPERIENCE, afterlife
from habitat import training


def queue_request(store, tmp_path):
    f = tmp_path / "exp.json"
    f.write_text(json.dumps(EXPERIENCE))
    assert afterlife(store, "nominate", "--file", str(f))["ok"]
    assert afterlife(store, "train", "--request", "--method", "sft")["ok"]


def fake_run(store, minutes_ago, status="ready", run_id="r1"):
    run = store / "runs" / run_id
    (run / "adapter").mkdir(parents=True)
    created = (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).strftime("%Y-%m-%dT%H:%M:%SZ")
    (run / "manifest.json").write_text(json.dumps({"run_id": run_id, "status": status, "created_at": created}))
    return run


def test_due_needs_a_pending_request(hab, tmp_path):
    ash = hab.agent("ash").store
    assert not training.due(ash)
    queue_request(ash, tmp_path)
    assert training.due(ash)


def test_cooldown_and_disabled(hab, tmp_path):
    ash = hab.agent("ash").store
    queue_request(ash, tmp_path)
    cfg = ash / "config.toml"
    cfg.write_text(cfg.read_text().replace("min_minutes_between_runs = 0", "min_minutes_between_runs = 60"))
    fake_run(ash, minutes_ago=10)
    assert not training.due(ash)
    fake_run(ash, minutes_ago=10, status="failed", run_id="r0")  # failed runs don't start a cooldown
    assert not training.due(ash)
    assert training.due(ash, now=datetime.now(timezone.utc) + timedelta(minutes=55))
    cfg.write_text(cfg.read_text().replace("training_enabled = true", "training_enabled = false"))
    assert not training.due(ash, now=datetime.now(timezone.utc) + timedelta(minutes=55))


def test_pick_is_round_robin(hab, tmp_path):
    stores = {a.name: a.store for a in hab.agents}
    for a in hab.agents:
        queue_request(a.store, tmp_path)
    assert training.pick(stores, None) == ["ash", "birch"]
    assert training.pick(stores, "ash") == ["birch", "ash"]


def test_run_worker_parses_json(tmp_path):
    script = tmp_path / "afterlife"
    script.write_text('#!/bin/sh\necho "training noise"\necho \'{"ok": true, "processed": []}\'\n')
    script.chmod(0o755)
    assert training.run_worker(script, tmp_path)["ok"] is True
    script.write_text('#!/bin/sh\necho boom >&2\nexit 3\n')
    r = training.run_worker(script, tmp_path)
    assert r["ok"] is False and "boom" in r["error"] and r["returncode"] == 3


def test_run_worker_selects_training_gpu(tmp_path, monkeypatch):
    script = tmp_path / "afterlife"
    script.write_text('#!/bin/sh\nprintf \'{"ok": true, "gpu": "%s", "home": "%s", "order": "%s"}\\n\' "$CUDA_VISIBLE_DEVICES" "$AFTERLIFE_HOME" "$CUDA_DEVICE_ORDER"\n')
    script.chmod(0o755)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    result = training.run_worker(script, tmp_path, gpu=1)
    assert result["gpu"] == "1"
    assert result["order"] == "PCI_BUS_ID"
    assert result["home"] == str(tmp_path)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    assert training.run_worker(script, tmp_path)["gpu"] == "0"


def test_active_adapter(hab):
    ash = hab.agent("ash").store
    assert training.active_adapter(ash) == (None, None)
    run = fake_run(ash, 5)
    (run / "adapter" / "adapter_config.json").write_text("{}")
    (ash / "active.json").write_text(json.dumps({"run_id": "r1", "history": []}))
    assert training.active_adapter(ash) == ("r1", run / "adapter")
