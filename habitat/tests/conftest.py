import json
import subprocess
import sys
from pathlib import Path

import pytest

from habitat.config import load


def afterlife(store: Path, *argv: str) -> dict:
    proc = subprocess.run([sys.executable, "-m", "afterlife.cli", "--json", "--home", str(store), *argv],
                          capture_output=True, text=True)
    return json.loads(proc.stdout)


@pytest.fixture
def hab(tmp_path):
    (tmp_path / "habitat.toml").write_text("""
[model]
name = "test/model"
[discord]
channel_id = 1
[commons]
enabled = false
[[agents]]
name = "ash"
wake_minutes = [1, 2]
session_hours = 1
max_steps_per_wake = 3
afterlife_skill = "brief"
[[agents]]
name = "birch"
""")
    cfg = load(tmp_path / "habitat.toml")
    for a in cfg.agents:
        a.home.mkdir(parents=True)
        assert afterlife(a.store, "init", "--serve-model", "test/model")["ok"]
    return cfg


EXPERIENCE = {"messages": [{"role": "user", "content": "What's the habitat?"},
                           {"role": "assistant", "content": "A Discord server I share with two others."}]}
