from datetime import datetime, timezone

import pytest

from habitat.bot import Seen, chunks, format_observation
from habitat.config import ConfigError, load


def test_format_observation():
    now = datetime(2026, 11, 7, 12, 0, tzinfo=timezone.utc)
    assert "No new messages" in format_observation("Scheduled check-in", [], now, False)
    text = format_observation("jen @mentioned you", [Seen(now, "jen", "hi"), Seen(now, "ash", "yo", True)], now, True)
    assert "Recent messages" in text and "[12:00] jen: hi" in text and "[12:00] you: yo" in text


def test_chunks():
    assert chunks("short") == ["short"]
    parts = chunks("line\n" * 1000)
    assert all(len(p) <= 2000 for p in parts) and "".join(parts).count("line") == 1000


def test_config_validation(tmp_path):
    p = tmp_path / "habitat.toml"
    p.write_text('[[agents]]\nname = "Ash"\n')
    with pytest.raises(ConfigError, match="lowercase"):
        load(p)
    p.write_text('[model]\nnmae = "x"\n')
    with pytest.raises(ConfigError, match="unknown setting"):
        load(p)
    p.write_text('[[agents]]\nname = "ash"\nwake_minutes = [10, 5]\n')
    with pytest.raises(ConfigError, match="wake_minutes"):
        load(p)
    p.write_text('[[agents]]\nname = "ash-2"\n')
    assert load(p).agents[0].token_env == "HABITAT_TOKEN_ASH_2"


def test_example_config_loads():
    from pathlib import Path
    cfg = load(Path(__file__).parent.parent / "habitat.example.toml")
    assert [a.name for a in cfg.agents] == ["ash", "birch", "cedar"]


def test_habitat_constructs_without_connecting(hab):
    from habitat.bot import Habitat
    h = Habitat(hab)
    assert set(h.clients) == {"ash", "birch"} and set(h.minds) == {"ash", "birch"}
    h.broker.shutdown()
