import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from habitat.bot import Seen, chunks, format_notice, format_observation
from habitat.config import ConfigError, load


def test_format_observation():
    now = datetime(2026, 11, 7, 12, 0, tzinfo=timezone.utc)
    assert "No new messages" in format_observation("Scheduled check-in", [], now, False)
    text = format_observation("jen @mentioned you", [Seen(now, "jen", "hi"), Seen(now, "ash", "yo", True)], now, True)
    assert "Recent messages" in text and "[12:00] jen: hi" in text and "[12:00] you: yo" in text


def test_notice_reports_new_messages_without_their_text():
    now = datetime(2026, 11, 7, 12, 0, tzinfo=timezone.utc)
    text = format_notice("Scheduled check-in", [Seen(now, "jen", "private words")], now)
    assert "1 new channel message" in text and "private words" not in text
    assert "discord tool" in text


def test_discord_scratchpad_search_reads_only_requested_channel(hab):
    from habitat.bot import Habitat

    h = Habitat(hab)
    now = datetime.now(timezone.utc)
    messages = [
        SimpleNamespace(id=3, author=SimpleNamespace(id=2, display_name="birch"),
                        clean_content="test the control", attachments=[], created_at=now),
        SimpleNamespace(id=2, author=SimpleNamespace(id=4, display_name="human"),
                        clean_content="a different note", attachments=[], created_at=now),
        SimpleNamespace(id=1, author=SimpleNamespace(id=1, display_name="ash"),
                        clean_content="which control?", attachments=[], created_at=now),
    ]

    class Channel:
        async def history(self, *, limit, before=None):
            for message in messages[:limit]:
                if before is None or message.id < before.id:
                    yield message

    async def get_channel(_agent):
        return Channel()

    h._channel = get_channel
    h.clients["ash"] = SimpleNamespace(user=SimpleNamespace(id=1))
    h.clients["birch"] = SimpleNamespace(user=SimpleNamespace(id=2))

    async def query():
        h.loop = asyncio.get_running_loop()
        return await asyncio.to_thread(h._query_discord, hab.agent("ash"),
                                       {"action": "search", "query": "control", "limit": 1})

    ok, text = asyncio.run(query())
    data = json.loads(text)
    assert ok and [m["id"] for m in data["discord_scratchpad"]] == ["3"]
    assert data["next_before_id"] == "3"  # no matches are skipped when paging
    h.broker.shutdown()


def test_discord_public_boundary_excludes_old_messages(hab):
    from habitat.bot import Habitat

    hab.discord.public_since_id = 3
    h = Habitat(hab)
    now = datetime.now(timezone.utc)
    current = SimpleNamespace(id=3, author=SimpleNamespace(id=1, display_name="ash"),
                              clean_content="public topic", attachments=[], created_at=now)
    old = SimpleNamespace(id=2, author=SimpleNamespace(id=1, display_name="ash"),
                          clean_content="private prior chat", attachments=[], created_at=now)

    class Channel:
        async def history(self, *, limit, before=None, oldest_first=False, after=None):
            for m in (current, old):
                yield m

    async def get_channel(_agent):
        return Channel()

    h._channel = get_channel
    h.clients["ash"] = SimpleNamespace(user=SimpleNamespace(id=1))

    async def query():
        h.loop = asyncio.get_running_loop()
        return await asyncio.to_thread(h._query_discord, hab.agent("ash"), {"action": "recent"})

    ok, result = asyncio.run(query())
    assert ok and "public topic" in result and "private prior chat" not in result
    assert json.loads(result)["next_before_id"] is None
    h.broker.shutdown()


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
    p.write_text('[lab]\nallow_public_publish = true\nrepo = "/private/checkout"\n'
                 'remote = "git@github.com:EigenformAI/habitat-lab.git"\n')
    with pytest.raises(ConfigError, match="public_since_id"):
        load(p)


def test_example_config_loads():
    from pathlib import Path
    cfg = load(Path(__file__).parent.parent / "habitat.example.toml")
    assert [a.name for a in cfg.agents] == ["ash", "birch", "cedar"]


def test_training_gpu_config(tmp_path):
    p = tmp_path / "habitat.toml"
    p.write_text("[training]\ngpu = 1\n")
    assert load(p).training.gpu == 1
    p.write_text("[training]\ngpu = -1\n")
    with pytest.raises(ConfigError, match="gpu"):
        load(p)


def test_agent_model_and_store_directory_config(tmp_path):
    config = tmp_path / "habitat.toml"
    config.write_text('[model]\nname = "Qwen/Qwen3-8B"\n'
                      '[[agents]]\nname = "ash"\n'
                      '[[agents]]\nname = "birch"\nmodel = "meta-llama/Llama-3.1-8B-Instruct"\n'
                      'store_dir = ".afterlife-llama"\n')
    cfg = load(config)
    assert cfg.agent("ash").model_name(cfg.model.name) == "Qwen/Qwen3-8B"
    assert cfg.agent("birch").model_name(cfg.model.name) == "meta-llama/Llama-3.1-8B-Instruct"
    assert cfg.agent("birch").store == cfg.root / "agents/birch/.afterlife-llama"
    config.write_text(config.read_text().replace(".afterlife-llama", "../ash/.afterlife"))
    with pytest.raises(ConfigError, match="store_dir"):
        load(config)


def test_epoch_validation(tmp_path):
    p = tmp_path / "habitat.toml"
    p.write_text('[[agents]]\nname = "ash"\nepoch = "research-two"\n')
    assert load(p).agent("ash").epoch == "research-two"
    p.write_text('[[agents]]\nname = "ash"\nepoch = "../old"\n')
    with pytest.raises(ConfigError, match="epoch"):
        load(p)
    p.write_text('[[agents]]\nname = "ash"\nepoch = "public-lab"\n'
                 'seed_steering_from_epoch = "public-lab"\n')
    with pytest.raises(ConfigError, match="seed_steering_from_epoch"):
        load(p)


def test_new_epoch_cursor_starts_at_service_start_and_is_respected(hab):
    from habitat.bot import Habitat

    agent = hab.agent("ash")
    agent.epoch = "new-research"
    (agent.home / "state.json").write_text(json.dumps({"last_seen": 123}))
    h = Habitat(hab)
    h._anchor_new_epochs()
    anchor = h._last_seen(agent)
    assert anchor > 123
    h._anchor_new_epochs()
    assert h._last_seen(agent) == anchor
    assert json.loads((agent.home / "state.json").read_text())["last_seen"] == 123

    now = datetime.now(timezone.utc)
    own = SimpleNamespace(id=anchor + 1, author=SimpleNamespace(id=1, display_name="ash"),
                          clean_content="old offer to help", attachments=[], created_at=now)
    peer = SimpleNamespace(id=anchor + 2, author=SimpleNamespace(id=2, display_name="birch"),
                           clean_content="new question", attachments=[], created_at=now)
    class Channel:
        def __init__(self):
            self.after = None

        async def history(self, *, limit, after=None, oldest_first=False):
            self.after = after
            for message in (own, peer):
                yield message

    channel = Channel()
    async def get_channel(_agent):
        return channel
    h._channel = get_channel
    h.clients["ash"] = SimpleNamespace(user=SimpleNamespace(id=1))
    h.clients["birch"] = SimpleNamespace(user=SimpleNamespace(id=2))
    seen, newest = asyncio.run(h._fetch(agent, fresh=True))
    assert channel.after.id == anchor
    assert [m.content for m in seen] == ["new question"] and newest == peer.id
    h.broker.shutdown()


def test_init_creates_model_specific_store_without_changing_old_one(hab, monkeypatch):
    from argparse import Namespace
    from afterlife.store import Store
    from habitat.cli import cmd_init, cmd_run

    birch = hab.agent("birch")
    old = birch.store
    birch.model = "other/model"
    monkeypatch.setattr("habitat.cli._load", lambda args: hab)
    with pytest.raises(ConfigError, match="store serves"):
        cmd_run(Namespace(config="unused"))
    birch.store_dir = ".afterlife-other"
    with pytest.raises(ConfigError, match="not initialised"):
        cmd_run(Namespace(config="unused"))
    assert cmd_init(Namespace(config="unused")) == 0
    assert Store(old).config().serve_model == hab.model.name
    assert Store(birch.store).config().base_model == birch.model
    assert Store(birch.store).config().serve_model == birch.model
    monkeypatch.setenv("HABITAT_TOKEN_ASH", "fake")
    monkeypatch.setenv("HABITAT_TOKEN_BIRCH", "fake")
    async def stop_before_connect(_self):
        return None
    monkeypatch.setattr("habitat.bot.Habitat.run", stop_before_connect)
    assert cmd_run(Namespace(config="unused")) == 0


def test_habitat_constructs_without_connecting(hab):
    from habitat.bot import Habitat
    h = Habitat(hab)
    assert set(h.clients) == {"ash", "birch"} and set(h.minds) == {"ash", "birch"}
    h.broker.shutdown()


def test_training_uses_configured_gpu(hab, monkeypatch):
    from habitat import training
    from habitat.bot import Habitat
    from habitat.cli import cmd_train_now
    from argparse import Namespace

    hab.training.gpu = 1
    monkeypatch.setattr(training, "pick", lambda stores, after: ["ash"])
    calls = []
    monkeypatch.setattr(training, "run_worker", lambda bin_, store, gpu=None: calls.append(gpu) or {"ok": True})
    h = Habitat(hab)
    assert h._train_due() == [("ash", {"ok": True})]
    h.broker.shutdown()
    monkeypatch.setattr("habitat.cli._load", lambda args: hab)
    assert cmd_train_now(Namespace(config="unused", agent="ash")) == 0
    assert calls == [1, 1]
