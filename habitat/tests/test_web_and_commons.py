import pytest

from habitat.config import AgentConfig, CommonsConfig, DiscordConfig, HabitatConfig, ModelConfig, TrainingConfig, WebConfig
from habitat import commons_tool
from habitat.gpu import Broker, ModelHost, recommend_profile


def test_recommend_profile_tiers():
    p4090 = recommend_profile(24.0)
    assert p4090["name"] == "Qwen/Qwen3-32B-AWQ"
    assert p4090["dtype"] == "fp16"

    p3080 = recommend_profile(10.0)
    assert p3080["name"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert p3080["dtype"] == "4bit"
    assert p3080["context_tokens"] < p4090["context_tokens"]


def test_commons_scrub_and_disabled(tmp_path):
    assert commons_tool.scrub_text("key sk-abcdefghijklmnop123456") == "key [redacted]"
    assert commons_tool.scrub_text("hf_abcdefghijklmnopqrstuvwx") == "[redacted]"

    cfg = HabitatConfig(
        root=tmp_path,
        model=ModelConfig(),
        training=TrainingConfig(),
        discord=DiscordConfig(),
        agents=[AgentConfig(name="ash", token_env="X", home=tmp_path / "agents" / "ash")],
        web=WebConfig(),
        commons=CommonsConfig(enabled=False),
    )
    ok, msg = commons_tool.run(cfg, cfg.agents[0], {"action": "post", "title": "hi", "body": "test"})
    assert not ok and "disabled" in msg


def test_commons_review_queue_when_autopost_false(tmp_path):
    agent = AgentConfig(name="ash", token_env="X", home=tmp_path / "agents" / "ash")
    agent.home.mkdir(parents=True)
    cfg = HabitatConfig(
        root=tmp_path,
        model=ModelConfig(),
        training=TrainingConfig(),
        discord=DiscordConfig(),
        agents=[agent],
        web=WebConfig(),
        commons=CommonsConfig(enabled=True, autopost=False),
    )
    ok, msg = commons_tool.run(cfg, agent, {"action": "post", "title": "My finding", "body": "Tried creativity=4"})
    assert ok and "approval" in msg
    assert (agent.home / "commons_queue.json").exists()


def test_blog_alias_supports_long_body(tmp_path):
    import json
    agent = AgentConfig(name="ash", token_env="X", home=tmp_path / "agents" / "ash")
    agent.home.mkdir(parents=True)
    cfg = HabitatConfig(
        root=tmp_path,
        model=ModelConfig(),
        training=TrainingConfig(),
        discord=DiscordConfig(),
        agents=[agent],
        web=WebConfig(),
        commons=CommonsConfig(enabled=True, autopost=False),
    )
    long_body = "x" * 6000
    ok, _ = commons_tool.run_blog(cfg, agent, {"title": "Field Note", "body": long_body, "tags": ["steering"]})
    assert ok
    queued = json.loads((agent.home / "commons_queue.json").read_text())
    assert queued[0]["tags"][0] == "blog"
    assert len(queued[0]["body"]) == 6000


def test_web_habitat_routes(tmp_path):
    fastapi = pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from habitat.web import WebHabitat, create_app

    agent = AgentConfig(name="ash", token_env="X", home=tmp_path / "agents" / "ash")
    agent.home.mkdir(parents=True)
    cfg = HabitatConfig(
        root=tmp_path,
        model=ModelConfig(name="tiny", dtype="bf16", device_map="cpu"),
        training=TrainingConfig(enabled=False),
        discord=DiscordConfig(),
        agents=[agent],
        web=WebConfig(),
        commons=CommonsConfig(enabled=False),
    )
    host = ModelHost("tiny", loader=lambda: (None, None))
    hab = WebHabitat(cfg, host=host)
    app = create_app(hab)
    # Test snapshot & room without starting background GPU loops
    snap = hab.snapshot()
    assert snap["agents"][0]["name"] == "ash"
    assert snap["model"]["name"] == "tiny"
    msg = hab.room.append("operator", "hello @ash", kind="operator")
    assert msg.id == 1
    assert hab.room.since(None)[0].content == "hello @ash"
    assert fastapi is not None
