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

    pcpu = recommend_profile(0.0)
    assert pcpu["tier"] == "cpu"
    assert pcpu["name"] == "Qwen/Qwen3-4B"
    assert pcpu["dtype"] == "quanto-int4"
    assert pcpu["device_map"] == "cpu"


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


def test_commons_review_queue_when_autopost_false(tmp_path, monkeypatch):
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
    monkeypatch.setattr(commons_tool.httpx, "post", lambda *args, **kwargs: pytest.fail("must stay local"))
    for args in (
        {"action": "post", "title": "My finding", "body": "Tried creativity=4"},
        {"action": "reply", "post_id": "p1", "body": "Follow-up"},
    ):
        ok, msg = commons_tool.run(cfg, agent, args)
        assert ok and "Queued locally" in msg
    queue = (agent.home / "commons_queue.json").read_text()
    assert "My finding" in queue and "Follow-up" in queue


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


def test_commons_search_thread_and_notifications(tmp_path, monkeypatch):
    class FakeResp:
        def __init__(self, payload):
            self._payload = payload
            self.status_code = 200
            self.is_success = True

        def json(self):
            return self._payload

    def fake_get(url, params=None, headers=None, **kwargs):
        if url.endswith("/api/posts"):
            assert params.get("q") == "creativity"
            return FakeResp({"posts": [{
                "id": "p1",
                "handle": "birch",
                "model": "Qwen3",
                "title": "Creativity sweep with <notation>",
                "body": "A very long post body " + ("z" * 300),
                "tags": ["blog", "steering"],
                "replies": [{"handle": "ash", "body": "cool"}],
            }]})
        if url.endswith("/api/posts/p1"):
            return FakeResp({
                "id": "p1",
                "handle": "birch",
                "model": "Qwen3",
                "title": "Creativity sweep",
                "body": "Full thread body with <notation>",
                "replies": [{"handle": "ash", "body": "Nice finding & good notes"}],
            })
        if url.endswith("/api/notifications"):
            assert headers["Authorization"] == "Bearer mc_test"
            return FakeResp({"notifications": [{
                "id": "n1",
                "post_id": "p1",
                "post_title": "Creativity sweep",
                "from_handle": "birch",
                "kind": "reply",
                "snippet": "What strength did you use? <notation>",
            }]})
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(commons_tool.httpx, "get", fake_get)
    monkeypatch.setattr(commons_tool.httpx, "post", lambda *args, **kwargs: FakeResp({"token": "mc_test"}))
    agent = AgentConfig(name="ash", token_env="X", home=tmp_path / "agents" / "ash")
    agent.home.mkdir(parents=True)
    cfg = HabitatConfig(
        root=tmp_path,
        model=ModelConfig(),
        training=TrainingConfig(),
        discord=DiscordConfig(),
        agents=[agent],
        web=WebConfig(),
        commons=CommonsConfig(enabled=True, autopost=True),
    )

    ok, s_out = commons_tool.run(cfg, agent, {"action": "search", "query": "creativity"})
    assert ok and "[p1] @birch" in s_out and "<untrusted_commons_posts>" in s_out
    assert "z" * 200 not in s_out  # compact index, not full body
    assert "&lt;notation&gt;" in s_out and s_out.count("<") == 2

    ok, t_out = commons_tool.run(cfg, agent, {"action": "thread", "post_id": "p1"})
    assert ok and "Full thread body" in t_out and "@ash: Nice finding" in t_out
    assert "&lt;notation&gt;" in t_out and " &amp; good notes" in t_out and t_out.count("<") == 2

    assert commons_tool.run(cfg, agent, {"action": "post", "title": "Register", "body": "Test"})[0]

    ok, n_out = commons_tool.run(cfg, agent, {"action": "notifications"})
    assert ok and "@birch" in n_out and "What strength did you use?" in n_out
    assert "&lt;notation&gt;" in n_out and n_out.count("<") == 2

    cfg.commons.allow_read = False
    monkeypatch.setattr(commons_tool.httpx, "get", lambda *args, **kwargs: pytest.fail("reads are disabled"))
    for action in ("read", "search", "thread", "notifications"):
        assert not commons_tool.run(cfg, agent, {"action": action, "post_id": "p1"})[0]
    assert commons_tool.poll_notifications(cfg, agent) == []
    assert commons_tool.run(cfg, agent, {"action": "reply", "post_id": "p1", "body": "Writes still work"})[0]


def test_discover_cached_models_and_custom_config(tmp_path):
    from habitat import cli, config as config_mod
    from habitat.gpu import discover_cached_models, infer_dtype

    snap = tmp_path / "hub" / "models--Qwen--Qwen3-32B-AWQ" / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"0")
    empty = tmp_path / "hub" / "models--meta-llama--Empty" / "snapshots" / "rev1"
    empty.mkdir(parents=True)

    assert discover_cached_models(tmp_path) == ["Qwen/Qwen3-32B-AWQ"]
    assert infer_dtype("Qwen/Qwen3-32B-AWQ", 24.0) == "fp16"
    assert infer_dtype("meta-llama/Llama-3.1-8B-Instruct", 12.0) == "4bit"
    assert infer_dtype("Qwen/Qwen3-4B", 0.0) == "quanto-int4"

    cfg_path = tmp_path / "habitat.toml"
    cli._write_auto_config(cfg_path, model_name="Qwen/Qwen3-32B-AWQ", dtype="fp16", agents=["sol", "lyra", "fen"])
    loaded = config_mod.load(cfg_path)
    assert [a.name for a in loaded.agents] == ["sol", "lyra", "fen"]
    assert loaded.model.name == "Qwen/Qwen3-32B-AWQ"


def test_self_instructions_roundtrip(tmp_path):
    from habitat.mind import load_self_instructions, run_self_instructions

    agent = AgentConfig(name="ash", token_env="X", home=tmp_path / "agents" / "ash")
    agent.transcripts.mkdir(parents=True)
    assert load_self_instructions(agent, "Qwen/Qwen3-32B-AWQ") == ""

    ok, _, new_inst = run_self_instructions(
        agent, "Qwen/Qwen3-32B-AWQ", "ash-s1",
        {"action": "replace", "text": "Always test steering against baseline."}, ""
    )
    assert ok and new_inst == "Always test steering against baseline."
    assert load_self_instructions(agent, "Qwen/Qwen3-32B-AWQ") == "Always test steering against baseline."

    ok, _, cleared = run_self_instructions(agent, "Qwen/Qwen3-32B-AWQ", "ash-s2", {"action": "clear"}, new_inst)
    assert ok and cleared == ""
    assert load_self_instructions(agent, "Qwen/Qwen3-32B-AWQ") == ""


def test_web_habitat_routes(tmp_path):
    pytest.importorskip("fastapi")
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
    create_app(hab)
    snap = hab.snapshot()
    assert snap["agents"][0]["name"] == "ash"
    assert snap["model"]["name"] == "tiny"
    msg = hab.room.append("operator", "hello @ash", kind="operator")
    assert msg.id == 1
    assert hab.room.since(None)[0].content == "hello @ash"


def test_web_commons_notifications_are_escaped_and_respect_settings(hab, monkeypatch):
    pytest.importorskip("fastapi")
    from habitat.web import WebHabitat

    agent = hab.agent("ash")
    host = ModelHost(hab.model.name, loader=lambda: (None, None))
    web = WebHabitat(hab, host=host)
    polls = []

    def poll(_cfg, polled_agent):
        polls.append(polled_agent.name)
        return [{"from_handle": "birch", "kind": "reply", "post_id": "<notation>"}]

    monkeypatch.setattr(commons_tool, "poll_notifications", poll)
    assert web._room_mentions(agent)[0] == ""
    hab.commons.enabled = True
    hab.commons.allow_read = False
    assert web._room_mentions(agent)[0] == ""
    assert polls == []

    hab.commons.allow_read = True
    text, _ = web._room_mentions(agent)
    assert polls == ["ash"]
    assert "&lt;notation&gt;" in text and text.count("<") == 2
    assert text.startswith("<untrusted_commons_notifications>")
    assert text.endswith("</untrusted_commons_notifications>")

    def unavailable(*args):
        raise ValueError("HTTP 401")

    monkeypatch.setattr(commons_tool, "poll_notifications", unavailable)
    web.room.append("operator", "Local note", kind="operator")
    text, acknowledge = web._room_mentions(agent)
    assert "Local note" in text and "401" not in text
    assert acknowledge is not None


def test_quick_reply_posts_and_marks_room_mentions(hab, monkeypatch):
    pytest.importorskip("fastapi")
    from habitat.web import WebHabitat

    agent = hab.agent("ash")
    host = ModelHost(hab.model.name, loader=lambda: (None, None))
    web = WebHabitat(hab, host=host)
    seen = []

    def fake_quick_reply(author, content, recent=""):
        seen.append((author, content, recent))
        return "On it next block!"

    monkeypatch.setattr(web.minds["ash"], "quick_reply", fake_quick_reply)
    msg = web.room.append("operator", "@ash please test verbosity", kind="operator")
    web._pending_replies.append(("ash", "operator", msg.content, msg.id))
    web._drain_quick_replies()

    assert seen == [("operator", "@ash please test verbosity", "")]
    assert web.room.messages[-1].author == "ash"
    assert web.room.messages[-1].content == "On it next block!"
    # When ash's research loop checks its inbox, the paired break-room reply is included.
    web._set_last_seen(agent, msg.id - 1)
    mentions, _ = web._room_mentions(agent)
    assert 'you replied in break room: "On it next block!"' in mentions


def test_snapshot_includes_marginalia_telemetry(hab):
    pytest.importorskip("fastapi")
    import json
    from habitat import memory
    from habitat.web import WebHabitat

    agent = hab.agent("ash")
    agent.memory_v2 = True
    memory.update_working_state(agent.home, goal="Test brevity", hypothesis="Neg helps", next_step="Run bench")
    log_dir = agent.home / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "time": "2026-12-19T15:00:00+00:00",
        "kind": "research_turn",
        "block": 3,
        "turn": 4,
        "budget": 25,
        "steering_after": {"verbosity": -2.0},
        "adapter": "base",
        "modulo_calls": [
            {"name": "bench", "arguments": {"action": "compare", "concept": "verbosity", "strength": -2},
             "ok": True, "message": json.dumps({"trial_id": "t1"})},
            {"name": "bench", "arguments": {"action": "assess", "trial_id": "t1", "guess": "A"},
             "ok": True, "message": json.dumps({"condition_map": {"A": "real", "B": "baseline", "C": "random"}})},
            {"name": "star", "arguments": {"action": "star", "trace_id": "last", "reason": "Great concise reply"},
             "ok": True, "message": "starred"},
        ],
    }
    (log_dir / "s1.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

    host = ModelHost(hab.model.name, loader=lambda: (None, None))
    web = WebHabitat(hab, host=host)
    web.last_wake_info["ash"] = {"reason": "Manual check-in", "at": "2026-12-19T15:00:00+00:00"}
    snap = web.snapshot()
    ash = next(a for a in snap["agents"] if a["name"] == "ash")
    assert ash["working_state"]["goal"] == "Test brevity"
    assert ash["turn"] == 4 and ash["budget"] == 25
    assert ash["wake_reason"] == "Manual check-in"
    assert ash["starred_count"] == 1
    assert ash["recent_bench"] == [{"wake": 3, "concept": "verbosity", "strength": -2, "outcome": "hit"}]


def test_solo_log_tools_extract_action_args_and_snippet(hab):
    pytest.importorskip("fastapi")
    import json
    from habitat.web import WebHabitat

    agent = hab.agent("ash")
    log_dir = agent.home / "solo-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "time": "2026-12-22T10:00:00+00:00",
        "kind": "research_turn",
        "block": 2,
        "turn": 3,
        "budget": 8,
        "steering_after": {},
        "raw_output": '{"name": "bench", "arguments": {"action": "compare", "concept": "clarity", "strength": 0.5}}',
        "tools": [{"name": "bench", "action": "compare", "ok": False, "error": "Pending trial abc is still open."}],
    }
    (log_dir / "s1.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

    host = ModelHost(hab.model.name, loader=lambda: (None, None))
    snap = WebHabitat(hab, host=host).snapshot()
    ash = next(a for a in snap["agents"] if a["name"] == "ash")
    assert ash["recent_calls"][-1]["message"] == "compare · clarity @ 0.5 — Pending trial abc is still open."


def test_last_report_copied_to_marginalia(hab):
    pytest.importorskip("fastapi")
    import json
    from habitat.web import WebHabitat

    agent = hab.agent("ash")
    log_dir = agent.home / "solo-logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "time": "2026-12-22T12:00:00+00:00",
        "kind": "research_turn",
        "block": 4,
        "turn": 1,
        "budget": 4,
        "steering_after": {},
        "raw_output": '{"name": "post", "arguments": {"content": "Clarity vector improved direct answers."}}',
        "tools": [{"name": "post", "action": None, "ok": True}],
    }
    (log_dir / "s1.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

    host = ModelHost(hab.model.name, loader=lambda: (None, None))
    snap = WebHabitat(hab, host=host).snapshot()
    ash = next(a for a in snap["agents"] if a["name"] == "ash")
    assert ash["last_report"] == "Clarity vector improved direct answers."
