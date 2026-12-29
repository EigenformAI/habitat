import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from modulo.agent import SteeringAgent, ToolCall, ToolResult
from modulo.registry import VectorRegistry

from habitat import artifacts, solo_rest
from habitat.config import ConfigError
from habitat.gpu import ModelHost
from habitat.mailbox_runner import MailboxHabitat, validate
from habitat.research_block import FIVE_TURNS, FOUNDING_MESSAGE, SCHEMAS, ResearchMind, steering_prompt
from test_solo import FakeSoloSteer


def call(name, args):
    return ToolCall(name, args, json.dumps({"name": name, "arguments": args}))


def research_mind(hab, script, *, read=None, post=None):
    agent = hab.agent("ash")
    agent.epoch = "mailbox-test"
    host = ModelHost(agent.model_name(hab.model.name), loader=lambda: (object(), None))
    steer = FakeSoloSteer(script)
    return ResearchMind(
        hab, agent, host, steer_factory=lambda _: steer,
        discord_reader=read or (lambda _: pytest.fail("unexpected Discord read")),
        discord_poster=post or (lambda _: pytest.fail("unexpected Discord post")),
    ), steer


def test_one_budget_with_narrative_and_final_warning(hab):
    mind, steer = research_mind(hab, [])
    mind.block()
    assert len(steer.seen) == 50
    prompts = [messages[0]["content"] for messages, _ in steer.seen]
    assert prompts[0].startswith("You are ash, a resident researcher")
    assert "Peers: birch" in prompts[0]
    assert [i for i, prompt in enumerate(prompts) if FOUNDING_MESSAGE in prompt] == [0]
    assert [i for i, prompt in enumerate(prompts) if FIVE_TURNS in prompt] == [45]
    tools = {schema["function"]["name"] for schema in steer.seen[0][1]["tools"]}
    assert {"discord", "post", "research", "bench", "help", "recall"} <= tools
    assert "scratchpad" not in tools and "afterlife" not in tools
    assert len(mind.transcript_path.read_text()) > 0


def test_mention_arriving_mid_block_reaches_next_turn(hab):
    mind, steer = research_mind(hab, [])
    acknowledged = []
    updates = iter([("", None), ('{"discord_scratchpad":[{"text":"Alder, why?"}]}',
                                lambda: acknowledged.append(True))])
    mind.discord_mentions = lambda: next(updates)

    mind.block(2)

    assert "Alder, why?" not in str(steer.seen[0][0])
    assert "Alder, why?" in str(steer.seen[1][0])
    assert "You have no obligation to answer" in str(steer.seen[1][0])
    assert acknowledged == [True]


def test_mailbox_post_can_reply_to_a_specific_message(hab):
    sent = []
    mind, _ = research_mind(hab, [("", [call("post", {"content": "How did it compare?", "reply_to": "123"})])],
                            post=lambda content, target: (sent.append((content, target)) or True, "Sent."))
    mind.block(1)
    assert sent == [("How did it compare?", 123)]


def test_research_blog_keeps_adapter_and_steering_out_of_commons_draft(hab, monkeypatch):
    hab.commons.enabled = True
    hab.commons.autopost = False
    mind, steer = research_mind(hab, [
        ("", [call("blog", {"title": "Field note", "body": "Observations", "tags": ["trial"]})]),
    ])
    original_step = steer.step

    def step(*args, **kwargs):
        mind.session.run_id = "run-internal"
        result = original_step(*args, **kwargs)
        result.steering_before = {"private-vector": 1.0}
        return result

    monkeypatch.setattr(steer, "step", step)
    mind.block(1)

    queued, = json.loads((mind.agent.home / "commons_queue.json").read_text())
    assert queued["metadata"] == {"model": hab.model.name}
    assert queued["body"] == "Observations"
    assert queued["tags"] == ["blog", "trial"]


def test_mailbox_context_can_be_raised(hab):
    hab.model.mailbox_context_tokens = 8192
    mind, steer = research_mind(hab, [])
    mind.block(1)
    assert steer.seen[0][1]["prompt_budget"] == 8192 - hab.model.max_new_tokens


def test_persistent_instructions_are_revised_once_at_expired_restart(hab):
    from datetime import timedelta
    from habitat.mind import now_utc

    hab.commons.enabled = True
    hab.agent("ash").memory_v2 = True
    original, _ = research_mind(hab, [])
    original.block(1)
    old_path = original.transcript_path
    old = json.loads(old_path.read_text())
    old["started"] = (now_utc() - timedelta(hours=original.agent.session_hours + 1)).isoformat()
    old_path.write_text(json.dumps(old))

    resumed, steer = research_mind(hab, [
        ("", [call("self_instructions", {"action": "replace", "text": "Value direct observation."})]),
    ])
    resumed.block(1)
    assert "In light of what you’ve experienced" in steer.seen[0][0][-1]["content"]
    assert "Modulo Commons" not in steer.seen[0][0][0]["content"]
    assert "Modulo Commons" in steer.seen[1][0][0]["content"]
    assert "Value direct observation." in steer.seen[1][0][0]["content"]
    assert len(list(resumed.instruction_dir.glob("*.json"))) == 1
    assert not any("self_instructions" in m["content"] for m in resumed.session.messages)

    resumed.transcript_path.unlink()  # Simulate restart before the new transcript was saved.
    again, steer = research_mind(hab, [])
    again.block(1)
    assert len(steer.seen) == 1
    assert "Value direct observation." in steer.seen[0][0][0]["content"]


def test_instruction_claim_never_overwrites_an_existing_record(hab):
    mind, _ = research_mind(hab, [])
    path = mind.instruction_dir / "session.json"
    mind._write_instruction_record(path, {"instructions": "first"}, claim=True)
    with pytest.raises(FileExistsError):
        mind._write_instruction_record(path, {"instructions": "second"}, claim=True)
    assert json.loads(path.read_bytes()) == {"instructions": "first"}
    mind._write_instruction_record(path, {"instructions": "updated"})
    assert json.loads(path.read_bytes()) == {"instructions": "updated"}
    assert list(mind.instruction_dir.iterdir()) == [path]


def test_only_explicit_sharing_and_on_demand_reads(hab, monkeypatch):
    posts, reads, pins = [], [], []
    script = [
        ("private finding", []),
        ("", [call("bench", {"action": "assess"})]),
        ("", [call("discord", {"action": "recent"})]),
        ("", [call("post", {"content": "Want to test this together?"})]),
        ("", [call("research", {"action": "propose", "title": "Trial", "question": "Why?",
                                "observation": "A weak effect", "limitations": "One trial",
                                "next_test": "Change the question"})]),
        ("", [call("research", {"action": "pin", "entry_id": "example"})]),
    ]
    mind, steer = research_mind(
        hab, script, read=lambda args: (reads.append(args) or True, "peer observation"),
        post=lambda content: (posts.append(content) or True, "posted"),
    )

    original = steer.step

    def step(*args, **kwargs):
        result = original(*args, **kwargs)
        if len(steer.seen) == 1:
            result.tool_results.append(ToolResult("report", {"concept": "humor"}, True, "private report"))
        return result

    steer.step = step
    monkeypatch.setattr("habitat.solo_bench.run", lambda *_: (True, "private bench assessment"))
    monkeypatch.setattr("habitat.lab.publish", lambda *args, **kwargs: (pins.append(args) or True, "published"))
    mind.block(6)
    assert reads == [{"action": "recent"}]
    assert posts == ["Want to test this together?"]
    assert pins[0][2]["action"] == "pin" and len(pins) == 1
    assert "peer observation" in str(steer.seen[3][0])
    assert "private bench assessment" in mind.transcript_path.read_text()
    assert "private report" in mind.transcript_path.read_text()


def test_mailbox_saves_private_workspace_artifact(hab):
    script = [
        ("", [call("workspace", {"action": "write", "workspace": "study",
                                 "file": "probe.py", "text": "print(5)\n"})]),
        ("", [call("artifact", {"action": "save", "workspace": "study", "files": ["probe.py"],
                                "title": "Sum probe", "summary": "A reusable baseline",
                                "reproduce": "python files/probe.py", "results": "Prints 5",
                                "limitations": "Only one trial"})]),
    ]
    mind, steer = research_mind(hab, script)

    mind.block(2)

    tools = {schema["function"]["name"] for schema in steer.seen[0][1]["tools"]}
    assert {"workspace", "artifact"} <= tools
    [snapshot] = artifacts.inventory(mind.agent)
    assert snapshot["submitted"] is False
    assert artifacts.run(mind.agent, mind.session, hab, {
        "action": "read", "artifact_id": snapshot["artifact_id"], "file": "probe.py",
    }) == (True, "print(5)\n")


def test_long_result_is_retrievable_and_private(hab):
    mind, steer = research_mind(hab, [("", [call("discord", {"action": "recent"})])],
                                read=lambda _: (True, "private long text " * 200))
    mind.block(2)
    saved = list(mind.result_dir.glob("*.txt"))
    assert len(saved) == 1
    assert saved[0].stat().st_mode & 0o777 == 0o600
    assert "Full result: recall" in str(steer.seen[1][0])
    ok, page = mind._recall({"id": saved[0].stem, "offset": 900})
    assert ok and "private long text" in page and "Next page:" in page


def test_stop_and_resume_keep_state_without_old_scratchpad(hab):
    mind, steer = research_mind(hab, [("my open question", [])])
    mind.block(50, stopping=lambda: len(steer.seen) == 1)
    assert len(steer.seen) == 1
    steer.active["humor"] = 4
    mind._save_transcript()
    (mind.agent.home / "scratchpad-mailbox-test.md").write_text("legacy private note")

    resumed, new_steer = research_mind(hab, [])
    resumed.block(2)
    assert resumed.session.id == mind.session.id
    assert new_steer.active == {"humor": 4}
    assert "my open question" in str(new_steer.seen[0][0])
    assert "legacy private note" not in str(new_steer.seen[0][0])
    assert "The habitat restarted" in new_steer.seen[0][0][0]["content"]
    assert "The habitat restarted" not in str(new_steer.seen[1][0])


def test_rest_ends_block_early(hab):
    mind, steer = research_mind(hab, [("", [call("rest", {"minutes": 15})])])
    mind.block()
    assert len(steer.seen) == 1
    assert solo_rest.seconds_remaining(mind.agent) > 0
    assert mind.transcript_path.is_file()


def test_mailbox_validation(hab, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    with pytest.raises(ConfigError, match="training"):
        validate(hab)
    hab.training.enabled = False
    with pytest.raises(ConfigError, match="named epoch"):
        validate(hab)
    for agent in hab.agents:
        agent.epoch = "mailbox-test"
    validate(hab)
    hab.lab.allow_public_publish = True
    with pytest.raises(ConfigError, match="history boundary"):
        validate(hab)
    hab.lab.repo, hab.lab.remote, hab.discord.public_since_id = "lab", "origin", 1
    validate(hab)
    hab.discord.channel_id = 0
    with pytest.raises(ConfigError, match="channel_id"):
        validate(hab)


def test_runner_sends_an_explicit_post_immediately(hab):
    for agent in hab.agents:
        agent.epoch = "mailbox-test"
    runner = MailboxHabitat(hab)
    sent = []

    async def send(agent, content):
        sent.append((agent.name, content))

    runner._send = send
    mind, steer = research_mind(hab, [("", [call("post", {"content": "Hi Birch"})]), ("private", [])],
                                post=lambda text: runner._post(hab.agent("ash"), text))
    runner.minds["ash"] = mind
    runner.turns = 2

    async def main():
        runner.loop = asyncio.get_running_loop()
        await asyncio.wait_for(runner.block(hab.agent("ash")), 3)

    try:
        asyncio.run(main())
        assert sent == [("ash", "Hi Birch")]
        assert "Posted to the shared Discord scratchpad" in str(steer.seen[1][0])
    finally:
        runner.broker.shutdown()


def test_stop_during_discord_startup_ends_the_run(hab, monkeypatch):
    for agent in hab.agents:
        agent.epoch = "mailbox-test"
        monkeypatch.setenv(agent.token_env, "token")
    runner = MailboxHabitat(hab)
    closed = []

    class Stalled:
        async def start(self, _token):
            await asyncio.Event().wait()

        async def wait_until_ready(self):
            await asyncio.Event().wait()

        async def close(self):
            closed.append(True)

    runner.clients = {a.name: Stalled() for a in hab.agents}

    async def main():
        asyncio.get_running_loop().call_soon(runner.request_stop)
        await asyncio.wait_for(runner.run(), 2)

    asyncio.run(main())
    assert len(closed) == len(hab.agents)


@pytest.mark.parametrize("model", ["Qwen--Qwen3-8B", "meta-llama--Llama-3.1-8B-Instruct",
                                  "mistralai--Mistral-7B-Instruct-v0.3"])
def test_compact_prompt_with_real_tokenizer(hab, tmp_path, model, monkeypatch):
    tokenizer_dir = os.getenv("HABITAT_TOKENIZER_DIR")
    if not tokenizer_dir:
        pytest.skip("Point HABITAT_TOKENIZER_DIR at local model tokenizer directories.")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(Path(tokenizer_dir) / model, local_files_only=True)
    mind, _ = research_mind(hab, [])
    registry = VectorRegistry(tmp_path / "vectors")
    steer = SteeringAgent(SimpleNamespace(device="cpu"), tokenizer, registry=registry,
                          model_name=model, auto_extract=False)
    steer._prompt_budget = 3796
    steer._steering_prompt = steering_prompt
    for notice in (FOUNDING_MESSAGE, "", FIVE_TURNS):
        prompt = mind._prompt(notice)
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": "Begin."}]
        for i in range(30):
            messages += [{"role": "assistant", "content": "older reasoning " * 200},
                         {"role": "tool", "content": f"result {i}"}]
        inputs = steer._encode(messages)
        decoded = tokenizer.decode(inputs.input_ids[0])
        assert inputs.input_ids.shape[1] <= 3796
        assert "resident researcher" in decoded and "result 29" in decoded
        assert "result 0" not in decoded
        assert 'research(action="list")' in decoded
        if notice:
            assert notice in decoded

    monkeypatch.setattr(steer, "_generate_ids", lambda *args: None)
    monkeypatch.setattr(steer, "_decode", lambda *args: '{"name":"help","arguments":{"tool":"bench"}}')
    result = steer.step(messages, tools=SCHEMAS, prompt_budget=3796,
                        steering_prompt=steering_prompt, render_tool_schemas=False)
    assert [item.name for item in result.other_tool_calls] == ["help"]
    mind.session = SimpleNamespace(steer=steer)
    ok, detail = mind._help(result.other_tool_calls[0].arguments)
    assert ok and '"compare"' in detail and '"strength"' in detail


def test_repeated_validation_failures_pause_tool_for_one_turn(hab, monkeypatch):
    script = [
        ("", [call("literature", {"query": "activation steering", "extra": n})])
        for n in range(4)
    ]
    script.append(("", [call("literature", {"action": "search", "query": "activation steering"})]))
    mind, steer = research_mind(hab, script)
    original = mind._tool
    executed = []

    def run_tool(name, args, *rest):
        executed.append((name, args))
        if args.get("action") == "search":
            return True, "one paper"
        return original(name, args, *rest)

    monkeypatch.setattr(mind, "_tool", run_tool)
    mind.block(5)
    correction = steer.seen[1][0][-1]["content"]
    assert {"name": "literature", "arguments": {"action": "search", "query": "activation steering"}} == (
        json.loads(json.loads(correction)["message"].split("Example call: ", 1)[1].split(". Use", 1)[0])
    )
    prompts = [messages[0]["content"] for messages, _ in steer.seen]
    assert [i for i, p in enumerate(prompts) if "Private recovery turn" in p] == [3]
    assert 'literature(action="search", query)' not in prompts[3]
    assert 'literature(action="search", query)' in prompts[4]
    assert len(executed) == 4 and executed[-1][1]["action"] == "search"


def test_repeated_successful_tool_call_triggers_recovery_pause(hab):
    hab.agent("ash").memory_v2 = True
    script = [
        ("", [call("note", {"action": "search", "query": "workspace tool status"})])
        for _ in range(5)
    ]
    mind, steer = research_mind(hab, script)
    mind.block(5)
    prompts = [messages[0]["content"] for messages, _ in steer.seen]
    assert [i for i, p in enumerate(prompts) if "Private recovery turn" in p] == [3, 4]
    assert "Temporarily unavailable: note." in prompts[3]
    assert "Temporarily unavailable: note." in prompts[4]


def test_alternating_loop_triggers_sticky_pause_and_mode_prompt_excludes_unavailable_tools(hab):
    hab.agent("ash").memory_v2 = True
    script = []
    for _ in range(4):
        script.append(("", [call("workspace", {"action": "list", "workspace": "study"})]))
        script.append(("", [call("note", {"action": "search", "query": "workspace tool status"})]))
    mind, steer = research_mind(hab, script)
    mind.block(8)
    prompts = [messages[0]["content"] for messages, _ in steer.seen]
    assert "Tools from other modes (`workspace`" in prompts[0]
    assert "write and run Python scripts" not in prompts[0]
    # Both workspace (3rd identical call at turn 4) and note (3rd identical call at turn 5) are sticky-paused by turn 6.
    assert "Temporarily unavailable: note, workspace." in prompts[6]


def test_rest_next_mode_switch_sets_skip_cooldown(hab):
    hab.agent("ash").memory_v2 = True
    mind, _ = research_mind(hab, [("", [call("rest", {"minutes": 15, "next_mode": "build"})])])
    mind.block(5)
    assert mind._next_mode == "build"
    assert mind._skip_cooldown is True


def test_lite_mode_uses_flat_toolset_and_prompt(hab):
    hab.model.lite = True
    hab.agent("ash").memory_v2 = True
    mind, steer = research_mind(hab, [("", [call("rest", {"minutes": 15})])])
    mind.block(8)
    prompt = steer.seen[0][0][0]["content"]
    assert "Tools in this experiment block:" in prompt
    assert "workspace(" not in prompt
    assert "literature(" not in prompt
    assert "star(" not in prompt
    # Next block in lite mode switches to the dedicated reporting stage.
    mind2, steer2 = research_mind(hab, [("", [call("rest", {"minutes": 15})])])
    mind2._mode_history = list(mind._mode_history)
    mind2.block(8)
    report_prompt = steer2.seen[0][0][0]["content"]
    assert "Reporting stage:" in report_prompt
    assert "commons(" in report_prompt
    assert "post(" in report_prompt
    # Third block in lite mode is consolidate (star + self_instructions).
    mind3, steer3 = research_mind(hab, [("", [call("rest", {"minutes": 15})])])
    mind3._mode_history = list(mind2._mode_history)
    mind3.block(8)
    consolidate_prompt = steer3.seen[0][0][0]["content"]
    assert "Consolidate stage:" in consolidate_prompt
    assert "star(" in consolidate_prompt
    assert "self_instructions(" in consolidate_prompt


def test_quick_reply_applies_active_steering_context(hab):
    from contextlib import contextmanager
    import torch

    mind, steer = research_mind(hab, [])
    mind.start_session("private")
    entered = []

    @contextmanager
    def fake_ctx(prompt_len):
        entered.append(prompt_len)
        yield

    steer._build_steering_context = fake_ctx

    class FakeTok:
        eos_token_id = 0
        def apply_chat_template(self, msgs, **_kw):
            return "prompt"
        def __call__(self, _prompt, **_kw):
            return {"input_ids": torch.tensor([[1, 2, 3]])}
        def decode(self, ids, **_kw):
            return "steered reply"

    class FakeModel:
        def parameters(self):
            return iter([torch.zeros(1)])
        def generate(self, **_kw):
            return torch.tensor([[1, 2, 3, 4, 5]])

    mind.host.base = mind.host.model = FakeModel()
    mind.host.tokenizer = FakeTok()
    reply = mind.quick_reply("operator", "hey ash")
    assert reply == "steered reply"
    assert entered == [3]
    assert steer.model is None


def test_block_boundary_compaction_omits_prior_block_raw_turns(hab):
    hab.agent("ash").memory_v2 = True
    mind, steer = research_mind(hab, [
        ("", [call("note", {"action": "search", "query": "old noise"})]),
        ("", [call("rest", {"minutes": 15})]),
    ])
    mind.block(1)
    mind.block(1)
    # Second block's opening messages should contain the deterministic state header, not the old search call.
    block2_msgs = steer.seen[1][0]
    joined = "\n".join(m["content"] for m in block2_msgs)
    assert "Vectors on menu:" in joined
    assert "old noise" not in joined


def test_report_block_caps_room_posts_to_one(hab):
    hab.model.lite = True
    hab.agent("ash").memory_v2 = True
    posted = []
    mind, steer = research_mind(hab, [
        ("", [call("post", {"content": "First summary."})]),
        ("", [call("post", {"content": "Second summary."})]),
    ])
    mind._mode_history = ["experiment"]
    mind.post_discord = lambda content, _target=None: (posted.append(content) or True, "ok")
    mind.block(2)
    assert posted == ["First summary."]
    tool_reply = json.loads(mind.session.messages[-1]["content"])
    assert tool_reply["ok"] is False
    assert "Only one room post is allowed per block" in tool_reply["message"]


def test_commons_schema_is_wired_in_report_mode(hab, monkeypatch):
    from habitat import commons_tool

    hab.model.lite = True
    hab.commons.enabled = True
    hab.agent("ash").memory_v2 = True
    called = []
    monkeypatch.setattr(commons_tool, "run", lambda _h, _a, args: (called.append(args) or True, "posted"))

    mind, _ = research_mind(hab, [
        ("", [call("commons", {"action": "post", "title": "Note", "body": "Body", "tags": ["steering"]})]),
    ])
    mind._mode_history = ["experiment"]  # next mode is report
    mind.block(1)
    assert called == [{"action": "post", "title": "Note", "body": "Body", "tags": ["steering"]}]
    assert json.loads(mind.session.messages[-1]["content"])["ok"] is True


def test_pending_trial_inlines_blinded_samples_without_condition_map(hab):
    from habitat import solo_bench, state_view

    agent = hab.agent("ash")
    agent.epoch = "inline-bench"
    tid = "a" * 32
    path = solo_bench._root(agent) / f"{tid}.json"
    path.write_text(json.dumps({
        "trial_id": tid,
        "vector": "clarity",
        "strength": 0.4,
        "question": "Explain gravity.",
        "samples": {"A": "Plain.", "B": "Clear.", "C": "Random."},
        "condition_map": {"A": "baseline", "B": "real", "C": "random"},
        "assessment": None,
    }), encoding="utf-8")

    hdr = state_view.format_agent_state_header(state_view.project_agent_state(agent))
    assert "Sample A: Plain." in hdr
    assert "Sample B: Clear." in hdr
    assert "Sample C: Random." in hdr
    assert "condition_map" not in hdr
    assert "baseline" not in hdr
