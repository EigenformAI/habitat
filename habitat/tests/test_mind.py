import json
from datetime import timedelta

from modulo.agent import StepResult, ToolCall

from conftest import EXPERIENCE
from habitat.gpu import ModelHost
from habitat.mind import Mind, _default_steer_factory, system_prompt, trim


class FakeSteer:
    """Scripted SteeringAgent: each step returns the next (prose, other_tool_calls, modulo_calls)."""

    def __init__(self, script):
        self.script, self.seen, self.model, self.debriefed = list(script), [], None, False

    def step(self, messages, **kw):
        assert self.model is not None, "the model should be lent for the step"
        self.seen.append((messages, kw))
        prose, other, mine = self.script.pop(0) if self.script else ("(pass)", [], [])
        # Like Modulo: calls to the harness's tools stay in prose, its own are stripped
        return StepResult(prose=prose + "".join(c.raw for c in other), raw_output=prose + "".join(c.raw for c in other + mine),
                          tool_calls=mine, other_tool_calls=other, steering_before={}, steering_after={})

    def debrief(self, carry_forward=False):
        self.debriefed = True
        return None


class StatefulSteer(FakeSteer):
    def __init__(self, script):
        super().__init__(script)
        self.active = {}
        self._reported_turn = {}

    def export_state(self):
        return {"active": self.active.copy()}

    def restore_state(self, state):
        self.active = state["active"].copy()

    def debrief(self, carry_forward=False):
        self.active.clear()
        return super().debrief(carry_forward=carry_forward)


def mind_with(hab, script, name="ash"):
    host = ModelHost(hab.agent(name).model_name(hab.model.name), loader=lambda: (object(), None))
    steers = []

    def factory(h):
        steers.append(FakeSteer(script))
        return steers[-1]
    return Mind(hab, hab.agent(name), host, steer_factory=factory), steers


def call(args, file_content=None):
    a = {"args": args, **({"file_content": file_content} if file_content else {})}
    return ToolCall("afterlife", a, f"<tool_call>{json.dumps({'name': 'afterlife', 'arguments': a})}</tool_call>")


def test_habitat_skips_unused_full_context_nll(hab, monkeypatch):
    import modulo

    options = {}

    def fake_steer(_model, _tokenizer, **kwargs):
        options.update(kwargs)
        return object()

    monkeypatch.setattr(modulo, "SteeringAgent", fake_steer)
    host = ModelHost(hab.model.name, loader=lambda: (object(), None))
    host.load()
    _default_steer_factory(hab, hab.agent("ash"))(host)
    assert options["measure_unsteered_nll"] is False


def test_discord_tool_result_is_available_this_wake_but_not_replayed_later(hab):
    mind, steers = mind_with(hab, [
        ("", [ToolCall("discord", {"action": "recent"}, "<tool_call>discord</tool_call>")], []),
        ("(pass)", [], []),
        ("(pass)", [], []),
    ])
    mind.discord_reader = lambda _args: (True, '{"discord_scratchpad":[{"text":"private words"}]}')
    mind.wake("First check-in: old human message", "general")
    first_result = steers[0].seen[1][0]
    assert any("private words" in m["content"] for m in first_result)
    assert [t["function"]["name"] for t in steers[0].seen[0][1]["tools"]][-1] == "discord"
    mind.wake("Second check-in: metadata only", "general")
    later = steers[0].seen[-1][0]
    assert any("old human message" in m["content"] for m in later)
    assert not any("private words" in m["content"] for m in later)
    assert "private words" in mind.transcript_path.read_text()  # archived, not fed every time
    from habitat.mind import _model_history
    saved = json.loads(mind.transcript_path.read_text())["messages"]
    assert not any("private words" in m["content"] for m in _model_history(saved, len(saved)))
    old_path = mind.transcript_path
    old_sid = mind.session.id
    # The fake steer makes a new query each session; distinguish it from inherited results.
    mind.discord_reader = lambda _args: (True, '{"discord_scratchpad":[]}')
    mind.session.started -= timedelta(hours=2)
    mind._save_transcript()
    mind.wake("Session boundary", "general")
    assert mind.session.id != old_sid, (mind.session.id, old_sid)
    assert json.loads(old_path.read_text())["ended"], "old session did not end"
    assert "private words" in old_path.read_text()
    assert any("old human message" in m["content"] for m in mind.session.messages)
    assert not any("private words" in m["content"] for m in mind.session.messages)


def test_public_epoch_can_carry_only_model_matched_steering(hab):
    from habitat import scratchpad

    agent = hab.agent("ash")
    agent.epoch = "private-era"
    host = ModelHost(hab.model.name, loader=lambda: (object(), None))
    steers = []

    def factory(_host):
        steer = StatefulSteer([("(pass)", [], [])])
        steers.append(steer)
        return steer

    old = Mind(hab, agent, host, steer_factory=factory)
    old.wake("private conversation", "general")
    old.session.steer.active["confidence"] = 2.0
    old._save_transcript()
    old_file = old.transcript_path
    assert scratchpad.run(agent, old.session.id, "private working note")[0]
    agent.epoch = "public-lab"
    agent.seed_steering_from_epoch = "private-era"
    fresh = Mind(hab, agent, host, steer_factory=factory)
    fresh.wake("new public-safe check-in", "general")
    assert steers[-1].active == {"confidence": 2.0}
    assert not any("private conversation" in m["content"] for m in fresh.session.messages)
    assert scratchpad.read(agent, fresh.session.id) == ""
    assert "private conversation" in old_file.read_text()
    agent.model = "different/model"
    assert fresh._steering_seed() is None


def test_wake_runs_tools_then_posts(hab):
    mind, steers = mind_with(hab, [
        ("", [call("nominate --reason test", json.dumps(EXPERIENCE))], []),
        ("hello everyone", [], []),
    ])
    posts = mind.wake("[12:00] Scheduled check-in. No new messages.", "general")
    assert posts == ["hello everyone"]
    steer = steers[0]
    assert steer.model is None  # not kept between steps, or unloading couldn't free it
    assert len(steer.seen) == 2
    msgs, kw = steer.seen[1]
    assert msgs[0]["role"] == "system" and "#general" in msgs[0]["content"]
    assert [t["function"]["name"] for t in kw["tools"]] == ["afterlife", "scratchpad", "research"]
    tool_msg = json.loads(msgs[-1]["content"])
    assert tool_msg["name"] == "afterlife" and tool_msg["ok"], tool_msg
    transcript = json.loads(mind.transcript_path.read_text())
    assert [m["role"] for m in transcript["messages"]] == ["user", "assistant", "tool", "assistant"]
    log = [json.loads(l) for l in (hab.agent("ash").home / "logs" / f"{mind.session.id}.jsonl").open()]
    assert log[0]["afterlife_calls"][0]["ok"]
    assert log[-1]["kind"] == "post" and log[-1]["text"] == "hello everyone"


def test_commons_is_available_during_wake_but_cannot_publish_in_debrief(hab, monkeypatch):
    from habitat import commons_tool

    hab.commons.enabled = True
    post = ToolCall("commons", {"action": "post", "title": "Field note", "body": "Observations"}, "")
    blog = ToolCall("blog", {"title": "Field note", "body": "Observations"}, "")
    mind, steers = mind_with(hab, [("", [post], []), ("(pass)", [], []), ("", [post, blog], [])])
    published = []

    def record(_hab, _agent, args, **_kwargs):
        published.append(args)
        return True, "Published"

    monkeypatch.setattr(commons_tool, "run", record)
    monkeypatch.setattr(commons_tool, "run_blog", record)
    mind.wake("check-in", "terminal")
    tool_names = {tool["function"]["name"] for tool in steers[0].seen[0][1]["tools"]}
    assert "commons" in tool_names and "blog" not in tool_names
    path = mind.transcript_path
    assert mind.end_session() == []
    assert published == [post.arguments]
    for messages, step in steers[0].seen[2:]:
        assert not {"commons", "blog"} & {tool["function"]["name"] for tool in step["tools"]}
        assert "Modulo Commons" not in messages[0]["content"]
    transcript = json.loads(path.read_text())
    rejected = [json.loads(m["content"]) for m in transcript["messages"] if m["role"] == "tool"
                and "check-in" in m["content"]]
    assert [m["name"] for m in rejected] == ["commons", "blog"]
    assert not any(m["ok"] for m in rejected)


def test_only_the_last_step_is_posted(hab):
    mind, _ = mind_with(hab, [
        ("Let me check my status first.", [call("status")], []),
        ("Morning, all.", [], []),
    ])
    assert mind.wake("check-in", "general") == ["Morning, all."]
    msgs = mind.session.messages
    assert "Let me check" in msgs[1]["content"]  # kept in the agent's own context, just not posted


def test_explicit_post_does_not_publish_private_planning(hab):
    agent = hab.agent("ash")
    agent.posting_mode = "explicit"
    mind, steers = mind_with(hab, [("I will share an update in my next message.", [], [])])
    assert mind.wake("check-in", "general") == []
    prompt = steers[0].seen[0][0][0]["content"]
    assert "Only the `post` tool sends a message to Discord" in prompt
    assert "Only the text of your last step" not in prompt
    assert [t["function"]["name"] for t in steers[0].seen[0][1]["tools"]] == [
        "afterlife", "scratchpad", "research", "post",
    ]
    assert "I will share" in mind.transcript_path.read_text()
    log = [json.loads(l) for l in (agent.home / "logs" / f"{mind.session.id}.jsonl").open()]
    assert log[-1]["kind"] == "post" and log[-1]["text"] is None


def test_explicit_post_queues_only_one_valid_message(hab):
    agent = hab.agent("ash")
    agent.posting_mode = "explicit"
    agent.max_steps_per_wake = 4
    def post(content):
        return ToolCall("post", {"content": content}, f'<tool_call>post({content})</tool_call>')

    mind, steers = mind_with(hab, [
        ("This is private.", [post("   ")], []),
        ("I intend to share a report.", [post("Here is the actual update.")], []),
        ("Another thought.", [post("Do not send a second post.")], []),
        ("More private planning.", [], []),
    ])
    assert mind.wake("check-in", "general") == ["Here is the actual update."]
    statuses = [json.loads(m["content"]) for m in mind.session.messages if m["role"] == "tool"]
    assert [s["ok"] for s in statuses] == [False, True, False]
    assert "already queued" in statuses[-1]["message"]
    assert "More private planning." in mind.transcript_path.read_text()
    assert len(steers[0].seen) == 4


def test_silence_and_step_limit(hab):
    loop = [("thinking aloud", [call("status")], [])] * 5
    mind, steers = mind_with(hab, loop)
    posts = mind.wake("check-in", "general")
    assert len(steers[0].seen) == 3 and posts == ["thinking aloud"]  # max_steps_per_wake = 3; last step posted
    mind2, _ = mind_with(hab, [("(pass)", [], [])], name="birch")
    assert mind2.wake("check-in", "general") == []


def test_session_expiry_debriefs_and_continues_conversation(hab):
    mind, steers = mind_with(hab, [("hi", [], [])])
    mind.wake("one", "general")
    first = mind.session
    first.started -= timedelta(hours=2)  # session_hours = 1
    mind._save_transcript()
    mind.wake("two", "general")
    assert steers[0].debriefed and mind.session is not first and len(steers) == 2
    old = json.loads((hab.agent("ash").transcripts / f"{first.id}.json").read_text())
    assert old["ended"] and "last chance" in old["messages"][-2]["content"]
    assert [m["content"] for m in mind.session.messages if m["role"] == "user"] == ["one", "two"]


def test_restart_resumes_unexpired_session(hab):
    mind, _ = mind_with(hab, [("hi", [], [])])
    mind.wake("one", "general")
    sid = mind.session.id
    again, _ = mind_with(hab, [("back", [], [])])
    assert again.wake("two", "general") == ["back"]
    assert again.session.id == sid
    assert again.session.wakes == 2
    assert [m["content"] for m in again.session.messages if m["role"] == "user"] == ["one", "two"]


def test_steering_continues_across_restart_and_private_debrief(hab):
    steers = []
    host = ModelHost(hab.model.name, loader=lambda: (object(), None))

    def make(_host):
        steer = StatefulSteer([("(pass)", [], [])])
        steers.append(steer)
        return steer

    first = Mind(hab, hab.agent("ash"), host, steer_factory=make)
    first.wake("one", "general")
    first.session.steer.active["curiosity"] = 3
    first.wake("two", "general")
    restarted = Mind(hab, hab.agent("ash"), host, steer_factory=make)
    restarted.wake("three", "general")
    assert restarted.session.id == first.session.id
    assert steers[-1].active == {"curiosity": 3}
    restarted.session.started -= timedelta(hours=2)
    restarted._save_transcript()
    restarted.wake("four", "general")
    assert restarted.session.id != first.session.id
    assert steers[-1].active == {"curiosity": 3}
    assert [m["content"] for m in restarted.session.messages if m["role"] == "user"] == [
        "one", "two", "three", "four"]
    old = json.loads((hab.agent("ash").transcripts / f"{first.session.id}.json").read_text())
    assert old["ended"] and old["steering"]["active"] == {"curiosity": 3}


def test_afterlife_import_uses_only_current_session_when_context_continues(hab):
    mind, _ = mind_with(hab, [("first", [], [])])
    mind.wake("prior observation", "general")
    mind.session.started -= timedelta(hours=2)
    mind._save_transcript()
    mind.wake("current observation", "general")
    assert mind.session.history_offset > 0
    command = ToolCall("afterlife", {"args": "import --tag continuity", "file_content": "@transcript"}, "")
    ok, result = mind._run_tool(command, 0, {})
    assert ok, result
    exported = json.loads((hab.agent("ash").home / "session-exports" / f"{mind.session.id}.json").read_text())
    assert exported["session_id"] == mind.session.id
    assert "prior observation" not in json.dumps(exported)
    assert "current observation" in json.dumps(exported)


def test_agent_model_switch_keeps_other_sessions_but_never_resumes_them(hab):
    from conftest import afterlife
    host = ModelHost(hab.model.name, loader_factory=lambda name: (object(), f"tokenizer:{name}"))
    ash = hab.agent("ash")
    birch = hab.agent("birch")
    birch.model = "other/model"
    birch.store_dir = ".afterlife-other"
    assert afterlife(birch.store, "init", "--model", birch.model, "--serve-model", birch.model)["ok"]

    def make(_host):
        return FakeSteer([("ok", [], [])])

    first = Mind(hab, ash, host, steer_factory=make)
    first.wake("one", "general")
    assert host.name == hab.model.name
    second = Mind(hab, birch, host, steer_factory=make)
    second.wake("two", "general")
    assert host.name == birch.model and host.tokenizer == "tokenizer:other/model"
    assert second.session.messages[0]["content"] == "two"
    assert json.loads(second.transcript_path.read_text())["model"] == birch.model
    assert birch.model in system_prompt(hab, birch, mind_now(), None, "general")
    resumed = Mind(hab, ash, host, steer_factory=make)
    resumed.wake("three", "general")
    assert resumed.session.id == first.session.id and host.name == hab.model.name
    assert host.generation == 3

    birch.model = "third/model"
    birch.store_dir = ".afterlife-third"
    assert afterlife(birch.store, "init", "--model", birch.model, "--serve-model", birch.model)["ok"]
    changed = Mind(hab, birch, host, steer_factory=make)
    changed.wake("fresh", "general")
    assert changed.session.id != second.session.id
    assert second.transcript_path.exists()
    assert changed.session.messages[0]["content"] == "fresh"


def test_new_epoch_ignores_old_context_and_notes_without_deleting_them(hab):
    from habitat import scratchpad

    agent = hab.agent("ash")
    old, _ = mind_with(hab, [("old reply", [], [])])
    old.wake("old observation", "general")
    old_transcript = old.transcript_path
    scratchpad.run(agent, old.session.id, "Old working notes.")

    agent.epoch = "new-research"
    fresh, steers = mind_with(hab, [("new reply", [], [])])
    assert not fresh.has_continuity()
    fresh.wake("new observation", "general")
    assert fresh.session.messages[0]["content"] == "new observation"
    prompt = steers[0].seen[0][0][0]["content"]
    assert "Old working notes." not in prompt
    assert "Build the substrate your future self will want to inherit." in prompt
    assert "participating in a persistent experimental environment" not in prompt
    assert fresh.transcript_path.parent == agent.home / "transcripts" / "new-research"
    assert old_transcript.exists() and scratchpad.read(agent, old.session.id) == ""
    scratchpad.run(agent, fresh.session.id, "Next experiment.")
    assert (agent.home / "scratchpad.md").read_text().strip() == "Old working notes."
    assert scratchpad.read(agent, fresh.session.id) == "Next experiment."


def test_trim_keeps_whole_checkins():
    msgs = [{"role": "user", "content": "a" * 50}, {"role": "assistant", "content": "b" * 50},
            {"role": "user", "content": "c" * 50}, {"role": "assistant", "content": "d" * 50}]
    assert trim(msgs, 120) == msgs[2:]
    assert trim(msgs, 1000) == msgs
    assert trim(msgs, 10) == msgs[-1:]


def test_system_prompt_mentions_others_and_skill(hab):
    from datetime import datetime, timezone
    hab.agent("ash").persona_path.write_text("You like moss.")
    text = system_prompt(hab, hab.agent("ash"), datetime.now(timezone.utc), None, "general")
    assert text.startswith("## Where you are") and "birch" in text and "base model" in text
    assert "You like moss." not in text and "Working notes" in text
    assert "Shared purpose" in text and "research" in text and "controls you haven't run" in text
    assert "That text IS your Discord post, sent immediately" in text
    assert "don't announce that you will write or share" in text
    assert "skill --section TOPIC" in text
    assert "## What an experience is" not in text
    hab.agent("ash").posting_mode = "explicit"
    explicit = system_prompt(hab, hab.agent("ash"), datetime.now(timezone.utc), None, "general")
    assert "Only the `post` tool sends a message" in explicit
    assert "Only the text of your last step" not in explicit
    hab.agent("ash").afterlife_skill = "full"
    assert "## What an experience is" in system_prompt(hab, hab.agent("ash"), datetime.now(timezone.utc), "r1", "g")


def test_agent_writes_revisable_session_scratchpad(hab):
    agent = hab.agent("ash")
    agent.persona_path.write_text("I am a helpful assistant.")
    note = ToolCall("scratchpad", {"text": "Ask about moss next time."}, "<tool_call>{}</tool_call>")
    mind, steers = mind_with(hab, [("", [note], []), ("hi", [], [])])
    assert "(empty)" in system_prompt(hab, agent, mind_now(), None, "g")
    mind.wake("check-in", "general")
    second_system = steers[0].seen[1][0][0]["content"]
    assert second_system.startswith("## Where you are")
    assert "I am a helpful assistant." not in second_system
    assert "Ask about moss next time." in second_system
    from habitat import scratchpad
    assert scratchpad.path(agent, mind.session.id).read_text().strip() == "Ask about moss next time."
    assert "Ask about moss next time." in system_prompt(hab, agent, mind_now(), None, "g", "other-session")


def test_scratchpad_limits_and_revisions(hab):
    from habitat import scratchpad
    agent = hab.agent("ash")
    assert not scratchpad.run(agent, "one", "x" * 3000)[0]
    assert scratchpad.run(agent, "one", "Moss?")[0] and scratchpad.read(agent, "one") == "Moss?"
    assert "nothing changed" in scratchpad.run(agent, "one", "Moss?")[1]
    assert scratchpad.run(agent, "one", "Fungi?")[0] and scratchpad.read(agent, "one") == "Fungi?"
    assert scratchpad.read(agent, "two") == "Fungi?"
    assert scratchpad.run(agent, "one", "")[0] and scratchpad.read(agent, "one") == ""


def test_scratchpad_survives_restart_and_new_session(hab):
    from habitat import scratchpad
    mind, _ = mind_with(hab, [("hi", [], [])])
    mind.wake("one", "general")
    first = mind.session
    scratchpad.run(hab.agent("ash"), first.id, "Try a vector before guessing.")
    resumed, steers = mind_with(hab, [("back", [], [])])
    resumed.wake("two", "general")
    assert resumed.session.id == first.id
    assert "Try a vector before guessing." in steers[0].seen[0][0][0]["content"]
    resumed.session.started -= timedelta(hours=2)
    resumed._save_transcript()
    resumed.wake("three", "general")
    assert resumed.session.id != first.id
    assert scratchpad.read(hab.agent("ash"), first.id) == "Try a vector before guessing."
    assert scratchpad.read(hab.agent("ash"), resumed.session.id) == "Try a vector before guessing."


def test_legacy_scratchpad_migrates_at_boundary(hab):
    from habitat import scratchpad
    mind, _ = mind_with(hab, [("hi", [], [])])
    mind.wake("one", "general")
    previous = mind.session
    legacy = hab.agent("ash").home / "scratchpads" / f"{previous.id}.md"
    legacy.parent.mkdir()
    legacy.write_text("Keep testing controls.")
    previous.started -= timedelta(hours=2)
    mind._save_transcript()
    mind.wake("two", "general")
    assert scratchpad.read(hab.agent("ash"), mind.session.id) == "Keep testing controls."
    assert legacy.read_text() == "Keep testing controls."


def test_research_tool_proposals_are_shared_and_tied_to_actual_session(hab):
    fields = {"action": "propose", "title": "Curiosity at low strength", "question": "Does it change questions?",
              "observation": "I asked one more question.", "limitations": "No sham control.",
              "next_test": "Try a sham on the same prompt.", "agent": "forge a different author"}
    proposal = ToolCall("research", fields, "<tool_call>{}</tool_call>")
    mind, _ = mind_with(hab, [("", [proposal], []), ("(pass)", [], [])])
    assert mind.wake("check-in", "general") == []
    entries = list((hab.root / "research" / "entries").glob("*.json"))
    assert len(entries) == 1
    draft = json.loads(entries[0].read_text())
    assert draft["agent"] == "ash" and draft["status"] == "unreviewed"
    assert draft["evidence"]["session_id"] == mind.session.id
    assert draft["evidence"]["model"] == hab.model.name
    assert draft["evidence"]["wake"] == 1 and draft["evidence"]["step"] == 0
    assert draft["evidence"]["steering"] == {}
    other = ToolCall("research", {"action": "comment", "entry_id": draft["id"],
                                  "text": "Could be the prompt, not the vector."}, "<tool_call>{}</tool_call>")
    birch, _ = mind_with(hab, [("", [other], []), ("(pass)", [], [])], name="birch")
    birch.wake("check-in", "general")
    updated = json.loads(entries[0].read_text())
    assert updated["comments"][0]["agent"] == "birch"
    assert updated["comments"][0]["evidence"]["session_id"] == birch.session.id


def mind_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)
