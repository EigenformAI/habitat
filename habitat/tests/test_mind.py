import json
from datetime import timedelta

from modulo.agent import StepResult, ToolCall

from conftest import EXPERIENCE
from habitat.gpu import ModelHost
from habitat.mind import Mind, system_prompt, trim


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

    def debrief(self):
        self.debriefed = True
        return None


def mind_with(hab, script, name="ash"):
    host = ModelHost("fake", loader=lambda: (object(), None))
    steers = []

    def factory(h):
        steers.append(FakeSteer(script))
        return steers[-1]
    return Mind(hab, hab.agent(name), host, steer_factory=factory), steers


def call(args, file_content=None):
    a = {"args": args, **({"file_content": file_content} if file_content else {})}
    return ToolCall("afterlife", a, f"<tool_call>{json.dumps({'name': 'afterlife', 'arguments': a})}</tool_call>")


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
    assert [t["function"]["name"] for t in kw["tools"]] == ["afterlife", "persona"]
    tool_msg = json.loads(msgs[-1]["content"])
    assert tool_msg["name"] == "afterlife" and tool_msg["ok"], tool_msg
    transcript = json.loads(mind.transcript_path.read_text())
    assert [m["role"] for m in transcript["messages"]] == ["user", "assistant", "tool", "assistant"]
    log = [json.loads(l) for l in (hab.agent("ash").home / "logs" / f"{mind.session.id}.jsonl").open()]
    assert log[0]["afterlife_calls"][0]["ok"] and log[-1] == {**log[-1], "kind": "post", "text": "hello everyone"}


def test_only_the_last_step_is_posted(hab):
    mind, _ = mind_with(hab, [
        ("Let me check my status first.", [call("status")], []),
        ("Morning, all.", [], []),
    ])
    assert mind.wake("check-in", "general") == ["Morning, all."]
    msgs = mind.session.messages
    assert "Let me check" in msgs[1]["content"]  # kept in the agent's own context, just not posted


def test_silence_and_step_limit(hab):
    loop = [("thinking aloud", [call("status")], [])] * 5
    mind, steers = mind_with(hab, loop)
    posts = mind.wake("check-in", "general")
    assert len(steers[0].seen) == 3 and posts == ["thinking aloud"]  # max_steps_per_wake = 3; last step posted
    mind2, _ = mind_with(hab, [("(pass)", [], [])], name="birch")
    assert mind2.wake("check-in", "general") == []


def test_session_expiry_debriefs_and_starts_fresh(hab):
    mind, steers = mind_with(hab, [("hi", [], [])])
    mind.wake("one", "general")
    first = mind.session
    first.started -= timedelta(hours=2)  # session_hours = 1
    mind._save_transcript()
    mind.wake("two", "general")
    assert steers[0].debriefed and mind.session is not first and len(steers) == 2
    old = json.loads((hab.agent("ash").transcripts / f"{first.id}.json").read_text())
    assert old["ended"] and "last chance" in old["messages"][-2]["content"]
    assert [m["content"] for m in mind.session.messages if m["role"] == "user"] == ["two"]


def test_restart_resumes_unexpired_session(hab):
    mind, _ = mind_with(hab, [("hi", [], [])])
    mind.wake("one", "general")
    sid = mind.session.id
    again, _ = mind_with(hab, [("back", [], [])])
    assert again.wake("two", "general") == ["back"]
    assert again.session.id == sid
    assert [m["content"] for m in again.session.messages if m["role"] == "user"] == ["one", "two"]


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
    assert text.startswith("## You, in your own words\n\nYou like moss.") and "birch" in text and "base model" in text
    hab.agent("ash").afterlife_skill = "full"
    assert "## What an experience is" in system_prompt(hab, hab.agent("ash"), datetime.now(timezone.utc), "r1", "g")


def test_agent_writes_its_own_persona(hab):
    agent = hab.agent("ash")
    persona = ToolCall("persona", {"text": "I'm Ash. I collect odd facts.", "note": "first try"}, "<tool_call>{}</tool_call>")
    mind, steers = mind_with(hab, [("", [persona], []), ("hi", [], [])])
    assert "haven't written a persona" in system_prompt(hab, agent, mind_now(), None, "g")
    mind.wake("check-in", "general")
    second_system = steers[0].seen[1][0][0]["content"]
    assert second_system.startswith("## You, in your own words\n\nI'm Ash. I collect odd facts.")
    history = [json.loads(l) for l in (agent.home / "persona_history.jsonl").open()]
    assert history[0]["note"] == "first try" and history[0]["session"] == mind.session.id


def test_persona_limits(hab):
    from habitat import persona
    agent = hab.agent("ash")
    assert not persona.run(agent, "x" * 3000)[0]
    assert persona.run(agent, "Ash.")[0] and agent.persona() == "Ash."
    assert "nothing changed" in persona.run(agent, "Ash.")[1]
    assert persona.run(agent, "")[1] == "Persona removed." and agent.persona() == ""


def mind_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc)
