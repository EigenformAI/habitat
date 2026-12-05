import json
import signal
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
from afterlife.config import render_default_config
from afterlife.store import Store
from modulo.agent import StepResult, ToolCall

from habitat import scratchpad, solo_rest
from habitat.config import ConfigError
from habitat.gpu import ModelHost
from habitat.solo import SoloMind
from habitat import solo_runner
from habitat.solo_runner import MISTRAL_PILOT_MODEL, validate


class FakeSoloSteer:
    def __init__(self, script):
        self.script = list(script)
        self.seen = []
        self.model = None
        self.active = {}

    def status(self):
        return f"active: {self.active}"

    def step(self, messages, **kwargs):
        assert self.model is not None
        self.seen.append((messages, kwargs))
        prose, calls = self.script.pop(0) if self.script else ("(pass)", [])
        raw = prose + "".join(call.raw for call in calls)
        return StepResult(prose=raw, raw_output=raw, tool_calls=[],
                          other_tool_calls=calls, steering_before=self.active.copy(),
                          steering_after=self.active.copy())

    def export_state(self):
        return {"active": self.active.copy()}

    def restore_state(self, state):
        self.active = state["active"].copy()

    def next_session(self):
        pass


def make_solo(hab, script):
    agent = hab.agent("ash")
    host = ModelHost(agent.model_name(hab.model.name), loader=lambda: (object(), None))
    created = []

    def factory(_host):
        steer = FakeSoloSteer(script)
        created.append(steer)
        return steer

    return SoloMind(hab, agent, host, steer_factory=factory), created


def test_solo_explores_without_harness_tools_then_journals_privately(hab):
    agent = hab.agent("ash")
    agent.epoch = "solo-private"
    agent.seed_steering_from_epoch = "prior-epoch"
    call = ToolCall("scratchpad", {"text": "A question to revisit."},
                    '<tool_call>{"name":"scratchpad","arguments":{"text":"A question to revisit."}}</tool_call>')
    mind, steers = make_solo(hab, [("First thought.", []), ("Second thought.", []), ("", [call])])
    mind.block(2)
    steer = steers[0]
    assert len(steer.seen) == 3
    assert [t["function"]["name"] for t in steer.seen[0][1]["tools"]] == ["bench"]
    assert [t["function"]["name"] for t in steer.seen[1][1]["tools"]] == ["bench"]
    assert "No one is replying" in str(steer.seen[1][0])
    assert [tool["function"]["name"] for tool in steer.seen[2][1]["tools"]] == [
        "scratchpad", "bench", "library", "rest", "literature",
    ]
    assert scratchpad.read(agent, mind.session.id) == "A question to revisit."
    assert "Discord" not in str(steer.seen[0][0])
    assert "Only private working notes" not in mind.transcript_path.read_text()
    assert mind.transcript_path.stat().st_mode & 0o777 == 0o600
    log = mind.solo_logs / f"{mind.session.id}.jsonl"
    assert log.stat().st_mode & 0o777 == 0o600
    assert [json.loads(line)["kind"] for line in log.read_text().splitlines()] == ["solo", "solo", "journal"]


def test_solo_restart_preserves_state_and_notes_without_importing_discord_text(hab):
    agent = hab.agent("ash")
    agent.epoch = "public-era"
    old, _ = make_solo(hab, [("an old Discord discussion", [])])
    old.block(1)
    old.session.steer.active["confidence"] = 3
    old._save_transcript()
    prior = old.transcript_path

    agent.epoch = "solo-private"
    agent.seed_steering_from_epoch = "public-era"
    first, steers = make_solo(hab, [("private thought", []), ("", [])])
    first.block(1)
    assert steers[0].active == {"confidence": 3}
    assert "an old Discord discussion" not in first.transcript_path.read_text()
    assert prior.exists()
    first_id = first.session.id
    scratchpad.run(agent, first_id, "My own working note.")
    first.session.steer.active["confidence"] = 2
    first._save_transcript()

    resumed, steers = make_solo(hab, [("continuing", []), ("", [])])
    resumed.block(1)
    assert resumed.session.id == first_id
    assert steers[0].active == {"confidence": 2}
    assert "My own working note." in str(steers[0].seen[0][0])
    assert "an old Discord discussion" not in resumed.transcript_path.read_text()


def test_solo_requires_no_live_social_or_public_lab_paths(hab, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    with pytest.raises(ConfigError, match="channel_id"):
        validate(hab)
    hab.discord.channel_id = 0
    hab.lab.repo = "/tmp/public"
    with pytest.raises(ConfigError, match="public lab"):
        validate(hab)


def test_fresh_mistral_cedar_is_separate_and_model_matched(hab, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    hab.discord.channel_id = 0
    hab.training.enabled = False
    hab.model.name = MISTRAL_PILOT_MODEL
    cedar = replace(hab.agent("ash"), name="cedar", model=MISTRAL_PILOT_MODEL,
                    home=hab.root / "agents" / "cedar", store_dir=".afterlife-mistral",
                    epoch="solo-mistral-20261117", seed_steering_from_epoch="", session_hours=168)
    hab.agents = [cedar]
    store = Store(cedar.store)
    store.init_layout()
    store.config_path.write_text(render_default_config(MISTRAL_PILOT_MODEL))
    validate(hab)

    cedar.seed_steering_from_epoch = "ash-old"
    with pytest.raises(ConfigError, match="without a prior steering seed"):
        validate(hab)
    cedar.seed_steering_from_epoch = ""
    cedar.model = "Qwen/Qwen3-8B"
    with pytest.raises(ConfigError, match="model-matched Mistral"):
        validate(hab)
    cedar.model = MISTRAL_PILOT_MODEL
    store.config_path.write_text(render_default_config("Qwen/Qwen3-8B"))
    with pytest.raises(ConfigError, match="different model"):
        validate(hab)


@pytest.mark.parametrize(("excluded", "expected"), [
    (set(), ["ash", "birch", "elm"]),
    ({"ash"}, ["birch", "elm"]),
])
def test_solo_runner_serializes_once_and_unloads(hab, monkeypatch, excluded, expected):
    # The scheduler has one host; testing its queue must never load a model.
    host = SimpleNamespace(unloaded=0)
    host.unload = lambda: setattr(host, "unloaded", host.unloaded + 1)
    order = []

    class StubMind:
        def __init__(self, cfg, agent, shared_host):
            assert shared_host is host
            self.agent, self.session = agent, None

        def block(self, turns):
            assert turns == 8
            order.append(self.agent.name)
            self.session = SimpleNamespace(wakes=1)

    from dataclasses import replace
    hab.agents.append(replace(hab.agent("birch"), name="elm"))
    monkeypatch.setattr(solo_runner, "validate", lambda cfg: None)
    monkeypatch.setattr(solo_runner, "ModelHost", lambda *args, **kwargs: host)
    monkeypatch.setattr(solo_runner, "SoloMind", StubMind)
    monkeypatch.setattr(solo_runner.time, "sleep", lambda delay: None)
    monkeypatch.setattr(solo_runner.time, "monotonic", lambda: 0)
    monkeypatch.setattr(solo_runner, "_wait_for_due", lambda stop, delay: False)
    solo_runner.run(hab, once=True, excluded=excluded)
    assert order == expected
    assert host.unloaded == 1


def test_solo_sigint_finishes_block_before_unloading(hab, monkeypatch):
    hab.agents = [hab.agent("ash")]
    events = []
    host = SimpleNamespace(unload=lambda: events.append("unload"))

    class StubMind:
        def __init__(self, cfg, agent, shared_host):
            self.session = None
            assert shared_host is host

        def block(self, turns):
            events.append("start")
            signal.raise_signal(signal.SIGINT)
            events.append("checkpoint")
            self.session = SimpleNamespace(wakes=1)

    previous = signal.getsignal(signal.SIGINT)
    monkeypatch.setattr(solo_runner, "validate", lambda cfg: None)
    monkeypatch.setattr(solo_runner, "ModelHost", lambda *args, **kwargs: host)
    monkeypatch.setattr(solo_runner, "SoloMind", StubMind)
    monkeypatch.setattr(solo_runner, "_wait_for_due", lambda stop, delay: False)
    solo_runner.run(hab)
    assert events == ["start", "checkpoint", "unload"]
    assert signal.getsignal(signal.SIGINT) is previous


def test_solo_sigint_interrupts_wait_without_starting_block(hab, monkeypatch):
    hab.agents = [hab.agent("ash")]
    events = []
    host = SimpleNamespace(unload=lambda: events.append("unload"))

    class StubMind:
        def __init__(self, cfg, agent, shared_host):
            self.session = None

        def block(self, turns):
            events.append("block")

    def interrupt_wait(stop, delay):
        signal.raise_signal(signal.SIGINT)
        return stop.is_set()

    monkeypatch.setattr(solo_runner, "validate", lambda cfg: None)
    monkeypatch.setattr(solo_runner, "ModelHost", lambda *args, **kwargs: host)
    monkeypatch.setattr(solo_runner, "SoloMind", StubMind)
    monkeypatch.setattr(solo_runner, "_wait_for_due", interrupt_wait)
    solo_runner.run(hab)
    assert events == ["unload"]


def test_solo_runner_refuses_to_exclude_every_agent(hab, monkeypatch):
    from dataclasses import replace
    hab.agents.append(replace(hab.agent("birch"), name="elm"))
    monkeypatch.setattr(solo_runner, "validate", lambda cfg: None)
    with pytest.raises(ConfigError, match="leave at least one"):
        solo_runner.run(hab, excluded={"ash", "birch", "elm"})


def test_invalid_solo_block_does_not_touch_the_state(hab):
    agent = hab.agent("ash")
    agent.epoch = "solo-private"
    mind, steers = make_solo(hab, [])
    with pytest.raises(ValueError, match="1-12"):
        mind.block(0)
    assert mind.session is None and steers == []
    assert not list(agent.transcripts.glob("*.json"))


def test_solo_rollover_keeps_steering_without_discord_debrief(hab):
    agent = hab.agent("ash")
    agent.epoch = "solo-private"
    agent.session_hours = 1
    mind, _ = make_solo(hab, [])
    mind.block(1)
    first_id = mind.session.id
    mind.session.steer.active["curiosity"] = 2
    mind.session.started -= timedelta(hours=2)
    mind._save_transcript()
    mind.block(1)
    assert mind.session.id != first_id
    assert mind.session.steer.active == {"curiosity": 2}
    old = agent.transcripts / f"{first_id}.json"
    assert json.loads(old.read_text())["ended"]
    assert "Discord" not in json.loads(mind.transcript_path.read_text())["messages"][0]["content"]


def test_solo_bench_is_optional_in_core_and_afterwards(hab, monkeypatch):
    agent = hab.agent("ash")
    agent.epoch = "private-bench"
    call = ToolCall("bench", {"action": "compare", "question": "What changed?",
                             "concept": "curiosity", "strength": 4}, "bench-call")
    mind, steers = make_solo(hab, [("core", []), ("", [call])])
    handled = []

    def bench_run(selected, session, host, cfg, args):
        handled.append((selected.name, args["action"], session.wakes))
        return True, '{"trial_id":"opaque","samples":{"A":"sample"}}'

    monkeypatch.setattr("habitat.solo_bench.run", bench_run)
    mind.block(1)
    assert [t["function"]["name"] for t in steers[0].seen[0][1]["tools"]] == ["bench"]
    assert "bench" in [tool["function"]["name"] for tool in steers[0].seen[1][1]["tools"]]
    assert handled == [("ash", "compare", 1)]
    assert "opaque" in str(json.loads(mind.transcript_path.read_text())["messages"])
    records = [json.loads(line) for line in
               (mind.solo_logs / f"{mind.session.id}.jsonl").read_text().splitlines()]
    assert next(row for row in records if row["kind"] == "journal")["tools"] == [
        {"name": "bench", "action": "compare", "ok": True, "new": True},
    ]


def test_three_identical_private_blocks_sleep_without_requesting_an_experiment(hab):
    agent = hab.agent("ash")
    agent.epoch = "private-rest"
    mind, steer = make_solo(hab, [("Nothing further.", []), ("", [])] * 3)
    for block in range(3):
        mind.block(1)
        assert (solo_rest.seconds_remaining(agent) > 0) == (block == 2)
    assert len(steer[0].seen) == 6
    assert json.loads(solo_rest.path(agent).read_text())["source"] == "repetition"
    assert solo_rest.path(agent).stat().st_mode & 0o777 == 0o600


def test_bench_comparison_can_be_assessed_immediately_without_eight_core_turns(hab, monkeypatch):
    agent = hab.agent("ash")
    agent.epoch = "immediate-research"
    compare = ToolCall("bench", {"action": "compare", "question": "What changed?",
                                  "concept": "curiosity", "strength": 4}, "bench-compare")
    assess = ToolCall("bench", {"action": "assess", "trial_id": "a" * 32,
                                 "guess": "A", "notes": "Tentative."}, "bench-assess")
    actions = []

    def bench_run(selected, session, host, cfg, args):
        actions.append(args["action"])
        return (True, '{"trial_id":"opaque","samples":{"A":"a","B":"b","C":"c"}}'
                if args["action"] == "compare" else
                '{"condition_map":{"A":"real","B":"baseline","C":"random"}}')

    monkeypatch.setattr("habitat.solo_bench.run", bench_run)
    mind, steers = make_solo(hab, [("Core stays Modulo-only.", []), ("", [compare]),
                                    ("", [assess]), ("Done.", [])])
    mind.block(1)
    assert actions == ["compare", "assess"]
    assert len(steers[0].seen) == 4
    assert [t["function"]["name"] for t in steers[0].seen[0][1]["tools"]] == ["bench"]
    assert "opaque" in str(steers[0].seen[2][0])
    assert "condition_map" in str(steers[0].seen[3][0])
    rows = [json.loads(line) for line in
            (mind.solo_logs / f"{mind.session.id}.jsonl").read_text().splitlines()]
    assert [row["kind"] for row in rows] == ["solo", "journal", "research", "research"]
    assert json.loads(mind.transcript_path.read_text())["wakes"] == 1


def test_literature_search_can_be_read_immediately_and_stops_on_silence(hab, monkeypatch):
    agent = hab.agent("ash")
    agent.epoch = "immediate-research"
    search = ToolCall("literature", {"action": "search", "query": "activation steering"}, "search")
    read = ToolCall("literature", {"action": "read", "search_id": "a" * 32,
                                   "result_index": 0}, "read")
    seen = []

    def literature_run(selected, session, cfg, args):
        seen.append(args["action"])
        return True, "Untrusted external result" if args["action"] == "search" else "Stored abstract"

    monkeypatch.setattr("habitat.solo_research.run", literature_run)
    mind, _ = make_solo(hab, [("Core.", []), ("", [search]), ("", [read]), ("No next action.", [])])
    mind.block(1)
    assert seen == ["search", "read"]
    assert [json.loads(line)["kind"] for line in
            (mind.solo_logs / f"{mind.session.id}.jsonl").read_text().splitlines()] == [
                "solo", "journal", "research", "research",
            ]


def test_second_comparison_refusal_does_not_prevent_immediate_assessment(hab, monkeypatch):
    agent = hab.agent("ash")
    agent.epoch = "one-comparison"
    compare = ToolCall("bench", {"action": "compare"}, "compare")
    assess = ToolCall("bench", {"action": "assess"}, "assess")
    seen = []

    def bench_run(selected, session, host, cfg, args):
        seen.append(args["action"])
        return True, "Result held until assessment."

    monkeypatch.setattr("habitat.solo_bench.run", bench_run)
    mind, _ = make_solo(hab, [
        ("Core.", []), ("", [compare]), ("", [compare]), ("", [assess]), ("End.", []),
    ])
    mind.block(1)
    assert seen == ["compare", "assess"]
    rows = [json.loads(line) for line in
            (mind.solo_logs / f"{mind.session.id}.jsonl").read_text().splitlines()]
    assert [row["kind"] for row in rows] == ["solo", "journal", "research", "research", "research"]
    assert rows[2]["tools"] == [{"name": "bench", "action": "compare",
                                  "ok": False, "new": False}]
    assert rows[3]["tools"][0]["ok"]


def test_bench_in_a_core_turn_shares_the_one_comparison_limit(hab, monkeypatch):
    agent = hab.agent("ash")
    agent.epoch = "core-bench"
    compare = ToolCall("bench", {"action": "compare", "question": "What changed?",
                                  "concept": "curiosity", "strength": 4}, "bench-compare")
    actions = []

    def bench_run(selected, session, host, cfg, args):
        actions.append(args["action"])
        return True, '{"trial_id":"opaque","samples":{"A":"a","B":"b","C":"c"}}'

    monkeypatch.setattr("habitat.solo_bench.run", bench_run)
    mind, steers = make_solo(hab, [("Trying the bench.", [compare]), ("", [compare]), ("", [])])
    mind.block(1)
    assert actions == ["compare"]
    assert "opaque" in str(steers[0].seen[1][0])
    assert "Only one private comparison" in mind.transcript_path.read_text()
    rows = [json.loads(line) for line in
            (mind.solo_logs / f"{mind.session.id}.jsonl").read_text().splitlines()]
    assert rows[0]["kind"] == "solo" and rows[0]["tools"] == [
        {"name": "bench", "action": "compare", "ok": True, "new": True}]


def test_rejected_core_comparison_does_not_use_up_the_block(hab, monkeypatch):
    agent = hab.agent("ash")
    agent.epoch = "core-bench-retry"
    bad = ToolCall("bench", {"action": "compare", "question": "Q?", "concept": "curiosity",
                              "strength": 99}, "bad")
    good = ToolCall("bench", {"action": "compare", "question": "Q?", "concept": "curiosity",
                               "strength": "4"}, "good")
    seen = []

    def bench_run(selected, session, host, cfg, args):
        seen.append(args["strength"])
        return (False, "Choose a nonzero strength inside this vector's safe range.") if args["strength"] == 99 \
            else (True, '{"trial_id":"opaque"}')

    monkeypatch.setattr("habitat.solo_bench.run", bench_run)
    mind, _ = make_solo(hab, [("", [bad]), ("", [good]), ("", [])])
    mind.block(2)
    assert seen == [99, "4"]
    assert "Only one private comparison" not in mind.transcript_path.read_text()
