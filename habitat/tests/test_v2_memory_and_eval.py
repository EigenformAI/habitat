"""Tests for v2 Private Memory, Shared Lab Feed, Star Curation, and Two-Gate Eval."""
from __future__ import annotations

import json
from pathlib import Path

from afterlife.store import Store

from habitat import curation, eval_gates, feed, memory
from habitat.config import AgentConfig, DiscordConfig, HabitatConfig, ModelConfig, TrainingConfig
from habitat.gpu import ModelHost
from habitat.mind import Mind
from modulo.agent import ToolCall
from tests.conftest import afterlife
from tests.test_mind import FakeSteer


def test_private_memory_working_state_notebook_and_traces(tmp_path: Path):
    home = tmp_path / "agents" / "ash"
    ok, _ = memory.run_note_tool(home, {
        "action": "set_state",
        "goal": "Test curiosity vector",
        "hypothesis": "Strength 3.0 improves multi-step synthesis",
        "next_step": "Run blinded bench",
    })
    assert ok
    rendered = memory.format_working_state(home)
    assert "Test curiosity vector" in rendered
    assert "Run blinded bench" in rendered

    tr = memory.record_trace(
        home, session_id="s1", wake=1, step=0, model="Qwen/Qwen3-8B", adapter=None,
        prompt="Solve X", messages=[{"role": "user", "content": "Solve X"}],
        raw_output="Answer Y", prose="Answer Y",
        steering_before={"curiosity": 3.0}, steering_after={"curiosity": 2.55},
    )
    assert memory.get_trace(home, tr["trace_id"])["prose"] == "Answer Y"

    ok, res = memory.run_note_tool(home, {
        "action": "write",
        "title": "Curiosity s1 result",
        "body": "Synthesized two ideas cleanly.",
        "tags": ["curiosity", "win"],
        "trace_refs": [tr["trace_id"]],
    })
    assert ok
    nid = json.loads(res)["note_id"]
    idx = memory.format_notebook_index(home)
    assert nid in idx and "Synthesized two ideas" not in idx  # index only, body pulled on demand

    ok, read_res = memory.run_note_tool(home, {"action": "read", "note_id": nid})
    assert ok and "Synthesized two ideas" in read_res

    ok, search_res = memory.run_note_tool(home, {"action": "search", "tags": ["curiosity"]})
    assert ok and json.loads(search_res)["count"] == 1


def test_shared_lab_feed_publish_digest_and_replicate(tmp_path: Path):
    root = tmp_path
    ash_home = root / "agents" / "ash"
    ok, note_res = memory.run_note_tool(ash_home, {
        "action": "write", "title": "Layer 16 sweet spot", "body": "Strength 3.0 helps without loop.",
    })
    nid = json.loads(note_res)["note_id"]

    ok, pub_res = feed.run_feed_tool(root, ash_home, author="ash", model="Qwen3-8B", args={
        "action": "publish", "note_id": nid, "limitations": "Single prompt family only.",
    })
    assert ok
    cid = json.loads(pub_res)["card_id"]

    assert feed.pending_digest(root, "ash", set())[0] == ""
    digest, unseen = feed.pending_digest(root, "birch", set())
    assert cid in digest and unseen == [cid]

    birch_home = root / "agents" / "birch"
    ok, rep_res = feed.run_feed_tool(root, birch_home, author="birch", model="Llama-3.1-8B", args={
        "action": "replicate",
        "parent_card_id": cid,
        "title": "Replication on Llama",
        "claim": "Confirmed partial transfer at strength 2.5.",
        "limitations": "Different tokenizer/layer depth.",
    })
    assert ok
    rep_id = json.loads(rep_res)["card_id"]
    ok, read_rep = feed.run_feed_tool(root, birch_home, author="birch", model="Llama-3.1-8B", args={
        "action": "read", "card_id": rep_id,
    })
    assert ok and json.loads(read_rep)["parent_card_id"] == cid


def test_star_curation_splits_train_and_holdout_into_afterlife_store(tmp_path: Path):
    home = tmp_path / "agents" / "ash"
    store_root = home / ".afterlife"
    afterlife(store_root, "init")

    trace_ids = []
    for i in range(6):
        tr = memory.record_trace(
            home, session_id="s1", wake=1, step=i, model="Qwen/Qwen3-8B", adapter=None,
            prompt=f"Question {i}", messages=[{"role": "user", "content": f"Question {i}"},
                                              {"role": "assistant", "content": f"Reasoned answer {i}"}],
            raw_output=f"Reasoned answer {i}", prose=f"Reasoned answer {i}",
            steering_before={"reasoning": 3.0} if i % 2 == 0 else {},
            steering_after={"reasoning": 2.55} if i % 2 == 0 else {},
        )
        trace_ids.append(tr["trace_id"])
        ok, _ = curation.run_star_tool(home, {
            "action": "star",
            "trace_id": tr["trace_id"],
            "skill_tag": "reasoning" if i < 4 else "coding",
            "reason": "clean derivation",
        })
        assert ok

    assert curation.prepare_consolidation_batch(home, store_root) is None  # below default min_stars=25
    batch = curation.prepare_consolidation_batch(home, store_root, holdout_ratio=0.2, min_stars=5, method="sft")
    assert batch is not None
    assert batch["train_count"] == 4
    assert batch["holdout_count"] == 2  # 1 from reasoning, 1 from coding
    assert batch["dynamic_probes"] == 2
    assert curation.active_stars(home) == []  # marked consolidated

    store = Store(store_root)
    decisions = store.latest_decisions()
    statuses = [d["status"] for d in decisions.values()]
    assert statuses.count("selected") == 4
    assert statuses.count("eval_only") == 2
    assert len(store.requests()) == 1
    assert store.requests()[0]["method"] == "sft"
    assert (store_root / "probes.jsonl").exists()


def test_two_gate_eval_promotes_and_rejects_non_destructively(tmp_path: Path):
    store_root = tmp_path / ".afterlife"
    store = Store(store_root)
    store.init_layout()

    good_report = {
        "probes": [{"id": "reg-1", "source": "regression", "answers": {"base": "ok", "candidate": "solid answer"}}],
        "regression_loss": {"base": 1.20, "candidate": 1.25},
        "held_out": {"base": 1.80, "candidate": 1.45},
        "memories": {"base": 1.75, "candidate": 1.10},
    }
    good = eval_gates.evaluate_candidate(
        good_report, bench_results={"base_unsteered": 0.4, "base_steered": 0.7, "candidate_unsteered": 0.6},
        min_distillation_gain=0.05,
    )
    assert good.passed
    assert eval_gates.promote_if_passed(store_root, "run-good", good)
    assert store.active().get("run_id") == "run-good"

    # Gate 1 failure: collapsed regression probe -> must NOT overwrite active run-good
    bad_g1 = {
        "probes": [{"id": "reg-1", "source": "regression", "answers": {"candidate": "loop loop loop loop loop loop loop loop loop loop loop loop"}}],
        "held_out": {"base": 1.80, "candidate": 1.40},
        "memories": {"base": 1.75, "candidate": 1.10},
    }
    d1 = eval_gates.evaluate_candidate(bad_g1)
    assert not d1.passed and not d1.gate1_passed
    assert not eval_gates.promote_if_passed(store_root, "run-bad1", d1)
    assert store.active().get("run_id") == "run-good"

    # Gate 2 failure: held-out loss worsened
    bad_g2 = {
        "probes": [{"id": "reg-1", "source": "regression", "answers": {"candidate": "clean answer"}}],
        "held_out": {"base": 1.50, "candidate": 1.75},
        "memories": {"base": 1.50, "candidate": 1.00},
    }
    d2 = eval_gates.evaluate_candidate(bad_g2)
    assert not d2.passed and d2.gate1_passed and not d2.gate2_passed
    assert not eval_gates.promote_if_passed(store_root, "run-bad2", d2)
    assert store.active().get("run_id") == "run-good"


def test_mind_memory_v2_wires_tools_prompts_and_traces(tmp_path: Path):
    ash_cfg = AgentConfig(name="ash", token_env="T", home=tmp_path / "agents" / "ash", memory_v2=True)
    hab = HabitatConfig(
        root=tmp_path,
        model=ModelConfig(name="fake-model"),
        training=TrainingConfig(enabled=False),
        discord=DiscordConfig(),
        agents=[ash_cfg],
    )
    host = ModelHost("fake-model", loader=lambda: (object(), None))
    steer = FakeSteer([
        ("", [ToolCall("note", {"action": "write", "title": "My note", "body": "Keep private"}, "<tc/>")], []),
        ("Done.", [], []),
    ])
    mind = Mind(hab, ash_cfg, host, steer_factory=lambda _h: steer)
    feed.publish_card(tmp_path, author="birch", model="fake-model", title="Birch finding",
                      claim="Works at 2.0", limitations="Small sample")

    mind.wake("Start private block", "lab")
    tool_names = [t["function"]["name"] for t in steer.seen[0][1]["tools"]]
    assert set(["note", "feed", "star"]).issubset(set(tool_names))
    sys_prompt = steer.seen[0][0][0]["content"]
    assert "Private Working State" in sys_prompt
    assert "Birch finding" in steer.seen[0][0][1]["content"]
    assert len(memory.list_traces(ash_cfg.home)) == 2
    assert len(memory.load_notes(ash_cfg.home)) == 1



def test_mind_skips_empty_assistant_message_on_double_repeat(tmp_path: Path):
    from modulo.agent import StepResult

    ash_cfg = AgentConfig(name="ash", token_env="T", home=tmp_path / "agents" / "ash", memory_v2=True)
    hab = HabitatConfig(
        root=tmp_path, model=ModelConfig(name="fake-model"),
        training=TrainingConfig(enabled=False), discord=DiscordConfig(), agents=[ash_cfg],
    )
    host = ModelHost("fake-model", loader=lambda: (object(), None))

    class RepeatSteer(FakeSteer):
        def step(self, messages, **_kwargs):
            self.seen.append((messages, _kwargs))
            return StepResult(
                prose="", raw_output="", tool_calls=[], other_tool_calls=[],
                steering_before={}, steering_after={}, tool_results=[],
                repeated_output="same old text",
            )

    mind = Mind(hab, ash_cfg, host, steer_factory=lambda _h: RepeatSteer([]))
    posts = mind.wake("Check-in", "lab")
    assert posts == []
    assert not any(m["role"] == "assistant" and m["content"] == "" for m in mind.session.messages)


def test_research_mind_memory_v2_uses_workshop_prompt_and_inventory(tmp_path: Path):
    from habitat.research_block import ResearchMind

    ash_cfg = AgentConfig(name="ash", token_env="T", home=tmp_path / "agents" / "ash",
                          epoch="ws-test", memory_v2=True)
    hab = HabitatConfig(
        root=tmp_path, model=ModelConfig(name="fake-model"),
        training=TrainingConfig(enabled=False), discord=DiscordConfig(), agents=[ash_cfg],
    )
    host = ModelHost("fake-model", loader=lambda: (object(), None))
    steer = FakeSteer([("Exploring.", [], [])])
    mind = ResearchMind(
        hab, ash_cfg, host,
        discord_reader=lambda _a: (True, "{}"),
        discord_poster=lambda _c, _t=None: (True, "ok"),
        steer_factory=lambda _h: steer,
    )
    mind.block(turns=1)
    sys_prompt = steer.seen[0][0][0]["content"]
    user_msg = steer.seen[0][0][1]["content"]
    assert "future self" in sys_prompt
    assert "No user is waiting" in sys_prompt
    assert "[block 1 | turn 1/1 | private]" in user_msg
    assert "[Workshop: 0 workspace files | 0 created vectors | 0 active stars | adapter: none]" in user_msg


def test_star_accepts_last_trace_id(tmp_path: Path):
    home = tmp_path / "agents" / "ash"
    tr = memory.record_trace(
        home, session_id="s1", wake=1, step=0, model="fake", adapter=None,
        prompt="p", messages=[{"role": "user", "content": "p"}],
        raw_output="out", prose="out", steering_before={}, steering_after={},
    )
    ok, res = curation.run_star_tool(home, {"action": "star", "trace_id": "last", "skill_tag": "reasoning", "reason": "clean multi-step synthesis"})
    assert ok and tr["trace_id"] in res
    tr2 = memory.record_trace(
        home, session_id="s1", wake=1, step=1, model="fake", adapter=None,
        prompt="p2", messages=[{"role": "user", "content": "p2"}],
        raw_output="out2", prose="out2", steering_before={}, steering_after={},
    )
    ok2, res2 = curation.run_star_tool(home, {"trace_id": "last", "skill_tag": "steering", "reason": "omitted action defaults to star"})
    assert ok2 and tr2["trace_id"] in res2
    ok3, err3 = curation.run_star_tool(home, {"reason": "missing action and trace_id"})
    assert not ok3 and "Use action='star'" in err3


def test_star_rejects_empty_reason_and_caps_numbered_tag_family(tmp_path: Path):
    home = tmp_path / "agents" / "ash"
    traces = []
    for i in range(6):
        tr = memory.record_trace(
            home, session_id="s1", wake=1, step=i, model="fake", adapter=None,
            prompt=f"p{i}", messages=[{"role": "user", "content": f"p{i}"}],
            raw_output=f"out{i}", prose=f"out{i}", steering_before={}, steering_after={},
        )
        traces.append(tr["trace_id"])

    ok, msg = curation.run_star_tool(home, {"action": "star", "trace_id": traces[0], "skill_tag": "ref", "reason": ""})
    assert not ok and "reason" in msg

    # Numbered reflection_1..reflection_5 hit the family cap at 5
    for i in range(5):
        ok, _ = curation.run_star_tool(home, {
            "action": "star",
            "trace_id": traces[i],
            "skill_tag": f"moderate_reflection_{i + 1}",
            "reason": f"distinct finding {i}",
        })
        assert ok

    ok, msg = curation.run_star_tool(home, {
        "action": "star",
        "trace_id": traces[5],
        "skill_tag": "moderate_reflection_6",
        "reason": "another reflection",
    })
    assert not ok and "family" in msg


def test_blog_generates_post_with_author_frontmatter_without_touching_memory(tmp_path: Path):
    from habitat import blog

    ash_cfg = AgentConfig(name="ash", token_env="T", home=tmp_path / "agents" / "ash", memory_v2=True)
    hab = HabitatConfig(
        root=tmp_path, model=ModelConfig(name="fake-model"),
        training=TrainingConfig(enabled=False), discord=DiscordConfig(), agents=[ash_cfg],
    )
    memory.record_trace(
        ash_cfg.home, session_id="s1", wake=1, step=0, model="fake-model", adapter=None,
        prompt="p", messages=[{"role": "user", "content": "p"}],
        raw_output="Tested steering at 2.0.", prose="Tested steering at 2.0.",
        steering_before={"curiosity": 2.0}, steering_after={"curiosity": 1.7},
    )
    host = ModelHost("fake-model", loader=lambda: (object(), None))
    seen_msgs = []

    def fake_gen(_model, _tok, messages, *_args):
        seen_msgs.append(messages)
        return "# Notes from the Workshop\n\nToday I tested curiosity steering."

    out = blog.generate_post(hab, ash_cfg, host, generator=fake_gen)
    text = out.read_text(encoding="utf-8")
    assert "layout: ../../layouts/Entry.astro" in text
    assert "author: ash" in text
    assert 'title: "Notes from the Workshop"' in text
    assert "Today I tested curiosity steering." in text
    assert blog.BLOG_PROMPT in seen_msgs[0][1]["content"]
    assert len(memory.list_traces(ash_cfg.home)) == 1  # out-of-band: no extra trace added


def test_prepare_consolidation_batch_retires_oldest_selected_above_cap(tmp_path: Path):
    home = tmp_path / "agents" / "ash"
    store_root = home / ".afterlife"
    afterlife(store_root, "init")

    for i in range(6):
        tr = memory.record_trace(
            home, session_id="s1", wake=1, step=i, model="fake", adapter=None,
            prompt=f"p{i}", messages=[{"role": "user", "content": f"p{i}"}, {"role": "assistant", "content": f"a{i}"}],
            raw_output=f"a{i}", prose=f"a{i}", steering_before={}, steering_after={},
        )
        ok, _ = curation.run_star_tool(home, {
            "action": "star", "trace_id": tr["trace_id"],
            "skill_tag": f"skill_{chr(97 + i)}", "reason": f"distinct reason {i}",
        })
        assert ok

    batch = curation.prepare_consolidation_batch(
        home, store_root, holdout_ratio=0.2, min_stars=5, max_selected_rows=3, method="sft",
    )
    assert batch is not None
    assert batch["train_count"] == 5
    assert batch["retired_count"] == 2
    decisions = Store(store_root).latest_decisions()
    statuses = [d["status"] for d in decisions.values()]
    assert statuses.count("selected") == 3
    assert statuses.count("retired") == 2
    assert statuses.count("eval_only") == 1


def test_star_revert_adapter_and_post_consolidation_unstar(tmp_path: Path):
    home = tmp_path / "agents" / "ash"
    store_root = home / ".afterlife"
    afterlife(store_root, "init")
    store = Store(store_root)

    store.write_json(store.active_path, {"run_id": "run-bad-vibe"})
    assert store.active().get("run_id") == "run-bad-vibe"

    ok, res = curation.run_star_tool(home, {"action": "revert_adapter", "reason": "made me too rigid"}, store_root=store_root)
    assert ok and "run-bad-vibe" in res
    assert store.active().get("run_id") is None
    assert (store_root / "archived_adapters.jsonl").exists()

    # Post-consolidation unstar retires an already-selected trace
    tids = []
    for i in range(6):
        tr = memory.record_trace(
            home, session_id="s1", wake=1, step=i, model="fake", adapter=None,
            prompt=f"p{i}", messages=[{"role": "user", "content": f"p{i}"}, {"role": "assistant", "content": f"a{i}"}],
            raw_output=f"a{i}", prose=f"a{i}", steering_before={}, steering_after={},
        )
        tids.append(tr["trace_id"])
        assert curation.run_star_tool(home, {
            "action": "star", "trace_id": tr["trace_id"],
            "skill_tag": f"skill_{chr(97 + i)}", "reason": f"distinct reason {i}",
        })[0]
    batch = curation.prepare_consolidation_batch(home, store_root, holdout_ratio=0.2, min_stars=5)
    assert batch is not None and batch["train_count"] == 5

    ok, ures = curation.run_star_tool(home, {"action": "unstar", "trace_id": tids[0], "reason": "actually noisy"}, store_root=store_root)
    assert ok and json.loads(ures)["retired_consolidated"] == 1
    statuses = [d["status"] for d in store.latest_decisions().values()]
    assert statuses.count("selected") == 4
    assert statuses.count("retired") == 1


def test_research_mind_mode_rotation_cap_and_history_pruning(tmp_path: Path):
    from habitat.research_block import ResearchMind

    ash_cfg = AgentConfig(name="ash", token_env="T", home=tmp_path / "agents" / "ash",
                          epoch="ws-test", memory_v2=True)
    hab = HabitatConfig(
        root=tmp_path, model=ModelConfig(name="fake-model"),
        training=TrainingConfig(enabled=False), discord=DiscordConfig(), agents=[ash_cfg],
    )
    host = ModelHost("fake-model", loader=lambda: (object(), None))
    mind = ResearchMind(hab, ash_cfg, host, steer_factory=lambda _h: FakeSteer([]))

    # Default rotation: experiment -> build -> consolidate
    assert [mind._choose_block_mode() for _ in range(3)] == ["experiment", "build", "consolidate"]

    # next_mode on rest() works, capped at 2 consecutive blocks of the same mode
    mind._mode_history = ["experiment", "experiment"]
    mind.start_session("private")
    ok, msg = mind._tool("rest", {"minutes": 15, "next_mode": "experiment"}, {"searches": 0, "comparisons": 0}, 1, {})
    assert ok and "Capped at 2 consecutive" in msg
    assert mind._choose_block_mode() == "build"

    # _history prunes older failed tool calls, recall pages, and bare private ticks, keeping last 6 verbatim
    mind.session.messages = [
        {"role": "user", "content": "[block 1 | turn 1/25 | private]"},
        {"role": "assistant", "content": "{\"name\":\"recall\",\"arguments\":{\"id\":\"0123456789ab\"}}"},
        {"role": "tool", "content": "{\"name\":\"recall\",\"ok\":true,\"message\":\"page 1\"}"},
        {"role": "assistant", "content": "{\"name\":\"star\",\"arguments\":{\"action\":\"star\"}}"},
        {"role": "tool", "content": "{\"name\":\"star\",\"ok\":false,\"message\":\"bad\"}"},
        {"role": "assistant", "content": "{\"name\":\"create\",\"arguments\":{\"concept\":\"x\"}}"},
        {"role": "tool", "content": "{\"name\":\"create\",\"ok\":true,\"message\":\"ok\"}"},
        *({"role": "user", "content": f"recent {i}"} for i in range(6)),
    ]
    h = mind._history()
    assert [m["content"] for m in h] == [
        "{\"name\":\"create\",\"arguments\":{\"concept\":\"x\"}}",
        "{\"name\":\"create\",\"ok\":true,\"message\":\"ok\"}",
        *(f"recent {i}" for i in range(6)),
    ]
