import json
from types import SimpleNamespace

from habitat import solo_bench


class Registry:
    def get(self, name):
        if name == "curiosity":
            return SimpleNamespace(name=name, layer=12, safe_strength_min=-0.8, safe_strength_max=0.8)
        return None

    def vector_sha256(self, entry):
        return "a" * 64


def trial_setup(hab):
    agent = hab.agent("ash")
    agent.epoch = "private-bench"
    session = SimpleNamespace(id="session-1", wakes=2, run_id=None, adapter_path=None,
                              steer=SimpleNamespace(registry=Registry()))
    calls = []

    def generate(host, selected, s, model, question, concept, strength, seed, random_seed):
        calls.append((selected, s, model, question, concept, strength, seed, random_seed))
        return {"baseline": "Plain.", "real": "Changed.", "random": "Random."}

    return agent, session, calls, generate


def test_bench_is_blind_private_and_assessed_before_reveal(hab):
    agent, session, calls, generate = trial_setup(hab)
    args = {"action": "compare", "question": "What changed?", "concept": "curiosity", "strength": 0.5}
    ok, result = solo_bench.run(agent, session, None, hab, args, generate=generate)
    assert ok and len(calls) == 1
    blinded = json.loads(result)
    assert set(blinded["samples"]) == {"A", "B", "C"}
    assert set(blinded["samples"].values()) == {"Plain.", "Changed.", "Random."}
    assert "condition_map" not in blinded
    path = agent.home / "solo-bench" / agent.epoch / f"{blinded['trial_id']}.json"
    record = json.loads(path.read_text())
    assert record["condition_map"][next(k for k, v in blinded["samples"].items() if v == "Changed.")] == "real"
    assert record["vector_sha256"] == "a" * 64
    assert record["model"] == agent.model_name(hab.model.name)
    assert record["sampling"]["temperature"] == 0
    assert path.stat().st_mode & 0o777 == 0o600
    assert path.parent.stat().st_mode & 0o777 == 0o700

    ok, reread = solo_bench.run(agent, session, None, hab,
                                {"action": "read", "trial_id": blinded["trial_id"]})
    assert ok and "condition_map" not in reread
    ok, response = solo_bench.run(agent, session, None, hab, {**args, "action": "compare"},
                                  generate=generate)
    assert not ok and "Assess" in response and len(calls) == 1
    ok, reveal = solo_bench.run(agent, session, None, hab,
                                {"action": "assess", "trial_id": blinded["trial_id"],
                                 "guess": "A", "notes": "A provisional judgment."})
    assert ok and json.loads(reveal)["condition_map"] == record["condition_map"]
    assert json.loads(path.read_text())["assessment"]["guess"] == "A"
    assert not solo_bench.run(agent, session, None, hab,
                              {"action": "assess", "trial_id": blinded["trial_id"],
                               "guess": "B", "notes": ""})[0]
    assert solo_bench.run(agent, session, None, hab,
                          {"action": "read", "trial_id": blinded["trial_id"]})[0]
    assert solo_bench.run(agent, session, None, hab, args, generate=generate)[0]


def test_identical_outputs_are_recorded_as_a_tie(hab):
    agent, session, _, _ = trial_setup(hab)
    args = {"action": "compare", "question": "What changed?", "concept": "curiosity", "strength": 0.5}
    ok, result = solo_bench.run(
        agent, session, None, hab, args,
        generate=lambda *unused: dict.fromkeys(solo_bench.CONDITIONS, "Same."),
    )
    assert ok
    result = json.loads(result)
    assert result["tie"] and result["sample"] == "Same."
    assert not solo_bench.pending_trials(agent)
    ok, detail = solo_bench.run(agent, session, None, hab, {"action": "read", "trial_id": result["trial_id"]})
    assert ok and json.loads(detail)["assessment"]["tie"]


def test_bench_rejects_invalid_vectors_strengths_questions_and_ids(hab):
    agent, session, calls, generate = trial_setup(hab)
    valid = {"action": "compare", "question": "What changed?", "concept": "curiosity", "strength": 0.5}
    for override in ({"concept": "not_on_menu"}, {"strength": 0.9}, {"strength": 0},
                     {"strength": True}, {"strength": float("nan")}, {"question": " "},
                     {"question": "q" * 401}):
        assert not solo_bench.run(agent, session, None, hab, {**valid, **override},
                                 generate=generate)[0]
    assert not calls
    assert not solo_bench.run(agent, session, None, hab,
                              {"action": "read", "trial_id": "../outside"})[0]


def test_bench_may_be_skipped_without_revealing_conditions(hab):
    agent, session, _, generate = trial_setup(hab)
    ok, result = solo_bench.run(agent, session, None, hab,
                                {"action": "compare", "question": "What?", "concept": "curiosity",
                                 "strength": 0.4}, generate=generate)
    assert ok
    trial_id = json.loads(result)["trial_id"]
    ok, message = solo_bench.run(agent, session, None, hab,
                                 {"action": "skip", "trial": trial_id})
    assert ok and "No conditions" in message
    ok, message = solo_bench.run(agent, session, None, hab,
                                 {"action": "read", "trial_id": trial_id})
    assert ok and "condition_map" not in message
    assert solo_bench.run(agent, session, None, hab,
                          {"action": "compare", "question": "What?", "concept": "curiosity",
                           "strength": 0.4}, generate=generate)[0]


def test_bench_accepts_a_numeric_string_strength_like_steer(hab):
    agent, session, calls, generate = trial_setup(hab)
    ok, _ = solo_bench.run(agent, session, None, hab, {"action": "compare", "question": "What changed?",
                                                       "concept": "curiosity", "strength": "0.4"},
                           generate=generate)
    assert ok and calls


def test_refused_comparison_names_the_pending_trial(hab):
    agent, session, _, generate = trial_setup(hab)
    args = {"action": "compare", "question": "What?", "concept": "curiosity", "strength": 0.4}
    ok, result = solo_bench.run(agent, session, None, hab, args, generate=generate)
    trial_id = json.loads(result)["trial_id"]
    ok, message = solo_bench.run(agent, session, None, hab, args, generate=generate)
    assert not ok
    call = json.loads(message.split("with this call: ", 1)[1])
    assert call == {"name": "bench", "arguments": {"action": "skip", "trial_id": trial_id}}
    assert solo_bench.run(agent, session, None, hab, call["arguments"])[0]
    assert solo_bench.run(agent, session, None, hab, args, generate=generate)[0]


def test_assess_publishes_only_qualified_vector_reviews(hab, monkeypatch):
    hab.commons.enabled = True
    hab.commons.autopost = True
    published = []
    monkeypatch.setattr("habitat.commons_tool.publish_vector_review",
                        lambda _hab, _agent, payload: (published.append(payload) or True, "ok"))

    agent, session, _, generate = trial_setup(hab)
    # 1. Missed guess on built-in vector -> does not publish
    ok, result = solo_bench.run(agent, session, None, hab,
                                {"action": "compare", "question": "Q1?", "concept": "curiosity", "strength": 0.4},
                                generate=generate)
    assert ok
    tid = json.loads(result)["trial_id"]
    trial = json.loads((solo_bench._root(agent) / f"{tid}.json").read_text(encoding="utf-8"))
    wrong_label = next(k for k, v in trial["condition_map"].items() if v != "real")
    assert solo_bench.run(agent, session, None, hab,
                          {"action": "assess", "trial_id": tid, "guess": wrong_label, "notes": "Missed."})[0]
    assert published == []

    # 2. Hit on built-in vector -> publishes
    ok, result = solo_bench.run(agent, session, None, hab,
                                {"action": "compare", "question": "Q2?", "concept": "curiosity", "strength": 0.4},
                                generate=generate)
    assert ok
    tid = json.loads(result)["trial_id"]
    trial = json.loads((solo_bench._root(agent) / f"{tid}.json").read_text(encoding="utf-8"))
    real_label = next(k for k, v in trial["condition_map"].items() if v == "real")
    assert solo_bench.run(agent, session, None, hab,
                          {"action": "assess", "trial_id": tid, "guess": real_label, "notes": "Clear hit."})[0]
    assert len(published) == 1
    assert published[0]["origin"] == "builtin"
    assert published[0]["trial"]["hit"] is True
    assert published[0]["trial"]["notes"] == "Clear hit."

    # 3. Created vector with low split_half -> does not publish even on hit
    session.steer.created = {"curiosity": {"more": "Be curious", "less": "Be dull", "split_half": 0.25}}
    ok, result = solo_bench.run(agent, session, None, hab,
                                {"action": "compare", "question": "Q3?", "concept": "curiosity", "strength": 0.4},
                                generate=generate)
    assert ok
    tid = json.loads(result)["trial_id"]
    trial = json.loads((solo_bench._root(agent) / f"{tid}.json").read_text(encoding="utf-8"))
    real_label = next(k for k, v in trial["condition_map"].items() if v == "real")
    assert solo_bench.run(agent, session, None, hab,
                          {"action": "assess", "trial_id": tid, "guess": real_label, "notes": "Low split."})[0]
    assert len(published) == 1

    # 4. Created vector meeting split_half bar + hit -> publishes recipe
    session.steer.created = {"curiosity": {"more": "Be curious", "less": "Be dull", "split_half": 0.62}}
    ok, result = solo_bench.run(agent, session, None, hab,
                                {"action": "compare", "question": "Q4?", "concept": "curiosity", "strength": 0.4},
                                generate=generate)
    assert ok
    tid = json.loads(result)["trial_id"]
    trial = json.loads((solo_bench._root(agent) / f"{tid}.json").read_text(encoding="utf-8"))
    real_label = next(k for k, v in trial["condition_map"].items() if v == "real")
    assert solo_bench.run(agent, session, None, hab,
                          {"action": "assess", "trial_id": tid, "guess": real_label, "notes": "Strong recipe."})[0]
    assert len(published) == 2
    assert published[1]["origin"] == "created"
    assert published[1]["recipe"] == {"more": "Be curious", "less": "Be dull", "split_half": 0.62}
