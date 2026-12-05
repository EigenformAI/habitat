import json
from types import SimpleNamespace

from habitat import solo_library


def trial_setup(hab):
    agent = hab.agent("ash")
    agent.epoch = "private-bench"
    entry = SimpleNamespace(name="curiosity", layer=12)
    registry = SimpleNamespace(get=lambda name: entry if name == "curiosity" else None,
                               vector_sha256=lambda value: "a" * 64)
    session = SimpleNamespace(id="session-1", wakes=2, run_id=None,
                              steer=SimpleNamespace(registry=registry))
    return agent, session


def test_private_library_records_vector_version_and_is_retrievable_across_epochs(hab):
    agent, session = trial_setup(hab)
    note = {"action": "record", "concept": "curiosity", "note": "No conclusion; compare blind samples."}
    ok, response = solo_library.run(agent, session, hab, note)
    assert ok and "does not verify" in response
    folder = agent.home / "solo-library"
    files = list(folder.glob("*.json"))
    assert len(files) == 1 and files[0].stat().st_mode & 0o777 == 0o600
    record = json.loads(files[0].read_text())
    assert record["vector_sha256"] == "a" * 64 and record["model"] == agent.model_name(hab.model.name)
    assert folder.stat().st_mode & 0o777 == 0o700
    assert solo_library.run(agent, session, hab, note)[0]
    assert len(list(folder.glob("*.json"))) == 1
    agent.epoch = "next-private-epoch"
    ok, listing = solo_library.run(agent, session, hab, {"action": "list"})
    assert ok and json.loads(listing)["entries"][0]["entry_id"] == record["entry_id"]
    assert "No conclusion" not in listing
    ok, full = solo_library.run(agent, session, hab, {"action": "read", "entry_id": record["entry_id"]})
    assert ok and json.loads(full)["note"] == note["note"]


def test_library_rejects_mismatched_model_and_unrelated_bench_trials(hab):
    agent, session = trial_setup(hab)
    note = {"action": "record", "concept": "curiosity", "note": "A tentative note."}
    assert not solo_library.run(agent, session, hab, {**note, "trial_id": "../outside"})[0]
    folder = agent.home / "solo-bench" / agent.epoch
    folder.mkdir(parents=True)
    trial_id = "a" * 32
    (folder / f"{trial_id}.json").write_text(json.dumps({
        "model": agent.model_name(hab.model.name), "vector_sha256": "b" * 64,
    }))
    assert not solo_library.run(agent, session, hab, {**note, "trial_id": trial_id})[0]
    assert solo_library.run(agent, session, hab, note)[0]
    hab.agent("ash").model = "different/model"
    assert not solo_library.run(agent, session, hab,
                                {"action": "read", "entry_id": next((agent.home / "solo-library").glob("*.json")).stem})[0]
