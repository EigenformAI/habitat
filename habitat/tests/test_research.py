import json

from habitat import research


def run(root, args, agent="ash"):
    return research.run(root, args, agent=agent, model="Qwen/Qwen3-8B", session_id=f"{agent}-one",
                        wake=2, step=1, steering={"curiosity": 3.0})


FIELDS = {
    "action": "propose", "title": "A question", "question": "Does it change anything?",
    "observation": "I saw one different response.", "limitations": "Only one trial.",
    "next_test": "Compare against a sham run.",
}


def test_shared_ledger_round_trip_and_private_files(tmp_path):
    assert run(tmp_path, {"action": "list"}) == (True, '{"unverified_drafts": []}')
    ok, message = run(tmp_path, FIELDS)
    assert ok and "not published" in message
    files = list((tmp_path / "research" / "entries").glob("*.json"))
    assert len(files) == 1
    entry = json.loads(files[0].read_text())
    assert entry["evidence"]["steering"] == {"curiosity": 3.0}
    assert entry["status"] == "unreviewed"
    assert files[0].stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "research").stat().st_mode & 0o777 == 0o700
    assert entry["id"] in run(tmp_path, {"action": "list"}, agent="birch")[1]
    assert entry["title"] in run(tmp_path, {"action": "read", "entry_id": entry["id"]})[1]
    assert run(tmp_path, {"action": "comment", "entry_id": entry["id"], "text": "Needs a control."},
               agent="birch")[0]
    updated = json.loads(files[0].read_text())
    assert updated["comments"][0]["agent"] == "birch"


def test_invalid_proposals_and_ids_do_not_write(tmp_path):
    assert not run(tmp_path, {**FIELDS, "limitations": ""})[0]
    assert not run(tmp_path, {**FIELDS, "title": "x" * 121})[0]
    assert not run(tmp_path, {"action": "comment", "entry_id": "../secret", "text": "hi"})[0]
    assert not run(tmp_path, {"action": "read", "entry_id": "0" * 16})[0]
    assert not (tmp_path / "research").exists()
