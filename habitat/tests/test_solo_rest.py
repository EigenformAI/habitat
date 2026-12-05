import json
from types import SimpleNamespace

from habitat import solo_rest


def test_agent_can_choose_private_rest_and_resume_after_restart(hab):
    agent = hab.agent("birch")
    agent.epoch = "private-rest"
    session = SimpleNamespace(id="session", wakes=4)
    assert not solo_rest.run(agent, session, {"minutes": 0})[0]
    assert not solo_rest.run(agent, session, {"minutes": True})[0]
    assert not solo_rest.run(agent, session, {"minutes": 721})[0]
    assert not solo_rest.path(agent).exists()
    ok, response = solo_rest.run(agent, session, {"minutes": 60, "reason": "No new question."})
    assert ok and "preserved" in response
    assert 3500 < solo_rest.seconds_remaining(agent) <= 3600
    saved = json.loads(solo_rest.path(agent).read_text())
    assert saved["source"] == "agent" and saved["session_id"] == "session"
    assert solo_rest.path(agent).stat().st_mode & 0o777 == 0o600
    until = saved["until_utc"]
    solo_rest.pause(agent, session, 15, "shorter", "repetition")
    assert json.loads(solo_rest.path(agent).read_text())["until_utc"] == until


def test_repetition_guard_does_not_sleep_on_new_comparison_or_creation():
    rows = []
    for block in range(1, 4):
        rows.append({"kind": "solo", "block": block, "raw_output": "same", "modulo_calls": []})
        rows.append({"kind": "journal", "block": block, "tools": [], "modulo_calls": []})
    assert solo_rest.repeating_without_new_evidence(rows, turns=1)
    rows[3]["tools"].append({"name": "bench", "action": "compare", "ok": True})
    assert not solo_rest.repeating_without_new_evidence(rows, turns=1)
    rows[3]["tools"].clear()
    rows[3]["tools"].append({"name": "library", "action": "record", "ok": True, "new": True})
    assert not solo_rest.repeating_without_new_evidence(rows, turns=1)
    rows[3]["tools"].clear()
    rows[2]["modulo_calls"].append({"name": "create", "ok": True})
    assert not solo_rest.repeating_without_new_evidence(rows, turns=1)
    rows[2]["modulo_calls"].clear()
    rows[4]["raw_output"] = "different"
    assert not solo_rest.repeating_without_new_evidence(rows, turns=1)
