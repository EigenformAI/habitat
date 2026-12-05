import json
from types import SimpleNamespace

import pytest

from habitat import artifacts, workspace


def test_artifact_is_an_opt_in_hash_checked_snapshot(hab, tmp_path):
    agent = hab.agents[0]
    agent.epoch = "study"
    session = SimpleNamespace(id="private-session", wakes=9, run_id="adapter-123")
    path = workspace.directory(agent, "study", create=True)
    workspace.write_file(path, "probe.py", "print(2 + 3)\n")
    workspace.write_file(path, "notes.txt", "do not export")
    save = {"action": "save", "workspace": "study", "files": ["probe.py"], "title": "Sum probe",
            "summary": "A reusable baseline", "reproduce": "python files/probe.py",
            "results": "Prints 5", "limitations": "Only tests one pair"}
    assert artifacts.run(agent, session, hab, save)[0]
    assert artifacts.run(agent, session, hab, save)[0]
    assert not artifacts.inventory(agent, submitted_only=True)
    [item] = artifacts.inventory(agent)
    artifact_id = item["artifact_id"]
    assert item["submitted"] is False
    assert not artifacts.inventory(hab.agents[1])
    assert artifacts.run(agent, session, hab, {"action": "list", "query": "REUSABLE"})[0]
    read = {"action": "read", "file": "probe.py", "artifact_id": artifact_id}
    workspace.write_file(path, "probe.py", "print('different')\n")
    assert artifacts.run(agent, session, hab, read) == (True, "print(2 + 3)\n")
    submit = {"action": "submit", "artifact_id": artifact_id}
    assert not artifacts.run(agent, session, hab, submit)[0]

    hab.lab.artifact_repo = "test/review"
    assert artifacts.run(agent, session, hab, submit)[0]
    assert artifacts.run(agent, session, hab, submit)[0]
    assert len(artifacts.inventory(agent, submitted_only=True)) == 1
    with pytest.raises(ValueError, match="No explicit submission"):
        artifacts.export(agent, artifact_id, "test/other", tmp_path)
    export = artifacts.export(agent, artifact_id, "test/review", tmp_path)
    assert workspace.read_file(export / "files", "probe.py") == "print(2 + 3)\n"
    assert not (export / "files" / "notes.txt").exists()
    manifest = json.loads((export / "artifact.json").read_text())
    assert "session" not in manifest and "block" not in manifest
    assert manifest["model"] == "test/model" and manifest["adapter"] == "adapter-123"

    private = agent.home / f"artifacts-{agent.epoch}" / artifact_id
    (private / "files" / "probe.py").write_text("changed after submission")
    assert not artifacts.run(agent, session, hab, read)[0]
    with pytest.raises(ValueError, match="does not match"):
        artifacts.export(agent, artifact_id, "test/review", tmp_path)
