import json
import os

import pytest

from habitat import solo_bench, workspace


def run(agent, action, **args):
    return workspace.run(agent, args.pop("image", ""), {"action": action, "workspace": "study", **args})


def test_workspace_is_private_to_agent_and_epoch(hab):
    ash, birch = hab.agents
    ash.epoch = birch.epoch = "private"
    assert run(ash, "write", file="notes.txt", text="private input")[0]
    assert run(ash, "read", file="notes.txt") == (True, "private input")
    assert run(birch, "list") == (True, "[]")
    assert not run(birch, "read", file="notes.txt")[0]
    path = workspace.directory(ash, "study")
    assert not run(ash, "read", file="../../notes.txt")[0]
    assert not run(ash, "write", file="large.txt", text="é" * workspace.FILE_BYTES)[0]
    assert not run(ash, "run", file="script.py")[0]
    (path / "link.txt").symlink_to(path / "notes.txt")
    assert not run(ash, "read", file="link.txt")[0]
    (path.parent / "redirect").symlink_to(path, target_is_directory=True)
    assert not workspace.run(ash, "", {"action": "list", "workspace": "redirect"})[0]
    ash.epoch = "next"
    assert run(ash, "list") == (True, "[]")


def test_run_copies_selected_outputs_but_never_updates_inputs(hab, monkeypatch):
    agent = hab.agents[0]
    assert run(agent, "write", file="script.py", text="print(5)")[0]
    assert not run(agent, "run", image="configured", file="script.py", output_files=["script.py"])[0]

    def execute(image, request):
        assert image == "configured"
        assert request == {"file": "script.py", "files": {"script.py": "print(5)"}, "output_files": ["out.txt"]}
        return {"exit_code": 3, "timed_out": False, "stdout": "5\n", "stderr": "error\n",
                "files": {"out.txt": "result"}}

    monkeypatch.setattr(workspace, "sandbox", execute)
    ok, output = run(agent, "run", image="configured", file="script.py", output_files=["out.txt"])
    assert ok and json.loads(output) == {"exit_code": 3, "timed_out": False,
                                        "stdout": "5\n", "stderr": "error\n", "output_files": ["out.txt"]}
    assert run(agent, "read", file="out.txt") == (True, "result")
    assert run(agent, "read", file="script.py") == (True, "print(5)")


def test_export_never_reveals_pending_or_declined_bench(hab):
    ash, birch = hab.agents
    trial_id = "a" * 32
    path = solo_bench._path(ash, trial_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    trial = dict.fromkeys(("model", "adapter", "vector", "vector_sha256", "layer", "strength", "question",
                           "protocol", "sampling", "samples"))
    trial.update(trial_id=trial_id, condition_map={"A": "real"}, session_id="private", assessment=None)

    for assessment in (None, {"declined": True}, {"guess": "A"}):
        trial["assessment"] = assessment
        path.write_text(json.dumps(trial))
        assert not run(birch, "export_bench", file="trial.json", trial_id=trial_id)[0]
        ok, msg = run(ash, "export_bench", file="trial.json", trial_id=trial_id)
        assert ok is (assessment == {"guess": "A"})
        if not ok:
            assert "Blinding is still in effect" in msg
    _, exported = run(ash, "read", file="trial.json")
    assert json.loads(exported)["condition_map"] == {"A": "real"}
    assert "session_id" not in exported


@pytest.fixture
def image():
    value = os.getenv("HABITAT_TEST_SANDBOX_IMAGE")
    if not value:
        pytest.skip("Set HABITAT_TEST_SANDBOX_IMAGE to a preloaded image ID to exercise real Podman.")
    return value


def test_real_sandbox_captures_outputs_and_isolates_host(image, monkeypatch, tmp_path):
    monkeypatch.setenv("HABITAT_TEST_SECRET", "placeholder")
    host_only = tmp_path / "host.txt"
    host_only.write_text("host-only")
    code = f"""
import os, sys
assert "HABITAT_TEST_SECRET" not in os.environ
assert not os.path.exists({str(host_only)!r})
assert list(os.listdir("/sys/class/net")) == ["lo"]
assert os.getuid() != 0
print("ok")
print("detail", file=sys.stderr)
with open("out.txt", "w") as f:
    f.write("result")
sys.exit(3)
"""
    result = workspace.sandbox(image, {"file": "job.py", "files": {"job.py": code}, "output_files": ["out.txt"]})
    assert result == {"exit_code": 3, "timed_out": False, "stdout": "ok\n",
                      "stderr": "detail\n", "files": {"out.txt": "result"}}


def test_real_sandbox_enforces_deadline(image):
    result = workspace.sandbox(image, {"file": "job.py", "files": {"job.py": "import time; time.sleep(60)"},
                                       "output_files": []})
    assert result["exit_code"] is None and result["timed_out"]
