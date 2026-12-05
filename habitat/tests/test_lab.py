import json
import subprocess
from datetime import datetime, timedelta, timezone

from habitat import lab, research
from habitat.config import LabConfig


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True,
                          capture_output=True, text=True).stdout.strip()


def notebook(tmp_path):
    remote, repo = tmp_path / "remote.git", tmp_path / "notebook"
    subprocess.run(["git", "init", "--bare", str(remote)], check=True, capture_output=True)
    subprocess.run(["git", "clone", str(remote), str(repo)], check=True, capture_output=True)
    for directory in ("shared", "agents/ash", "agents/birch"):
        folder = repo / directory
        folder.mkdir(parents=True)
        (folder / "README.md").write_text("Private working notes.\n")
    git(repo, "add", ".")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-m", "Initial notebook")
    git(repo, "push", "origin", "HEAD:main")
    git(repo, "checkout", "-B", "main")
    git(remote, "symbolic-ref", "HEAD", "refs/heads/main")
    git(repo, "fetch", "origin")
    return LabConfig(repo=str(repo), remote=str(remote), allow_public_publish=True), repo


def propose(root, agent="ash"):
    ok, _ = research.run(
        root, {"action": "propose", "title": "Test", "question": "What happened?",
               "observation": "One changed output.", "limitations": "No control.",
               "next_test": "Run a sham condition."}, agent=agent, model="test/model",
        session_id=f"{agent}-session", wake=2, step=1, steering={"curiosity": 3.0})
    assert ok
    entry = next((root / "research" / "entries").glob("*.json"))
    return json.loads(entry.read_text())["id"]


def pin(root, config, entry_id, agent="ash", audience="shared", **overrides):
    args = {"action": "pin", "entry_id": entry_id, "audience": audience,
            "title": "A provisional finding", "summary": "The response changed once.",
            "limitations": "No control was run.", **overrides}
    return research.run(root, args, agent=agent, model="test/model",
                        session_id=f"{agent}-session", wake=2, step=2,
                        steering={}, lab_config=config,
                        public_since_id=int((datetime.now(timezone.utc).timestamp() - 3600 -
                                             1420070400) * 1000) << 22)


def test_private_pin_selects_only_new_summary_and_provenance(tmp_path):
    config, repo = notebook(tmp_path)
    entry_id = propose(tmp_path)
    assert pin(tmp_path, config, entry_id, method="One steered turn.", next_test="Try a sham.")[0]
    note = json.loads((repo / "shared" / f"{entry_id}.json").read_text())
    assert note["summary"] == "The response changed once."
    assert note["method"] == "One steered turn." and note["next_test"] == "Try a sham."
    assert note["status"] == "unverified"
    assert note["evidence"]["model"] == "test/model"
    assert note["source_entry_id"] == entry_id
    assert "observation" not in note and "comments" not in note
    assert git(repo, "rev-list", "--count", "origin/main..main") == "0"
    assert not pin(tmp_path, config, entry_id)[0]
    assert not pin(tmp_path, config, entry_id, audience="self")[0]
    assert lab.pending(config, "birch", set())[1] == [f"shared/{entry_id}.json"]
    assert entry_id in lab.browse(config, "birch")[1]
    assert "The response changed once." in lab.browse(config, "birch", entry_id)[1]


def test_only_author_can_pin_and_private_content_is_rejected(tmp_path):
    config, repo = notebook(tmp_path)
    entry_id = propose(tmp_path)
    assert not pin(tmp_path, config, entry_id, agent="birch")[0]
    assert not pin(tmp_path, config, entry_id, summary="https://discord.com/private")[0]
    assert not pin(tmp_path, config, entry_id, title="contact a@b.com")[0]
    assert not list((repo / "shared").glob("*.json"))


def test_wrong_origin_cannot_receive_notes(tmp_path):
    config, repo = notebook(tmp_path)
    entry_id = propose(tmp_path)
    config.remote = "git@github.com:somewhere-else/public.git"
    assert not pin(tmp_path, config, entry_id)[0]
    assert not list((repo / "shared").glob("*.json"))
    assert lab.pending(config, "birch", set()) == ("", [])


def test_public_publish_requires_explicit_operator_opt_in(tmp_path):
    config, repo = notebook(tmp_path)
    entry_id = propose(tmp_path)
    config.allow_public_publish = False
    assert pin(tmp_path, config, entry_id) == (False, "Public lab publishing is disabled by the operator.")
    assert not list((repo / "shared").glob("*.json"))


def test_terminal_mind_cannot_publish_from_live_config(hab):
    from modulo.agent import ToolCall
    from test_mind import mind_with

    config, repo = notebook(hab.root)
    hab.lab = config
    hab.discord.public_since_id = int((datetime.now(timezone.utc).timestamp() - 3600 -
                                       1420070400) * 1000) << 22
    entry_id = propose(hab.root)
    args = {"action": "pin", "entry_id": entry_id, "audience": "shared",
            "title": "Test", "summary": "One technical observation.",
            "limitations": "No controls."}
    mind, _ = mind_with(hab, [
        ("", [ToolCall("research", args, "<tool_call>research</tool_call>")], []),
        ("(pass)", [], []),
    ])
    mind.wake("Terminal check-in", "terminal")
    assert not list((repo / "shared").glob("*.json"))
    rows = [json.loads(line) for line in (hab.agent("ash").home / "logs" /
            f"{mind.session.id}.jsonl").read_text().splitlines()]
    assert not rows[0]["afterlife_calls"][0]["ok"]


def test_old_private_drafts_cannot_be_pinned_after_public_boundary(tmp_path):
    config, repo = notebook(tmp_path)
    entry_id = propose(tmp_path)
    after_draft = int((datetime.now(timezone.utc).timestamp() + 3600 - 1420070400) * 1000) << 22
    ok, message = research.run(tmp_path, {"action": "pin", "entry_id": entry_id, "audience": "shared",
                                          "title": "Test", "summary": "One observation.",
                                          "limitations": "No control."},
                               agent="ash", model="test/model", session_id="ash-session",
                               wake=2, step=2, steering={}, lab_config=config, public_since_id=after_draft)
    assert not ok and "predates" in message
    assert not list((repo / "shared").glob("*.json"))
    def old(action):
        return research.run(tmp_path, {"action": action, "entry_id": entry_id, "text": "old comment"},
                            agent="ash", model="test/model", session_id="ash-session",
                            wake=3, step=1, steering={}, lab_config=config,
                            public_since_id=after_draft)
    assert entry_id not in old("list")[1]
    assert not old("read")[0] and not old("comment")[0]


def test_oversized_provenance_cannot_publish_undeliverable_note(tmp_path):
    config, repo = notebook(tmp_path)
    entry_id = propose(tmp_path)
    source = tmp_path / "research" / "entries" / f"{entry_id}.json"
    data = json.loads(source.read_text())
    data["evidence"]["steering"] = {"large": "x" * 2400}
    source.write_text(json.dumps(data))
    ok, message = pin(tmp_path, config, entry_id)
    assert not ok and "too long" in message
    assert not list((repo / "shared").glob("*.json"))


def test_failed_push_does_not_claim_publication_or_deliver(tmp_path, monkeypatch):
    config, repo = notebook(tmp_path)
    entry_id = propose(tmp_path)
    original = lab._git

    def failed_push(path, *args):
        if args[0] == "push":
            raise lab.LabError("test failure")
        return original(path, *args)

    monkeypatch.setattr(lab, "_git", failed_push)
    ok, message = pin(tmp_path, config, entry_id)
    assert not ok and "not published" in message
    assert git(repo, "rev-list", "--count", "origin/main..main") == "1"
    assert lab.pending(config, "birch", set()) == ("", [])
    monkeypatch.setattr(lab, "_git", original)
    assert lab.recap(config, "birch", read_only=True) == ""
    assert not lab.browse(config, "birch", entry_id, read_only=True)[0]
    assert git(repo, "rev-list", "--count", "origin/main..main") == "1"
    assert lab.pending(config, "birch", set())[1] == [f"shared/{entry_id}.json"]


def test_published_symlink_cannot_expose_local_files(tmp_path):
    config, repo = notebook(tmp_path)
    secret = tmp_path / "private.txt"
    secret.write_text("sensitive local material")
    entry_id = "a" * 16
    (repo / "shared" / f"{entry_id}.json").symlink_to(secret)
    git(repo, "add", ".")
    git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
        "commit", "-m", "Untrusted symlink")
    git(repo, "push", "origin", "main")
    assert lab.pending(config, "ash", set()) == ("", [])
    assert not lab.browse(config, "ash", entry_id)[0]


def test_self_notes_not_delivered_to_peers_and_backlog_is_bounded(tmp_path):
    config, _ = notebook(tmp_path)
    entry_id = propose(tmp_path)
    assert pin(tmp_path, config, entry_id, audience="self")[0]
    assert lab.pending(config, "birch", set()) == ("", [])
    assert lab.browse(config, "birch", entry_id)[0]  # public notes can be sought out by peers
    note, ids = lab.pending(config, "ash", set())
    assert entry_id in note and ids == [f"agents/ash/{entry_id}.json"]
    assert lab.pending(config, "ash", set(ids)) == ("", [])
    for i in range(5):
        entry_id = propose_new(tmp_path, i)
        assert pin(tmp_path, config, entry_id, summary="Finding " + "x" * 420)[0]
    delivered = set(ids)
    for _ in range(6):
        text, fresh = lab.pending(config, "ash", delivered)
        if not fresh:
            break
        assert len(text) <= lab.MAX_DELIVERY_CHARS
        delivered.update(fresh)
    assert len(delivered) == 6


def test_mind_delivers_shared_note_once_across_restart(hab):
    from test_mind import mind_with

    config, _ = notebook(hab.root)
    hab.lab = config
    entry_id = propose(hab.root)
    assert pin(hab.root, config, entry_id)[0]
    ash, steers = mind_with(hab, [("(pass)", [], [])])
    ash.wake("Discord check-in", "general")
    assert "The response changed once." in steers[0].seen[0][0][-1]["content"]
    assert f"shared/{entry_id}.json" in ash.session.lab_delivered
    again, steers = mind_with(hab, [("(pass)", [], [])])
    again.wake("Next check-in", "general")
    assert "The response changed once." not in steers[0].seen[0][0][-1]["content"]
    birch, steers = mind_with(hab, [("(pass)", [], [])], name="birch")
    birch.wake("Next check-in", "general")
    assert "The response changed once." in steers[0].seen[0][0][-1]["content"]
    again.session.started -= timedelta(hours=2)
    again._save_transcript()
    again.wake("After session boundary", "general")
    assert f"shared/{entry_id}.json" in again.session.lab_delivered
    assert entry_id in again.session.messages[-2]["content"] or entry_id in again.session.messages[-1]["content"]


def propose_new(root, index):
    before = set((root / "research" / "entries").glob("*.json"))
    research.run(root, {"action": "propose", "title": f"Test {index}",
                        "question": "What happened?", "observation": "A change.",
                        "limitations": "No control.", "next_test": "Run a sham."},
                 agent="ash", model="test/model", session_id="ash-session",
                 wake=index + 3, step=1, steering={})
    files = set((root / "research" / "entries").glob("*.json")) - before
    assert len(files) == 1
    return files.pop().stem
