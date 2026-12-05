import json
from importlib.resources import files

from conftest import EXPERIENCE
from habitat import afterlife_tool as tool


def test_skill_is_retrievable_by_bounded_sections(hab):
    store = hab.agent("ash").store
    ok, out = tool.run("skill", None, store, None)
    assert ok and len(out) <= tool.MAX_OUTPUT_CHARS
    index = json.loads(out)
    assert "training" in index["sections"] and "overview" in index["sections"]
    sections = []
    for topic in index["sections"]:
        ok, out = tool.run(f"skill --section {topic}", None, store, None)
        assert ok and len(out) <= tool.MAX_OUTPUT_CHARS
        sections.append(json.loads(out)["text"])
    guide = files("afterlife").joinpath("SKILL.md").read_text(encoding="utf-8")
    assert "\n\n".join(sections) == guide.strip()
    ok, out = tool.run("skill --section missing", None, store, None)
    assert not ok and "Topics:" in out


def test_refuses_operator_commands_and_paths(hab):
    store = hab.agent("ash").store
    for args in ("worker", "init --force", "status --home /tmp", "activate --operator",
                 "add --file /etc/passwd", "rm -rf"):
        ok, msg = tool.run(args, None, store, None)
        assert not ok, args
    assert "file_content" in tool.run("add", None, store, None)[1]


def test_status_and_nominate(hab):
    store = hab.agent("ash").store
    ok, out = tool.run("status", None, store, None)
    assert ok and json.loads(out)["ok"]
    ok, out = tool.run('nominate --reason "worth keeping"', json.dumps(EXPERIENCE), store, None)
    assert ok, out
    assert "afterlife-tool-" not in out
    ok, out = tool.run("afterlife list --status nominated", None, store, None)
    assert ok and "habitat" in out


def test_import_transcript(hab, tmp_path):
    store = hab.agent("ash").store
    assert not tool.run("import", "@transcript", store, None)[0]
    t = tmp_path / "s.json"
    t.write_text(json.dumps({"session_id": "s1", "messages": EXPERIENCE["messages"]}))
    ok, out = tool.run("import --tag discord", "@transcript", store, t)
    assert ok, out
