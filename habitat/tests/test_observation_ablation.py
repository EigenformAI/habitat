import json

from scripts.observation_ablation import context, entries, format_channel, recorded_case


def test_format_channel_marks_speakers_and_keeps_multiline_messages():
    observation = ("[2026-11-10 12:00 UTC] Scheduled check-in. New messages since your last check-in:\n"
                   "[12:01] ash: Let's look at moss.\nStill curious.\n"
                   "[12:02] Jen: A new question?")
    parsed = entries(observation)
    assert parsed == [("12:01", "ash", "Let's look at moss.\nStill curious."),
                      ("12:02", "Jen", "A new question?")]
    lines = format_channel(observation).splitlines()[2:]
    assert json.loads(lines[0])["kind"] == "bot"
    assert json.loads(lines[1])["kind"] == "human"
    assert json.loads(lines[1])["text"] == "A new question?"


def test_dedup_only_elides_bot_messages_across_observations():
    one = {"role": "user", "content": "check-in\n[12:01] ash: I repeat.\n[12:02] Jen: Also repeat."}
    two = {"role": "user", "content": "check-in\n[12:03] ash: I repeat.\n[12:04] Jen: Also repeat."}
    raw = context([one, two], "raw")
    assert raw == [one, two]
    typed = context([one, two], "typed")
    assert len(typed[1]["content"].splitlines()) == 4
    dedup = context([one, two], "typed_dedup")
    assert len(dedup[1]["content"].splitlines()) == 3
    assert '"kind": "human"' in dedup[1]["content"]


def test_recorded_case_uses_post_order_not_restarted_wake_counter(tmp_path):
    home = tmp_path / "agents" / "ash"
    (home / "logs").mkdir(parents=True)
    (home / "transcripts").mkdir()
    (home / "logs" / "ash-first.jsonl").write_text(
        json.dumps({"kind": "post", "wake": 1, "text": "old"}) + "\n"
        + json.dumps({"kind": "post", "wake": 1, "text": "new"}) + "\n")
    (home / "transcripts" / "ash-first.json").write_text(json.dumps({
        "messages": [{"role": "user", "content": "first"}, {"role": "assistant", "content": "old"},
                     {"role": "user", "content": "second"}, {"role": "assistant", "content": "new"}]}))
    _, prefix, actual = recorded_case(tmp_path, "ash", 2)
    assert prefix[-1]["content"] == "second" and actual == "new"
