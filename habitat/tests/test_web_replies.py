"""Exercise only the local room. No downloads, external calls or GPU required."""
import asyncio
import json
from threading import Event

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from habitat.gpu import ModelHost
from habitat.web import WebHabitat, create_app


def fixture(hab):
    hab.commons.enabled = False
    hab.training.enabled = False
    return WebHabitat(hab, host=ModelHost(hab.model.name, loader=lambda: (None, None)))


def test_two_agents_and_consecutive_mentions_resume_once(hab, monkeypatch):
    web = fixture(hab)
    a, b = [agent.name for agent in hab.agents]
    first = web.room.append("operator", "one", "operator", targets=[a, b])
    second = web.room.append("operator", "two", "operator", targets=[a])
    web.room.append(a, "completed", reply_to=first.id)
    web = fixture(hab)
    assert [w["name"] for w in web.progress()["waiting"]] == [b, a]
    for mind in web.minds.values():
        monkeypatch.setattr(mind, "quick_reply", lambda *_: "done")
    web._drain_quick_replies()
    restored = fixture(hab)
    assert not restored.progress()["waiting"]
    assert [(m.author, m.reply_to) for m in restored.room.messages[2:]] == [
        (a, first.id), (b, first.id), (a, second.id)]
    assert all(json.loads(s) for s in restored.room.path.read_text().splitlines())


def test_reply_yields_research_without_parallel_model_access(hab, monkeypatch):
    async def exercise():
        web = fixture(hab)
        web.loop = asyncio.get_running_loop()
        first, second = hab.agents
        research = Event()
        resume = Event()
        order = []

        def block(*args, **kwargs):
            research.set()
            assert resume.wait(5)
            web._before_forward(None, ())
            order.append("unwanted partial turn")

        monkeypatch.setattr(web.minds[first.name], "block", block)
        monkeypatch.setattr(web.minds[second.name], "quick_reply", lambda *args: order.append("reply") or "Done")
        try:
            task = asyncio.create_task(web._wake_once(first, "test"))
            assert await asyncio.to_thread(research.wait, 5)
            msg = web.room.append("operator", "one", "operator", targets=[second.name])
            web._enqueue(second.name, msg)
            web._schedule_replies()
            assert not order
            resume.set()
            await task
            if web._reply_task:
                await web._reply_task
            assert order == ["reply"]
            assert web.room.messages[-1].reply_to == msg.id
        finally:
            resume.set()
            web.stop_background()
    asyncio.run(exercise())


@pytest.mark.parametrize("empty", [True, False])
def test_failed_generation_retries_and_manual_retry_is_idempotent(hab, monkeypatch, caplog, empty):
    web = fixture(hab)
    name = hab.agents[0].name
    calls = []

    def fail(*args):
        calls.append(True)
        if empty:
            return "  "
        raise RuntimeError("sensitive-fixture")

    monkeypatch.setattr(web.minds[name], "quick_reply", fail)
    msg = web.room.append("operator", "sensitive-fixture", "operator", targets=[name])
    web._enqueue(name, msg)
    web._drain_quick_replies()
    assert len(calls) == 2
    assert "sensitive-fixture" not in caplog.text
    restarted = fixture(hab)
    assert restarted.progress()["failed"] == [{"id": msg.id, "name": name}]
    monkeypatch.setattr(restarted.minds[name], "quick_reply", lambda *args: "done")
    with TestClient(create_app(restarted)) as client:
        for _ in range(2):
            assert client.post(f"/api/retry/{msg.id}/{name}").status_code == 200
        for _ in range(200):
            if len(restarted.room.messages) == 2:
                break
            Event().wait(.01)
        assert [m.reply_to for m in restarted.room.messages] == [None, msg.id]
    assert not fixture(hab).progress()["failed"]


def test_stop_leaves_the_interrupted_request_pending(hab, monkeypatch):
    web = fixture(hab)
    name = hab.agents[0].name
    message = web.room.append("operator", "one", "operator", targets=[name])
    web._enqueue(name, message)

    def interrupt(*_):
        web.stopping.set()
        web._before_forward(None, ())
        return "partial"

    monkeypatch.setattr(web.minds[name], "quick_reply", interrupt)
    with pytest.raises(asyncio.CancelledError):
        web._drain_quick_replies()
    reopened = fixture(hab)
    assert [r["id"] for r in reopened.progress()["waiting"]] == [message.id]
    assert len(reopened.room.messages) == 1
    assert reopened.room.path.read_bytes().endswith(b"\n")
