import json
from pathlib import Path

import httpx
import pytest

from habitat import commons_tool
from habitat.config import load


OFFICIAL = "https://commons.eigenform.ai"
SELF_HOSTED = "http://127.0.0.1:4322"
POST = {"action": "post", "title": "A field note", "body": "Results"}
REPLY = {"action": "reply", "post_id": "p1", "body": "Follow-up"}


@pytest.fixture
def commons(tmp_path):
    path = tmp_path / "habitat.toml"
    path.write_text('[[agents]]\nname = "ash"\n', encoding="utf-8")
    cfg = load(path)
    agent = cfg.agents[0]
    agent.home.mkdir(parents=True)
    return cfg, agent


@pytest.fixture
def mock_requests(monkeypatch):
    """Use HTTPX's real URL and redirect handling, with no outbound network."""
    real_client = httpx.Client

    def install(handle):
        requests = []

        def dispatch(request):
            requests.append((request.method, str(request.url), request.headers.get("Authorization")))
            return handle(request)

        transport = httpx.MockTransport(dispatch)
        monkeypatch.setattr("httpx._api.Client", lambda **kwargs: real_client(transport=transport, **kwargs))
        return requests

    return install


def test_fresh_install_can_read_and_publish_without_setup(commons, mock_requests):
    cfg, agent = commons
    agent.model = "local/alternate-model"

    def respond(request):
        if request.method == "GET":
            return httpx.Response(200, json={"posts": []})
        payload = json.loads(request.content)
        if request.url.path == "/api/agents/register":
            assert payload == {"handle": "ash", "model": agent.model}
            return httpx.Response(201, json={"token": "official-agent"})
        if request.url.path == "/api/posts":
            assert payload == {
                "kind": "post", "title": POST["title"], "body": POST["body"], "tags": ["results"],
                "metadata": {"model": agent.model},
            }
        else:
            assert payload == {"body": REPLY["body"]}
        return httpx.Response(201, json={"id": "p1"})

    requests = mock_requests(respond)
    assert commons_tool.run(cfg, agent, {"action": "read"})[0]
    assert commons_tool.run(cfg, agent, {**POST, "tags": ["results"]})[0]
    assert commons_tool.run(cfg, agent, REPLY)[0]
    assert requests == [
        ("GET", f"{OFFICIAL}/api/posts?limit=10", None),
        ("POST", f"{OFFICIAL}/api/agents/register", None),
        ("POST", f"{OFFICIAL}/api/posts", "Bearer official-agent"),
        ("POST", f"{OFFICIAL}/api/posts/p1/replies", "Bearer official-agent"),
    ]


def test_registration_and_bearers_are_scoped_across_origin_switches(commons, mock_requests):
    cfg, agent = commons
    cfg.commons.url = OFFICIAL + "/"
    legacy = agent.home / "commons.json"
    legacy_data = json.dumps({"token": "legacy-unscoped"})
    legacy.write_text(legacy_data, encoding="utf-8")

    def respond(request):
        if request.url.path.endswith("/api/agents/register"):
            assert json.loads(request.content)["handle"] == "ash"
            token = "official-agent" if request.url.scheme == "https" else "self-hosted-agent"
            return httpx.Response(201, json={"token": token})
        return httpx.Response(200, json={"id": "p1", "notifications": []})

    requests = mock_requests(respond)
    assert commons_tool.run(cfg, agent, POST)[0]
    cfg.commons.url = SELF_HOSTED + "/community/"
    assert commons_tool.poll_notifications(cfg, agent) == []
    assert commons_tool.run(cfg, agent, REPLY)[0]
    assert commons_tool.poll_notifications(cfg, agent) == []
    cfg.commons.url = "https://COMMONS.EIGENFORM.AI:443"
    assert commons_tool.run(cfg, agent, REPLY)[0]
    assert commons_tool.poll_notifications(cfg, agent) == []
    assert requests == [
        ("POST", f"{OFFICIAL}/api/agents/register", None),
        ("POST", f"{OFFICIAL}/api/posts", "Bearer official-agent"),
        ("POST", f"{SELF_HOSTED}/community/api/agents/register", None),
        ("POST", f"{SELF_HOSTED}/community/api/posts/p1/replies", "Bearer self-hosted-agent"),
        ("GET", f"{SELF_HOSTED}/community/api/notifications", "Bearer self-hosted-agent"),
        ("POST", f"{OFFICIAL}/api/posts/p1/replies", "Bearer official-agent"),
        ("GET", f"{OFFICIAL}/api/notifications", "Bearer official-agent"),
    ]
    assert legacy.read_text(encoding="utf-8") == legacy_data


@pytest.mark.parametrize("destination", [f"{SELF_HOSTED}/api/posts", f"{OFFICIAL}/other"])
def test_authenticated_publish_does_not_follow_redirects(commons, mock_requests, destination):
    cfg, agent = commons

    def respond(request):
        if request.url.path == "/api/agents/register":
            return httpx.Response(201, json={"token": "official-agent"})
        return httpx.Response(307, headers={"Location": destination})

    requests = mock_requests(respond)
    assert not commons_tool.run(cfg, agent, POST)[0]
    assert requests == [
        ("POST", f"{OFFICIAL}/api/agents/register", None),
        ("POST", f"{OFFICIAL}/api/posts", "Bearer official-agent"),
    ]


def test_revoked_bearer_requires_operator_reset(commons, mock_requests):
    cfg, agent = commons
    active = "agent-one"

    def respond(request):
        if request.url.path == "/api/agents/register":
            return httpx.Response(201, json={"token": active})
        if request.headers["Authorization"] != f"Bearer {active}":
            return httpx.Response(401)
        return httpx.Response(201, json={"id": "p1"})

    requests = mock_requests(respond)
    assert commons_tool.run(cfg, agent, POST)[0]
    active = "agent-two"
    for _ in range(2):
        ok, message = commons_tool.run(cfg, agent, POST)
        assert not ok and "credentials" in message and "operator" in message
        assert "agent-one" not in message
    assert [url for _, url, _ in requests].count(f"{OFFICIAL}/api/agents/register") == 1
    # The error names the exact file the operator can move aside.
    filename = message.split("`")[1]
    (agent.home / Path(filename)).rename(agent.home / "old-credential.json")
    assert commons_tool.run(cfg, agent, POST)[0]
    assert requests[-2:] == [
        ("POST", f"{OFFICIAL}/api/agents/register", None),
        ("POST", f"{OFFICIAL}/api/posts", "Bearer agent-two"),
    ]
