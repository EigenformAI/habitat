import json
from types import SimpleNamespace

from habitat import solo_research


def test_literature_search_is_bounded_private_and_readable(hab):
    agent = hab.agent("ash")
    agent.epoch = "private-literature"
    seen = []

    def fetch(query):
        seen.append(query)
        return {"results": [
            {"id": "https://openalex.org/W123", "title": "A test paper",
             "publication_year": 2025, "doi": "https://doi.org/10.1/test",
             "abstract_inverted_index": {"A": [0], "test": [1], "abstract.": [2]}},
            {"id": "https://untrusted.example/private", "title": "Unsafe source"},
        ]}

    session = SimpleNamespace(id="session-1", wakes=3)
    ok, response = solo_research.run(agent, session, hab,
                                     {"action": "search", "query": "  activation steering "}, fetch=fetch)
    assert ok and seen == ["activation steering"]
    result = json.loads(response)
    assert len(result["results"]) == 1
    assert result["results"][0]["abstract_excerpt"] == "A test abstract."
    assert "untrusted.example" not in response.lower()
    search_id = result["search_id"]
    file = agent.home / "solo-literature" / agent.epoch / f"{search_id}.json"
    record = json.loads(file.read_text())
    assert record["query_sent_externally"] == "activation steering"
    assert record["model"] == agent.model_name(hab.model.name)
    assert file.stat().st_mode & 0o777 == 0o600
    assert file.parent.stat().st_mode & 0o777 == 0o700
    ok, read = solo_research.run(agent, session, hab, {
        "action": "read", "search_id": search_id, "result_index": 0})
    assert ok and "Untrusted external source" in read and "A test abstract." in read
    assert not solo_research.run(agent, session, hab, {
        "action": "read", "search_id": "../outside", "result_index": 0})[0]
    assert not solo_research.run(agent, session, hab, {
        "action": "read", "search_id": search_id, "result_index": True})[0]
    agent.model = "a/different-model"
    assert not solo_research.run(agent, session, hab, {
        "action": "read", "search_id": search_id, "result_index": 0})[0]


def test_literature_rejects_secrets_and_enforces_epoch_quota(hab, monkeypatch):
    agent = hab.agent("ash")
    agent.epoch = "private-literature"
    session = SimpleNamespace(id="session-1", wakes=1)
    seen = []

    def fetch(query):
        seen.append(query)
        return {"results": []}

    for query in ("a" * 121, "person@example.com", "https://private.example",
                  "sk-secretlong", "a\nb", " "):
        assert not solo_research.run(agent, session, hab,
                                     {"action": "search", "query": query}, fetch=fetch)[0]
    assert not seen
    monkeypatch.setattr(solo_research, "EPOCH_SEARCH_LIMIT", 2)
    assert solo_research.run(agent, session, hab, {"action": "search", "query": "activation"},
                             fetch=fetch)[0]
    assert solo_research.run(agent, session, hab, {"action": "search", "query": "steering"},
                             fetch=fetch)[0]
    assert not solo_research.run(agent, session, hab, {"action": "search", "query": "control"},
                                 fetch=fetch)[0]
    assert seen == ["activation", "steering"]


def test_literature_fetch_uses_single_fixed_https_origin_and_verified_ca(monkeypatch, tmp_path):
    bundle = tmp_path / "ca.pem"
    bundle.write_text("test CA")
    monkeypatch.setattr(solo_research.ssl, "get_default_verify_paths",
                        lambda: SimpleNamespace(cafile=str(bundle)))
    monkeypatch.setattr(solo_research.ssl, "create_default_context",
                        lambda **kwargs: SimpleNamespace(cafile=kwargs["cafile"]))
    requests = []

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, limit):
            assert limit == solo_research.RESPONSE_LIMIT + 1
            return b'{"results":[]}'

    class Opener:
        def open(self, request, timeout):
            requests.append((request.full_url, timeout))
            return Response()

    monkeypatch.setattr(solo_research.urllib.request, "build_opener",
                        lambda *handlers: Opener())
    assert solo_research._fetch("activation steering") == {"results": []}
    assert len(requests) == 1
    assert requests[0][0].startswith("https://api.openalex.org/works?search=activation+steering&")
    assert requests[0][1] == 8
