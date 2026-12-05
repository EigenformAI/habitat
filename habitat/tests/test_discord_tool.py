from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from habitat import discord_tool


def test_query_arguments_bounded():
    assert discord_tool.validate({"action": "recent"}) == ("recent", 10, None, "")
    assert discord_tool.validate({"action": "search", "query": "vector", "limit": 2,
                                  "before_id": "123"}) == ("search", 2, 123, "vector")
    assert discord_tool.validate({"action": "search", "query": "vector", "limit": 50}) == (
        "search", 10, None, "vector")
    for args in ({"action": "search"}, {"action": "search", "query": " "},
                 {"action": "search", "query": "x" * 81},
                 {"action": "recent", "limit": 0},
                 {"action": "recent", "limit": True},
                 {"action": "recent", "before_id": "../private"},
                 {"action": "send"}):
        with pytest.raises(ValueError):
            discord_tool.validate(args)


def test_render_truncates_discord_content():
    message = SimpleNamespace(id=42, created_at=datetime.now(timezone.utc),
                              author=SimpleNamespace(display_name="researcher"),
                              clean_content="a" * 5000, attachments=[])
    rendered = discord_tool.render([message])
    assert len(rendered) < 1200 and "a" * 1000 in rendered
