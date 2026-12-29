import pytest

from habitat import post_tool
from habitat.config import ConfigError, load


def test_post_rejects_empty_and_oversized_messages():
    for args in (None, {}, {"content": ""}, {"content": " \n "},
                 {"content": 5}, {"content": "a" * (post_tool.MAX_CHARS + 1)}):
        with pytest.raises(ValueError):
            post_tool.validate(args)
    assert post_tool.validate({"content": "  actual message \n"}) == "actual message"


def test_unknown_posting_mode_is_rejected(tmp_path):
    config = tmp_path / "habitat.toml"
    config.write_text('[[agents]]\nname = "ash"\nposting_mode = "automatic"\n')
    with pytest.raises(ConfigError, match="posting_mode"):
        load(config)


def test_post_optional_tag_prefixes_and_validates():
    assert post_tool.validate({"content": "Result", "tag": "Finding!"}) == "[finding] Result"
    assert post_tool.validate({"content": "[finding] Result", "tag": "finding"}) == "[finding] Result"
    with pytest.raises(ValueError):
        post_tool.validate({"content": "Result", "tag": 123})
    with pytest.raises(ValueError):
        post_tool.validate({"content": "a" * post_tool.MAX_CHARS, "tag": "finding"})
