import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest

from habitat import cli, config, gpu


COMMONS_DEFAULTS = {
    "enabled": True,
    "url": "https://commons.eigenform.ai",
    "autopost": True,
    "allow_read": True,
}


def test_commons_defaults_match_example_and_missing_section(tmp_path):
    example = Path(__file__).resolve().parents[1] / "habitat.example.toml"
    path = tmp_path / "habitat.toml"
    path.write_text("[model]\nname = 'local-model'\n", encoding="utf-8")
    assert tomllib.loads(example.read_text(encoding="utf-8"))["commons"] == COMMONS_DEFAULTS
    for config_path in (path, example):
        assert vars(config.load(config_path).commons) == COMMONS_DEFAULTS


@pytest.mark.parametrize("setting", ["enabled", "autopost", "allow_read"])
def test_cli_rejects_quoted_commons_toggles(tmp_path, capsys, setting):
    path = tmp_path / "habitat.toml"
    original = f'[commons]\n{setting} = "false"\n'
    path.write_text(original, encoding="utf-8")
    assert cli.main(["--config", str(path), "init", "--auto"]) == 1
    assert f"[commons].{setting} must be a boolean" in capsys.readouterr().err
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize(
    "platform,vram,model,dtype,context,names,probe",
    [
        ("win32", 24, "Qwen/Qwen3-8B", "bf16", 4096, ["ash"], None),
        ("win32", 12, "Qwen/Qwen3-8B", "bf16", 4096, ["ash"], None),
        ("linux", 24, "Qwen/Qwen3-32B-AWQ", "fp16", 8192, ["ash", "birch"], 1024),
        ("linux", 12, "meta-llama/Llama-3.1-8B-Instruct", "4bit", 4096, ["ash", "birch"], 512),
        ("linux", 0, "Qwen/Qwen3-4B", "quanto-int4", 4096, ["ash"], 512),
    ],
)
def test_init_platform_defaults_and_no_overwrite(
    tmp_path, monkeypatch, platform, vram, model, dtype, context, names, probe
):
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform=platform, executable=sys.executable, stderr=sys.stderr))
    monkeypatch.setattr(gpu, "detect_vram_gb", lambda: vram)
    path = tmp_path / "habitat.toml"
    assert cli.main(["--config", str(path), "init", "--auto"]) == 0
    cfg = config.load(path)
    native = platform == "win32"
    cpu_only = (not native) and vram <= 0
    assert (cfg.model.name, cfg.model.dtype, cfg.model.context_tokens) == (model, dtype, context)
    assert cfg.model.device_map == ("cpu" if cpu_only else "cuda")
    assert cfg.model.max_new_tokens == (400 if cpu_only else (600 if native or vram >= 20 else 500))
    assert cfg.model.auto_extract_vectors is native
    assert cfg.model.lite is cpu_only
    assert cfg.training.enabled is (not native and not cpu_only)
    assert [a.name for a in cfg.agents] == names
    expected_wake = (2, 5) if len(names) == 1 else (20, 45)
    assert all(a.wake_minutes == expected_wake for a in cfg.agents)
    assert cfg.root == tmp_path
    assert tomllib.loads(path.read_text(encoding="utf-8"))["commons"] == COMMONS_DEFAULTS
    store_paths = [a.store / "config.toml" for a in cfg.agents]
    for store_path in store_paths:
        data = tomllib.loads(store_path.read_text())
        assert data["operator"]["training_enabled"] is (not native and not cpu_only)
        assert data["operator"]["min_minutes_between_runs"] == 120
        assert data["operator"]["max_run_minutes"] == 60
        assert data["eval"]["probe_max_new_tokens"] == (probe or 2048)
        store_path.write_text(store_path.read_text() + "\n# operator store setting\n")
    path.write_text(path.read_text().replace(
        '[commons]\nenabled = true\nurl = "https://commons.eigenform.ai"',
        '[commons]\nenabled = false\nurl = "http://127.0.0.1:4322"',
    ) + "\n# operator config\n", encoding="utf-8")
    before = [p.read_bytes() for p in [path, *store_paths]]
    assert cli.main(["--config", str(path), "init", "--auto"]) == 0
    assert [p.read_bytes() for p in [path, *store_paths]] == before
    assert cli.main(["--config", str(path), "init", "--interactive"]) == 0
    assert [p.read_bytes() for p in [path, *store_paths]] == before
    assert config.load(path).commons.enabled is False
    assert config.load(path).commons.url == "http://127.0.0.1:4322"


@pytest.mark.parametrize("platform,count", [("win32", 1), ("linux", 2)])
def test_interactive_accepts_platform_defaults(tmp_path, monkeypatch, platform, count):
    monkeypatch.setattr(cli, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(gpu, "detect_vram_gb", lambda: 12)
    monkeypatch.setattr(gpu, "discover_cached_models", lambda: ["Qwen/Qwen3-32B-AWQ"] if platform == "win32" else [])
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    path = tmp_path / "habitat.toml"
    cli._prompt_interactive_config(path)
    cfg = config.load(path)
    assert len(cfg.agents) == count
    assert cfg.model.dtype == ("bf16" if platform == "win32" else "4bit")
    assert cfg.training.enabled is (platform != "win32")
    assert tomllib.loads(path.read_text(encoding="utf-8"))["commons"] == COMMONS_DEFAULTS
