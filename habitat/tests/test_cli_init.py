import sys
import tomllib
from types import SimpleNamespace

import pytest

from habitat import cli, config, gpu


@pytest.mark.parametrize(
    "platform,vram,model,dtype,context,names,probe",
    [
        ("win32", 24, "Qwen/Qwen3-8B", "bf16", 4096, ["ash"], None),
        ("win32", 12, "Qwen/Qwen3-8B", "bf16", 4096, ["ash"], None),
        ("linux", 24, "Qwen/Qwen3-32B-AWQ", "fp16", 8192, ["ash", "birch"], 1024),
        ("linux", 12, "meta-llama/Llama-3.1-8B-Instruct", "4bit", 4096, ["ash", "birch"], 512),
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
    assert (cfg.model.name, cfg.model.dtype, cfg.model.context_tokens) == (model, dtype, context)
    assert cfg.model.max_new_tokens == (600 if native or vram >= 20 else 500)
    assert cfg.model.auto_extract_vectors is native
    assert cfg.training.enabled is not native
    assert [a.name for a in cfg.agents] == names
    assert cfg.root == tmp_path
    store_paths = [a.store / "config.toml" for a in cfg.agents]
    for store_path in store_paths:
        data = tomllib.loads(store_path.read_text())
        assert data["operator"]["training_enabled"] is not native
        assert data["operator"]["min_minutes_between_runs"] == 120
        assert data["operator"]["max_run_minutes"] == 60
        assert data["eval"]["probe_max_new_tokens"] == (probe or 2048)
        store_path.write_text(store_path.read_text() + "\n# operator store setting\n")
    path.write_text(path.read_text().replace("port = 8080", "port = 18089") + "\n# operator config\n")
    before = [p.read_bytes() for p in [path, *store_paths]]
    assert cli.main(["--config", str(path), "init", "--auto"]) == 0
    assert [p.read_bytes() for p in [path, *store_paths]] == before
    assert cli.main(["--config", str(path), "init", "--interactive"]) == 0
    assert [p.read_bytes() for p in [path, *store_paths]] == before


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
