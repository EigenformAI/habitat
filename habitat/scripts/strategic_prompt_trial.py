"""Fresh synthetic check-ins under the production and candidate research prompts.

Uses isolated stores and vector copies. Never connects to Discord or publishes.
Uses only models already cached in the HF_HOME provided by the caller.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch

import habitat.mind as mind_module
from habitat.config import load
from habitat.gpu import Broker, ModelHost, hf_loader
from habitat.mind import Mind
from modulo.agent import SteeringAgent


def candidate_prompt(prompt: str, mission: str) -> str:
    head, rest = prompt.split("## Shared purpose\n\n", 1)
    _, tail = rest.split("## Afterlife\n\n", 1)
    return head + mission.rstrip() + "\n\n" + "## Afterlife\n\n" + tail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--mission", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    cfg = load(args.config)
    cfg.commons.enabled = False
    mission = args.mission.read_text(encoding="utf-8")
    if not mission.startswith("## Shared purpose\n\n"):
        raise ValueError("mission file must start with ## Shared purpose")
    args.out.mkdir(parents=True, mode=0o700)
    vectors = args.out / "vectors"
    vectors.mkdir(mode=0o700)
    for model in {a.model_name(cfg.model.name) for a in cfg.agents}:
        slug = model.replace("/", "_")
        shutil.copytree(args.vectors / slug, vectors / slug)
    os.environ["MODULO_VECTORS_DIR"] = str(vectors)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    host = ModelHost(cfg.model.name, loader_factory=lambda name: hf_loader(
        name, cfg.model.dtype, cfg.model.device_map))
    broker = Broker(host)
    original_prompt = mind_module.system_prompt
    summary = []
    try:
        for agent in cfg.agents:
            for arm in ("production", "strategic"):
                home = args.out / arm / agent.name
                home.mkdir(parents=True, mode=0o700)
                trial_agent = replace(agent, home=home, store_dir=".afterlife", epoch="",
                                      max_steps_per_wake=3)
                model = agent.model_name(cfg.model.name)
                command = [sys.executable, "-m", "afterlife.cli", "--json", "--home",
                           str(trial_agent.store), "init", "--model", model, "--serve-model", model]
                result = subprocess.run(command, capture_output=True, text=True, check=True)
                if not json.loads(result.stdout)["ok"]:
                    raise RuntimeError(f"failed to initialize {arm}/{agent.name} store")
                trial_cfg = replace(cfg, root=args.out / arm, agents=[
                    replace(a, home=args.out / arm / a.name, store_dir=".afterlife", epoch="")
                    for a in cfg.agents], model=replace(cfg.model, max_new_tokens=180))
                current_agent = trial_cfg.agent(agent.name)

                def steer_factory(current_host):
                    return SteeringAgent(current_host.model, current_host.tokenizer, model_name=model,
                                         auto_extract=False, menu_seed=0, rotate_created=True)

                def prompt(*params, **kw):
                    text = original_prompt(*params, **kw)
                    return candidate_prompt(text, mission) if arm == "strategic" else text

                mind_module.system_prompt = prompt
                mind = Mind(trial_cfg, current_agent, host, steer_factory=steer_factory)

                def wake():
                    torch.manual_seed(17)
                    random.seed(17)
                    return mind.wake("[offline scheduled check-in] No new channel messages.", "research-room")

                posts = broker.run_sync(f"offline:{agent.name}:{arm}", wake)
                rows = [json.loads(line) for p in (home / "logs").glob("*.jsonl")
                        for line in p.read_text(encoding="utf-8").splitlines()]
                steps = [r for r in rows if r["kind"] == "wake"]
                record = {"agent": agent.name, "arm": arm, "model": model, "steps": len(steps),
                          "posted": bool(posts),
                          "generic_offer": any(("help you" in p.lower() or "ready to assist" in p.lower()
                                                or "anything you need" in p.lower()) for p in posts),
                          "modulo_tools": [t["name"] for r in steps for t in r.get("modulo_calls", [])],
                          "other_tools": [t["name"] for r in steps for t in r.get("afterlife_calls", [])]}
                summary.append(record)
                print(json.dumps(record), flush=True)
        out = args.out / "summary.json"
        out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        out.chmod(0o600)
    finally:
        mind_module.system_prompt = original_prompt
        broker.shutdown()
        host.unload()


if __name__ == "__main__":
    main()
