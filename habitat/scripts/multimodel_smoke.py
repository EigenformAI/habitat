"""Offline GPU smoke for serial model switching; never connects to Discord."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import torch

from habitat.config import load
from habitat.gpu import Broker, ModelHost, hf_loader
from habitat.mind import Mind
from modulo.agent import SteeringAgent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--vectors", required=True, type=Path)
    parser.add_argument("--assign", action="append", required=True, metavar="AGENT=MODEL")
    args = parser.parse_args()
    mapping = dict(value.split("=", 1) for value in args.assign)
    if args.out.exists():
        raise FileExistsError(args.out)
    config = load(args.config)
    config.commons.enabled = False
    if set(mapping) != {agent.name for agent in config.agents}:
        raise ValueError("assign exactly one model to each configured agent")
    args.out.mkdir(mode=0o700, parents=True)
    agents = [replace(agent, home=args.out / "agents" / agent.name, model=mapping[agent.name],
                      store_dir=".afterlife", max_steps_per_wake=1) for agent in config.agents]
    cfg = replace(config, root=args.out, agents=agents, model=replace(config.model, max_new_tokens=96))
    vectors = args.out / "vectors"
    vectors.mkdir(mode=0o700)
    for name in set(mapping.values()):
        slug = name.replace("/", "_")
        shutil.copytree(args.vectors / slug, vectors / slug)
    os.environ["MODULO_VECTORS_DIR"] = str(vectors)

    for agent in agents:
        agent.home.mkdir(mode=0o700, parents=True)
        command = [sys.executable, "-m", "afterlife.cli", "--json", "--home", str(agent.store),
                   "init", "--model", agent.model, "--serve-model", agent.model]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        if not json.loads(result.stdout)["ok"]:
            raise RuntimeError(f"failed to initialize isolated store for {agent.name}")

    host = ModelHost(cfg.model.name,
                     loader_factory=lambda name: hf_loader(name, cfg.model.dtype, cfg.model.device_map))
    broker = Broker(host)

    def steer_factory(agent):
        def make(current_host):
            return SteeringAgent(current_host.model, current_host.tokenizer, model_name=agent.model,
                                 auto_extract=False, menu_seed=0)
        return make

    minds = {agent.name: Mind(cfg, agent, host, steer_factory=steer_factory(agent)) for agent in agents}
    report = []
    try:
        order = list(mapping) + [next(iter(mapping))]
        for name in order:
            def wake():
                mind = minds[name]
                posts = mind.wake("[offline check-in] No new messages.", "research-room")
                actual = getattr(host.base.config, "_name_or_path", None)
                assert host.name == mapping[name] and actual == mapping[name], (host.name, actual)
                count = len(mind.session.steer.registry.list_names())
                assert count > 0, f"{name}: no vectors for {mapping[name]}"
                return {"agent": name, "model": actual, "vector_count": count,
                        "posted_privately": bool(posts),
                        "allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2)}

            record = broker.run_sync(f"thinking:{name}", wake)
            report.append(record)
            print(json.dumps(record), flush=True)
            if len(report) == 2:
                result = broker.run_sync("training", broker.train, [("noop", lambda: {
                    "unloaded": not host.loaded and torch.cuda.memory_allocated() < 1 << 30,
                })])
                assert result == [{"unloaded": True}], result
        (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (args.out / "summary.json").chmod(0o600)
    finally:
        broker.shutdown()
        host.unload()


if __name__ == "__main__":
    main()
