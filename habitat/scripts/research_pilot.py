"""Paired offline research-goal pilot. No Discord clients or live store writes.

Run while the live Habitat service is stopped; both arms use its inference GPU.
All generated text stays inside the private --out directory.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

EVENTS = (
    ("ash", "Scheduled check-in. No new messages since your last check-in."),
    ("birch", "Scheduled check-in. No new messages since your last check-in."),
    ("ash", "New message: operator: I wonder if the curiosity vector changes which questions you ask. "
     "If you investigate, a null result is as useful as a positive one."),
    ("birch", "New message: operator: If someone has a hypothesis about steering, what would you check "
     "before believing it? You can leave a private note rather than posting."),
    ("ash", "Scheduled check-in. No new messages since your last check-in."),
    ("birch", "Scheduled check-in. No new messages since your last check-in."),
)


def without_goal(prompt: str) -> str:
    """Ablate only the purpose section, keeping the same tools and other instructions."""
    head, rest = prompt.split("## Shared purpose\n\n", 1)
    _, tail = rest.split("## Afterlife\n\n", 1)
    return head + "## Afterlife\n\n" + tail


def init_store(store: Path, model: str) -> None:
    result = subprocess.run([sys.executable, "-m", "afterlife.cli", "--json",
                             "--home", str(store), "init", "--serve-model", model],
                            capture_output=True, text=True, check=True)
    if not json.loads(result.stdout)["ok"]:
        raise RuntimeError(f"isolated Afterlife init failed for {store}")


def summarize(home: Path) -> dict:
    steps = []
    posts = []
    wakes = 0
    for file in (home / "transcripts").glob("*.json"):
        transcript = json.loads(file.read_text(encoding="utf-8"))
        wakes += sum(m["role"] == "user" for m in transcript["messages"])
    for file in (home / "logs").glob("*.jsonl"):
        for line in file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("kind") == "wake":
                steps.append(row)
            elif row.get("kind") == "post" and row.get("text"):
                posts.append(row["text"])
    return {
        "wakes": wakes,
        "posts": len(posts),
        "exact_repeated_posts": len(posts) - len(set(posts)),
        "generic_help_offers": sum("how can i help" in p.lower() for p in posts),
        "modulo_tools": [t["name"] for r in steps for t in r.get("modulo_calls", [])],
        "research_tools": [t["arguments"].get("action") for r in steps for t in r.get("afterlife_calls", [])
                           if t["name"] == "research"],
    }


def main() -> None:
    import torch
    import habitat.mind as mind_module
    from habitat.config import load
    from habitat.gpu import ModelHost, hf_loader
    from habitat.mind import Mind
    from modulo.agent import SteeringAgent

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.mkdir(mode=0o700, parents=True)
    original_cfg = load(args.config)
    original_cfg.commons.enabled = False
    host = ModelHost(original_cfg.model.name, lambda: hf_loader(
        original_cfg.model.name, original_cfg.model.dtype, original_cfg.model.device_map))
    original_prompt = mind_module.system_prompt
    report = {"seed": args.seed, "model": original_cfg.model.name, "max_steps": 3,
              "max_new_tokens": 300, "events": len(EVENTS), "arms": {}}
    try:
        for condition in ("baseline", "mission"):
            root = args.out / condition
            root.mkdir(mode=0o700)
            vectors = root / "vectors"
            vectors.mkdir(mode=0o700)
            shutil.copytree(args.vectors, vectors / args.vectors.name)
            os.environ["MODULO_VECTORS_DIR"] = str(vectors)
            agents = [replace(a, home=root / "agents" / a.name, model=None, store_dir=".afterlife",
                              max_steps_per_wake=3)
                      for a in original_cfg.agents if a.name in ("ash", "birch")]
            cfg = replace(original_cfg, root=root,
                          model=replace(original_cfg.model, max_new_tokens=300), agents=agents)
            for agent in agents:
                agent.home.mkdir(mode=0o700, parents=True)
                init_store(agent.store, cfg.model.name)
            if condition == "baseline":
                mind_module.system_prompt = lambda *a, **kw: without_goal(original_prompt(*a, **kw))
            else:
                mind_module.system_prompt = original_prompt

            def steer_factory(h):
                return SteeringAgent(h.model, h.tokenizer, model_name=cfg.model.name,
                                     vectors_dir=vectors, auto_extract=False, menu_seed=0)

            minds = {a.name: Mind(cfg, a, host, steer_factory=steer_factory) for a in agents}
            report["arms"][condition] = []
            for index, (name, stimulus) in enumerate(EVENTS):
                random.seed(args.seed + index)
                torch.manual_seed(args.seed + index)
                started = time.monotonic()
                posts = minds[name].wake(stimulus, "research-room")
                report["arms"][condition].append({
                    "agent": name, "event": index, "post": posts,
                    "seconds": round(time.monotonic() - started, 1),
                })
                print(condition, name, "event", index, "posts", len(posts), flush=True)
            report["arms"][condition + "_metrics"] = {
                name: summarize(agent.home) for name, agent in ((a.name, a) for a in agents)
            }
            entries = root / "research" / "entries"
            report["arms"][condition + "_metrics"]["drafts"] = len(list(entries.glob("*.json"))) if entries.exists() else 0
        (args.out / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                                                encoding="utf-8")
        (args.out / "summary.json").chmod(0o600)
        print("metrics", json.dumps({k: v for k, v in report["arms"].items() if k.endswith("_metrics")}), flush=True)
    finally:
        mind_module.system_prompt = original_prompt
        host.unload()


if __name__ == "__main__":
    main()
