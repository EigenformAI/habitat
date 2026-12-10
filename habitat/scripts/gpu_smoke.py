"""End-to-end GPU check, no Discord: check-ins, a training run through the broker, a new adapter.

    HF_HOME=/workspace/hf_cache .venv/bin/python scripts/gpu_smoke.py --config habitat.toml

Needs two agents in the config (the first gets trained) and Afterlife's examples/gpu_smoke data
next to the habitat (../afterlife). Trains SFT for 40 steps on three invented facts, which
Afterlife's own smoke test showed is enough for recall, then checks that the trained agent
knows one and the untrained one doesn't, with a steering vector active on the trained one.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import torch

from habitat import config as config_mod, training
from habitat.gpu import Broker, ModelHost, hf_loader
from habitat.mind import Mind

SMOKE = Path(__file__).resolve().parents[2] / "afterlife" / "examples" / "gpu_smoke"
QUESTION = "Quick question: what is Zorblat's Quarterly, and who edits it? Answer in one sentence."


def gb(n: int) -> float:
    return round(n / 1e9, 2)


def vram() -> dict:
    free, total = torch.cuda.mem_get_info()
    return {"used_on_card": gb(total - free), "allocated_by_us": gb(torch.cuda.memory_allocated()),
            "peak_allocated_by_us": gb(torch.cuda.max_memory_allocated())}


def afterlife(store: Path, *argv: str) -> dict:
    out = subprocess.run([sys.executable, "-m", "afterlife.cli", "--json", "--home", str(store), *argv],
                         capture_output=True, text=True)
    return json.loads(out.stdout or '{"ok": false, "error": %s}' % json.dumps(out.stderr))


def say(title: str, payload) -> None:
    print(f"\n=== {title}\n{json.dumps(payload, indent=2, default=str)}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="habitat.toml")
    ap.add_argument("--steps", type=int, default=40)
    args = ap.parse_args()
    cfg = config_mod.load(Path(args.config))
    cfg.commons.enabled = False
    trained, control = cfg.agents[0], cfg.agents[1]
    host = ModelHost(cfg.model.name, lambda: hf_loader(cfg.model.name, cfg.model.dtype, cfg.model.device_map))
    events = []
    broker = Broker(host, on_state=lambda s: events.append((time.time(), s)))
    minds = {a.name: Mind(cfg, a, host) for a in (trained, control)}
    report: dict = {}

    # 1. A check-in on the base model, inviting the agent to use both toolkits.
    t = time.time()
    posts = broker.run_sync("thinking", minds[trained.name].wake,
                            "[check-in] operator: Hi! You have steering tools and an afterlife tool. Feel free to "
                            "try one, e.g. look at your afterlife status, then say hello.", "general")
    report["checkin_base"] = {"seconds": round(time.time() - t, 1), "posts": posts, "vram": vram()}
    say("check-in on base", report["checkin_base"])

    # 2. Queue a training request on the trained agent's store, as the agent would.
    store = trained.store
    r1 = afterlife(store, "add", "--file", str(SMOKE / "experiences.jsonl"))
    r2 = afterlife(store, "policy", "set", "--mode", "all")
    r3 = afterlife(store, "train", "--request", "--method", "sft", "--set", f"max_steps={args.steps}",
                   "--set", "learning_rate=2e-4")
    say("queued", {"add": r1.get("ok"), "policy": r2.get("ok"), "train": r3})
    assert training.due(store), "request should be due"

    # 3. Training through the broker, with a control check-in queued behind it.
    def train_job():
        host.unload()
        report["vram_after_unload"] = vram()
        result = broker.train([(trained.name, lambda: training.run_worker(cfg.afterlife_bin(), store, cfg.training.gpu))])
        report["train_done_at"] = time.time()  # on the GPU thread, before the next job can start
        return result

    t0 = time.time()
    f_train = broker._pool.submit(broker._wrap, "training", train_job)
    time.sleep(1)
    queued_at = time.time()
    f_wake = broker._pool.submit(broker._wrap, "thinking", lambda: (time.time(), minds[control.name].wake(
        "[check-in] operator: hello, how are you?", "general")))
    train_result = f_train.result()
    t_train_done = report.pop("train_done_at")
    wake_started, control_posts = f_wake.result()
    report["training"] = {"seconds": round(t_train_done - t0, 1), "result": train_result,
                          "vram_after_unload": report.pop("vram_after_unload"),
                          "control_checkin_waited_for_training": wake_started >= t_train_done,
                          "control_queued_seconds": round(wake_started - queued_at, 1),
                          "control_posts": control_posts}
    say("training", report["training"])
    if any(not item.get("ok") for result in train_result for item in result.get("processed", [])):
        broker.shutdown()
        return 1

    # 4. The agent activates the run; its next session loads the adapter.
    act = afterlife(store, "activate", "--run", "latest")
    ev = afterlife(store, "eval", "--run", "latest")
    report["activate"] = {"ok": act.get("ok"), "eval_summary": ev.get("summary") or ev.get("eval", {}).get("summary")}
    say("activate", report["activate"])
    mind = minds[trained.name]
    broker.run_sync("thinking", mind.end_session)

    def ask_trained():
        mind.start_session("general")
        ok, msg = mind.session.steer.apply("curiosity", 4) if "curiosity" in mind.session.steer.registry.list_names() \
            else (False, "no curiosity vector")
        return ok, msg, mind.wake(QUESTION, "general")

    torch.cuda.reset_peak_memory_stats()
    ok, msg, posts = broker.run_sync("thinking", ask_trained)
    log = [json.loads(line) for line in (trained.home / "logs" / f"{mind.session.id}.jsonl").open()]
    report["trained_answer"] = {"adapter": mind.session.run_id, "steer_applied": ok, "steer_msg": msg,
                                "steering_before": next(entry["steering_before"] for entry in reversed(log)
                                                        if "steering_before" in entry), "posts": posts,
                                "knows_fact": any("Mirrow" in p for p in posts), "vram": vram(),
                                "peft_adapters": list(getattr(host.model, "peft_config", {}))}
    say("trained agent, new session", report["trained_answer"])

    posts = broker.run_sync("thinking", minds[control.name].wake, QUESTION, "general")
    report["control_answer"] = {"posts": posts, "knows_fact": any("Mirrow" in p for p in posts)}
    say("control agent (base model)", report["control_answer"])

    broker.shutdown()
    passed = (report["trained_answer"]["knows_fact"] and not report["control_answer"]["knows_fact"]
              and report["training"]["control_checkin_waited_for_training"]
              and report["training"]["vram_after_unload"]["allocated_by_us"] < 0.1)
    say("RESULT", {"passed": passed, "gpu_states": [s for _, s in events if s != "idle"][:20]})
    Path("gpu_smoke_report.json").write_text(json.dumps(report, indent=2, default=str))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
