"""Deterministic state projection for both ResearchMind prompts and the Web UI."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from habitat import solo_bench
from habitat.config import AgentConfig

CONSISTENCY_RE = re.compile(r"Split-half agreement\s+([0-9]+(?:\.[0-9]+)?)")


def _raw_call_args(raw_output: str, tool_name: str | None) -> dict[str, Any]:
    if not raw_output or not tool_name:
        return {}
    cleaned = re.sub(r"<think>.*?</think>", "", raw_output, flags=re.DOTALL)
    for line in cleaned.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("name") == tool_name and isinstance(obj.get("arguments"), dict):
            return obj["arguments"]
    return {}


def format_call_summary(name: str | None, args: dict[str, Any], action: str | None, error: str = "") -> str:
    bits: list[str] = []
    act = action or args.get("action")
    if act:
        bits.append(str(act))
    if args.get("concept"):
        s = f" @ {args['strength']}" if args.get("strength") is not None else ""
        bits.append(f"{args['concept']}{s}")
    elif args.get("guess"):
        bits.append(f"guess={args['guess']}")
    elif args.get("tool"):
        bits.append(f"tool={args['tool']}")
    elif args.get("vector"):
        bits.append(f"vector={args['vector']}")
    elif args.get("minutes") is not None and name == "rest":
        bits.append(f"{args['minutes']}m")
    summary = " · ".join(bits)
    if error:
        short_err = error.strip().splitlines()[0][:120]
        return f"{summary} — {short_err}" if summary else short_err
    return summary


def _pending_trial_info(agent: AgentConfig) -> dict[str, Any] | None:
    try:
        trials = solo_bench.pending_trials(agent)
    except (OSError, ValueError, KeyError):
        return None
    if not trials:
        return None
    tid = trials[0]
    path = solo_bench._path(agent, tid)
    if path is None or not path.is_file():
        return {"trial_id": tid}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        samples = data.get("samples")
        blinded_samples = (
            {k: str(samples[k])[:240] for k in ("A", "B", "C") if k in samples}
            if isinstance(samples, dict) else {}
        )
        return {
            "trial_id": tid,
            "concept": data.get("vector"),
            "strength": data.get("strength"),
            "question": str(data.get("question") or "")[:120],
            "samples": blinded_samples,
        }
    except (OSError, ValueError):
        return {"trial_id": tid}


def _latest_log_files(agent: AgentConfig) -> list[Path]:
    solo_dir = agent.home / "solo-logs" / agent.epoch
    logs_dir = agent.home / "logs"
    files = sorted(solo_dir.glob("*.jsonl")) if solo_dir.exists() else []
    if not files and logs_dir.exists():
        files = sorted(logs_dir.glob("*.jsonl"))
    return files


def project_agent_state(agent: AgentConfig, *, steer: Any = None, max_blocks: int = 3) -> dict[str, Any]:
    """Project deterministic agent state and recent outcomes from disk."""
    out: dict[str, Any] = {
        "steering": {},
        "adapter": None,
        "wake": 0,
        "turn": 0,
        "budget": 0,
        "last_turn_at": None,
        "last_report": "",
        "starred_count": 0,
        "pending_trial": _pending_trial_info(agent),
        "recent_bench": [],
        "created_vectors": [],
        "recent_calls": [],
        "block_digests": [],
    }
    if steer is not None and getattr(steer, "active", None):
        out["steering"] = {
            k: round(float(getattr(v, "current_strength", v)), 2)
            for k, v in steer.active.items()
        }

    files = _latest_log_files(agent)
    if not files:
        return out
    try:
        lines = files[-1].read_text(encoding="utf-8").splitlines()
    except OSError:
        return out

    created: dict[str, dict[str, Any]] = {}
    calls: list[dict[str, Any]] = []
    trials: dict[str, dict[str, Any]] = {}
    benches: list[dict[str, Any]] = []
    block_events: dict[int, list[str]] = {}
    starred = 0

    for line in lines:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if "steering_after" in rec and steer is None:
            out["steering"] = rec.get("steering_after") or {}
        if "adapter" in rec:
            out["adapter"] = rec.get("adapter")
        wake_num = int(rec.get("wake", rec.get("block", 0)) or 0)
        if wake_num:
            out["wake"] = wake_num
        if rec.get("turn"):
            out["turn"] = rec.get("turn", 0)
            out["budget"] = rec.get("budget", 0)
            out["last_turn_at"] = rec.get("time")
        raw_out = str(rec.get("raw_output") or "")
        events = block_events.setdefault(wake_num, [])

        for c in (rec.get("modulo_calls") or []) + (rec.get("afterlife_calls") or []) + (rec.get("tools") or []):
            name = c.get("name")
            args = c.get("arguments") or _raw_call_args(raw_out, name)
            action = c.get("action") or args.get("action")
            ok = bool(c.get("ok"))
            msg = str(c.get("message") or "")
            err = str(c.get("error") or ("" if ok else msg))
            summary = msg[:240] if msg else format_call_summary(name, args, action, error=err)
            calls.append({
                "wake": wake_num,
                "name": name,
                "arguments": args,
                "ok": ok,
                "message": summary,
            })

            if name == "post" and ok and args.get("content"):
                text = str(args["content"]).strip()
                out["last_report"] = text[:240]
                events.append(f"posted report ({text[:60]})")
            elif name == "commons" and ok and args.get("action") == "post":
                title = str(args.get("title") or "").strip()
                body = str(args.get("body") or "").strip()
                rep = f"[Commons] {title}: {body}" if title else f"[Commons] {body}"
                out["last_report"] = rep[:240]
                events.append(f"published to Commons ({title or body[:40]})")
            elif name == "star" and ok and args.get("action") == "star":
                starred += 1
                events.append("starred trace")
            elif name == "create" and ok:
                m = CONSISTENCY_RE.search(msg)
                vname = str(args.get("name") or args.get("concept") or "custom")
                cons = float(m.group(1)) if m else None
                created[vname] = {
                    "name": vname,
                    "more": str(args.get("more") or "")[:90],
                    "less": str(args.get("less") or "")[:90],
                    "consistency": cons,
                }
                events.append(f"created {vname}" + (f" ({cons:.2f})" if cons is not None else ""))
            elif name == "steer" and ok and args.get("concept"):
                events.append(f"steered {args['concept']} @ {args.get('strength')}")
            elif name == "bench" and ok:
                try:
                    payload = json.loads(msg) if msg.startswith("{") else {}
                except ValueError:
                    payload = {}
                if action == "compare" and payload.get("trial_id"):
                    trials[str(payload["trial_id"])] = {
                        "concept": args.get("concept"),
                        "strength": args.get("strength"),
                    }
                    if payload.get("tie"):
                        benches.append({
                            "wake": wake_num,
                            "concept": args.get("concept"),
                            "strength": args.get("strength"),
                            "outcome": "tie",
                        })
                        events.append(f"bench {args.get('concept')} -> tie")
                elif action == "assess":
                    info = trials.get(str(args.get("trial_id") or ""), {})
                    cmap = payload.get("condition_map") or {}
                    guess = args.get("guess")
                    hit = bool(guess and cmap.get(guess) == "real")
                    outcome = "hit" if hit else ("none" if guess == "none" else "miss")
                    concept = info.get("concept") or "bench"
                    benches.append({
                        "wake": wake_num,
                        "concept": concept,
                        "strength": info.get("strength"),
                        "outcome": outcome,
                    })
                    events.append(f"bench {concept} -> {outcome}")
                elif action == "skip":
                    events.append("skipped bench trial")

    digests: list[str] = []
    for blk in sorted(block_events):
        if blk <= 0 or not block_events[blk]:
            continue
        # Deduplicate while preserving order for concise per-block summaries.
        seen_ev: list[str] = []
        for ev in block_events[blk]:
            if ev not in seen_ev:
                seen_ev.append(ev)
        digests.append(f"Block {blk}: " + "; ".join(seen_ev[:4]))

    out["starred_count"] = starred
    out["recent_bench"] = benches[-5:]
    out["created_vectors"] = list(created.values())[-6:]
    out["recent_calls"] = calls[-8:]
    out["block_digests"] = digests[-max_blocks:]
    return out


def format_agent_state_header(state: dict[str, Any]) -> str:
    """Render deterministic state and recent block digests for a block's opening turn."""
    lines: list[str] = []
    vecs = state.get("created_vectors") or []
    if vecs:
        vstr = ", ".join(
            f"{v['name']} ({v['consistency']:.2f})" if v.get("consistency") is not None else v["name"]
            for v in vecs
        )
    else:
        vstr = "none yet"
    lines.append(f"Vectors on menu: {vstr}.")

    steering = state.get("steering") or {}
    if steering:
        sstr = ", ".join(f"{k} {v:+.2f}" if isinstance(v, (int, float)) else f"{k} {v}" for k, v in steering.items())
    else:
        sstr = "none"
    lines.append(f"Active steering: {sstr}.")

    pt = state.get("pending_trial")
    if isinstance(pt, dict) and pt.get("trial_id"):
        tid = pt["trial_id"]
        desc = f" ({pt['concept']} @ {pt['strength']})" if pt.get("concept") else ""
        lines.append(
            f'Pending bench trial: {tid}{desc}. Assess it with '
            f'bench(action="assess", trial_id="{tid}", guess="A"|"B"|"C"|"none", notes="...") '
            f'or skip it with bench(action="skip", trial_id="{tid}").'
        )
        if pt.get("question"):
            lines.append(f"  Question: {pt['question']}")
        samples = pt.get("samples") or {}
        for label in ("A", "B", "C"):
            if label in samples:
                lines.append(f"  Sample {label}: {samples[label]}")

    digests = state.get("block_digests") or []
    if digests:
        lines.append("Recent blocks:\n- " + "\n- ".join(digests))
    return "\n".join(lines)
