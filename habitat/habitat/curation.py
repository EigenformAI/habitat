"""Low-friction `star` curation and consolidation batch preparation.

Replaces manual `afterlife` CLI management during live sessions with a single
reversible `star(trace_id, skill_tag, reason)` action. When enough starred traces
accumulate, `prepare_consolidation_batch` splits them into:
  - ~80% training (`selected`)
  - ~20% held-out (`eval_only`) stratified by skill_tag
and writes dynamic distillation probes for Gate 2 evaluation.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from habitat import memory

TOOL_NAME = "star"
MIN_REASON_CHARS = 3
MAX_STARS_PER_FAMILY = 5

SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Bookmark a good turn/trace for future weight consolidation (low-stakes and reversible; "
            "a candidate LoRA is only promoted if it passes regression and held-out eval gates). "
            "Actions: star (mark trace_id), unstar (remove mark or retire consolidated trace from future LoRAs), list (show active stars), revert_adapter (safeword: archive active LoRA and revert to base model)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["star", "unstar", "list", "revert_adapter"]},
                "trace_id": {"type": "string", "description": "Trace ID to star/unstar (or 'last' for your most recent turn)"},
                "skill_tag": {"type": "string", "description": "Optional skill/theme tag (e.g. reasoning, tool_use)"},
                "reason": {"type": "string", "description": "Why this trace is worth reinforcing"},
            },
            "required": ["action"],
        },
    },
}


def _stars_path(agent_home: Path) -> Path:
    d = agent_home / "memory"
    d.mkdir(parents=True, exist_ok=True)
    return d / "stars.jsonl"


def load_star_events(agent_home: Path) -> list[dict[str, Any]]:
    path = _stars_path(agent_home)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def active_stars(agent_home: Path) -> list[dict[str, Any]]:
    """Currently starred traces that have not yet been consolidated."""
    state: dict[str, dict[str, Any]] = {}
    for ev in load_star_events(agent_home):
        tid = ev.get("trace_id")
        if not tid:
            continue
        kind = ev.get("event")
        if kind == "star":
            state[tid] = ev
        elif kind in ("unstar", "consolidated"):
            state.pop(tid, None)
    return list(state.values())


def _tag_family(skill_tag: str) -> str:
    return re.sub(r"[_-]\d+$", "", (skill_tag or "general").strip().lower()) or "general"


def star_trace(
    agent_home: Path,
    trace_id: str,
    *,
    skill_tag: str = "general",
    reason: str = "",
) -> dict[str, Any]:
    reason_clean = (reason or "").strip()[:300]
    if len(reason_clean) < MIN_REASON_CHARS:
        raise ValueError(f"star requires a 'reason' string (at least {MIN_REASON_CHARS} characters) explaining what worked. Example: {{\"action\":\"star\",\"trace_id\":\"last\",\"skill_tag\":\"{skill_tag}\",\"reason\":\"what worked and why\"}}")
    tid = (trace_id or "").strip()
    if not tid or tid.lower() == "last":
        recent = memory.list_traces(agent_home, limit=1)
        if not recent:
            raise ValueError("No traces recorded yet.")
        tid = recent[0]["trace_id"]
    trace = memory.get_trace(agent_home, tid)
    if trace is None:
        raise ValueError(f"Trace {tid!r} not found.")
    tag = (skill_tag or "general").strip().lower()[:48] or "general"
    family = _tag_family(tag)
    current = active_stars(agent_home)
    if any(s.get("trace_id") == tid for s in current):
        raise ValueError(f"Trace {tid!r} is already starred.")
    family_count = sum(1 for s in current if _tag_family(s.get("skill_tag", "general")) == family)
    if family_count >= MAX_STARS_PER_FAMILY:
        raise ValueError(
            f"Already have {family_count} active stars in family {family!r} (limit {MAX_STARS_PER_FAMILY}); "
            "unstar an older one or star a different skill/experiment."
        )
    ev = {
        "event": "star",
        "trace_id": tid,
        "skill_tag": tag,
        "reason": reason_clean,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    with open(_stars_path(agent_home), "a", encoding="utf-8") as f:
        f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    return ev


def unstar_trace(
    agent_home: Path,
    trace_id: str,
    *,
    store_root: Optional[Path] = None,
    reason: str = "",
) -> dict[str, Any]:
    tid = (trace_id or "").strip()
    removed_active = any(s["trace_id"] == tid for s in active_stars(agent_home))
    if removed_active:
        ev = {
            "event": "unstar",
            "trace_id": tid,
            "reason": (reason or "").strip()[:300],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with open(_stars_path(agent_home), "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    retired_consolidated = 0
    if store_root is not None:
        from afterlife.store import Store, utc_now

        store = Store(store_root)
        if store.exists():
            latest = store.latest_decisions()
            for exp in store.experiences():
                src = exp.get("source") or {}
                if src.get("trajectory_ref") == tid:
                    eid = exp["experience_id"]
                    if latest.get(eid, {}).get("status") == "selected":
                        ts = utc_now()
                        store.append(store.decisions_path, {
                            "experience_id": eid,
                            "decision": "reject",
                            "status": "retired",
                            "reason": (reason or "unstarred by agent").strip()[:300],
                            "created_at": ts,
                            "decided_at": ts,
                        })
                        retired_consolidated += 1

    return {"removed_active": removed_active, "retired_consolidated": retired_consolidated}


def revert_adapter(store_root: Optional[Path], *, reason: str = "") -> tuple[bool, str]:
    """Safeword: deactivate/archive the active LoRA and revert to the base model."""
    if store_root is None:
        return False, "No Afterlife store configured."
    from afterlife.store import Store, utc_now

    store = Store(store_root)
    if not store.exists():
        return False, "No Afterlife store initialized yet."
    old_run = store.active().get("run_id")
    if not old_run:
        return False, "No LoRA adapter is currently active (already on base model)."
    now = utc_now()
    archive_path = store_root / "archived_adapters.jsonl"
    with open(archive_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "run_id": old_run,
            "reason": (reason or "reverted by agent safeword").strip()[:300],
            "reverted_at": now,
        }, ensure_ascii=False) + "\n")
    store.write_json(store.active_path, {"run_id": None, "reverted_from": old_run, "reverted_at": now})
    store.sync_active_link()
    return True, json.dumps({
        "ok": True,
        "reverted_from": old_run,
        "message": "Active LoRA archived. Base model will be used starting next session.",
    }, ensure_ascii=False)


def run_star_tool(
    agent_home: Path,
    args: dict[str, Any],
    *,
    store_root: Optional[Path] = None,
) -> tuple[bool, str]:
    action = str((args or {}).get("action") or "").strip()
    if not action and isinstance(args, dict) and args.get("trace_id"):
        action = "star"
    if action == "list":
        stars = active_stars(agent_home)
        return True, json.dumps({"count": len(stars), "stars": stars}, ensure_ascii=False)
    if action == "star":
        try:
            ev = star_trace(
                agent_home,
                str(args.get("trace_id") or ""),
                skill_tag=str(args.get("skill_tag") or "general"),
                reason=str(args.get("reason") or ""),
            )
        except ValueError as exc:
            return False, str(exc)
        return True, json.dumps({"ok": True, "starred": ev["trace_id"], "skill_tag": ev["skill_tag"]}, ensure_ascii=False)
    if action == "unstar":
        tid = str(args.get("trace_id") or "").strip()
        if not tid:
            return False, "unstar requires trace_id"
        res = unstar_trace(agent_home, tid, store_root=store_root, reason=str(args.get("reason") or ""))
        if not res["removed_active"] and not res["retired_consolidated"]:
            return False, f"{tid!r} is not starred or selected for training."
        return True, json.dumps({"ok": True, "unstarred": tid, **res}, ensure_ascii=False)
    if action == "revert_adapter":
        return revert_adapter(store_root, reason=str(args.get("reason") or ""))
    return False, (
        f"Unknown star action {action!r}. Use action='star', 'unstar', 'list', or 'revert_adapter', "
        'e.g. {"action":"star","trace_id":"last","skill_tag":"steering","reason":"what worked and why"}'
    )


def split_train_holdout(
    stars: list[dict[str, Any]],
    holdout_ratio: float = 0.2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stratified split by skill_tag so held-out items match what the agent starred."""
    if len(stars) < 2:
        return list(stars), []
    by_tag: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in stars:
        by_tag[s.get("skill_tag", "general")].append(s)
    train, holdout = [], []
    for tag in sorted(by_tag):
        group = by_tag[tag]
        if len(group) == 1:
            train.extend(group)
            continue
        n_val = max(1, round(len(group) * holdout_ratio))
        if n_val >= len(group):
            n_val = len(group) - 1
        holdout.extend(group[-n_val:])
        train.extend(group[:-n_val])
    if not holdout and len(train) >= 2:
        holdout.append(train.pop())
    return train, holdout


def _prune_selected(store: Any, max_selected_rows: int, batch_id: str, now_ts: str) -> int:
    if max_selected_rows <= 0:
        return 0
    decisions = store.latest_decisions()
    selected_ids = [d["experience_id"] for d in store.decisions() if d.get("status") == "selected"]
    # Keep insertion order of still-selected items, deduplicated
    seen: set[str] = set()
    active_selected = []
    for eid in selected_ids:
        if eid not in seen and decisions.get(eid, {}).get("status") == "selected":
            seen.add(eid)
            active_selected.append(eid)
    excess = len(active_selected) - max_selected_rows
    if excess <= 0:
        return 0
    for eid in active_selected[:excess]:
        store.append(store.decisions_path, {
            "experience_id": eid,
            "decision": "defer",
            "status": "retired",
            "reason": f"FIFO replay cap ({max_selected_rows} rows)",
            "batch_id": batch_id,
            "created_at": now_ts,
            "decided_at": now_ts,
        })
    return excess


def prepare_consolidation_batch(
    agent_home: Path,
    store_root: Path,
    *,
    holdout_ratio: float = 0.2,
    min_stars: int = 25,
    max_selected_rows: int = 5000,
    method: str = "sft",
) -> Optional[dict[str, Any]]:
    """Convert active stars into Afterlife train + eval_only experiences and a training request."""
    stars = active_stars(agent_home)
    if len(stars) < min_stars:
        return None
    from afterlife.schemas import build_experience
    from afterlife.store import Store, new_id, utc_now

    store = Store(store_root)
    if not store.exists():
        raise FileNotFoundError(f"Afterlife store missing at {store_root}")

    train_stars, holdout_stars = split_train_holdout(stars, holdout_ratio=holdout_ratio)
    existing_ids = store.experience_ids()
    batch_id = new_id("batch")
    train_ids, holdout_ids, dynamic_probes = [], [], []

    def _add(star_item: dict[str, Any], status: str) -> Optional[str]:
        trace = memory.get_trace(agent_home, star_item["trace_id"])
        if trace is None:
            return None
        msgs = list(trace.get("messages") or [])
        if not msgs or msgs[-1].get("role") != "assistant":
            msgs = [{"role": "user", "content": trace.get("prompt") or "(prompt)"},
                    {"role": "assistant", "content": trace.get("prose") or trace.get("raw_output") or ""}]
        exp = build_experience({
            "messages": msgs,
            "tags": [star_item.get("skill_tag", "general"), "starred",
                     "steered" if trace.get("steering_before") else "unsteered"],
            "session_id": trace.get("session_id"),
            "trajectory_ref": trace["trace_id"],
        })
        if exp["experience_id"] not in existing_ids:
            store.append(store.experiences_path, exp)
            existing_ids.add(exp["experience_id"])
        ts = utc_now()
        store.append(store.decisions_path, {
            "experience_id": exp["experience_id"],
            "decision": "nominate" if status == "selected" else "defer",
            "status": status,
            "reason": star_item.get("reason") or f"starred ({star_item.get('skill_tag', 'general')})",
            "batch_id": batch_id,
            "created_at": ts,
            "decided_at": ts,
        })
        if status == "eval_only":
            dynamic_probes.append({
                "id": f"star-{trace['trace_id']}",
                "prompt": trace.get("prompt") or msgs[0].get("content", ""),
                "skill_tag": star_item.get("skill_tag", "general"),
                "steered_with": trace.get("steering_before") or {},
            })
        return exp["experience_id"]

    for s in train_stars:
        eid = _add(s, "selected")
        if eid:
            train_ids.append(eid)
    for s in holdout_stars:
        eid = _add(s, "eval_only")
        if eid:
            holdout_ids.append(eid)
    if not train_ids:
        return None

    if dynamic_probes:
        probes_path = store_root / "probes.jsonl"
        with open(probes_path, "a", encoding="utf-8") as f:
            for p in dynamic_probes:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    retired_count = _prune_selected(store, max_selected_rows, batch_id, utc_now())

    req_id = new_id("req")
    store.save_request({
        "request_id": req_id,
        "status": "pending",
        "method": method,
        "batch_id": batch_id,
        "created_at": utc_now(), "requested_at": utc_now(),
    })

    now = datetime.now(timezone.utc).isoformat()
    with open(_stars_path(agent_home), "a", encoding="utf-8") as f:
        for s in stars:
            f.write(json.dumps({
                "event": "consolidated",
                "trace_id": s["trace_id"],
                "batch_id": batch_id,
                "timestamp": now,
            }, ensure_ascii=False) + "\n")

    return {
        "batch_id": batch_id,
        "request_id": req_id,
        "train_count": len(train_ids),
        "holdout_count": len(holdout_ids),
        "dynamic_probes": len(dynamic_probes),
        "retired_count": retired_count,
    }

