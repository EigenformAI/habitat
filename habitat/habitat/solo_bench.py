"""Private, agent-requested blinded comparisons; never publishes or trains."""
from __future__ import annotations

import json
import hashlib
import math
import random
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

from habitat import commons_tool
from habitat.config import AgentConfig, HabitatConfig
from modulo import SteeringAgent
from modulo.chat import chat_prompt, encode

TOOL_NAME = "bench"
QUESTION_LIMIT = 400
NOTES_LIMIT = 1000
SAMPLE_TOKENS = 96
MIN_CREATED_SPLIT_HALF = 0.4
PROBE_SYSTEM = "Answer the question directly."
TRIAL_ID = re.compile(r"[0-9a-f]{32}")
CONDITIONS = ("baseline", "real", "random")

SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Optional private instrument: compare one question under no steering, a vector you choose, "
            "and an equally strong random direction. Samples A/B/C are shuffled and the map stays hidden "
            "until you record an assessment. This is not evidence of a general effect."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["compare", "read", "assess", "skip"]},
                "question": {"type": "string", "description": "one question, up to 400 characters"},
                "concept": {"type": "string", "description": "one vector on your menu"},
                "strength": {"type": "number", "description": "signed fraction in [-1.0, +1.0] of the layer's residual norm (within the vector's safe range)"},
                "trial_id": {"type": "string", "description": "trial to read or assess"},
                "guess": {"type": "string", "enum": ["A", "B", "C", "none"],
                          "description": "which sample seems to be the named vector, if any"},
                "notes": {"type": "string", "description": "provisional observation, up to 1000 characters"},
            },
            "required": ["action"],
        },
    },
}


def _root(agent: AgentConfig) -> Path:
    root = agent.home / "solo-bench" / agent.epoch
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    root.chmod(0o700)
    return root


def _path(agent: AgentConfig, trial_id: object) -> Path | None:
    if not isinstance(trial_id, str) or not TRIAL_ID.fullmatch(trial_id):
        return None
    return _root(agent) / f"{trial_id}.json"


def pending_trials(agent: AgentConfig) -> list[str]:
    return sorted(path.stem for path in _root(agent).glob("*.json")
                  if json.loads(path.read_text(encoding="utf-8"))["assessment"] is None)


def _save(path: Path, trial: dict, *, new: bool = False) -> None:
    data = json.dumps(trial, ensure_ascii=False, indent=2) + "\n"
    if new:
        with path.open("x", encoding="utf-8") as out:
            out.write(data)
        path.chmod(0o600)
    else:
        temp = path.with_suffix(f".{secrets.token_hex(4)}.tmp")
        with temp.open("x", encoding="utf-8") as out:
            out.write(data)
        temp.chmod(0o600)
        temp.replace(path)


def _blinded(trial: dict) -> str:
    return json.dumps({
        "trial_id": trial["trial_id"], "samples": trial["samples"],
        "note": "Labels are blinded. You can assess later, or leave this unassessed.",
    }, ensure_ascii=False)


def _maybe_publish_vector_review(cfg: HabitatConfig, agent: AgentConfig, session, trial: dict) -> None:
    """Publish qualified vector recipes and bench reviews to the dedicated Commons API."""
    if not cfg.commons.enabled:
        return
    assessment = trial.get("assessment") or {}
    guess = assessment.get("guess")
    condition_map = trial.get("condition_map") or {}
    actual_condition = condition_map.get(guess, "none")
    hit = actual_condition == "real"
    if not hit:
        return

    steer = getattr(session, "steer", None)
    concept = trial.get("vector")
    created_map = (getattr(steer, "created", None) or {}) if steer is not None else {}
    created_meta = created_map.get(concept) if isinstance(created_map, dict) else None
    if created_meta is not None:
        split_half = created_meta.get("split_half")
        if split_half is None or float(split_half) < MIN_CREATED_SPLIT_HALF:
            return
        recipe = {
            "more": created_meta.get("more"),
            "less": created_meta.get("less"),
            "split_half": split_half,
        }
        origin = "created"
    else:
        registry = getattr(steer, "registry", None)
        entry = registry.get(concept) if registry is not None else None
        recipe = {
            "description": getattr(entry, "description", None),
            "sign_convention": getattr(entry, "sign_convention", None),
            "source": getattr(entry, "source", None),
        }
        origin = "builtin"

    relative_layer = None
    model = getattr(steer, "model", None)
    if model is not None and isinstance(trial.get("layer"), int):
        try:
            from modulo.hooks import num_layers
            total_layers = num_layers(model)
            if total_layers > 0:
                relative_layer = round(trial["layer"] / total_layers, 4)
        except Exception:
            pass

    payload = {
        "concept": concept,
        "origin": origin,
        "model": trial.get("model"),
        "layer": trial.get("layer"),
        "relative_layer": relative_layer,
        "vector_sha256": trial.get("vector_sha256"),
        "recipe": recipe,
        "trial": {
            "trial_id": trial.get("trial_id"),
            "agent": trial.get("agent"),
            "strength": trial.get("strength"),
            "question": trial.get("question"),
            "guess": guess,
            "actual_condition": actual_condition,
            "hit": hit,
            "notes": assessment.get("notes"),
            "samples": {
                cond: trial["samples"][label][:400]
                for label, cond in condition_map.items()
                if label in (trial.get("samples") or {})
            },
            "recorded_utc": assessment.get("recorded_utc"),
        },
    }
    try:
        commons_tool.publish_vector_review(cfg, agent, payload)
    except Exception:
        pass


def _samples(host, agent: AgentConfig, session, model_name: str, question: str, concept: str,
             strength: float, seed: int, random_seed: int) -> dict[str, str]:
    import torch

    from habitat.gpu import ModelHost

    if not isinstance(host, ModelHost):
        raise TypeError("a GPU ModelHost is required")
    devices = [torch.cuda.current_device()] if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        host.select_model(model_name)
        with host.adapter(agent.name, session.run_id, session.adapter_path) as model:
            tokenizer = host.tokenizer
            text = chat_prompt(tokenizer, [
                {"role": "system", "content": PROBE_SYSTEM},
                {"role": "user", "content": question},
            ])
            inputs = encode(tokenizer, text, model.device)
            prompt_len = inputs.input_ids.shape[1]
            samples = {}
            for condition in CONDITIONS:
                probe = SteeringAgent(
                    model, tokenizer, registry=session.steer.registry, model_name=model_name,
                    control=condition if condition != "baseline" else "sham",
                    control_seed=random_seed, rotate_created=True, measure_unsteered_nll=False,
                )
                if condition != "baseline":
                    ok, message = probe.apply(concept, strength)
                    if not ok:
                        raise ValueError(message)
                torch.manual_seed(seed)
                with probe._build_steering_context(prompt_len):
                    output = probe._generate_ids(inputs, SAMPLE_TOKENS, temperature=0, top_p=1.0)
                samples[condition] = probe._decode(output, prompt_len)
    return samples


def run(agent: AgentConfig, session, host, cfg: HabitatConfig, args: dict,
        generate=None) -> tuple[bool, str]:
    if not isinstance(args, dict):
        return False, "Pass bench arguments as an object."
    action = args.get("action")
    if action in ("read", "assess", "skip"):
        path = _path(agent, args.get("trial_id", args.get("trial")))
        if path is None or not path.is_file():
            return False, "Unknown private trial ID."
        trial = json.loads(path.read_text(encoding="utf-8"))
        if action == "read":
            return True, (_blinded(trial) if trial["assessment"] is None or
                          trial["assessment"].get("declined") else
                          json.dumps({"trial_id": trial["trial_id"], "samples": trial["samples"],
                                      "condition_map": trial["condition_map"],
                                      "assessment": trial["assessment"]}, ensure_ascii=False))
        if trial["assessment"] is not None:
            return False, "This trial has already been assessed."
        if action == "skip":
            trial["assessment"] = {"guess": None, "notes": None, "declined": True,
                                   "recorded_utc": datetime.now(timezone.utc).isoformat()}
            _save(path, trial)
            return True, "Trial left unassessed. No conditions were revealed."
        guess, notes = args.get("guess"), args.get("notes")
        if guess not in ("A", "B", "C", "none") or not isinstance(notes, str) or len(notes) > NOTES_LIMIT:
            example = json.dumps({
                "name": "bench",
                "arguments": {
                    "action": "assess",
                    "trial_id": trial["trial_id"],
                    "guess": "A",
                    "notes": "Sample A matched the steered property.",
                },
            })
            return False, (
                "Missing or invalid guess/notes. Pass guess in A/B/C/none and notes (<=1000 chars), "
                f"e.g. {example}"
            )
        trial["assessment"] = {"guess": guess, "notes": notes,
                               "recorded_utc": datetime.now(timezone.utc).isoformat()}
        _save(path, trial)
        _maybe_publish_vector_review(cfg, agent, session, trial)
        return True, json.dumps({"trial_id": trial["trial_id"],
                                 "condition_map": trial["condition_map"],
                                 "assessment_recorded": True}, ensure_ascii=False)

    if action != "compare":
        return False, "Use compare, read, assess, or skip."
    question, concept, strength = args.get("question"), args.get("concept"), args.get("strength")
    if not isinstance(question, str) or not question.strip() or len(question) > QUESTION_LIMIT:
        return False, f"Choose one question of at most {QUESTION_LIMIT} characters."
    if not isinstance(concept, str):
        return False, "Choose a vector on your menu."
    entry = session.steer.registry.get(concept)
    if entry is None:
        return False, "That vector is not on your model-matched menu."
    if isinstance(strength, str):
        try:
            strength = float(strength)
        except ValueError:
            pass
    if (type(strength) not in (float, int) or not math.isfinite(strength)
            or not max(entry.safe_strength_min, -1.0) <= strength <= min(entry.safe_strength_max, 1.0)
            or strength == 0):
        lo, hi = max(entry.safe_strength_min, -1.0), min(entry.safe_strength_max, 1.0)
        return False, f"Choose a nonzero strength in [{lo:g}, {hi:g}] (fraction of the layer's residual norm)."
    pending = pending_trials(agent)
    if pending:
        assess_call = json.dumps({
            "name": "bench",
            "arguments": {"action": "assess", "trial_id": pending[0], "guess": "A", "notes": "Observation."},
        })
        skip_call = json.dumps({
            "name": "bench", "arguments": {"action": "skip", "trial_id": pending[0]},
        })
        return False, (
            f"Pending trial {pending[0]} is still open. Assess it with {assess_call} "
            f"or skip it with this call: {skip_call}"
        )
    model_name = agent.model_name(cfg.model.name)
    seed, random_seed = secrets.randbelow(2**31), secrets.randbelow(2**31)
    generator = generate or _samples
    # The model is lent only for this synchronous job; it does not alter the agent's steering state.
    samples = generator(host, agent, session, model_name, question.strip(), concept,
                        float(strength), seed, random_seed)
    order = list(CONDITIONS)
    random.SystemRandom().shuffle(order)
    labels = dict(zip("ABC", order))
    trial_id = secrets.token_hex(16)
    trial = {
        "version": 1, "trial_id": trial_id, "created_utc": datetime.now(timezone.utc).isoformat(),
        "agent": agent.name, "epoch": agent.epoch, "session_id": session.id,
        "wake": session.wakes, "model": model_name, "adapter": session.run_id,
        "vector": concept, "vector_sha256": session.steer.registry.vector_sha256(entry),
        "layer": entry.layer, "strength": strength, "question": question.strip(),
        "protocol": {"system_prompt": PROBE_SYSTEM, "conditions": list(CONDITIONS),
                     "random_control": "equal-norm random direction, not a no-op placebo",
                     "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
        "sampling": {"max_new_tokens": SAMPLE_TOKENS, "temperature": 0, "top_p": 1,
                     "seed": seed, "random_direction_seed": random_seed},
        "samples": {label: samples[condition] for label, condition in labels.items()},
        "condition_map": labels, "assessment": None,
    }
    if len(set(samples.values())) == 1:
        trial["assessment"] = {"guess": None, "tie": True,
                               "recorded_utc": trial["created_utc"]}
    _save(_root(agent) / f"{trial_id}.json", trial, new=True)
    if trial["assessment"] is not None:
        return True, json.dumps({"trial_id": trial_id, "tie": True,
                                 "message": "All three outputs were identical. No guess is needed.",
                                 "sample": samples["baseline"]}, ensure_ascii=False)
    return True, _blinded(trial)
