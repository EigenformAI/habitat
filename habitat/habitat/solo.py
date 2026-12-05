"""Private, serialized self-turns with Habitat's persistent steering state."""
from __future__ import annotations

import json
import logging

from habitat import scratchpad, solo_bench, solo_library, solo_research, solo_rest
from habitat.mind import CHARS_PER_TOKEN, Mind, now_utc, trim

log = logging.getLogger(__name__)
RESEARCH_WINDOW_TURNS = 4


class SoloMind(Mind):
    def __init__(self, hab, agent, host, steer_factory=None):
        super().__init__(hab, agent, host, steer_factory=steer_factory)
        self.agent.transcripts.chmod(0o700)
        self.solo_logs = agent.home / "solo-logs" / agent.epoch
        self.solo_logs.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.solo_logs.chmod(0o700)

    def _save_transcript(self, ended=False, steering=None):
        super()._save_transcript(ended=ended, steering=steering)
        self.transcript_path.chmod(0o600)

    def _log(self, record):
        path = self.solo_logs / f"{self.session.id}.jsonl"
        with path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        path.chmod(0o600)

    def _step(self, messages, tools=None, **options):
        s, cfg = self.session, self.hab.model
        self.host.select_model(self.agent.model_name(cfg.name))
        with self.host.adapter(self.agent.name, s.run_id, s.adapter_path) as model:
            s.steer.model = model
            try:
                result = s.steer.step(messages, max_new_tokens=cfg.max_new_tokens,
                                      temperature=cfg.temperature, top_p=cfg.top_p, tools=tools, **options)
            finally:
                s.steer.model = None
        s.messages.append({"role": "assistant", "content": result.raw_output})
        s.messages.extend(result.tool_messages())
        return result

    def _bench(self, args: dict, limits: dict[str, int]) -> tuple[bool, str]:
        s, action = self.session, args.get("action")
        if action == "compare" and limits["comparisons"] >= 1:
            return False, "Only one private comparison may run per block."
        try:
            ok, message = solo_bench.run(self.agent, s, self.host, self.hab, args)
        except Exception:
            if action == "compare":
                limits["comparisons"] += 1
            log.exception("%s: private comparison failed", self.agent.name)
            self._log({"time": now_utc().isoformat(), "kind": "bench_error",
                       "block": s.wakes, "tool": solo_bench.TOOL_NAME})
            return False, "The private comparison failed; see the operator log."
        if ok and action == "compare":
            limits["comparisons"] += 1  # a rejected request does not use up the block's comparison
        return ok, message

    def _optional_turn(self, kind: str, limits: dict[str, int]) -> bool:
        s = self.session
        history = trim(s.messages, int(self.hab.model.context_tokens * CHARS_PER_TOKEN))
        result = self._step(history, tools=[scratchpad.SCHEMA, solo_bench.SCHEMA,
                                            solo_library.SCHEMA, solo_rest.SCHEMA,
                                            solo_research.SCHEMA])
        outcomes = []
        continue_window = False
        resting = False
        for call in result.other_tool_calls:
            args = call.arguments if isinstance(call.arguments, dict) else {}
            action = args.get("action")
            if call.name == scratchpad.TOOL_NAME:
                ok, message = scratchpad.run(self.agent, s.id, args.get("text"))
            elif call.name == solo_bench.TOOL_NAME:
                ok, message = self._bench(args, limits)
            elif call.name == solo_research.TOOL_NAME:
                if action == "search" and limits["searches"] >= 2:
                    ok, message = False, "Only two literature searches may run per block."
                else:
                    if action == "search":
                        limits["searches"] += 1
                    try:
                        ok, message = solo_research.run(self.agent, s, self.hab, args)
                    except Exception:
                        ok, message = False, "Literature search failed; see the operator log."
                        log.exception("%s: private literature search failed", self.agent.name)
            elif call.name == solo_library.TOOL_NAME:
                ok, message = solo_library.run(self.agent, s, self.hab, args)
            elif call.name == solo_rest.TOOL_NAME:
                ok, message = solo_rest.run(self.agent, s, args)
                resting = ok
            else:
                ok, message = False, "Only private notes, bench, literature, library and rest are available."
            new = ok and (
                (call.name == solo_bench.TOOL_NAME and action == "compare")
                or (call.name == solo_research.TOOL_NAME and action == "search")
                or (call.name == solo_library.TOOL_NAME and message.startswith("Private note recorded"))
                or (call.name == scratchpad.TOOL_NAME and message.startswith("Working notes"))
            )
            outcomes.append({"name": call.name, "action": action, "ok": ok, "new": new})
            s.messages.append({"role": "tool", "content": json.dumps({
                "name": call.name, "ok": ok, "message": message}, ensure_ascii=False)})
            if ok and (call.name == solo_bench.TOOL_NAME and action in ("compare", "read", "assess")
                       or call.name == solo_research.TOOL_NAME and action in ("search", "read")):
                continue_window = True
            if kind == "research" and ok and call.name != solo_rest.TOOL_NAME:
                continue_window = True
            if (kind == "research" and not ok and call.name == solo_bench.TOOL_NAME
                    and action == "compare" and limits["comparisons"] >= 1):
                continue_window = True
        self._log({"time": now_utc().isoformat(), "kind": kind, "block": s.wakes,
                   "raw_output": result.raw_output, "tools": outcomes,
                   "steering_before": result.steering_before, "steering_after": result.steering_after,
                   "modulo_calls": [{"name": r.name, "arguments": r.arguments, "ok": r.ok,
                                     "message": r.message} for r in result.tool_results],
                   "degenerate_reason": result.degenerate_reason,
                   "repeated": result.repeated_output is not None})
        self._save_transcript()
        return continue_window and not resting

    def block(self, turns: int = 8) -> list[str]:
        """Run one private block followed by the optional instruments."""
        if not 1 <= turns <= 12:
            raise ValueError("solo blocks must have 1-12 core turns")
        if self.session_expired():
            if self.session is not None:
                # Do not run the Discord debrief or drop live steering at a private rollover.
                self._save_transcript(ended=True)
                self.session = None
            self.start_session("private")
        s = self.session
        s.wakes += 1
        limits = {"comparisons": 0, "searches": 0}
        s.messages.append({"role": "user", "content":
                           "You have some private time. No one is waiting for a response."})
        notes = scratchpad.read(self.agent, s.id)
        if notes:
            s.messages.append({"role": "tool", "content":
                               "[Your provisional working notes from earlier private blocks]\n" + notes})
        for turn in range(turns):
            history = trim(s.messages, int(self.hab.model.context_tokens * CHARS_PER_TOKEN))
            result = self._step(history, tools=[solo_bench.SCHEMA])
            outcomes = []
            for call in result.other_tool_calls:
                args = call.arguments if isinstance(call.arguments, dict) else {}
                if call.name == solo_bench.TOOL_NAME:
                    ok, message = self._bench(args, limits)
                else:
                    ok, message = False, "Only steering tools and bench are available during private turns."
                outcomes.append({"name": call.name, "action": args.get("action"), "ok": ok,
                                 "new": ok and call.name == solo_bench.TOOL_NAME and args.get("action") == "compare"})
                s.messages.append({"role": "tool", "content": json.dumps({
                    "name": call.name, "ok": ok, "message": message}, ensure_ascii=False)})
            self._log({"time": now_utc().isoformat(), "kind": "solo", "block": s.wakes,
                       "turn": turn, "raw_output": result.raw_output, "tools": outcomes,
                       "steering_before": result.steering_before, "steering_after": result.steering_after,
                       "modulo_calls": [{"name": r.name, "arguments": r.arguments, "ok": r.ok,
                                         "message": r.message} for r in result.tool_results],
                       "degenerate_reason": result.degenerate_reason,
                       "repeated": result.repeated_output is not None})
            self._save_transcript()
            if turn + 1 < turns and not result.tool_messages() and not outcomes:
                s.messages.append({"role": "tool", "content": (
                    f"[status] Turn {turn + 1} of {turns}. No one is replying during this block; "
                    "the transcript is saved to be read later.\n"
                    f"Steering for your next turn:\n{s.steer.status()}\nThis turn is yours.")})

        # The other optional instruments live outside the core turns; only the bench is offered there too.
        note = ("[status] This private block has ended. Nothing is posted to Discord. "
                "If useful, revise your notes, request a blinded comparison, search public "
                "literature, consult your private vector library, or rest. None is required. "
                "A chosen comparison or literature search can receive immediate follow-up turns.")
        s.messages.append({"role": "tool", "content": note})
        if self._optional_turn("journal", limits):
            for _ in range(RESEARCH_WINDOW_TURNS):
                if not self._optional_turn("research", limits):
                    break
        log_path = self.solo_logs / f"{s.id}.jsonl"
        records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        if not solo_rest.seconds_remaining(self.agent):
            if solo_rest.repeating_without_new_evidence(records, turns):
                until = solo_rest.pause(self.agent, s, 60, "Three identical private blocks", "repetition")
                self._log({"time": now_utc().isoformat(), "kind": "rest", "block": s.wakes,
                           "source": "repetition", "until_utc": until})
        return []
