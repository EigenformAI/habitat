"""The `afterlife` tool: an agent runs the Afterlife CLI on its own store.

The agent passes the CLI arguments as a string. Operator commands, --home and
--operator are refused, and the agent can't name files: a command that needs
--file gets one written from `file_content`, or the agent's own transcript of
the current session when file_content is "@transcript".
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from importlib.resources import files
from pathlib import Path
from typing import Optional

TOOL_NAME = "afterlife"
MAX_OUTPUT_CHARS = 4000

AGENT_COMMANDS = {
    "skill", "add", "import", "nominate", "reject", "defer", "external", "list", "show",
    "policy", "methods", "preview", "train", "retry", "status", "eval", "activate", "rollback",
}
FILE_COMMANDS = {"add", "import", "nominate", ("policy", "set"), ("policy", "check")}
FORBIDDEN_FLAGS = {"--home", "--operator", "--file"}

SCHEMA = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": (
            "Run an Afterlife command on your own memory store, e.g. args='status', "
            "args='skill' for guide topics, args='skill --section TOPIC' to read one topic, "
            "args='nominate --reason \"worth keeping\"' with file_content set to an experience as JSON, "
            "args='import --tag discord' with file_content='@transcript' to store this session's "
            "conversation so far, or args='train --request --method asft'. Output is JSON."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "args": {"type": "string", "description": "the command and its flags, without 'afterlife' or --file"},
                "file_content": {
                    "type": "string",
                    "description": "for commands that take --file: the file's content (JSON/JSONL), "
                                   "or '@transcript' for this session's conversation",
                },
            },
            "required": ["args"],
        },
    },
}


def _needs_file(argv: list[str]) -> bool:
    return argv[0] in FILE_COMMANDS or (len(argv) > 1 and (argv[0], argv[1]) in FILE_COMMANDS)


def check(argv: list[str]) -> Optional[str]:
    """Why argv isn't allowed, or None."""
    if not argv:
        return "No command given. Try args='status' or args='--help'."
    if argv[0] in ("--help", "-h"):
        return None
    if argv[0] not in AGENT_COMMANDS:
        return f"'{argv[0]}' isn't available to you. Commands: {', '.join(sorted(AGENT_COMMANDS))}."
    for a in argv:
        flag = a.split("=", 1)[0]
        if flag in FORBIDDEN_FLAGS:
            return (f"{flag} is set for you." if flag != "--file"
                    else "Pass the file's content as file_content instead of --file.")
    return None


def _skill(argv: list[str]) -> tuple[bool, str]:
    guide = files("afterlife").joinpath("SKILL.md").read_text(encoding="utf-8")
    headings = list(re.finditer(r"(?m)^## (.+)$", guide))
    sections = {"overview": guide[:headings[0].start()].strip()}
    for i, heading in enumerate(headings):
        name = re.sub(r"[^a-z0-9]+", "-", heading.group(1).lower()).strip("-")
        end = headings[i + 1].start() if i + 1 < len(headings) else len(guide)
        sections[name] = guide[heading.start():end].strip()
    if len(argv) == 1:
        result = {"overview": sections["overview"], "sections": list(sections),
                  "usage": "args='skill --section TOPIC' reads one section"}
    elif len(argv) == 3 and argv[1] == "--section" and argv[2] in sections:
        result = {"section": argv[2], "text": sections[argv[2]]}
    else:
        return False, "Choose skill or skill --section TOPIC. Topics: " + ", ".join(sections)
    out = json.dumps(result, ensure_ascii=False)
    if len(out) > MAX_OUTPUT_CHARS:
        return False, "This guide section exceeds the tool output limit."
    return True, out


def run(args: str, file_content: Optional[str], store: Path, transcript: Optional[Path],
        timeout: float = 120) -> tuple[bool, str]:
    """Run one agent command. Returns (ok, text for the tool result)."""
    try:
        argv = shlex.split(args or "")
    except ValueError as exc:
        return False, f"Couldn't parse args: {exc}"
    if argv and argv[0] == "afterlife":
        argv = argv[1:]
    problem = check(argv)
    if problem:
        return False, problem
    if argv[0] == "skill":
        return _skill(argv)
    tmp = None
    try:
        if file_content is not None and argv[0] not in ("--help", "-h") and _needs_file(argv):
            if file_content.strip() == "@transcript":
                if transcript is None or not transcript.exists():
                    return False, "There's no transcript for this session yet."
                argv += ["--file", str(transcript)]
            else:
                fd, tmp = tempfile.mkstemp(suffix=".json", prefix="afterlife-tool-")
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    f.write(file_content)
                argv += ["--file", tmp]
        elif _needs_file(argv) and argv[0] != "nominate":  # nominate also works with --id alone
            return False, f"'{' '.join(argv[:2])}' needs file_content."
        cmd = [sys.executable, "-m", "afterlife.cli", "--json", "--home", str(store), *argv]
        env = {**os.environ, "AFTERLIFE_HOME": str(store)}
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
    except subprocess.TimeoutExpired:
        return False, f"The command took longer than {timeout:.0f}s and was stopped."
    finally:
        if tmp:
            os.unlink(tmp)
    out = (proc.stdout or "").strip() or (proc.stderr or "").strip()
    if tmp:
        out = out.replace(tmp, "<file_content>")
    ok = proc.returncode == 0
    if ok and argv[0] not in ("--help", "-h", "skill"):
        try:  # compact JSON: fewer tokens in the agent's context
            out = json.dumps(json.loads(out), ensure_ascii=False, separators=(",", ":"))
        except json.JSONDecodeError:
            pass
    if len(out) > MAX_OUTPUT_CHARS:
        out = out[:MAX_OUTPUT_CHARS] + f"... [{len(out) - MAX_OUTPUT_CHARS} more characters cut]"
    return ok, out
