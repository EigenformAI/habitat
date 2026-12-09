"""Bounded, agent-owned text workspaces. Only copies enter or leave the sandbox."""
from __future__ import annotations

import json
import os
import re
import selectors
import subprocess
import tempfile
import time
from pathlib import Path
from uuid import uuid4

from habitat import solo_bench

NAME = "workspace"
FILE_BYTES = 16_384
MAX_FILES = 16
MAX_WORKSPACES = 64
MAX_OUTPUT_FILES = 4
OUTPUT_BYTES = 6 * (MAX_OUTPUT_FILES * FILE_BYTES + 4096) + 4096
RUNTIME = "/usr/bin/podman"
WINDOWS_EXECUTION_ERROR = "Running agent-written code requires the Linux Podman sandbox. Host execution is disabled."
IDENTIFIER = re.compile(r"[a-z][a-z0-9-]{0,31}")
FILENAME = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}")
SCHEMA = {"type": "function", "function": {
    "name": NAME,
    "description": ("Keep flat text files in a private experiment workspace. Run Python with no network or "
                    "host access. Only named output_files are copied back. export_bench exports one assessed "
                    "trial's bounded metadata and samples for local analysis."),
    "parameters": {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["list", "read", "write", "run", "export_bench"]},
        "workspace": {"type": "string", "description": "Lowercase workspace ID, e.g. humor-study"},
        "file": {"type": "string", "description": "A flat filename, or the Python entry point for run"},
        "text": {"type": "string"},
        "trial_id": {"type": "string"},
        "output_files": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_OUTPUT_FILES},
    }, "required": ["action", "workspace"]},
}}

# The container has no host mounts. Even the entry point, inputs and named outputs are byte copies.
DRIVER = r"""
import json, os, resource, stat, subprocess, sys, tempfile

request = json.load(sys.stdin)
for name, text in request["files"].items():
    with open(name, "x", encoding="utf-8") as f:
        f.write(text)

def limits():
    resource.setrlimit(resource.RLIMIT_FSIZE, (16384, 16384))
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))

result = {"timed_out": False, "exit_code": None, "files": {}}
with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
    try:
        result["exit_code"] = subprocess.run(
            [sys.executable, "-EBs", request["file"]], stdin=subprocess.DEVNULL,
            stdout=out, stderr=err, preexec_fn=limits, timeout=8, check=False
        ).returncode
    except subprocess.TimeoutExpired:
        result["timed_out"] = True
    for key, stream in (("stdout", out), ("stderr", err)):
        stream.seek(0)
        result[key] = stream.read(2048).decode("utf-8", "replace")

for name in request["output_files"]:
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as f:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                data = f.read(16385)
                if len(data) <= 16384:
                    result["files"][name] = data.decode("utf-8")
    except (OSError, UnicodeError):
        pass
print(json.dumps(result, ensure_ascii=False))
"""


def _matches(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value)


def directory(agent, key: str, *, create: bool = False) -> Path:
    if not _matches(IDENTIFIER, key):
        raise ValueError("Workspace ID must be lowercase letters, digits or hyphens, starting with a letter.")
    root = agent.home / f"workspaces-{agent.epoch}"
    path = root / key
    if root.is_symlink() or path.is_symlink():
        raise ValueError("Workspace directories cannot be symbolic links.")
    if create:
        root.mkdir(mode=0o700, exist_ok=True)
        if not path.exists() and sum(1 for _ in root.iterdir()) >= MAX_WORKSPACES:
            raise ValueError("Private workspace limit reached.")
        path.mkdir(mode=0o700, exist_ok=True)
    return path


def read_file(path: Path, name: str) -> str:
    if not _matches(FILENAME, name):
        raise ValueError("Use a flat filename without spaces or path separators.")
    source = path / name
    if source.is_symlink() or not source.is_file():
        raise ValueError(f"File not found: {name}")
    with source.open("rb") as f:
        data = f.read(FILE_BYTES + 1)
    if len(data) > FILE_BYTES:
        raise ValueError(f"File exceeds {FILE_BYTES} bytes: {name}")
    return data.decode("utf-8")


def write_file(path: Path, name: str, text: str) -> None:
    if not _matches(FILENAME, name) or not isinstance(text, str) or len(text.encode("utf-8")) > FILE_BYTES:
        raise ValueError(f"Supply a flat filename and UTF-8 text no larger than {FILE_BYTES} bytes.")
    if not (path / name).is_file() and sum(1 for _ in path.iterdir()) >= MAX_FILES:
        raise ValueError("Private workspace file limit reached.")
    with tempfile.NamedTemporaryFile(dir=path, delete=False) as temp:
        temp.write(text.encode("utf-8"))
    Path(temp.name).replace(path / name)


def evidence(agent, trial_id) -> dict:
    path = solo_bench._path(agent, trial_id)
    if path is None or path.is_symlink() or not path.is_file():
        raise ValueError("No such private bench trial.")
    trial = json.loads(path.read_text(encoding="utf-8"))
    if not trial.get("assessment") or trial["assessment"].get("declined"):
        raise ValueError("Only assessed, revealed trials can be exported. Blinding is still in effect.")
    return {key: trial[key] for key in (
        "trial_id", "model", "adapter", "vector", "vector_sha256", "layer", "strength", "question",
        "protocol", "sampling", "samples", "condition_map", "assessment",
    )}


def _collect(process, seconds: int = 20) -> bytes:
    deadline = time.monotonic() + seconds
    data = bytearray()
    with selectors.DefaultSelector() as ready:
        ready.register(process.stdout, selectors.EVENT_READ)
        while ready.select(max(0, deadline - time.monotonic())):
            chunk = os.read(process.stdout.fileno(), 8192)
            if not chunk:
                process.wait(timeout=max(0, deadline - time.monotonic()))
                return bytes(data)
            data.extend(chunk)
            if len(data) > OUTPUT_BYTES:
                raise ValueError("Sandbox response exceeded its output limit.")
            if time.monotonic() >= deadline:
                break
    raise TimeoutError("Sandbox startup or execution timed out.")


def sandbox(image: str, request: dict) -> dict:
    if os.name == "nt":
        raise ValueError(WINDOWS_EXECUTION_ERROR)
    if not os.getuid() or not _matches(re.compile(r"sha256:[a-f0-9]{64}"), image):
        raise ValueError("Execution requires an unprivileged service user and a trusted local Podman image ID.")
    env = {key: os.environ[key] for key in ("HOME", "USER", "LOGNAME", "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS")
           if key in os.environ}
    env["PATH"] = "/usr/bin:/bin"
    status = subprocess.run([RUNTIME, "info", "--format", "json"], capture_output=True, env=env,
                            timeout=8, check=True)
    host = json.loads(status.stdout)["host"]
    if (not host["security"]["rootless"] or not host["security"]["seccompEnabled"]
            or host["cgroupVersion"] != "v2"
            or not {"memory", "pids"}.issubset(host["cgroupControllers"])):
        raise ValueError("Execution requires rootless Podman with seccomp and delegated memory and PID limits.")
    for base in (Path("/usr/share"), Path("/etc"), Path.home() / ".config"):
        mounts = base / "containers" / "mounts.conf"
        if mounts.exists() and any(line.strip() and not line.lstrip().startswith("#")
                                   for line in mounts.read_text(encoding="utf-8").splitlines()):
            raise ValueError("Execution is disabled while Podman has automatic host mounts.")
    name = "habitat-python-" + uuid4().hex
    cmd = [
        RUNTIME, "run", "--rm", "--name", name, "--interactive", "--pull=never", "--no-healthcheck",
        "--network=none", "--http-proxy=false", "--read-only", "--read-only-tmpfs=false", "--image-volume=ignore",
        "--cap-drop=all", "--security-opt=no-new-privileges", "--user=65534:65534",
        "--ipc=private", "--pid=private", "--pids-limit=16", "--log-driver=none", "--timeout=14",
        "--memory=128m", "--memory-swap=128m", "--ulimit=core=0:0",
        *(["--cpus=1"] if "cpu" in host["cgroupControllers"] else []),
        "--tmpfs=/work:rw,noexec,nosuid,nodev,size=2m,mode=1777",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=2m,mode=1777",
        "--workdir=/work", "--entrypoint=/usr/local/bin/python", image, "-IBc", DRIVER,
    ]
    with tempfile.TemporaryFile() as stdin:
        stdin.write(json.dumps(request, ensure_ascii=False).encode("utf-8"))
        stdin.seek(0)
        with subprocess.Popen(cmd, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env) as p:
            try:
                response = _collect(p)
                if p.returncode != 0:
                    raise ValueError("Sandbox failed to start or was stopped by a resource limit.")
                result = json.loads(response)
                if (not isinstance(result, dict)
                        or type(result.get("timed_out")) is not bool
                        or (result.get("exit_code") is not None and type(result["exit_code"]) is not int)
                        or not isinstance(result.get("stdout"), str)
                        or not isinstance(result.get("stderr"), str)
                        or not isinstance(result.get("files"), dict)):
                    raise ValueError("Invalid sandbox response.")
                outputs = result["files"]
                if any(name not in request["output_files"] or not isinstance(text, str)
                       or len(text.encode("utf-8")) > FILE_BYTES for name, text in outputs.items()):
                    raise ValueError("Invalid sandbox output file.")
                return result
            finally:
                if p.poll() is None:
                    p.kill()
                    subprocess.run([RUNTIME, "rm", "--force", name], env=env, timeout=8,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run(agent, image: str, args: dict) -> tuple[bool, str]:
    try:
        action = args.get("action")
        path = directory(agent, args.get("workspace"), create=action in ("write", "export_bench"))
        name = args.get("file")
        if action == "list":
            return True, json.dumps(sorted(f.name for f in path.iterdir()) if path.exists() else [])
        if action == "read":
            return True, read_file(path, name)
        if action == "write":
            write_file(path, name, args.get("text"))
            return True, "Saved privately."
        if action == "export_bench":
            data = evidence(agent, args.get("trial_id"))
            write_file(path, name, json.dumps(data, ensure_ascii=False, indent=2))
            return True, "Saved assessed bench evidence privately; do not submit it without reviewing the contents."
        if action != "run":
            return False, "Use list, read, write, export_bench or run."
        if os.name == "nt":
            return False, WINDOWS_EXECUTION_ERROR
        if not image:
            return False, "Python execution is disabled until the operator configures a trusted sandbox image."
        if not _matches(FILENAME, name) or not name.endswith(".py"):
            return False, "Choose a Python file in this workspace."
        outputs = args.get("output_files", [])
        if (not isinstance(outputs, list) or len(outputs) > MAX_OUTPUT_FILES
                or any(not _matches(FILENAME, item) for item in outputs)):
            return False, "Name at most four flat output files."
        files = {f.name: read_file(path, f.name) for f in path.iterdir()} if path.exists() else {}
        if name not in files:
            return False, "Write the Python file in this workspace first."
        if set(outputs).intersection(files):
            return False, "Use new filenames for outputs; input files are not changed by runs."
        if len(files) + len(set(outputs)) > MAX_FILES:
            return False, "Private workspace file limit reached."
        result = sandbox(image, {"file": name, "output_files": outputs, "files": files})
        for output in outputs:
            text = result["files"].get(output)
            if text is not None:
                write_file(path, output, text)
        return True, json.dumps({"exit_code": result["exit_code"], "timed_out": result["timed_out"],
                                 "stdout": result["stdout"][:2048], "stderr": result["stderr"][:2048],
                                 "output_files": sorted(set(outputs).intersection(result["files"]))},
                                ensure_ascii=False)
    except ValueError as exc:
        return False, str(exc)
    except (OSError, subprocess.SubprocessError, KeyError, TypeError):
        return False, "Workspace or rootless sandbox unavailable; ask the operator."
