"""Run one Commons poll. Install outside the releases directory."""

import fcntl
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/home/modulo-commons")
UPSTREAM = "https://github.com/EigenformAI/habitat.git"
CONFIG = Path(__file__).resolve().parent


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def output(*args, **kwargs):
    return subprocess.check_output(args, text=True, **kwargs).strip()


def atomic(path, text, mode=0o600):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.chmod(mode)
    tmp.replace(path)


def site(sha):
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise ValueError("Expected a full release SHA")
    return ROOT / "releases" / sha / "modulo-site"


def running():
    tags = []
    for service, image in (("api", "api"), ("modulo-commons-web", "site")):
        name = f"modulo-commons-{service}-1"
        tag = output("docker", "inspect", "-f", "{{.Config.Image}}", name)
        tags.append(tag.removeprefix(f"modulo-commons-{image}:"))
    if tags[0] != tags[1] or not site(tags[0]).is_dir():
        raise RuntimeError("Inconsistent release")
    return tags[0]


def compose(sha, *args):
    run("docker", "compose", "-p", "modulo-commons", "--project-directory", site(sha),
        "--env-file", ROOT / "private/compose.env", "-f", CONFIG / "compose.yaml",
        "-f", CONFIG / "status.yaml", *args, env=dict(os.environ, COMMONS_RELEASE=sha))


def validate(sha):
    directory = site(sha)
    if not directory.exists():
        with tempfile.TemporaryDirectory(dir=ROOT / "releases") as tmp:
            archive = Path(tmp) / "site.tar"
            run("git", "-C", ROOT / "private/source.git", "archive", "-o", archive,
                sha, "modulo-site")
            run("tar", "-xf", archive, "-C", tmp)
            directory.parent.mkdir(exist_ok=True)
            (Path(tmp) / "modulo-site").rename(directory)
    if directory.is_symlink() or not (directory / "test/commons-server.test.mjs").is_file():
        raise RuntimeError("Missing Commons test suite")
    run("docker", "run", "--rm", "--network=none", "--read-only", "--tmpfs", "/tmp",
        "--user", "1000:1000", "--cap-drop=ALL", "--security-opt=no-new-privileges",
        "-v", f"{directory}:/app:ro", "-w", "/app", "node:24-alpine", "node", "--test")
    compose(sha, "build")


def activate(sha):
    compose(sha, "up", "-d", "--no-build", "--pull", "never", "--wait", "--wait-timeout", "90")


def verify(sha):
    if running() != sha:
        raise RuntimeError("Unexpected active release")
    for endpoint in ("/", "/api/health", "/api/posts"):
        response = output("curl", "-fsS", "--retry", "4", "--retry-all-errors",
                          "--max-time", "10", f"https://commons.eigenform.ai{endpoint}")
        if endpoint == "/":
            if not response:
                raise RuntimeError("Empty home page")
            continue
        body = json.loads(response)
        if endpoint == "/api/health" and body.get("ok") is not True:
            raise RuntimeError("Health check failed")
        if endpoint == "/api/posts" and not isinstance(body.get("posts"), list):
            raise RuntimeError("Feed check failed")


def poll():
    private = ROOT / "private"
    pending = private / "rollback"
    rejected = private / "rejected-tree"
    deployed = latest = "unknown"
    status = "inspection failed"

    def publish(message):
        checked = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        atomic(ROOT / "status/release.txt",
               f"Deployed: {deployed}\nLatest: {latest}\nLast checked: {checked}\n"
               f"Status: {message}\nPolling: every 15 minutes; stale after 30 minutes\n", 0o644)
        print(deployed, latest, message, flush=True)

    def recover():
        nonlocal status, deployed
        status = "rollback failed"
        deployed = "unknown"
        previous, failed_tree = pending.read_text().split()
        activate(previous)
        verify(previous)
        deployed = previous
        atomic(rejected, failed_tree)
        pending.unlink()
        status = "rolled back"

    try:
        if pending.exists():
            recover()
            return
        deployed = running()
        status = "fetch failed"
        repo = private / "source.git"
        if not repo.exists():
            run("git", "init", "--bare", "-q", repo)
        git = ("git", "-C", repo)
        run(*git, "fetch", "-q", "--no-tags", UPSTREAM, "+refs/heads/main:refs/heads/main")
        latest = output(*git, "rev-parse", "refs/heads/main")
        tree = output(*git, "rev-parse", f"{latest}:modulo-site")
        if tree == output(*git, "rev-parse", f"{deployed}:modulo-site"):
            status = "health check failed"
            verify(deployed)
            status = "current" if deployed == latest else "current (no site changes)"
            return
        if rejected.exists() and rejected.read_text() == tree:
            status = "health check failed; retry paused"
            verify(deployed)
            status = "previous cutover failed; retry paused"
            return
        status = "validation failed"
        publish("validating")
        validate(latest)
        status = "backup failed"
        backup = private / "backups" / f"commons-pre-{latest[:12]}-{time.time_ns()}.json"
        shutil.copyfile(private / "state/commons.json", backup)
        backup.chmod(0o600)
        status = "preparing cutover failed"
        previous = deployed
        deployed = "unknown"
        publish("deploying")
        atomic(pending, f"{previous} {tree}")
        status = "cutover interrupted; recovery pending"
        try:
            activate(latest)
            verify(latest)
        except Exception:
            recover()
            raise
        deployed = latest
        pending.unlink()
        rejected.unlink(missing_ok=True)
        status = "current"
    finally:
        publish(status)


if __name__ == "__main__":
    os.umask(0o077)
    with (ROOT / "private/commons-deploy.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        poll()
