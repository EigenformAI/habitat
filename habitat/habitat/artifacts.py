"""Private immutable artifact snapshots and explicit requests for operator review."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from habitat import workspace

NAME = "artifact"
ARTIFACT_ID = re.compile(r"[a-f0-9]{32}")
MAX_ARTIFACTS = 64
MAX_FILES = 8
FIELDS = {"title": 120, "summary": 800, "reproduce": 1200, "results": 1000, "limitations": 800}
SCHEMA = {"type": "function", "function": {
    "name": NAME,
    "description": ("Collect reusable work as a private snapshot. Only submit asks the operator to review an "
                    "exact artifact for a GitHub PR. Do not include secrets, transcripts or Discord text."),
    "parameters": {"type": "object", "properties": {
        "action": {"type": "string", "enum": ["save", "list", "read", "submit"]},
        "artifact_id": {"type": "string"}, "workspace": {"type": "string"},
        "file": {"type": "string", "description": "On read, optionally retrieve a specific snapshotted file."},
        "files": {"type": "array", "items": {"type": "string"}, "maxItems": MAX_FILES,
                  "description": "Optional exact file list from your workspace; no automatic evidence export."},
        "query": {"type": "string", "description": "Filter list by title, summary or artifact ID."},
        **{key: {"type": "string", "description": f"Required on save, 1–{limit} characters."}
           for key, limit in FIELDS.items()},
    }, "required": ["action"]},
}}


def _root(agent) -> Path:
    return agent.home / f"artifacts-{agent.epoch}"


def _target(agent, artifact_id) -> Path:
    if not isinstance(artifact_id, str) or not ARTIFACT_ID.fullmatch(artifact_id):
        raise ValueError("Supply a valid artifact ID.")
    return _root(agent) / artifact_id


def _sha(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _id(data: dict) -> str:
    return _sha(json.dumps(data, sort_keys=True, ensure_ascii=False))[:32]


def _load(path: Path) -> dict:
    manifest = json.loads((path / "artifact.json").read_text(encoding="utf-8"))
    stable = {k: v for k, v in manifest.items() if k not in ("artifact_id", "session", "block", "created_utc")}
    if manifest["artifact_id"] != path.name or _id(stable) != path.name:
        raise ValueError("Artifact manifest does not match its ID.")
    return manifest


def _read_file(path: Path, manifest: dict, name: str) -> str:
    if not isinstance(name, str) or name not in manifest["files"]:
        raise ValueError("File is not in this artifact.")
    text = workspace.read_file(path / "files", name)
    if _sha(text) != manifest["files"][name]:
        raise ValueError("Artifact file does not match the snapshot.")
    return text


def inventory(agent, query: str = "", submitted_only: bool = False) -> list[dict]:
    items = []
    for path in sorted(_root(agent).glob("*")):
        if not ARTIFACT_ID.fullmatch(path.name):
            continue
        submitted = (path / "submitted").is_file()
        if submitted_only and not submitted:
            continue
        manifest = _load(path)
        if query in " ".join(manifest[k] for k in ("title", "summary", "artifact_id")).casefold():
            items.append({k: manifest[k] for k in ("artifact_id", "title", "created_utc")} | {"submitted": submitted})
    return sorted(items, key=lambda item: item["created_utc"], reverse=True)


def _save(agent, session, hab, args: dict) -> str:
    summary = {key: args.get(key) for key in FIELDS}
    if any(not isinstance(v, str) or not v.strip() or len(v) > FIELDS[k] for k, v in summary.items()):
        raise ValueError("Supply title, summary, reproduce, results and limitations within their size limits.")
    names = args.get("files", [])
    if (not isinstance(names, list) or len(names) > MAX_FILES
            or any(not workspace._matches(workspace.FILENAME, name) for name in names)):
        raise ValueError("Supply at most eight explicit workspace filenames.")
    files = {}
    if names:
        path = workspace.directory(agent, args.get("workspace"))
        files = {name: workspace.read_file(path, name) for name in names}
    stable = {"version": 1, **summary, "agent": agent.name, "model": agent.model_name(hab.model.name),
              "epoch": agent.epoch, "adapter": session.run_id, "files": {name: _sha(text) for name, text in files.items()}}
    artifact_id = _id(stable)
    target = _target(agent, artifact_id)
    if target.exists():
        return artifact_id
    target.parent.mkdir(mode=0o700, exist_ok=True)
    if sum(1 for _ in target.parent.iterdir()) >= MAX_ARTIFACTS:
        raise ValueError("Private artifact limit reached.")
    staging = Path(tempfile.mkdtemp(dir=target.parent))
    try:
        manifest = {**stable, "artifact_id": artifact_id, "session": session.id, "block": session.wakes,
                    "created_utc": datetime.now(timezone.utc).isoformat()}
        (staging / "artifact.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
        (staging / "files").mkdir()
        for name, text in files.items():
            workspace.write_file(staging / "files", name, text)
        staging.rename(target)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return artifact_id


def run(agent, session, hab, args: dict) -> tuple[bool, str]:
    try:
        action = args.get("action")
        if action == "save":
            artifact_id = _save(agent, session, hab, args)
            return True, f"Saved private artifact {artifact_id}. Nothing was submitted or published."
        if action == "list":
            query = args.get("query", "")
            if not isinstance(query, str):
                return False, "Query must be text."
            return True, json.dumps(inventory(agent, query[:120].casefold())[:10], ensure_ascii=False)
        if action not in ("read", "submit"):
            return False, "Use save, list, read or submit."
        if action == "submit" and not hab.lab.artifact_repo:
            return False, "GitHub review requests are not configured; the artifact can stay private."
        path = _target(agent, args.get("artifact_id"))
        manifest = _load(path)
        if action == "read":
            if "file" in args:
                return True, _read_file(path, manifest, args["file"])
            return True, json.dumps(manifest, ensure_ascii=False)
        request = path / "submitted"
        if request.exists():
            if request.read_text(encoding="utf-8").strip() != hab.lab.artifact_repo:
                return False, "This snapshot was already submitted to a different review destination."
        else:
            with request.open("x", encoding="utf-8") as f:
                f.write(hab.lab.artifact_repo + "\n")
        return True, "Queued this exact snapshot for operator review. Nothing was sent to GitHub."
    except (OSError, ValueError, KeyError) as exc:
        if isinstance(exc, ValueError):
            return False, str(exc)
        return False, "Artifact unavailable; check the ID or ask the operator."


def export(agent, artifact_id: str, repo: str, dest: Path) -> Path:
    """Export only an explicitly submitted, hash-verified snapshot. Never call GitHub."""
    target = _target(agent, artifact_id)
    if not repo or (target / "submitted").read_text(encoding="utf-8").strip() != repo:
        raise ValueError("No explicit submission to the configured GitHub repository.")
    manifest = _load(target)
    files = {name: _read_file(target, manifest, name) for name in manifest["files"]}
    # Session IDs are private; content, model, adapter, and selected file hashes stay reproducible.
    public = {k: v for k, v in manifest.items() if k not in ("session", "block")}
    output = dest / artifact_id
    output.mkdir(mode=0o700)
    try:
        (output / "artifact.json").write_text(json.dumps(public, indent=2, ensure_ascii=False) + "\n",
                                               encoding="utf-8")
        if files:
            (output / "files").mkdir()
            for name, text in files.items():
                workspace.write_file(output / "files", name, text)
    except Exception:
        shutil.rmtree(output)
        raise
    return output
