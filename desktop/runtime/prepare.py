"""Stage the target's locked runtime inputs and tracked application sources."""
import hashlib
import io
import platform
import shutil
import subprocess
import tarfile
import urllib.request
import os
from pathlib import Path

base = Path(__file__).resolve().parent
root = base.parents[1]
native = base.parent / "src-tauri"
resources = native / "resources"
artifacts = {
    "osx-64": "535116f6c9ef426f43ca9500615954951fc6f0664f98d43f0d20bc02d6ee8acf",
    "osx-arm64": "9288bb5412a65b1f71ee0651292750fe53c91bd49561707a5d4d164d6afdeb6f",
    "linux-64": "ac4e93e4e20c41525042e7c789efc6a3a615a954dfed52afebe83ddafe4199ad",
    "win-64": "5f16d17c6f363188752199f35792427e5cd3fb273490858213468969091064c9",
}


def stage_manager(target):
    name = "micromamba-2.10.0-1.tar.bz2"
    wheel = Path(os.environ.get("HABITAT_BUILD_MANAGER", base / name))
    if not wheel.exists():
        url = f"https://conda.anaconda.org/conda-forge/{target}/{name}"
        with urllib.request.urlopen(url, timeout=60) as response:
            payload = response.read()
    else:
        payload = wheel.read_bytes()
    if hashlib.sha256(payload).hexdigest() != artifacts[target]:
        raise ValueError("Micromamba checksum mismatch")
    binary = "Library/bin/micromamba.exe" if target == "win-64" else "bin/micromamba"
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:bz2") as archive:
        for member in archive.getmembers():
            if member.name == binary or (member.name.startswith("info/licenses/") and member.isfile()):
                archive.extract(member, resources, filter="data")
    manager = resources / binary
    manager.chmod(0o755)


def stage():
    target = {
        ("Darwin", "x86_64"): "osx-64", ("Darwin", "arm64"): "osx-arm64",
        ("Linux", "x86_64"): "linux-64", ("Windows", "AMD64"): "win-64",
    }[(platform.system(), platform.machine())]
    if resources.exists():
        if resources.is_symlink() or not (resources / "bridge.py").exists():
            if any(resources.iterdir()):
                raise ValueError("Unexpected contents in the generated resources folder")
        shutil.rmtree(resources)
    resources.mkdir()
    stage_manager(target)
    for device in (["cpu"] if target.startswith("osx") else ["cpu", "cuda"]):
        digest = hashlib.sha256()
        for suffix in ("conda", "txt"):
            lock = base / "locks" / f"{target}-{device}.{suffix}"
            digest.update(lock.read_bytes())
            shutil.copyfile(lock, resources / f"{device}.{suffix}")
        (resources / f"{device}.version").write_text(digest.hexdigest()[:16])
    for file in ("bridge.py", "server.py", "memory_budget.py"):
        shutil.copyfile(base / file, resources / file)
    sources = ["habitat/habitat", "modulo/modulo", "modulo/community/vectors.yaml",
               "afterlife/src/afterlife", "LICENSE", "THIRD_PARTY_NOTICES.md", "afterlife/LICENSE", "afterlife/LICENSES"]
    files = subprocess.check_output(["git", "ls-files", "-z", "--", *sources], cwd=root)
    for raw in files.split(b"\0"):
        if raw:
            path = Path(raw.decode())
            (resources / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / path, resources / path)


if __name__ == "__main__":
    stage()
