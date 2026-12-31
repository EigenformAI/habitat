"""Refresh distribution inputs on a build machine. Never run during app startup."""
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

base = Path(__file__).resolve().parent
root = base.parents[1]
targets = {
    "osx-64": "x86_64-apple-darwin",
    "osx-arm64": "aarch64-apple-darwin",
    "win-64": "x86_64-pc-windows-msvc",
    "linux-64": "x86_64-unknown-linux-gnu",
}


def requirements(cuda):
    for project in ("habitat", "modulo", "afterlife"):
        manifest = tomllib.loads((root / project / "pyproject.toml").read_text())
        for dep in manifest["project"]["dependencies"]:
            name = dep.split(">")[0]
            if name in {"modulo", "afterlife"}:
                continue
            if name == "autoawq" or (name == "bitsandbytes" and not cuda):
                continue
            yield dep
    yield "numpy<2.3"
    yield "sentencepiece==0.2.2"
    yield "peft==0.15.2"
    yield "huggingface-hub<1"
    yield "setuptools<81"


def resolve(target, device):
    intel = target == "osx-64"
    cuda = device == "cuda"
    if cuda and target not in ("win-64", "linux-64"):
        raise ValueError("No CUDA recipe for this target")
    dest = base / "locks" / f"{target}-{device}"
    env = dict(os.environ, CONDA_OVERRIDE_OSX="14.0", CONDA_OVERRIDE_GLIBC="2.31")
    plan = subprocess.check_output([
        sys.argv[1], "create", "--no-rc", "--dry-run", "--json", "-c", "conda-forge",
        "--platform", target, "-p", str(base / "solve"), "python=3.12", "pip",
        *(["pytorch=2.6.0=cpu*"] if intel else [])
    ], env=env)
    packages = json.loads(plan)["actions"]["LINK"]
    explicit = ["@EXPLICIT"]
    for pkg in packages:
        if not pkg["url"].startswith("https://conda.anaconda.org/conda-forge/") or len(pkg["sha256"]) != 64:
            raise ValueError(pkg["name"])
        explicit.append(pkg["url"] + "#" + pkg["sha256"])
    dest.with_suffix(".conda").write_text("\n".join(explicit) + "\n")
    # Intel torch comes from the explicit environment. Resolve universal wheel hashes
    # using the same torch metadata on arm64, then require pip to check Intel wheels.
    args = ["uv", "pip", "compile", "-", "--python-version", "3.12",
            "--python-platform", targets["osx-arm64" if intel else target],
            "--generate-hashes", "--no-header", "--no-annotate", "--only-binary", ":all:",
            "--output-file", str(dest.with_suffix(".txt"))]
    if intel:
        args.extend(["--no-emit-package", "torch"])
    if not target.startswith("osx"):
        args.extend(["--torch-backend", "cu128" if cuda else "cpu"])
    deps = [*requirements(cuda), "torch==2.6.0" if intel else "torch==2.7.1"]
    subprocess.run(args, input="\n".join(deps), text=True, check=True)


if __name__ == "__main__":
    resolve(sys.argv[2], sys.argv[3])
