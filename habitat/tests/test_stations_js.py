"""Runs the live plate's truth rules (stations.test.js) under Node, when Node 18+ is installed."""
import shutil
import subprocess
from pathlib import Path

import pytest


def test_conservatory_plate_rules():
    node = shutil.which("node")
    version = subprocess.run([node, "--version"], capture_output=True, text=True).stdout if node else ""
    if not version.startswith("v") or int(version[1:].split(".")[0]) < 18:
        pytest.skip("needs Node 18 or newer for node --test")
    here = Path(__file__).parent
    proc = subprocess.run([node, "--test", "stations.test.js"], cwd=here, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
