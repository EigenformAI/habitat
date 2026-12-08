"""Run with unittest discover; no model, network, or GPU needed."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from afterlife.store import Store
from afterlife.worker import WorkerError, run_pending
from habitat import workspace


class NativePortabilityTests(unittest.TestCase):
    def test_store_lock_serializes_processes(self):
        code = """from afterlife.store import Store
from pathlib import Path
import sys
p = Path(sys.argv[1])
print('ready', flush=True)
with Store(p).locked():
    print('acquired', flush=True)
"""
        with tempfile.TemporaryDirectory() as d:
            with Store(Path(d)).locked():
                proc = subprocess.Popen([sys.executable, "-P", "-c", code, d], stdout=subprocess.PIPE, text=True)
                self.addCleanup(proc.stdout.close)
                self.addCleanup(proc.wait, 5)
                self.addCleanup(proc.kill)
                self.assertEqual(proc.stdout.readline().strip(), "ready")
                with self.assertRaises(subprocess.TimeoutExpired):
                    proc.wait(timeout=0.2)
            self.assertEqual(proc.communicate(timeout=5)[0].strip(), "acquired")
            self.assertEqual(proc.returncode, 0)

    @unittest.skipUnless(os.name == "nt", "Windows worker guard")
    def test_training_fails_before_starting_a_process(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(WorkerError, "POSIX"):
                run_pending(Store(Path(d)))

    @unittest.skipUnless(os.name == "nt", "Windows sandbox guard")
    def test_sandbox_fails_even_with_a_configured_image(self):
        with self.assertRaisesRegex(ValueError, "Host execution is disabled"):
            workspace.sandbox("sha256:" + "a" * 64, {})
