import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pull


class PollTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        for directory in ("private/state", "private/backups", "status", "releases"):
            (root / directory).mkdir(parents=True)
        self.store = root / "private/state/commons.json"
        self.store.write_text("before")
        self.status = root / "status/release.txt"
        self.repo = root / "upstream"
        self.repo.mkdir()
        self.git("init", "-q", "-b", "main")
        (self.repo / "modulo-site").mkdir()
        self.old = self.commit("modulo-site/index", "v1")
        self.live = self.old
        self.updates = []
        self.mocks = patch.multiple(pull, ROOT=root, UPSTREAM=str(self.repo),
                                    running=lambda: self.live, activate=self.activate,
                                    validate=lambda sha: self.fail("unexpected build"),
                                    verify=lambda sha: None)
        self.mocks.start()
        self.addCleanup(self.mocks.stop)
        pull.poll()

    def git(self, *args):
        return subprocess.check_output(["git", "-c", "user.name=test", "-c",
            "user.email=test@example.org", *args], cwd=self.repo, text=True).strip()

    def commit(self, name, text):
        (self.repo / name).write_text(text)
        self.git("add", ".")
        self.git("commit", "-qm", text)
        return self.git("rev-parse", "HEAD")

    def activate(self, sha):
        self.updates.append(sha)
        self.live = sha

    def test_unrelated_commit(self):
        other = self.commit("README", "docs")
        pull.poll()
        self.assertIn(f"Latest: {other}", self.status.read_text())
        self.assertIn("Status: current", self.status.read_text())
        self.assertEqual(self.updates, [])

    def test_failed_validation(self):
        self.commit("modulo-site/index", "broken")
        with patch.object(pull, "validate", side_effect=RuntimeError("private detail")):
            with self.assertRaises(RuntimeError):
                pull.poll()
        self.assertEqual(self.updates, [])
        self.assertIn("validation failed", self.status.read_text())
        self.assertNotIn("private detail", self.status.read_text())

    def test_bad_release_preserves_later_writes(self):
        new = self.commit("modulo-site/index", "v2")

        def check(sha):
            if sha == new:
                self.store.write_text("later")
                raise RuntimeError("unhealthy")

        with patch.object(pull, "validate"), patch.object(pull, "verify", check):
            with self.assertRaises(RuntimeError):
                pull.poll()
        self.assertEqual(self.updates, [new, self.old])
        self.assertEqual(self.store.read_text(), "later")
        self.assertIn("rolled back", self.status.read_text())
        self.assertIn(f"Deployed: {self.old}", self.status.read_text())
        pull.poll()
        self.assertIn("retry paused", self.status.read_text())
        self.assertEqual(self.updates, [new, self.old])
        with patch.object(pull, "verify", side_effect=RuntimeError("outage")):
            with self.assertRaises(RuntimeError):
                pull.poll()
        self.assertIn("health check failed", self.status.read_text())

    def test_preparation_failure_retries(self):
        new = self.commit("modulo-site/index", "v2")
        obstacle = self.store.parents[1] / "rollback.tmp"
        obstacle.mkdir()
        with patch.object(pull, "validate"):
            with self.assertRaises(OSError):
                pull.poll()
            obstacle.rmdir()
            pull.poll()
        self.assertEqual(self.updates, [new])

    def test_successful_release(self):
        new = self.commit("modulo-site/index", "v2")
        with patch.object(pull, "validate") as validate:
            pull.poll()
            pull.poll()
        validate.assert_called_once_with(new)
        self.assertEqual(self.updates, [new])
        self.assertIn(f"Deployed: {new}", self.status.read_text())
        backups = self.store.parents[1] / "backups"
        self.assertEqual([p.read_text() for p in backups.iterdir()], ["before"])

    def test_interrupted_cutover(self):
        new = self.commit("modulo-site/index", "v2")
        with patch.object(pull, "validate"), patch.object(pull, "verify", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                pull.poll()
        self.assertIn("Deployed: unknown", self.status.read_text())
        pull.poll()
        self.assertEqual(self.updates, [new, self.old])
