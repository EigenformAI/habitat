"""Check each native build input without running a solver or loading a model."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import prepare


class RecipeChecks(unittest.TestCase):
    def test_native_resources_match_the_target_and_device(self):
        targets = [
            ("Darwin", "x86_64", "osx-64", {"cpu": None}),
            ("Darwin", "arm64", "osx-arm64", {"cpu": "2.7.1"}),
            ("Linux", "x86_64", "linux-64", {"cpu": "2.7.1+cpu", "cuda": "2.7.1+cu128"}),
            ("Windows", "AMD64", "win-64", {"cpu": "2.7.1+cpu", "cuda": "2.7.1+cu128"}),
        ]
        for system, machine, target, profiles in targets:
            with (
                self.subTest(target=target), TemporaryDirectory() as tmp,
                patch.object(prepare, "resources", Path(tmp) / "staged") as output,
                patch.object(prepare.platform, "system", return_value=system),
                patch.object(prepare.platform, "machine", return_value=machine),
                patch.object(prepare, "stage_manager") as manager,
            ):
                prepare.stage()
                manager.assert_called_once_with(target)
                self.assertRegex(prepare.artifacts[target], r"^[a-f0-9]{64}$")
                self.assertEqual({f.stem for f in output.glob("*.version")}, set(profiles))
                for name in ("bridge.py", "memory_budget.py", "server.py", "habitat/habitat/static/index.html"):
                    self.assertTrue((output / name).is_file(), name)
                for device, torch in profiles.items():
                    explicit, *urls = (output / f"{device}.conda").read_text().splitlines()
                    self.assertEqual(explicit, "@EXPLICIT")
                    self.assertTrue(urls)
                    for url in urls:
                        self.assertRegex(url, rf"^https://conda\.anaconda\.org/conda-forge/({target}|noarch)/[^#]+#[0-9a-f]{{64}}$")
                    self.assertTrue(any("/python-3.12." in url for url in urls))
                    wheels = (output / f"{device}.txt").read_text()
                    for dep in wheels.replace(chr(92) + "\n", " ").splitlines():
                        if dep and not dep.startswith("#"):
                            self.assertRegex(dep, r"^\S+==\S+ .*--hash=sha256:[0-9a-f]{64}")
                    if torch:
                        self.assertIn(f"torch=={torch} ", wheels)
                    else:
                        self.assertTrue(any("/pytorch-2.6.0-cpu" in url for url in urls))
                    self.assertEqual("bitsandbytes==" in wheels, target == "linux-64" and device == "cuda")
