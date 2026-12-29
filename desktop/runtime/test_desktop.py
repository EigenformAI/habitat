"""Use isolated local data. Model and network use are excluded by default."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import bridge
from server import LocalSession
from fastapi import FastAPI
from fastapi.testclient import TestClient
from habitat import config


class SessionTest(unittest.TestCase):
    def test_webview_session(self):
        app = FastAPI()

        @app.post("/api/message")
        @app.get("/api/state")
        def ok():
            return {"agents": [{"name": "ash"}]}

        root = "http://127.0.0.1:55505"
        session = LocalSession(app, 55505, "a" * 64)
        with TestClient(session, base_url=root) as client:
            self.assertEqual(client.get("/api/state").status_code, 403)
            client.headers["cookie"] = session.cookie.decode()
            self.assertEqual(client.get("/api/state").status_code, 200)
            self.assertEqual(client.get("/api/state", headers={"host": "localhost:55505"}).status_code, 403)
            for headers in ({}, {"origin": "null"}, {"origin": root + ".invalid"}, {"origin":"https://example.org"}):
                self.assertEqual(client.post("/api/message", headers=headers).status_code, 403)
            self.assertEqual(client.post("/api/message", headers={"origin":root}).status_code, 200)

    def test_failure_never_publishes_partial_room_and_retry_reuses_stores(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(bridge,"DATA",Path(temp)), \
                patch.object(bridge,"ROOM",Path(temp)/"room"), patch.object(bridge,"prepare_model") as fetch:
            settings = dict(model="Qwen/Qwen3-1.7B", names=["ash"], sharing="off")
            approved = bridge.setup("review","cpu",settings)
            self.assertFalse(bridge.ROOM.exists())
            fetch.side_effect = OSError()
            with self.assertRaises(OSError):
                bridge.setup("create","cpu",approved)
            self.assertFalse(bridge.ROOM.exists())
            fetch.side_effect = None
            self.assertEqual(approved,bridge.setup("create","cpu",approved))
            cfg = config.load(bridge.ROOM / bridge.CONFIG)
            saved = cfg.agents[0].store / "config.toml"
            original = saved.read_bytes()
            with self.assertRaises(config.ConfigError):
                bridge.setup("create","cpu",approved)
            with patch.object(bridge,"check_runtime"):
                report = bridge.inspect("cpu")
                self.assertEqual(report["existing"], approved)
                self.assertFalse(report["confirm"])
                with (bridge.ROOM / bridge.CONFIG).open("a") as f:
                    f.write("\n# edited settings\n")
                self.assertTrue(bridge.inspect("cpu")["confirm"])
            self.assertEqual(saved.read_bytes(), original)
            self.assertFalse(cfg.commons.enabled)
            with patch.object(cfg.model,"name","Qwen/Qwen3-4B"), self.assertRaises(config.ConfigError):
                bridge.check_stores(cfg)


    def test_snapshot_populates_offline_default_and_rejects_a_changed_revision(self):
        metadata = SimpleNamespace(sha="approved", siblings=[SimpleNamespace(rfilename="model.safetensors", size=1)])
        with patch("huggingface_hub.HfApi.model_info", return_value=metadata), \
                patch("huggingface_hub.try_to_load_from_cache", return_value=None), \
                patch("huggingface_hub.snapshot_download", return_value="/snapshots/approved") as download:
            bridge.prepare_model("example/model")
            self.assertEqual(download.call_args.kwargs["revision"], "main")
            download.return_value = "/snapshots/new"
            with self.assertRaisesRegex(config.ConfigError, "changed"):
                bridge.prepare_model("example/model")

    def test_incompatible_checkpoint_is_rejected_before_weights_download(self):
        metadata = SimpleNamespace(siblings=[SimpleNamespace(rfilename="pytorch_model.bin")])
        with patch("huggingface_hub.HfApi.model_info", return_value=metadata), \
                patch("huggingface_hub.snapshot_download") as download:
            with self.assertRaisesRegex(config.ConfigError, "Safetensors"):
                bridge.prepare_model("example/model")
            download.assert_not_called()

if __name__ == "__main__":
    unittest.main()
