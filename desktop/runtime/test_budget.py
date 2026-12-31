"""Offline selection checks. No model is loaded by this file."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import memory_budget as budget
from memory_budget import GiB, SMALL, estimate, recommendation

CPU = {"name":"Qwen/Qwen3-4B", "device_map":"cpu", "dtype":"fp32", "context_tokens":4096}
MAC = {"total":16*GiB, "available":12*GiB, "disk":23*GiB, "arch":"x86_64"}


class MemoryTests(unittest.TestCase):
    def setUp(self):
        cached = patch.object(budget, "cached_snapshot", return_value=None)
        self.cache = cached.start()
        self.addCleanup(cached.stop)

    def test_fp32_intel_and_risky_explicit_profile(self):
        with patch.object(sys, "platform", "darwin"):
            self.assertEqual(recommendation(CPU, MAC), SMALL)
            self.assertEqual(CPU["name"], "Qwen/Qwen3-4B")
            small = estimate(SMALL, "fp32", "cpu", 4096, 1, MAC)
            saved = estimate(CPU["name"], "fp32", "cpu", 4096, 2, MAC)
            self.assertTrue(small["fits"])
            self.assertFalse(saved["fits"])
            self.assertGreater(saved["weights"], 14.9 * GiB)
            self.assertGreater(saved["peak"], MAC["total"])
            self.assertEqual(saved["cache"], 1.125 * GiB)
            self.assertLess(saved["download"], 8 * GiB)
            self.assertFalse(estimate(SMALL, "fp32", "cpu", 4096, 1, dict(MAC,available=4*GiB))["fits"])

    def test_precision_shared_memory_and_limited_dedicated_video_memory(self):
        with patch.object(sys, "platform", "linux"):
            roomier = dict(MAC,total=64*GiB,available=50*GiB)
            self.assertEqual(recommendation(CPU, roomier), CPU["name"])
            self.assertEqual(recommendation(CPU, dict(roomier,available=9*GiB)), SMALL)
        info = dict(MAC,arch="arm64",unified=True)
        self.assertFalse(estimate(CPU["name"], "fp32", "cpu", 4096, 1, info)["fits"])
        self.assertLess(estimate(SMALL, "fp16", "cpu", 1024, 1, info)["peak"],
                        estimate(SMALL, "fp32", "cpu", 4096, 1, info)["peak"])
        gpu = dict(MAC,gpu_total=24*GiB,gpu_free=6*GiB)
        profile = dict(CPU, device_map="cuda", dtype="bf16")
        self.assertEqual(recommendation(profile, gpu), SMALL)
        self.assertFalse(estimate(CPU["name"], "bf16", "cuda", 4096, 2, gpu)["fits"])
        self.assertTrue(estimate(CPU["name"], "bf16", "cuda", 4096, 2, dict(gpu,gpu_free=21*GiB))["fits"])
        self.assertFalse(estimate("other/id", "fp32", "cpu", 4096, 1, MAC)["fits"])
        self.assertFalse(estimate(SMALL, "fp32", "cpu", 4096, 1, dict(MAC,disk=1))["fits"])

    def test_cached_config_and_index_override_uncached_estimates(self):
        with TemporaryDirectory() as scratch:
            folder = Path(scratch)
            self.cache.return_value = folder
            (folder/"config.json").write_text(json.dumps(dict(torch_dtype="float16", num_hidden_layers=12,
                  num_key_value_heads=3, head_dim=128)))
            (folder/"model.safetensors.index.json").write_text(json.dumps(dict(metadata=dict(total_size=3*GiB))))
            one=estimate("test/fixture","fp32","cpu",1024,1,MAC)
            three=estimate("test/fixture","fp32","cpu",2048,3,MAC)
            self.assertEqual(one["weights"], 6*GiB)
            self.assertEqual(three["cache"], 2*one["cache"])
            self.assertGreater(three["peak"], one["peak"])
            self.assertEqual(three["weights"], one["weights"])
