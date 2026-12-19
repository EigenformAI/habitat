"""The only code that touches the GPU.

ModelHost keeps one base model loaded at a time and its agents' Afterlife adapters
(PEFT, one named adapter per agent). Broker runs every GPU job, inference and
training alike, on a single worker thread, so jobs never overlap: a training
run can't be killed by an inference job grabbing VRAM, and inference waits
while training has the card.

Training needs the model out of VRAM (Qwen3-8B in bf16 is ~16 GB; Afterlife's
eval peaks around 19 GB), so a training job unloads it, runs the Afterlife
worker as a subprocess, and the next inference job loads it again.
"""
from __future__ import annotations

import asyncio
import gc
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)

LEAK_BYTES = 1 << 30   # more than this left after unloading means the weights are still referenced
DTYPES = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}


def detect_vram_gb() -> float:
    """Return total VRAM in GB for GPU 0, or 0.0 if CUDA is unavailable."""
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    except Exception:
        return 0.0


def recommend_profile(vram_gb: float) -> dict[str, Any]:
    if vram_gb >= 20.0:
        return {
            "tier": "24gb+",
            "name": "Qwen/Qwen3-32B-AWQ",
            "dtype": "fp16",
            "device_map": "cuda",
            "context_tokens": 8192,
            "max_new_tokens": 600,
            "eval_probe_max_new_tokens": 1024,
        }
    if vram_gb > 0.0:
        return {
            "tier": "10-16gb",
            "name": "meta-llama/Llama-3.1-8B-Instruct",
            "dtype": "4bit",
            "device_map": "cuda",
            "context_tokens": 4096,
            "max_new_tokens": 500,
            "eval_probe_max_new_tokens": 512,
        }
    return {
        "tier": "cpu",
        "name": "Qwen/Qwen3-4B",
        "dtype": "quanto-int4",
        "device_map": "cpu",
        "context_tokens": 4096,
        "max_new_tokens": 400,
        "eval_probe_max_new_tokens": 512,
    }


def discover_cached_models(hf_home: Optional[Path] = None) -> list[str]:
    """Return HuggingFace repo IDs already cached with weight files in HF_HOME/hub."""
    import os
    root = Path(hf_home or os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface"))
    hub = root / "hub"
    if not hub.is_dir():
        return []
    found = []
    for d in sorted(hub.glob("models--*")):
        if not d.is_dir():
            continue
        snaps = d / "snapshots"
        has_weights = any(snaps.glob("*/*.safetensors")) or any(snaps.glob("*/*.bin"))
        if has_weights:
            parts = d.name[len("models--"):].split("--", 1)
            if len(parts) == 2:
                found.append(f"{parts[0]}/{parts[1]}")
    return found


def infer_dtype(model_name: str, vram_gb: float) -> str:
    if vram_gb <= 0.0:
        return "quanto-int4"
    low = model_name.lower()
    if "awq" in low:
        return "fp16"
    if "bnb-4bit" in low or vram_gb < 20.0:
        return "4bit"
    return "bf16"


def _ensure_venv_bin_on_path() -> None:
    import os
    import sys
    bin_dir = str(Path(sys.executable).parent)
    path = os.environ.get("PATH", "")
    if bin_dir not in path.split(os.pathsep):
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{path}" if path else bin_dir


def hf_loader(name: str, dtype: str = "bf16", device_map: str = "cuda"):
    """Load an HF causal LM and its tokenizer (the default ModelHost loader)."""
    import torch
    import transformers.activations as _acts
    if not hasattr(_acts, "PytorchGELUTanh") and hasattr(_acts, "GELUTanh"):
        _acts.PytorchGELUTanh = _acts.GELUTanh
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(name)
    use_quanto = dtype in ("quanto-int4", "quanto-int8") or (
        dtype == "4bit" and device_map == "cpu" and "bnb-4bit" not in name.lower()
    )
    if use_quanto:
        _ensure_venv_bin_on_path()
        from transformers import QuantoConfig
        weights = "int8" if dtype == "quanto-int8" else "int4"
        qcfg = QuantoConfig(weights=weights)
        model = AutoModelForCausalLM.from_pretrained(
            name,
            quantization_config=qcfg,
            torch_dtype=torch.bfloat16,
            device_map=device_map,
        )
    elif dtype == "4bit":
        if "bnb-4bit" in name.lower():
            model = AutoModelForCausalLM.from_pretrained(name, device_map=device_map)
        else:
            from transformers import BitsAndBytesConfig
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(name, quantization_config=qcfg, device_map=device_map)
    else:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=getattr(torch, DTYPES[dtype]), device_map=device_map)
    return model.eval(), tokenizer


def adapter_key(agent: str, run_id: str) -> str:
    # PEFT adapter names become module attribute names: no dots or dashes.
    return re.sub(r"[^A-Za-z0-9_]", "_", f"{agent}__{run_id}")


class ModelHost:
    def __init__(self, name: str, loader: Optional[Callable[[], tuple[Any, Any]]] = None,
                 loader_factory: Optional[Callable[[str], tuple[Any, Any]]] = None):
        self.name = name
        self._loader_factory = loader_factory or (hf_loader if loader is None else None)
        self._loader = loader or (lambda: self._loader_factory(name))
        self.base = None          # the HF model
        self.model = None         # the model to generate with: base, or a PeftModel wrapping it
        self.tokenizer = None
        self._adapters: dict[str, str] = {}   # agent -> loaded adapter key
        self.generation = 0       # bumped on every load, so holders of `model` know to refresh

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def load(self) -> None:
        if self.loaded:
            return
        log.info("loading %s", self.name)
        self.base, self.tokenizer = self._loader()
        self.model = self.base
        self._adapters = {}
        self.generation += 1

    def select_model(self, name: str) -> None:
        """Switch weights only between Broker jobs; no adapters cross model boundaries."""
        if name == self.name:
            return
        if self._loader_factory is None:
            raise RuntimeError("this ModelHost has no loader factory for switching models")
        self.unload()
        if self.cuda_allocated() > LEAK_BYTES:
            raise RuntimeError("cannot switch models while the previous model still holds GPU memory")
        self.name = name
        self._loader = lambda: self._loader_factory(name)
        self.tokenizer = None

    def unload(self) -> None:
        if not self.loaded:
            return
        log.info("unloading %s", self.name)
        self.base = self.model = None
        self._adapters = {}
        gc.collect()
        left = self.cuda_allocated()
        if left:
            import torch
            torch.cuda.empty_cache()
            left = self.cuda_allocated()
        if left > LEAK_BYTES:
            log.error("%.1f GB still allocated after unloading: something kept a reference to the model", left / 1e9)

    @staticmethod
    def cuda_allocated() -> int:
        try:
            import torch
        except ImportError:
            return 0
        return torch.cuda.memory_allocated() if torch.cuda.is_available() else 0

    def _ensure_adapter(self, agent: str, run_id: str, path: Path) -> str:
        key = adapter_key(agent, run_id)
        if self._adapters.get(agent) == key:
            return key
        from peft import PeftModel
        if self.model is self.base:
            self.model = PeftModel.from_pretrained(self.base, str(path), adapter_name=key).eval()
        else:
            self.model.load_adapter(str(path), adapter_name=key)
        old = self._adapters.get(agent)
        self._adapters[agent] = key
        if old is not None:
            self.model.set_adapter(key)  # can't delete the active adapter
            self.model.delete_adapter(old)
        return key

    @contextmanager
    def adapter(self, agent: str, run_id: Optional[str], path: Optional[Path]):
        """Generate as `agent`: with its adapter if it has one, else the plain base model."""
        self.load()
        if run_id is not None and path is not None:
            key = self._ensure_adapter(agent, run_id, path)
            self.model.set_adapter(key)
            yield self.model
        else:
            disable = self.model.disable_adapter() if self.model is not self.base else nullcontext()
            with disable:
                yield self.model


class Broker:
    """Serialises GPU jobs onto one thread. `await broker.run(fn, ...)` from asyncio code."""

    def __init__(self, host: ModelHost, on_state: Optional[Callable[[str], None]] = None):
        self.host = host
        self.state = "idle"
        self._on_state = on_state
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu")

    def _set_state(self, state: str) -> None:
        self.state = state
        if self._on_state:
            try:
                self._on_state(state)
            except Exception:  # noqa: BLE001 - a status callback must never break a GPU job
                log.exception("state callback failed")

    def _wrap(self, state: str, fn: Callable, *args, **kwargs):
        self._set_state(state)
        try:
            return fn(*args, **kwargs)
        finally:
            self._set_state("idle")

    async def run(self, state: str, fn: Callable, *args, **kwargs):
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._pool, lambda: self._wrap(state, fn, *args, **kwargs))

    def run_sync(self, state: str, fn: Callable, *args, **kwargs):
        return self._pool.submit(self._wrap, state, fn, *args, **kwargs).result()

    def train(self, jobs: list[tuple[str, Callable[[], Any]]]) -> list[Any]:
        """Run training jobs (name, fn) back to back with the model unloaded. Call on the GPU thread."""
        if not jobs:
            return []
        self.host.unload()
        left = self.host.cuda_allocated()
        if left > LEAK_BYTES:
            # Training next to leftover weights could run out of memory mid-run; don't start it.
            raise RuntimeError(f"{left / 1e9:.1f} GB still allocated after unloading the model; not training")
        results = []
        for name, job in jobs:
            self._set_state(f"training:{name}")
            try:
                results.append(job())
            except Exception as exc:  # noqa: BLE001 - one agent's failed run mustn't stop the others
                log.exception("training for %s failed", name)
                results.append({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return results

    def shutdown(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
