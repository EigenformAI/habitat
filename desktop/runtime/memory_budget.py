"""Estimate peak use at the requested context. All internal sizes are bytes."""
import json
import platform
import shutil
import sys
from pathlib import Path

GiB = 1 << 30
SMALL = "Qwen/Qwen3-1.7B"
# Offline estimates when no local checkpoint exists. Qwen3 uses grouped-query attention.
PRESETS = {
    SMALL: (1_720_000_000, 28, 8, 128),
    "Qwen/Qwen3-4B": (4_022_468_096, 36, 8, 128),
    "Qwen/Qwen3-8B": (8_190_000_000, 36, 8, 128),
}


def hardware(device):
    import psutil
    import torch
    ram = psutil.virtual_memory()
    cores = psutil.cpu_count(logical=False) or 0
    info = dict(arch=platform.machine(), cores=cores, threads=torch.get_num_threads(),
                capability=torch.backends.cpu.get_cpu_capability(), total=ram.total,
                available=ram.available, disk=shutil.disk_usage(Path.cwd()).free,
                unified=sys.platform == "darwin" and platform.machine() == "arm64")
    if device == "cuda" and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        info.update(gpu_free=free, gpu_total=total)
    return info


def cached_snapshot(model):
    from huggingface_hub import try_to_load_from_cache
    if not isinstance(model, str) or not model or ("/" not in model and model not in PRESETS):
        return None
    hit = try_to_load_from_cache(model, "config.json")
    return Path(hit).parent if isinstance(hit, str) else None


def dimensions(model):
    snapshot = cached_snapshot(model)
    if snapshot:
        try:
            cfg = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
            index = snapshot / "model.safetensors.index.json"
            size = 0
            if index.is_file():
                size = json.loads(index.read_text(encoding="utf-8"))["metadata"]["total_size"]
            if not size:
                size = sum(p.stat().st_size for p in snapshot.glob("*.safetensors") if p.is_file())
            kv = cfg.get("num_key_value_heads") or cfg["num_attention_heads"]
            dim = cfg.get("head_dim") or cfg["hidden_size"] // cfg["num_attention_heads"]
            bytes_per_weight = {"float16":2, "bfloat16":2, "float32":4}[cfg.get("torch_dtype") or cfg["dtype"]]
            if not cfg.get("quantization_config") and size and (model not in PRESETS or index.exists()):
                return (size // bytes_per_weight, cfg["num_hidden_layers"], kv, dim), size, "cache"
        except (OSError, KeyError, ValueError, TypeError, ZeroDivisionError):
            pass
    preset = PRESETS.get(model)
    if preset:
        return preset, 2 * preset[0], "estimate"
    return None, None, "unknown"


def estimate(model, dtype, device, context, agents, machine):
    shape, download, source = dimensions(model)
    warnings = []
    result = dict(source=source, download=download, peak=None, weights=None, cache=None,
                  warnings=warnings, fits=False)
    if not shape:
        warnings.append("Weight or attention details are unavailable. This model may exceed memory or use an unsupported format.")
        return result
    params, layers, heads, width = shape
    # Packed weights still have unquantized embeddings, scales and scratch buffers.
    per_weight = {"fp32":4, "bf16":2, "fp16":2, "quanto-int4":0.85, "quanto-int8":1.25, "4bit":0.85}.get(dtype)
    if per_weight is None:
        warnings.append("Memory use for this precision is unknown.")
        return result
    weights = int(params * per_weight)
    kv = 2 * layers * heads * width * context * (4 if dtype == "fp32" else 2)
    # Single shared model and active request. Reserve for Python, tools, attention
    # scratch, and the other agents' working state. These are planning allowances.
    scratch = max(GiB, weights // 5) + max(agents - 1, 0) * (GiB // 4)
    peak = weights + kv + scratch
    budget = min(machine["available"], machine["total"] * 0.8)
    if device == "cuda":
        free = min(machine.get("gpu_free", 0), machine.get("gpu_total", 0) * 0.9)
        if peak > free:
            warnings.append("The estimated peak exceeds available video memory. Choose a smaller model or CPU.")
        if budget < scratch + min(download, 4 * GiB):
            warnings.append("There may be too little system memory to stage the GPU weights.")
    elif peak > budget:
        warnings.append("This model can cause heavy swapping or stop responding. Choose a smaller model or free memory.")
    if machine["disk"] < download and cached_snapshot(model) is None:
        warnings.append("There is too little free disk space for the estimated download.")
    result.update(weights=weights, cache=kv, peak=peak, fits=not warnings)
    return result


def recommendation(profile, machine):
    initial = profile["name"]
    device = profile["device_map"]
    # The 1.7B check used native Intel FP32. Prefer the smaller preset for
    # unaccelerated Intel Macs even when a larger model fits on paper.
    if device == "cpu" and machine["arch"] == "x86_64" and sys.platform == "darwin":
        return SMALL
    budget = estimate(initial, profile["dtype"], device, profile["context_tokens"], 1, machine)
    if budget["fits"]:
        return initial
    return SMALL
