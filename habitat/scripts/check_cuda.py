"""Fail before starting Habitat if native BF16 CUDA is unavailable."""
import torch


if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
    raise SystemExit("Native Habitat needs an NVIDIA GPU with BF16 support and a CUDA 12.8-compatible driver.")

# Small integer dot products are exact in BF16, so this checks actual GPU execution.
sample = torch.tensor([[1, 2], [3, 4]], dtype=torch.bfloat16, device="cuda")
torch.testing.assert_close((sample @ sample).cpu(), torch.tensor([[7, 10], [15, 22]], dtype=torch.bfloat16))
print(f"CUDA BF16 check passed on {torch.cuda.get_device_name()}.")
