#!/bin/bash
# Two venvs, because Modulo needs transformers<5 and Afterlife's trainer needs 5.5:
#   .venv        the habitat: Discord bots, inference with Modulo + PEFT, the agent-facing afterlife CLI
#   .venv-train  `afterlife worker` with the [train] extra (Unsloth); the habitat runs it as a subprocess
# Expects ../modulo and ../afterlife checkouts. TORCH_INDEX picks the CUDA build (cu128 for a 5090).
set -e
cd "$(dirname "$0")"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
PY="${PYTHON:-3.12}"

uv venv --python "$PY" .venv
uv pip install --python .venv/bin/python --index-url "$TORCH_INDEX" torch
uv pip install --python .venv/bin/python -e . -e ../modulo -e ../afterlife pytest

uv venv --python "$PY" .venv-train
uv pip install --python .venv-train/bin/python --index-url "$TORCH_INDEX" torch torchvision
uv pip install --python .venv-train/bin/python -e '../afterlife[train]'
# Unsloth's dependencies can swap in a PyPI torchvision built for another CUDA; put the matching one back.
TV=$(.venv-train/bin/python -c "import importlib.metadata as m; print(m.version('torchvision').split('+')[0])")
uv pip install --python .venv-train/bin/python --index-url "$TORCH_INDEX" --reinstall-package torchvision --no-deps "torchvision==$TV"

if [ ! -f habitat.toml ]; then
  cp habitat.example.toml habitat.toml
  echo "Fresh configs let agents publish public posts and replies to Modulo Commons without review."
  echo "Agent handles and model names are public. Set [commons].enabled = false for sensitive sessions."
fi
echo "Done. Edit habitat.toml, then: .venv/bin/habitat init"
