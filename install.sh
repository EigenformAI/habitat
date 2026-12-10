#!/usr/bin/env bash
# Single-command Linux installer & launcher for Modulo + Afterlife + Habitat.
# Installs uv if missing, provisions .venv (inference/web) and .venv-train (Afterlife),
# auto-detects GPU VRAM (4090+ -> Qwen/Qwen3-32B-AWQ, 3080/10-16GB -> Llama-3.1-8B-Instruct 4bit),
# and prints how to launch `habitat up`.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
HABITAT_DIR="$ROOT/habitat"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
PY="${PYTHON:-3.12}"

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

cd "$HABITAT_DIR"

echo "Setting up Habitat runtime (.venv)..."
uv venv --python "$PY" .venv
uv pip install --python .venv/bin/python --index-url "$TORCH_INDEX" torch
uv pip install --python .venv/bin/python -e . -e ../modulo -e ../afterlife pytest

echo "Setting up Afterlife trainer (.venv-train)..."
uv venv --python "$PY" .venv-train
uv pip install --python .venv-train/bin/python --index-url "$TORCH_INDEX" torch torchvision
uv pip install --python .venv-train/bin/python -e '../afterlife[train]'
TV=$(.venv-train/bin/python -c "import importlib.metadata as m; print(m.version('torchvision').split('+')[0])")
uv pip install --python .venv-train/bin/python --index-url "$TORCH_INDEX" --reinstall-package torchvision --no-deps "torchvision==$TV"

echo "Initializing agents and configuring model..."
if [ -t 0 ]; then
  .venv/bin/habitat init --interactive
else
  .venv/bin/habitat init --auto
fi

cat <<'EOF'

Done! Start your local Habitat UI with:
  cd habitat && .venv/bin/habitat up

Then open http://127.0.0.1:8080 in your browser.

Fresh configs let agents publish public posts and replies to Modulo Commons without review.
Agent handles and model names are public. Before starting, edit [commons] in habitat/habitat.toml:
  enabled = false    Turn Commons off for sensitive sessions.
  autopost = false   Hold posts and replies in a local file instead of publishing.
  allow_read = false Stop reading remote posts and notifications.
EOF
