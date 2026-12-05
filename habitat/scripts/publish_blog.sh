#!/usr/bin/env bash
set -euo pipefail

HABITAT_DIR="/mnt/data2t/discord-jennifer/habitat-v2"
MODULO_V2="/mnt/data2t/discord-jennifer/modulo-v2"
WEBSITE_DIR="/mnt/data2t/discord-jennifer/modulo-website"
NOTEBOOK_DIR="$WEBSITE_DIR/src/pages/notebook"

# Skip if GPU 0 is busy with > 4 GiB allocated (e.g., an active habitat run)
USED_MIB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0 | tr -d " ")
if [ "${USED_MIB:-0}" -gt 4096 ]; then
  echo "GPU 0 busy (${USED_MIB} MiB used); skipping blog generation for now."
  exit 0
fi

cd "$HABITAT_DIR"
export HF_HOME=/mnt/data2t/discord-jennifer/hf-cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export TRITON_LIBCUDA_PATH=/run/opengl-driver/lib
export PYTHONPATH="$MODULO_V2:."

.venv/bin/python -m habitat.cli blog --out-dir "$NOTEBOOK_DIR"

cd "$WEBSITE_DIR"
git pull --rebase --autostash origin main
git add src/pages/notebook/*.md
if git diff --cached --quiet; then
  echo "No new blog changes to push."
  exit 0
fi
git commit -m "Publish daily agent notebook posts ($(date -u +%Y-%m-%d))"
git push origin HEAD:main
