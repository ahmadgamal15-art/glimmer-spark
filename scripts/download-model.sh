#!/usr/bin/env bash
# Download the official Q4_K GGUF and the DFlash2 drafter (about 17.6 GB) from Hugging Face.
# usage: scripts/download-model.sh      env: MODEL_DIR (default $HOME/models/glimmer15)
# Needs the Hugging Face CLI: pip install -U huggingface_hub
set -euo pipefail
MODEL_DIR="${MODEL_DIR:-$HOME/models/glimmer15}"
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  LICENSE USAGE_POLICY.md \
  --local-dir "$MODEL_DIR"
ls -la "$MODEL_DIR"
