#!/usr/bin/env bash
# Serve Muse Glimmer 1.5 30B with DFlash2 speculative decoding (OpenAI-compatible API).
#
# Default: probabilistic chain drafting, 15 draft tokens (the configuration we run day to day).
# Tree drafting: set DDTREE=<budget> (16 measured best); this forces one slot and a unified KV cache.
#
# env: LLAMA_CPP_DIR, MODEL_DIR, PORT (8080), HOST (127.0.0.1), CTX (131072), NP (1), DRAFT_N (15),
#      DDTREE (unset = chain drafting), LLAMA_API_KEY (required; read by llama-server from the environment)
set -euo pipefail
DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp-glimmer}"
M="${MODEL_DIR:-$HOME/models/glimmer15}"
: "${LLAMA_API_KEY:=CHANGE_ME}"
if [ "$LLAMA_API_KEY" = "CHANGE_ME" ]; then
  echo "warning: LLAMA_API_KEY is the placeholder CHANGE_ME; set your own key" >&2
fi
export LLAMA_API_KEY

ARGS=(-m "$M/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
      --model-draft "$M/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
      --spec-type draft-dflash --spec-draft-n-max "${DRAFT_N:-15}" --spec-draft-sampling probabilistic -ngld 999
      -ngl 999 -fa on --jinja -c "${CTX:-131072}"
      --host "${HOST:-127.0.0.1}" --port "${PORT:-8080}" --alias glimmer-1.5)

if [ -n "${DDTREE:-}" ]; then
  export LLAMA_DDTREE="$DDTREE"
  ARGS+=(-np 1 -kvu)   # tree drafting supports exactly one slot and needs the unified KV cache
else
  ARGS+=(-np "${NP:-1}")
fi
exec "$DIR/build/bin/llama-server" "${ARGS[@]}" "$@"
