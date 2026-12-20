#!/usr/bin/env bash
# Start a private llama-server with one configuration, run the 8-prompt probe REPEATS times per temperature, stop it.
# usage: bench/server-bench.sh <tag> <ddtree budget, 0 = chain drafting> ["<extra llama-server args>"]
# examples:
#   DRAFT=0 bench/server-bench.sh nodraft 0                 # no drafter at all
#   bench/server-bench.sh chain15 0                         # production chain drafting, 15 tokens
#   bench/server-bench.sh tree16 16                         # DDTree tree drafting, budget 16
# env: DRAFT (1; 0 = no drafter), LLAMA_CPP_DIR, MODEL_DIR, PORT (8012), TEMPS ("0.2 1.0"), REPEATS (3), OUT (results.jsonl)
# Stop every other GPU job first: numbers are only meaningful on an otherwise idle Spark.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp-glimmer}"; M="${MODEL_DIR:-$HOME/models/glimmer15}"
PORT="${PORT:-8012}"; tag="$1"; budget="$2"; extra="${3:-}"
export LLAMA_API_KEY="${LLAMA_API_KEY:-bench-local}"

DRAFT_ARGS=(--model-draft "$M/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" --spec-type draft-dflash --spec-draft-n-max 15
            --spec-draft-sampling probabilistic -ngld 999)
[ "${DRAFT:-1}" = "0" ] && DRAFT_ARGS=()
env LLAMA_DDTREE="$budget" "$DIR/build/bin/llama-server" -m "$M/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
  "${DRAFT_ARGS[@]}" -ngl 999 -fa on --jinja -np 1 -kvu -c 32768 \
  --host 127.0.0.1 --port "$PORT" $extra > "srv-$tag.log" 2>&1 &
pid=$!
trap 'kill $pid 2>/dev/null; wait $pid 2>/dev/null' EXIT
for _ in $(seq 180); do curl -s "127.0.0.1:$PORT/health" | grep -q ok && break; sleep 2; done
for t in ${TEMPS:-0.2 1.0}; do
  for r in $(seq "${REPEATS:-3}"); do
    python3 "$HERE/client8.py" "$PORT" "$t" high "$tag" | tee -a "${OUT:-results.jsonl}"
  done
done
