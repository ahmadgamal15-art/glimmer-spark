#!/usr/bin/env bash
# Offline DDTree sweep with llama-ddtree-bench (no HTTP server): 4 pre-rendered prompts (p0..p3.txt) per config.
# usage: bench/ddtree/sweep.sh <out.jsonl> "<tag> <chain 0|1> <budget>" ...
#   e.g. bench/ddtree/sweep.sh sweep.jsonl "chain 1 0" "tree16 0 16" "tree23 0 23"
# env: LLAMA_CPP_DIR, MODEL_DIR, TEMPS ("0.2 1.0"), N (tokens per prompt, 1200)
# The bench tool also reads DDT_OUT=<file> (write generated text) and DDT_CHECK=1 (re-score accepted paths as a chain).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp-glimmer}"; M="${MODEL_DIR:-$HOME/models/glimmer15}"
out="$1"; shift; CFGS=("$@")
for t in ${TEMPS:-0.2 1.0}; do for cfg in "${CFGS[@]}"; do
  set -- $cfg; tok=0; sec=0; rnd=0; acc=0
  for i in 0 1 2 3; do
    DDT_CHAIN=$2 DDT_BUDGET=$3 timeout 900 "$DIR/build/bin/llama-ddtree-bench" -m "$M/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
      --model-draft "$M/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" --spec-type draft-dflash --spec-draft-n-max 15 -ngld 999 -ngl 999 \
      -fa on -c 8192 --temp "$t" --top-p 0.95 --top-k 64 -s $((42+i)) -n "${N:-1200}" -f "$HERE/p$i.txt" 2>/dev/null \
      | grep '^{"budget' > last.json
    read -r tk dsec r a < <(python3 -c 'import json;d=json.load(open("last.json"));print(d["n_predict"],d["dec_s"],d["rounds"],d["acc_per_round"]*d["rounds"])')
    tok=$((tok+tk)); sec=$(python3 -c "print($sec+$dsec)"); rnd=$((rnd+r)); acc=$(python3 -c "print($acc+$a)")
  done
  python3 -c "import json;print(json.dumps({'tag':'$1','temp':$t,'tok_s':round($tok/$sec,2),'tokens':$tok,'tok_per_round':round($tok/$rnd,3),'acc_per_round':round($acc/$rnd,3)}))" | tee -a "$out"
done; done
