#!/usr/bin/env bash
# Clone upstream llama.cpp at the tested base commit, apply our patches, build for DGX Spark (GB10, sm_121).
# usage: scripts/build.sh            env: LLAMA_CPP_DIR (default $HOME/llama.cpp-glimmer), JOBS, CUDA=0 for a CPU-only check build
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BASE="$(cat "$HERE/UPSTREAM_COMMIT")"
DIR="${LLAMA_CPP_DIR:-$HOME/llama.cpp-glimmer}"

if [ ! -d "$DIR/.git" ]; then
  git clone https://github.com/ggml-org/llama.cpp "$DIR"
fi
cd "$DIR"
if [ -n "$(git status --porcelain)" ]; then
  echo "error: $DIR has local changes; use a fresh LLAMA_CPP_DIR" >&2; exit 1
fi
git fetch -q origin
git checkout -q -B glimmer-spark "$BASE"
git -c user.name=glimmer-spark -c user.email=noreply@example.invalid am "$HERE"/patches/*.patch

if [ "${CUDA:-1}" = "0" ]; then
  cmake -S . -B build-cpu -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build build-cpu -j "${JOBS:-$(nproc)}" --target llama-server llama-ddtree-bench
  echo "built: $DIR/build-cpu/bin"
else
  # GB10 is compute capability 12.1; the CUDA 13 nvcc lives in /usr/local/cuda on DGX OS
  cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
        -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build build -j "${JOBS:-$(nproc)}" --target llama-server llama-ddtree-bench llama-bench
  echo "built: $DIR/build/bin"
fi
