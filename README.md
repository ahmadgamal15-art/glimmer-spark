# glimmer-spark

Small patches for [llama.cpp](https://github.com/ggml-org/llama.cpp) that make Meta's **Muse Glimmer 1.5 30B**
(dense) decode faster on one **NVIDIA DGX Spark** (GB10, arm64, unified memory, compute capability 12.1), using the
official Q4_K GGUF and its DFlash2 drafter for speculative decoding.

This is a patch set, not a fork: three patches against one pinned upstream commit, a build script, a serve script,
the benchmark harness, and the measured numbers.

## Read this first: faster engines exist

As of 2026-12-20, community recipes that run Glimmer 1.5 through **vLLM or SGLang with NVFP4 weights** report clearly
higher single-request speeds on the same hardware than this llama.cpp/Q4_K setup:

| Project | Engine / weights | Reported single-request speed (their tests, not ours) |
|---|---|---|
| [tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark](https://github.com/tonyd2wild/Muse-Glimmer-1.5-30B-NVFP4-DGX-Spark) | vLLM nightly, NVFP4, DFlash-2 k=15 | code 84.4 tok/s, prose 47.0 (temp 1.0, 3-run median); 76.0 median at temp 0 |
| [dedene/Muse-Glimmer-1.5-30B-DGX-Spark](https://github.com/dedene/Muse-Glimmer-1.5-30B-DGX-Spark) | SGLang, NVFP4, DFlash-2 | about 39-40 tok/s (code 42.1); its llama.cpp INT4 option 36.9 |
| [HawkBearPig/dgpp](https://github.com/HawkBearPig/dgpp) | custom GB10 C++/CUDA engine, NVFP4 | 21.4-62.0 tok/s depending on prompt class |

Their prompts, output lengths and settings differ from ours, so the numbers are not directly comparable, but a
roughly 2x gap on code at temperature 1.0 (84 vs 45 tok/s) is too large to be test noise. **If you want the fastest
Glimmer 1.5 on a Spark today, try the vLLM NVFP4 recipe first.** This repository is useful if you want llama.cpp
(GGUF, small memory footprint, fast start-up, no Python serving stack), or if you want to work on the two ideas here:
GB10-specific matmul tiles and draft-tree verification in llama.cpp.

## What the patches do

| Patch | What it changes |
|---|---|
| `0001` cuda: GB10 uses 16-row few-row MMQ tiles | On GB10 the 32-row ("tall") quantized matmul tiles were slower for 9-16 columns. Forcing 16-row tiles cut one 16-token verify pass from 84.6 to 73.6 ms (the bandwidth floor is about 64 ms). This lets a 15-token draft verify at roughly the cost of an 8-token one. Only affects devices that report as GB10. |
| `0002` ddtree-bench + few-row MMQ up to 32 columns | Adds `examples/ddtree-bench` (`llama-ddtree-bench`), an offline tool for draft-tree verification with DFlash2, and raises the few-row MMQ path from 3 to 4 column groups (up to 32 columns) so tree verify batches stay on the fast kernel. The column-group change applies to all CUDA devices, not only GB10. |
| `0003` server: DDTree tree drafting | `LLAMA_DDTREE=<budget>` makes `llama-server` verify a best-first tree of the drafter's top continuations in one target pass, instead of a single chain. Based on DDTree ([arXiv:2604.12989](https://arxiv.org/abs/2604.12989)). Needs one slot (`-np 1`) and the unified KV cache (`-kvu`). |

Upstream base commit: `e922afc6eaafefa3aafe1ef5a806643171b46841` (llama.cpp, 2026-12-18), in `UPSTREAM_COMMIT`.

## Measured speed

One DGX Spark, nothing else running on it. 8 coding prompts x 1200 generated tokens, `reasoning_effort: high`,
top_p 0.95, top_k 64, one slot. Decode speed only (prompt processing excluded).

| Configuration | temp 0.2 | temp 1.0 |
|---|---|---|
| No drafter (4-prompt run) | 13.0 | 13.0 |
| Chain drafting, 15 tokens, probabilistic (`scripts/serve.sh` default) | 42.5 | 42.2 |
| Tree drafting, `LLAMA_DDTREE=16` | 49.1 | 44.8 |

- Run-to-run noise is about +-2 tok/s. The repeat check was done on the 4-prompt version of the probe; the
  8-prompt rows above are single passes. Use 3 repeats when you compare.
- Tree drafting helps clearly at low temperature (+15%) but only 0-6% at temperature 1.0; bigger trees (23, 31)
  were not better in the server.
- Hardware ceiling: measured read bandwidth 232 GB/s (`bench/bw.cu`); one verify pass reads about 14.9 GB, so a
  pass cannot take less than about 64 ms.
- Full tables, raw result lines and the offline sweep: [`results/measurements.md`](results/measurements.md).

## Requirements

- NVIDIA DGX Spark (or another GB10 machine) with DGX OS, CUDA 13 (`/usr/local/cuda/bin/nvcc`), CMake, git, Python 3.
- About 18 GB of disk for the model files.

## Build

```bash
git clone <this repository> glimmer-spark && cd glimmer-spark
scripts/build.sh                    # clones llama.cpp into $HOME/llama.cpp-glimmer, applies patches, builds
```

The script checks out the pinned base commit, applies `patches/*.patch` with `git am`, and builds with
`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`.
Set `LLAMA_CPP_DIR` to build somewhere else, or `CUDA=0` for a CPU-only compile check.

Manual equivalent:

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
git checkout e922afc6eaafefa3aafe1ef5a806643171b46841
git am /path/to/glimmer-spark/patches/*.patch
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
      -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-ddtree-bench
```

## Download the model

The weights are not in this repository. Get them from the official Hugging Face repository
[meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)
and follow its license (Apache-2.0 per the model card) and Meta's usage policy (`USAGE_POLICY.md` there).

```bash
pip install -U huggingface_hub
scripts/download-model.sh           # into $HOME/models/glimmer15 (set MODEL_DIR to change)
```

Files used: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (15.7 GB) and `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (1.9 GB).

## Serve

`llama-server` reads the API key from the `LLAMA_API_KEY` environment variable, so it never shows in the process list.

```bash
export LLAMA_API_KEY=CHANGE_ME           # pick your own key
scripts/serve.sh                         # chain drafting, 15 draft tokens, port 8080, 128K context
DDTREE=16 scripts/serve.sh               # tree drafting, budget 16 (forces -np 1 -kvu)
```

Other settings by environment variable: `PORT`, `HOST` (default `127.0.0.1`), `CTX`, `NP` (parallel slots, chain
mode only), `DRAFT_N`. Extra arguments are passed through to `llama-server`. The server speaks the OpenAI chat API:

```bash
curl -s localhost:8080/v1/chat/completions -H "Authorization: Bearer $LLAMA_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"glimmer-1.5","messages":[{"role":"user","content":"Write a haiku about GPUs."}],"max_tokens":512}'
```

Glimmer is a reasoning model: the reasoning arrives before the answer, so give `max_tokens` enough room (512 or more)
or the visible answer can be empty.

## Reproduce the benchmark

Stop every other GPU job on the Spark first; shared GPU time makes the numbers meaningless.

```bash
DRAFT=0 bench/server-bench.sh nodraft 0      # no drafter
bench/server-bench.sh chain15 0              # chain drafting, 15 tokens
bench/server-bench.sh tree16 16              # tree drafting, budget 16
```

Each run starts a private server on port 8012, runs the 8-prompt probe (`bench/client8.py`) 3 times at temperature
0.2 and 1.0, appends JSON lines to `results.jsonl`, and stops the server. Change with `TEMPS`, `REPEATS`, `OUT`.

Other tools:

- `bench/same.py <port> <out.txt>`: greedy output of two prompts; compare files from two configurations with `cmp`.
- `bench/ddtree/sweep.sh out.jsonl "chain 1 0" "tree16 0 16"`: offline tree sweep with `llama-ddtree-bench`.
- `bench/bw.cu`: memory read bandwidth probe (`nvcc -O3 -arch=sm_121 bench/bw.cu -o bw && ./bw`).

## Known limits

- **Slower than vLLM/SGLang NVFP4 recipes** for single requests (see the top of this file).
- **Tree drafting** (`LLAMA_DDTREE`) supports exactly one slot, needs `-kvu`, and gains only 0-6% at temperature 1.0.
  It has had short benchmark runs, not long production use. It has no byte-identical greedy check yet.
- **Lossless claim is narrow.** Greedy output with 7-token and 15-token chains was byte-identical. Output with the
  drafter vs. without it was not byte-identical (most likely batched-vs-single floating-point differences; not
  proven). That check predates patch 0001.
- **Not included:** an experimental change that limits a KV-cache sequence-copy loop to the used cells (a possible
  speed-up for tree drafting). It was never tested, so it is not part of these patches.
- The CUDA patches were measured only on GB10. The few-row MMQ change in `0002` (4 column groups) affects all CUDA
  GPUs and has not been checked on any other GPU.
- Pinned to one upstream commit. As of 2026-12-20 the patches also apply to upstream master `07fd344e` and that
  tree compiles (CPU-only check); later upstream changes may break them.
- Measured with the Q4_K GGUF only. No NVFP4 path in llama.cpp is used here.

## Contributing

Improvements are welcome, especially:

- **A better drafter or drafting policy**: higher acceptance at temperature 1.0 is where the remaining speed is
  (acceptance is about 18% per drafted token at 15 tokens). Adaptive draft length is open upstream
  ([llama.cpp#34109](https://github.com/ggml-org/llama.cpp/issues/34109)).
- **NVFP4 in llama.cpp on GB10**: the vLLM results suggest FP4 weights are the biggest single lever.
- **Upstreaming**: patch 0001 is small and self-contained and should go to llama.cpp as a PR after someone checks it
  on more GB10 machines. Tree drafting would need multi-slot support and a cleaner API before it is upstreamable.
- **More measurements**: other prompt types (prose, tool calls), longer outputs, other GB10 boxes.

Please include the exact commands and the raw JSON lines with any speed claim, run 3 repeats, and state the
temperature. Keep patches as `git format-patch` output against the commit in `UPSTREAM_COMMIT`; if you move the base,
update that file and re-run the build and benchmark.

## License

Our own files (scripts, benchmark harness, documentation) are MIT, see `LICENSE`. The patches modify llama.cpp,
which is MIT licensed, copyright (c) 2023-2026 The ggml authors; its license text is in `LICENSE-llama.cpp` and
applies to the patched code. Model weights are not included and are under their own license on Hugging Face.

This is an unofficial community project, not affiliated with Meta, NVIDIA or the llama.cpp project.
