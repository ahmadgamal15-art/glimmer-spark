# Measurements (one DGX Spark, 2026-12-18/19)

Hardware: one NVIDIA DGX Spark (GB10, 128 GB unified memory), NVIDIA driver 580.196.07, CUDA 13.0 (nvcc V13.0.88).
Engine: llama.cpp `e922afc` + the patches in this repository. All other models on the machine were stopped.
Model: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` from
`meta-models/Muse-Glimmer-1.5-30B-GGUF`.

"tok/s" is decode speed only: generated tokens divided by the server's `predicted_ms` (prompt processing excluded).

## Server, 8 coding prompts (`bench/client8.py`)

8 prompts x 1200 generated tokens (9,600 tokens per row), `reasoning_effort: high`, top_p 0.95, top_k 64,
fixed seeds, one slot, unified KV cache, context 32768.

| Configuration | temp 0.2 | temp 1.0 |
|---|---|---|
| Chain drafting, 15 tokens, probabilistic (production) | 42.54 | 42.20 |
| DDTree tree drafting, budget 16 | 49.05 | 44.76 |
| DDTree, budget 23 | 47.59 | 42.93 |
| DDTree, budget 31 | 49.76 | 42.15 |

Raw rows:

```
{"tag": "base-prob-8p", "temp": 0.2, "tok_s": 42.54, "tokens": 9600, "accepted": 7044, "drafted": 37984}
{"tag": "base-prob-8p", "temp": 1.0, "tok_s": 42.2, "tokens": 9600, "accepted": 7041, "drafted": 37966}
{"tag": "ddt16-8p", "temp": 0.2, "tok_s": 49.05, "tokens": 9600, "accepted": 7560, "drafted": 32512}
{"tag": "ddt16-8p", "temp": 1.0, "tok_s": 44.76, "tokens": 9600, "accepted": 7340, "drafted": 36016}
{"tag": "ddt23-8p", "temp": 0.2, "tok_s": 47.59, "tokens": 9600, "accepted": 7565, "drafted": 46591}
{"tag": "ddt23-8p", "temp": 1.0, "tok_s": 42.93, "tokens": 9600, "accepted": 7338, "drafted": 51752}
{"tag": "ddt31-8p", "temp": 0.2, "tok_s": 49.76, "tokens": 9600, "accepted": 7742, "drafted": 57350}
{"tag": "ddt31-8p", "temp": 1.0, "tok_s": 42.15, "tokens": 9600, "accepted": 7397, "drafted": 67968}
```

Each row above is one pass over the 8 prompts. Repeat noise was measured on the 4-prompt variant of the same probe:
three repeats of chain drafting n15 gave 44.94 / 45.22 / 47.32 tok/s at temp 0.2 and 43.83 / 41.36 / 42.07 at
temp 1.0, so treat differences under about 2 tok/s as noise.

## Server, 4 coding prompts: no drafter vs draft length

Same settings, first 4 prompts only (4,800 tokens per row). These rows were taken before the GB10 tile patch.

| Configuration | temp 0.2 | temp 1.0 |
|---|---|---|
| No drafter | 12.95 | 12.95 |
| Chain, 7 tokens | 43.92 | 39.34 |
| Chain, 15 tokens (before tile patch) | 35.98 | 32.70 |

With the tile patch, 15-token verify costs about the same as 8-token verify, which is why 15 became the default.

## Offline DDTree sweep (`bench/ddtree/sweep.sh`, `llama-ddtree-bench`)

4 pre-rendered prompts x 1200 tokens, no HTTP server.

| Configuration | temp 0.2 | temp 1.0 |
|---|---|---|
| Chain (stock path) | 41.2 | 36.78 |
| Tree, budget 16 | 50.12 | 43.62 |
| Tree, budget 23 | 57.03 | 46.06 |
| Tree, budget 31 | 48.19 | 44.85 |

The offline tool shows a larger tree gain than the server does; the server numbers are the ones to trust for serving.

## Kernel and bandwidth

- `bench/bw.cu`: best achievable device read bandwidth on GB10 measured 232 GB/s.
- One target verify pass reads about 14.9 GB of weights, so the floor is about 64 ms per pass.
- Verify pass with 16 draft columns: 84.6 ms before the tile patch, 73.6 ms after (11 columns: 83 -> 72.7 ms).

## Lossless check (`bench/same.py`, temperature 0)

- Chain drafting with 7 tokens and with 15 tokens produced byte-identical text.
- With and without the drafter the text was NOT byte-identical (first difference at byte 2152). The likely cause is
  the floating-point difference between batched verify and single-token decode; we have not proven that. So
  "lossless" here is only shown between draft lengths, not against the no-drafter path.
- This check was run before the GB10 tile patch and before tree drafting existed. It has not been repeated on the
  patched build, and tree drafting (LLAMA_DDTREE) has no byte-identical check yet.
