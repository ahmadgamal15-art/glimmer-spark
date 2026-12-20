# 8-prompt coding speed probe against a running llama-server; prints one JSON line of aggregate decode stats.
# usage: python3 client8.py <port> <temperature> <reasoning_effort> <tag>     env: LLAMA_API_KEY
import json, os, sys, urllib.request

port, temp, effort, tag = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
P = ["Write a Python function that parses human-readable sizes like 1.5 GiB, 200kb, 3 MB into bytes, with tests.",
     "Implement an LRU cache class in Python with get/put in O(1), plus unit tests.",
     "Write a function that applies a unified diff to a list of lines and raises on context mismatch. Include tests.",
     "Explain and implement Dijkstra algorithm in Python with a heap, and test it on a small graph.",
     "Write a thread-safe token-bucket rate limiter in Python with a context manager API and tests.",
     "Implement a SQLite-backed key-value store class in Python with TTL expiry, and write pytest tests.",
     "Write a Rust function that tokenizes arithmetic expressions and evaluates them with operator precedence. Include tests.",
     "Write a TypeScript function that deep-merges two JSON objects with array concatenation and cycle detection, with Jest tests."]
H = {"Authorization": "Bearer " + os.environ.get("LLAMA_API_KEY", "CHANGE_ME"), "Content-Type": "application/json"}
tok = sec = acc = dr = 0
for i, q in enumerate(P):
    body = {"model": "g", "max_tokens": 1200, "temperature": temp, "top_p": 0.95, "top_k": 64, "seed": 1000 + i,
            "chat_template_kwargs": {"reasoning_effort": effort}, "messages": [{"role": "user", "content": q}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), H)
    r = json.load(urllib.request.urlopen(req, timeout=900))
    t = r["timings"]
    tok += t["predicted_n"]; sec += t["predicted_ms"] / 1000
    acc += t.get("draft_n_accepted", 0) or 0; dr += t.get("draft_n", 0) or 0
print(json.dumps({"tag": tag, "temp": temp, "tok_s": round(tok / sec, 2), "tokens": tok, "accepted": acc, "drafted": dr}), flush=True)
