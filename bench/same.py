# Lossless check: run two greedy (temperature 0) prompts and write the text to a file. Run it against servers with
# different draft settings and compare the files byte for byte (cmp a.txt b.txt).
# usage: python3 same.py <port> <out.txt>     env: LLAMA_API_KEY
import json, os, sys, urllib.request

H = {"Authorization": "Bearer " + os.environ.get("LLAMA_API_KEY", "CHANGE_ME"), "Content-Type": "application/json"}
out = []
for q in ["Write a Python function that merges overlapping intervals, with tests.", "Explain how a B-tree insert works, step by step."]:
    body = {"model": "g", "max_tokens": 400, "temperature": 0, "seed": 1, "chat_template_kwargs": {"reasoning_effort": "low"},
            "messages": [{"role": "user", "content": q}]}
    req = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions", json.dumps(body).encode(), H)
    m = json.load(urllib.request.urlopen(req, timeout=900))["choices"][0]["message"]
    out.append((m.get("reasoning_content") or "") + "\n----\n" + (m.get("content") or ""))
open(sys.argv[2], "w").write("\n=====\n".join(out))
