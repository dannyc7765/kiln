"""Stream one chat completion from an OpenAI-compatible server and print it as it arrives.

    python scripts/chat.py "Why is the sky blue?" [--url http://127.0.0.1:8000] [--max-tokens 200]
"""
import argparse
import http.client
import json
import sys
import time
import urllib.parse

ap = argparse.ArgumentParser()
ap.add_argument("prompt")
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--max-tokens", type=int, default=200)
a = ap.parse_args()
u = urllib.parse.urlparse(a.url)
c = http.client.HTTPConnection(u.hostname, u.port)
start = time.perf_counter()
c.request("POST", "/v1/chat/completions", json.dumps({
    "messages": [{"role": "user", "content": a.prompt}], "max_tokens": a.max_tokens,
    "temperature": 0.7, "seed": 0, "stream": True}))
first, chunks = None, 0
for raw in c.getresponse():
    line = raw.decode().strip()
    if line.startswith("data: {"):
        text = json.loads(line[6:])["choices"][0]["delta"].get("content", "")
        if text:
            first = first or time.perf_counter() - start
            chunks += 1
            sys.stdout.write(text)
            sys.stdout.flush()
total = time.perf_counter() - start
print(f"\n\n[{chunks} tokens, first after {1e3 * first:.0f} ms, "
      f"{(chunks - 1) / (total - first):.1f} tok/s]")
