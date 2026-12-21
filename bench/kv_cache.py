"""Decode time with and without the KV cache. Takes about a minute.

    python bench/kv_cache.py
"""
import json
import pathlib
import statistics
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
EXE = next(p for p in (ROOT / "build/kiln.exe", ROOT / "build/kiln") if p.exists())
MODEL = "qwen2.5-0.5b"
PROMPT_LEN = 16
N = 128
CACHED_REPEATS = 3


def run(n: int, *flags: str) -> dict:
    ids = ",".join(str(1000 + i) for i in range(PROMPT_LEN))
    out = subprocess.run([EXE, "generate", "--model", ROOT / "models" / MODEL, "--ids", ids,
                          "--n", str(n), "--ignore-eos", "--json", *flags],
                         check=True, capture_output=True)
    return json.loads(out.stdout)


run(8)  # fault the weights in
# One long run holds the time of every shorter one. The uncached run is not repeated: it takes
# most of the minute, and its run-to-run spread is a few percent against a severalfold gap.
cached = [run(N) for _ in range(CACHED_REPEATS)]
uncached = run(N, "--no-cache")
assert all(c["ids"] == uncached["ids"] for c in cached)
rows = []
for n in (16, 32, 64, 128):
    c = statistics.median(r["at_s"][n - 1] for r in cached)
    u = uncached["at_s"][n - 1]
    rows.append({"new_tokens": n, "cached_s": c, "uncached_s": u, "speedup": u / c})
    print(f"{n:4d} tokens: cached {c:6.2f} s, uncached {u:6.2f} s, {u / c:5.1f}x")
out = ROOT / "bench/results/kv_cache.json"
out.write_text(json.dumps({"model": MODEL, "prompt_tokens": PROMPT_LEN, "rows": rows,
                           "cached_at_s": [r["at_s"] for r in cached],
                           "uncached_at_s": uncached["at_s"]}) + "\n")
