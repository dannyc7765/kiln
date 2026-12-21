"""Load-test an OpenAI-compatible server with concurrent streaming chat requests.

    python scripts/loadtest.py --url http://127.0.0.1:8000 --concurrency 1 4 8 16

Standard library only. Each client keeps one request in flight; requests ask for exactly
--max-tokens tokens (ignore end-of-sequence is not part of the API, so a short prompt that
invites a long answer is used and completions that stop early are counted separately).
"""
import argparse
import http.client
import json
import statistics
import threading
import time
import urllib.parse

TOPICS = ["the history of the printing press", "how vaccines work", "the rules of chess",
          "why the sea is salty", "how a bicycle stays upright", "the life cycle of stars",
          "how compilers optimize loops", "the causes of the French Revolution"]


def one_request(url, i, max_tokens):
    u = urllib.parse.urlparse(url)
    body = {"messages": [{"role": "user", "content": f"Write a long essay about {TOPICS[i % len(TOPICS)]}."}],
            "max_tokens": max_tokens, "temperature": 0.7, "seed": i, "stream": True}
    start = time.perf_counter()
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = c.getresponse()
    if r.status != 200:
        return {"error": r.status}
    stamps, finish = [], None
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        choice = json.loads(line[6:])["choices"][0]
        if choice["delta"].get("content"):
            stamps.append(time.perf_counter() - start)
        finish = choice["finish_reason"] or finish
    return {"stamps": stamps, "finish": finish, "total": time.perf_counter() - start}


def run_level(url, concurrency, requests, max_tokens):
    results, lock, next_i = [], threading.Lock(), [0]

    def client():
        while True:
            with lock:
                i = next_i[0]
                next_i[0] += 1
            if i >= requests:
                return
            r = one_request(url, i, max_tokens)
            with lock:
                results.append(r)

    t0 = time.perf_counter()
    threads = [threading.Thread(target=client) for _ in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    ok = [r for r in results if "stamps" in r and r["stamps"]]
    gaps = [b - a for r in ok for a, b in zip(r["stamps"], r["stamps"][1:])]
    tokens = sum(len(r["stamps"]) for r in ok)  # text chunks; one per token except at UTF-8 joins
    q = lambda v, p: statistics.quantiles(v, n=100, method="inclusive")[p - 1] if len(v) > 1 else float("nan")
    return {
        "concurrency": concurrency, "requests": requests, "errors": len(results) - len(ok),
        "stopped_early": sum(r["finish"] == "stop" for r in ok), "wall_s": wall,
        "output_tok_s": tokens / wall, "req_per_s": len(ok) / wall,
        "ttft_p50_ms": 1e3 * q([r["stamps"][0] for r in ok], 50),
        "ttft_p99_ms": 1e3 * q([r["stamps"][0] for r in ok], 99),
        "itl_p50_ms": 1e3 * q(gaps, 50), "itl_p99_ms": 1e3 * q(gaps, 99),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--requests", type=int, default=0, help="per level; default 2x concurrency, at least 8")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", help="write results as JSON here")
    a = ap.parse_args()
    rows = []
    for c in a.concurrency:
        r = run_level(a.url, c, a.requests or max(8, 2 * c), a.max_tokens)
        rows.append(r)
        print(f"concurrency {c:3d}: {r['output_tok_s']:6.1f} tok/s, {r['req_per_s']:.2f} req/s, "
              f"TTFT p50 {r['ttft_p50_ms']:6.0f} p99 {r['ttft_p99_ms']:6.0f} ms, inter-token p50 "
              f"{r['itl_p50_ms']:5.1f} p99 {r['itl_p99_ms']:5.1f} ms, errors {r['errors']}, "
              f"stopped early {r['stopped_early']}", flush=True)
    if a.out:
        with open(a.out, "w", newline="\n") as f:
            json.dump({"url": a.url, "max_tokens": a.max_tokens, "rows": rows}, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
