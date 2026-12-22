"""Benchmark kiln, llama.cpp and Hugging Face transformers on the same grid.

    python bench/run.py kiln        # about a minute per engine
    python bench/run.py llama.cpp
    python bench/run.py transformers
    python bench/run.py kiln-int8   # and kiln-int4, llama.cpp-q8_0, llama.cpp-q4_0
    python bench/charts.py

Run one engine at a time on an otherwise idle machine: each uses all physical cores.
Results go to bench/results/<engine>.json.
bench/run_all.sh runs these and every other benchmark from a clean commit.
"""
import argparse
import json
import os
import pathlib
import platform
import statistics
import subprocess
import sys
import threading
import time

import psutil

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODEL = "qwen2.5-0.5b"
LLAMA = ROOT / "baselines" / "llama-b13581"
GEN = 32
REPEATS = 3
THREADS = psutil.cpu_count(logical=False)  # one per physical core: 8 here
ALL_THREADS = psutil.cpu_count(logical=True)  # every hardware thread: 16 here, the "16" variants
# Paths that benchmark runs write. Keep in step with OUTPUTS in bench/run_all.sh.
OUTPUTS = ("bench/results", "docs/img", "BENCHMARKS.md")
# (batch, prompt tokens). Memory only grows down the list, so that the transformers run, which
# shares one process, reports a meaningful high-water mark for each row.
GRID = [(1, 32), (1, 128), (1, 512), (2, 128), (4, 128), (8, 128)]


def peak_memory(info) -> int:
    return getattr(info, "peak_wset", info.rss)


def run(cmd: list) -> tuple[str, int]:
    """Runs cmd and returns its stdout and peak resident memory, mapped weights included."""
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                         text=True)
    peak = 0

    def watch() -> None:
        nonlocal peak
        try:
            ps = psutil.Process(p.pid)
            while p.poll() is None:
                peak = max(peak, peak_memory(ps.memory_info()))
                time.sleep(0.02)
        except psutil.NoSuchProcess:
            pass

    t = threading.Thread(target=watch)
    t.start()
    out, _ = p.communicate()
    t.join()
    if p.returncode:
        sys.exit(f"{cmd[0]} exited with {p.returncode}")
    return out, peak


def summarize(batch, prompt, prefills, steps, decode_rates, peak) -> dict:
    row = {
        "batch": batch, "prompt": prompt,
        "ttft_ms": 1e3 * statistics.median(prefills),
        "prefill_tok_s": batch * prompt / statistics.median(prefills),
        "decode_tok_s": statistics.median(decode_rates),
        "decode_tok_s_all": decode_rates,
        "peak_mb": peak / 1e6,
    }
    if steps:
        q = statistics.quantiles(steps, n=100, method="inclusive")
        row |= {"p50_ms": 1e3 * q[49], "p99_ms": 1e3 * q[98], "samples": len(steps)}
    return row


def bench_kiln(*flags, threads=THREADS):
    exe = next(p for p in (ROOT / "build/kiln.exe", ROOT / "build/kiln") if p.exists())
    for batch, prompt in GRID:
        out, peak = run([exe, "bench", "--model", ROOT / "models" / MODEL, "--batch", batch,
                         "--prompt-len", prompt, "--n", GEN + 1, "--repeat", REPEATS,
                         "--threads", threads, *flags])
        runs = [json.loads(line) for line in out.splitlines()]
        yield summarize(batch, prompt, [r["prefill_s"] for r in runs],
                        [s for r in runs for s in r["steps_s"]],
                        [batch * GEN / sum(r["steps_s"]) for r in runs], peak)


def bench_llama(quant="fp16", threads_batch=THREADS):
    exe = next(p for p in (LLAMA / "llama-batched-bench.exe", LLAMA / "llama-batched-bench")
               if p.exists())
    for batch, prompt in GRID:
        # The tool has no repeat option, but accepts the same batch size several times.
        out, peak = run([exe, "-m", ROOT / "baselines" / f"{MODEL}-{quant}.gguf",
                         "-c", batch * (prompt + GEN), "-b", 2048, "-ub", 512, "-npp", prompt,
                         "-ntg", GEN, "-npl", ",".join([str(batch)] * REPEATS), "-t", THREADS,
                         "-tb", threads_batch, "--output-format", "jsonl"])
        runs = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
        assert len(runs) == REPEATS and all(r["pl"] == batch for r in runs), out
        yield summarize(batch, prompt, [r["t_pp"] for r in runs], None,
                        [batch * GEN / r["t_tg"] for r in runs], peak)


def bench_transformers(dtype="float32", attn="sdpa", threads=THREADS):
    import torch
    from transformers import AutoModelForCausalLM

    torch.set_num_threads(threads)
    model = AutoModelForCausalLM.from_pretrained(ROOT / "models" / MODEL, dtype=getattr(torch, dtype),
                                                 attn_implementation=attn).eval()
    with torch.inference_mode():
        model(torch.arange(1000, 1032)[None])  # warm up
        for batch, prompt in GRID:
            prefills, steps, rates = [], [], []
            for _ in range(REPEATS):
                ids = torch.tensor([[1000 + (b * 7919 + i * 31) % 10000 for i in range(prompt)]
                                    for b in range(batch)])
                cache, took = None, []
                for _ in range(GEN + 1):
                    t = time.perf_counter()
                    r = model(ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    ids, cache = r.logits[:, -1].argmax(-1, keepdim=True), r.past_key_values
                    took.append(time.perf_counter() - t)
                prefills.append(took[0])
                steps += took[1:]
                rates.append(batch * GEN / sum(took[1:]))
            yield summarize(batch, prompt, prefills, steps, rates,
                            peak_memory(psutil.Process().memory_info()))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def source_commit() -> str:
    """The commit these results come from, with -dirty if the source differs from it.

    bench/run_all.sh pins the commit once in KILN_BENCH_COMMIT, so the result files it writes
    along the way don't mark later results dirty. A change anywhere else still does, and so does
    HEAD moving away from the pinned commit."""
    pinned = os.environ.get("KILN_BENCH_COMMIT")
    if not pinned:
        return git("describe", "--always", "--dirty")
    changed = git("status", "--porcelain", "--", ".", *(f":(exclude){p}" for p in OUTPUTS))
    dirty = bool(changed) or git("rev-parse", "HEAD") != pinned
    return git("rev-parse", "--short", pinned) + ("-dirty" if dirty else "")


# Each engine runs in every configuration it supports that could be its fastest on this machine
# (see BENCHMARKS.md). kiln has one thread count for prefill and decode; llama.cpp has separate
# ones (-t decode, -tb prefill); transformers has one, plus a dtype and an attention kernel.
# name: (function, description, settings recorded in the result)
KILN_INT4 = "int4 weights; output layer and down_proj int8"
ENGINES = {
    "kiln": (bench_kiln, "bf16 weights, f32 arithmetic", {"threads": THREADS}),
    "kiln-t16": (lambda: bench_kiln(threads=ALL_THREADS), "bf16 weights, f32 arithmetic",
                 {"threads": ALL_THREADS}),
    "kiln-int8": (lambda: bench_kiln("--quant", "int8"), "int8 weights, f32 arithmetic",
                  {"threads": THREADS}),
    "kiln-int8-t16": (lambda: bench_kiln("--quant", "int8", threads=ALL_THREADS),
                      "int8 weights, f32 arithmetic", {"threads": ALL_THREADS}),
    "kiln-int4": (lambda: bench_kiln("--quant", "int4"), KILN_INT4, {"threads": THREADS}),
    "kiln-int4-t16": (lambda: bench_kiln("--quant", "int4", threads=ALL_THREADS), KILN_INT4,
                      {"threads": ALL_THREADS}),
    **{f"llama.cpp{suffix}{tb_name}": (
        (lambda q=quant, tb=tb: bench_llama(q, tb)), f"{label} GGUF, build b13581",
        {"threads": THREADS, "threads_batch": tb})
       for suffix, quant, label in [("", "fp16", "f16"), ("-q8_0", "q8_0", "q8_0"),
                                    ("-q4_0", "q4_0", "q4_0")]
       for tb_name, tb in [("", THREADS), ("-tb16", ALL_THREADS)]},
    **{name: ((lambda d=dtype, a=attn, t=threads: bench_transformers(d, a, t)),
              f"{dtype.replace('float32', 'f32').replace('bfloat16', 'bf16')}, {attn} attention, "
              "PyTorch CPU", {"threads": threads, "dtype": dtype, "attention": attn})
       for name, dtype, attn, threads in [
           ("transformers", "float32", "sdpa", THREADS),
           ("transformers-t16", "float32", "sdpa", ALL_THREADS),
           ("transformers-eager", "float32", "eager", THREADS),
           ("transformers-eager-t16", "float32", "eager", ALL_THREADS),
           ("transformers-bf16", "bfloat16", "sdpa", THREADS)]},
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("engine", choices=ENGINES)
    name = ap.parse_args().engine
    fn, config, settings = ENGINES[name]
    env = {
        "cpu": platform.processor(), "os": platform.platform(),
        "ram_free_mb_at_start": psutil.virtual_memory().available // 10**6,
        "cpu_busy_percent_at_start": psutil.cpu_percent(interval=2),
        "commit": source_commit(),
    }
    print(f"{name}: {config}; {env['cpu_busy_percent_at_start']:.0f}% CPU already in use, "
          f"{env['ram_free_mb_at_start']} MB RAM free")
    rows = []
    for r in fn():
        rows.append(r)
        tail = f"  p50 {r['p50_ms']:.1f} p99 {r['p99_ms']:.1f} ms" if "p50_ms" in r else ""
        print(f"  batch {r['batch']} prompt {r['prompt']:4d}: ttft {r['ttft_ms']:7.0f} ms, prefill "
              f"{r['prefill_tok_s']:5.0f} tok/s, decode {r['decode_tok_s']:6.1f} tok/s, "
              f"peak {r['peak_mb']:5.0f} MB{tail}", flush=True)
    out = ROOT / "bench" / "results" / f"{name}.json"
    out.write_text(json.dumps({"engine": name, "config": config, "settings": settings,
                               "model": MODEL, "gen": GEN,
                               "repeats": REPEATS, "env": env, "rows": rows}, indent=1) + "\n",
                   newline="\n")


if __name__ == "__main__":
    main()
