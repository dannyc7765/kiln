# Benchmarks

Every number here was produced by a script in [bench/](bench/), whose raw output is in
[bench/results/](bench/results/). The **Reproducing** section at the end lists the commands.

## Setup

| | |
|---|---|
| Machine | Dell Inspiron 16 5625, Ryzen 7 5825U (Zen 3, 8 cores, AVX2), 16 GB dual-channel DDR4-3200 |
| OS | Windows 11, Balanced power plan, on mains power |
| Model | Qwen2.5-0.5B-Instruct |
| kiln | clang 23.1.8, Release (`-O3`), `-mavx2 -mfma -mf16c`; bf16 weights, f32 arithmetic and KV cache |
| llama.cpp | official Windows CPU release b13581 (commit 50283ac0e, Clang 22.1.8), official Qwen GGUFs, f16 KV cache, `llama-batched-bench` |
| transformers | transformers 5.27.1, PyTorch 2.16.0 CPU build (MKL, oneDNN, AVX2 kernels) |

**Every engine runs in each configuration it supports that could be its fastest here, and each
figure below is its fastest configuration for that cell and metric** (prefill and decode can come
from different configurations; the main table names them). Every configuration's raw results are
in [bench/results/](bench/results/), one file each.

| Engine | Configurations run | Fastest in this run |
|---|---|---|
| kiln | `--threads 8` and `--threads 16`. One setting covers prefill and decode; there is no separate prefill thread count. | 8 threads everywhere, except two batch-8 prefill cells where 16 is level (within 0.7%) |
| llama.cpp | `-t 8 -tb 8` and `-t 8 -tb 16` (8 decode threads; 8 or 16 for batches of more than one token, which covers prefill and batched decode) | `-tb 16` for prefill, batch-8 decode and q4_0 decode at batch 4; `-tb 8` for the other batched decodes. At batch 1 the two are level, since decode uses `-t 8` in both |
| transformers | fp32 and bf16 weights; SDPA and eager attention; 8 and 16 threads (5 combinations; see below) | bf16, SDPA, 8 threads for decode in every cell; fp32, 8 threads for prefill |

What was checked for the baselines:

- **llama.cpp** loads its AVX2/FMA/F16C CPU backend (`ggml-cpu-haswell.dll`), the fastest of the
  release's per-CPU builds that runs on Zen 3; the AVX-512 builds (zen4 and newer) cannot. Flash
  attention is on (`auto`). The q4_0 file runs on llama.cpp's repacked AVX2 kernels (a 192 MiB
  `CPU_REPACK` buffer). Batch and micro-batch sizes are the defaults (`-b 2048 -ub 512`), and each
  sequence has its own prompt, as in kiln. The GGUFs are Qwen's own: f16; q8_0; and q4_0 with one
  q8_0 tensor.
- **transformers** runs with the KV cache on, equal-length batches with no padding, and greedy
  argmax. This CPU has no native bf16 arithmetic, so bf16 is emulated: in this run its prefill
  reached only 45 to 49 tok/s, but it decoded fastest of all transformers settings, presumably
  because it reads half the bytes. Of the bf16 settings, only SDPA at 8 threads was run in full; in
  a shorter check, eager attention and 16 threads were slower in every cell. `torch.compile` is not
  available: its CPU backend needs MSVC, which is not installed.

Each cell is 3 repeats of a prefill followed by 32 decode steps, after a
warm-up. Tables show medians. TTFT is the prefill time of the whole batch. Step percentiles pool the
96 decode steps, so p99 is close to the maximum. `llama-batched-bench` reports only totals, so it has
no step percentiles. Peak memory is the process working set and includes mapped weights.

**These are laptop numbers with a desktop session open.** Before each configuration's run 1.3 to
2.5% of the CPU was already busy (12.5% before transformers at 16 threads), and configurations ran
one after another rather than interleaved. In the table below the three repeats of a kiln or
llama.cpp cell agree within 4%, and of a transformers cell within 11%. Some configurations not
shown spread more: up to 21% for llama.cpp q4_0 at `-tb 8` and batch 8, where one repeat was slower.
Results also move between sessions: llama.cpp's 8-thread prefill measured 299 tok/s at 128 tokens
here and 399 in an earlier run on the same machine (commit d26a881), so compare engines within one run, as these
tables do. Read gaps under about 10% as a tie.

## Results

![Decode throughput by batch size](docs/img/decode_throughput.png)
![Time to first token by prompt length](docs/img/ttft.png)
![Peak memory by batch size](docs/img/memory.png)

<!-- table:begin -->
| Batch | Prompt | Engine | TTFT ms | Prefill tok/s | Decode tok/s (min to max) | Step p50 / p99 ms | Peak MB | Fastest config: prefill / decode |
|--:|--:|---|--:|--:|--:|--:|--:|---|
| 1 | 32 | kiln | 78 | 408 | 29.0 (28.6 to 29.0) | 34 / 39 | 1,006 | 8t / 8t |
| 1 | 32 | llama.cpp | 91 | 353 | 28.9 (28.6 to 29.0) | not reported | 1,076 | -tb 16 / -tb 16 |
| 1 | 32 | transformers | 226 | 141 | 18.7 (18.0 to 18.7) | 53 / 63 | 1,364 | f32 eager 8t / bf16 sdpa 8t |
| 1 | 128 | kiln | 280 | 457 | 28.8 (28.8 to 29.0) | 34 / 37 | 1,014 | 8t / 8t |
| 1 | 128 | llama.cpp | 320 | 400 | 29.0 (29.0 to 29.1) | not reported | 1,086 | -tb 16 / -tb 16 |
| 1 | 128 | transformers | 436 | 293 | 18.6 (16.6 to 18.6) | 54 / 65 | 1,364 | f32 eager 8t / bf16 sdpa 8t |
| 1 | 512 | kiln | 1,109 | 462 | 27.9 (27.4 to 28.0) | 36 / 39 | 1,046 | 8t / 8t |
| 1 | 512 | llama.cpp | 1,298 | 395 | 27.9 (27.5 to 27.9) | not reported | 1,125 | -tb 16 / -tb 16 |
| 1 | 512 | transformers | 1,758 | 291 | 16.8 (16.6 to 16.9) | 58 / 70 | 1,392 | f32 sdpa 8t / bf16 sdpa 8t |
| 2 | 128 | kiln | 532 | 481 | 57.6 (57.2 to 57.8) | 34 / 38 | 1,026 | 8t / 8t |
| 2 | 128 | llama.cpp | 629 | 407 | 55.9 (55.4 to 56.2) | not reported | 1,100 | -tb 16 / -tb 8 |
| 2 | 128 | transformers | 765 | 335 | 24.9 (24.6 to 25.2) | 77 / 104 | 1,392 | f32 eager 8t / bf16 sdpa 8t |
| 4 | 128 | kiln | 1,096 | 467 | 112.5 (109.4 to 112.7) | 35 / 40 | 1,050 | 8t / 8t |
| 4 | 128 | llama.cpp | 1,261 | 406 | 109.6 (109.6 to 109.9) | not reported | 1,131 | -tb 16 / -tb 8 |
| 4 | 128 | transformers | 1,734 | 295 | 28.7 (28.0 to 29.2) | 135 / 185 | 1,396 | f32 sdpa 8t / bf16 sdpa 8t |
| 8 | 128 | kiln | 2,344 | 437 | 193.5 (189.9 to 193.5) | 41 / 45 | 1,098 | 8t / 8t |
| 8 | 128 | llama.cpp | 2,472 | 414 | 174.3 (168.4 to 174.6) | not reported | 1,156 | -tb 16 / -tb 16 |
| 8 | 128 | transformers | 3,158 | 324 | 31.3 (31.0 to 31.8) | 249 / 307 | 1,429 | f32 eager 8t / bf16 sdpa 8t |
<!-- table:end -->

## Reading the results

- **Against llama.cpp's fastest configuration at equal precision, kiln ties on decode up to batch 4
  and leads modestly elsewhere.** Decode is within 3% from batch 1 to 4, inside the noise: both
  engines read 16-bit weights and widen them in AVX2 kernels, so both hit the same memory limit. At
  batch 8 kiln is 11% ahead (193.5 against 174.3 tok/s). On prefill kiln is 14 to 18% faster from
  batch 1 to 4, so its time to first token is lower (1,109 against 1,298 ms for a 512-token prompt),
  and level at batch 8 (5.5%). Giving llama.cpp 16 prefill threads cut kiln's prefill lead from 41
  to 56% (against `-tb 8` in this run) to these figures. I have not profiled llama.cpp to explain the remaining gap. llama.cpp's
  advantage is at 4 bits; see Quantization below.
- **Batching is nearly free until arithmetic catches up.** At batch 1 a decode step streams about
  1 GB of weights to produce one token. At batch 8 the same stream serves eight, and throughput
  rises 6.7x while the median step grows by 19% (34 to 41 ms).
- **transformers trails everywhere.** Its fastest prefill (fp32) runs at 35% of kiln's rate with a
  32-token prompt and at 63 to 74% from 128 tokens up, so fixed overhead matters most for short
  prompts. Its fastest decode (bf16) is 1.6x slower than kiln at batch 1 and 6.2x slower at batch 8:
  it pays framework overhead on each step, and its batched decode scales poorly (18.6 to 31.3 tok/s
  from batch 1 to 8). In fp32 its batch-2 decode (24.1 tok/s) is faster than its batch-4 and batch-8
  results (18.8 and 21.7); I have not established why.
- **Memory:** kiln and llama.cpp are both dominated by the 1 GB of weights. The transformers figure
  is a high-water mark over a shared process, for its fastest-decoding configuration (bf16 weights,
  about 1 GB).

## KV cache

`python bench/kv_cache.py`, 16-token prompt:

| New tokens | Cached | Recomputed | Speedup |
|--:|--:|--:|--:|
| 16 | 0.72 s | 1.32 s | 1.8x |
| 32 | 1.28 s | 3.08 s | 2.4x |
| 64 | 2.38 s | 8.40 s | 3.5x |
| 128 | 4.60 s | 26.32 s | 5.7x |

## Paged KV cache

`./build/bench_kv_memory` drives the real block allocator with 2,000 synthetic requests (lognormal
lengths, median 128 prompt and 96 output tokens, outputs capped at 512) and a 512 MB budget. No model
runs. The contiguous cache reserves prompt + 512 tokens, because it cannot grow and the output
length is unknown at admission.

| Cache | Block tokens | Mean concurrent sequences | Memory holding tokens | Preemptions |
|---|--:|--:|--:|--:|
| contiguous | | 30.0 | 42.5% | 0 |
| paged | 8 | 67.8 | 98.8% | 36 |
| **paged (default)** | **16** | **65.4** | **97.5%** | **5** |
| paged | 32 | 60.9 | 95.0% | 0 |
| paged | 64 | 53.8 | 90.2% | 0 |
| paged | 128 | 43.5 | 82.1% | 0 |

The gain depends on the workload: the further real outputs fall short of the cap, the more a
contiguous reservation wastes.

Speed cost (`python bench/paged_overhead.py`, batch 4, 256-token prompts, 4 interleaved runs each):
-0.3% per decode step and -0.4% on prefill. Both are inside the run-to-run spread, so the cost is
too small to measure.

## Continuous batching

`./build/bench_scheduler <static|continuous>` replays one trace in real time: 40 requests, Poisson
arrivals at 4 per second, lognormal lengths (median 48 prompt and 48 output tokens), batch limit 8.
That rate is more than the machine can serve, so a queue builds up. Two runs each, order swapped:

| | Static | Continuous |
|---|--:|--:|
| Output tok/s | 73.6, 74.1 | **112.0, 111.9** |
| Mean sequences decoding per step | 3.0 | 5.4 |
| TTFT p50 | 9.1 s, 8.7 s | **2.4 s, 2.4 s** |
| TTFT p99 | 19.3 s, 19.1 s | **6.5 s, 6.5 s** |
| Time per output token p50 | **44 ms, 43 ms** | 53 ms, 53 ms |
| Request latency p50 | 12.2 s, 11.9 s | **5.5 s, 5.5 s** |

Continuous batching is about 1.5x faster because finished sequences are replaced at once. Static
batching wins on time per output token: its batch drains, so each step carries less work, and no
prompts are processed between decode steps. The static baseline is a favourable one, since its
finished sequences drop out of the pass instead of being padded.

## Quantization

Weight-only, symmetric, one f32 scale per group of 32 weights (`src/kernels.cpp`, `quantize_row`).
Activations, arithmetic and the KV cache stay f32. `kiln quantize --bits 8|4` writes a mappable
file once; loading it copies nothing. In int4 mode the embedding/output matrix and `down_proj` stay
int8.

**Quality.** Perplexity on the first 32 windows of 512 tokens of the WikiText-2 raw test set
(16,352 scored tokens; `python bench/perplexity.py`). Each window starts with an empty cache. All
formats score the same tokens, so the paired difference is much more precise than either value:

| Weights | File | Perplexity | Change in mean NLL (paired stderr) |
|---|--:|--:|--:|
| bf16 | 988 MB | 17.60 | |
| int8 | 556 MB | 17.57 | -0.0012 (0.0005) |
| int4 (output and down_proj int8) | 429 MB | 19.30 | +0.0923 (0.0042) |

int8 is lossless within noise. int4 costs 9.7% in perplexity. These figures are not comparable with
`llama-perplexity`'s, which scores only the second half of each window.

How the int4 recipe was chosen. *Historical experiment: these variants ran on temporary code that
is no longer in the repo, so the current code can't reproduce this table, and `bench/run_all.sh`
doesn't regenerate it.* (8 windows, paired stderr about 0.011; `bench/results/int4_variants.json`):

| int4 variant | Change in mean NLL | File |
|---|--:|--:|
| Scale from the largest weight in the group | +0.147 | 377 MB |
| Least-squares scale search (32 windows) | +0.140 | 377 MB |
| Scale search weighted by x² | +0.135 | 377 MB |
| **Largest-weight scale, down_proj int8 (shipped)** | **+0.104** | **429 MB** |
| Weighted search, down_proj int8 | +0.099 | 429 MB |

Minimizing weight error barely moved perplexity; protecting the matrix with the largest input
outliers removed a third of the loss for 14% more bytes. The weighted search adds a little more,
within noise, so the simpler rule shipped.

**Speed.**

![Decode throughput by weight format](docs/img/formats.png)

| Weights | Decode tok/s, batch 1 | Decode tok/s, batch 8 | Prefill tok/s (512) | Peak MB, batch 1 |
|---|--:|--:|--:|--:|
| kiln bf16 | 28.8 | 193.5 | 462 | 1,014 |
| kiln int8 | 44.8 | 215.7 | 361 | 583 |
| kiln int4 | 54.6 | 212.4 | 350 | 456 |
| llama.cpp f16 | 29.0 (-tb 16) | 174.3 (-tb 16) | 395 (-tb 16) | 1,086 |
| llama.cpp q8_0 | 54.0 (-tb 8) | 193.2 (-tb 16) | 359 (-tb 16) | 621 |
| llama.cpp q4_0 | 79.2 (-tb 8) | 237.6 (-tb 16) | 474 (-tb 16) | 644 |

The decode and memory columns use 128-token prompts; prefill uses a single 512-token prompt. Each
figure is the engine's fastest configuration; for llama.cpp the faster `-tb` setting is in
parentheses. kiln was fastest at 8 threads in every cell shown.

At batch 1 int8 cuts the bytes per token by 44% and makes decode 1.6x faster. int4 adds another
22%, much less than its byte savings, because kiln's kernel stops being limited by memory: each
weight is widened to f32 and multiplied in f32, about five instructions per eight weights.
llama.cpp quantizes the activations to int8 as well and multiplies integers, 32 at a time, so at
batch 1 its q4_0 is 1.4x faster than kiln int4 and its q8_0 1.2x faster than kiln int8.

At batch 8 the gap narrows. kiln's quantized formats are 10 to 12% faster than its bf16 (212.4 and
215.7 against 193.5 tok/s), and kiln int8 beats llama.cpp's q8_0 by 12% (215.7 against 193.2), but
llama.cpp's q4_0 with 16 batch threads is 12% faster than kiln int4 (237.6 against 212.4). On
prefill kiln int8 and q8_0 are level (361 against 359 tok/s), and int4 trails q4_0 (350 against
474). kiln int4 uses the least memory: llama.cpp keeps a second, repacked copy of the q4_0 weights.

Quantized prefill is about a quarter slower than bf16 (361 and 350 against 462 tok/s at 512
tokens). Prefill is compute-bound, and unpacking int8 or int4 groups most likely costs instructions
that widening bf16 (a shift) does not; I have not profiled it. These numbers include one fix: quantized
prefill once unpacked the weights again for each group of three tokens, and now unpacks four rows
once per pass and reuses them for every token, with identical arithmetic. The before-fix figure,
151 tok/s, is a historical measurement from an earlier run that the current code can't reproduce.

## Fused attention

`attend` in `src/kernels.cpp` replaces three passes (all scores, softmax, weighted sum of values)
with one pass and an online softmax. Keys come 16 at a time; the scores of the 7 query heads that
share a KV head are computed together by the matmul tile kernel; and the output stays in registers
while value rows stream past. Each K and V row is read once per KV head instead of once per query
head.

Microbenchmark (`./build/bench_attention`, one thread, one decode step of Qwen's shape, paged
layout, best of 5):

| Context | Unfused | Fused | Speedup |
|--:|--:|--:|--:|
| 128 | 12.0 µs | 6.1 µs | 2.0x |
| 512 | 46.6 µs | 24.7 µs | 1.9x |
| 2,048 | 194 µs | 80 µs | 2.4x |
| 8,192 | 777 µs | 320 µs | 2.4x |
| 32,768 | 4,777 µs | 1,543 µs | 3.1x |

End to end (`python bench/fused_attention.py`, 2,048-token prompt, 8 threads, 2 interleaved runs):
prefill went from 7.64 s to 6.16 s (19% less) and decode steps from 47.5 ms to 41.1 ms (13% less).

Writing the kernel took two attempts. The first, with one dot product per score, was only 1.3x to
1.8x faster: each dot ends in a horizontal sum, and the 7 heads re-read every key from L1. (That
figure is historical: the first version is no longer in the repo.) Computing scores with the tile
kernel made it 1.9x to 3.1x.

## HTTP server under load

`./build/kiln serve --max-batch 16`, then `python scripts/loadtest.py --concurrency 1 4 8 16`: each
client keeps one streaming chat request in flight, 64 output tokens, temperature 0.7. Times are
measured by the client and include HTTP and JSON.

| Concurrent clients | Output tok/s | TTFT p50 / p99 | Inter-token p50 / p99 | Errors |
|--:|--:|--:|--:|--:|
| 1 | 26.7 | 119 / 205 ms | 36 / 39 ms | 0 |
| 4 | 85.4 | 335 / 433 ms | 40 / 46 ms | 0 |
| 8 | 123.4 | 429 / 842 ms | 52 / 286 ms | 0 |
| 16 | 147.6 | 623 / 1,793 ms | 84 / 344 ms | 0 |

Throughput is below the `kiln bench` figures at the same batch size (123 against 193 tok/s at 8)
because new prompts keep arriving: each pass carries up to 128 prompt tokens alongside the decodes.
That is the likely source of the inter-token p99 from 8 clients up. At kiln's measured 437 to 481
tok/s prefill, a 128-token chunk alone takes about 0.27 to 0.29 s, close to the 286 ms p99 at 8
clients, and every stream in that pass waits. A smaller `step_tokens` would trade time to first
token for steadier streams.

## Speculative decoding

`python bench/speculative.py`: target Qwen2.5-1.5B-Instruct at int8, draft Qwen2.5-0.5B-Instruct, greedy,
two chat prompts with 96 output tokens each. Decode time only (prefill is excluded); one run per
configuration. Every configuration produced exactly the target's own greedy tokens, which the script
asserts.

| Draft | Draft tokens accepted | Decode tok/s | vs no draft |
|---|--:|--:|--:|
| none | | 15.9 | 1.00x |
| 0.5B int8, k = 2 | 67% | **20.3** | **1.28x** |
| 0.5B int8, k = 4 | 55% | 18.3 | 1.15x |
| 0.5B int8, k = 6 | 46% | 15.1 | 0.95x |
| 0.5B int4, k = 4 | 58% | **20.5** | **1.29x** |

The best gain is 1.3x, and two configurations tie for it: the int8 draft at k = 2 and the cheaper
int4 draft at k = 4. Longer int8 drafts lose ground, because acceptance falls while their cost
rises linearly, and at k = 6 speculation is slower than none.

A simple cost model gets the direction right but overestimates the size. The int8 0.5B model's
batch-1 decode step takes 22.2 ms (`kiln-int8.json`) against 63.0 ms per target token here, so a
draft step costs c = 0.35 of a target step; at int4 (18.0 ms) c = 0.29. A round that drafts k tokens
and accepts a fraction f of them yields 1 + f·k tokens for k·c + 1 target steps. That predicts 1.37x,
1.33x and 1.20x for the int8 draft at k = 2, 4 and 6, and 1.55x for int4 at k = 4, against 1.28x,
1.15x, 0.95x and 1.29x measured. The error grows with k, so something that scales with k costs more
than the model counts, such as the target's verification pass over k + 1 tokens. I have not
measured which. Speculation pays most when the draft is far cheaper than the target, for example
0.5B drafting for 7B (c below 0.1), which I have not tried on this 16 GB machine.

## Reproducing

Fetch the models, baselines and eval set once, then rerun everything from a clean commit:

```sh
python scripts/fetch_model.py && python scripts/fetch_model.py qwen2.5-1.5b
python scripts/fetch_baselines.py && python scripts/fetch_baselines.py q8_0 q4_0
python scripts/fetch_wikitext.py
bench/run_all.sh            # about 35 minutes; bench/run_all.sh --resume after a failure
```

The script refuses to start with a dirty working tree, stamps every result with the one commit it
started from (in `bench/results/run_all.json` and each engine's `env.commit`), prints the CPU load
and free RAM first, and keeps its log in `~/kiln-bench/`. The individual steps:

```sh
python bench/run.py kiln          # one configuration at a time; names in bench/run.py ENGINES
python bench/run.py kiln-t16
python bench/run.py llama.cpp && python bench/run.py llama.cpp-tb16
python bench/run.py transformers  # and -t16, -eager, -eager-t16, -bf16
python bench/charts.py            # picks each engine's fastest configuration per cell
python bench/kv_cache.py
./build/bench_kv_memory
./build/bench_scheduler static && ./build/bench_scheduler continuous
python bench/paged_overhead.py
./build/kiln quantize --bits 8 && ./build/kiln quantize --bits 4
python scripts/fetch_baselines.py q8_0 q4_0 && python scripts/fetch_wikitext.py
python bench/perplexity.py
./build/bench_attention && python bench/fused_attention.py
./build/kiln serve & python scripts/loadtest.py --out bench/results/loadtest.json
./build/kiln quantize --model models/qwen2.5-1.5b --bits 8 && python bench/speculative.py
for e in kiln-int8 kiln-int4 llama.cpp-q8_0 llama.cpp-q4_0; do python bench/run.py $e; done  # and their -t16 / -tb16 variants
```
