# Benchmarks

Every number here was produced by a script in [bench/](bench/), whose raw output is in
[bench/results/](bench/results/). The **Reproducing** section at the end lists the commands.

## Setup

| | |
|---|---|
| Machine | Dell Inspiron 16 5625, Ryzen 7 5825U (Zen 3, 8 cores, AVX2), 16 GB dual-channel DDR4-3200 |
| OS | Windows 11, Balanced power plan, on mains power |
| Model | Qwen2.5-0.5B-Instruct |
| kiln | clang 23, `-O3 -mavx2 -mfma`; bf16 weights, f32 arithmetic and KV cache |
| llama.cpp | official CPU build b13581, official f16 GGUF, f16 KV cache, `llama-batched-bench` |
| transformers | f32, PyTorch CPU build |

All engines use 8 threads. Each cell is 3 repeats of a prefill followed by 32 decode steps, after a
warm-up. Tables show medians. TTFT is the prefill time of the whole batch. Step percentiles pool the
96 decode steps, so p99 is close to the maximum. `llama-batched-bench` reports only totals, so it has
no step percentiles. Peak memory is the process working set and includes mapped weights.

**These are laptop numbers with a desktop session open.** Before each engine's run 2 to 3% of the
CPU was already busy (9% before kiln int4), and engines ran one after another rather than
interleaved. In the table below the three repeats of a cell agree within 8%. A few quantized cells
spread more because one repeat was slower: up to 23% for llama.cpp q8_0 at batch 8 and 17% for kiln
int4 at batch 1. Read gaps under about 10% as a tie.

## Results

![Decode throughput by batch size](docs/img/decode_throughput.png)
![Time to first token by prompt length](docs/img/ttft.png)
![Peak memory by batch size](docs/img/memory.png)

<!-- table:begin -->
| Batch | Prompt | Engine | TTFT ms | Prefill tok/s | Decode tok/s (min to max) | Step p50 / p99 ms | Peak MB |
|--:|--:|---|--:|--:|--:|--:|--:|
| 1 | 32 | kiln | 73 | 441 | 29.2 (29.1 to 29.4) | 34 / 39 | 1,006 |
| 1 | 32 | llama.cpp | 93 | 345 | 28.7 (28.4 to 28.9) | not reported | 1,076 |
| 1 | 32 | transformers | 221 | 145 | 8.7 (8.6 to 8.7) | 115 / 124 | 2,420 |
| 1 | 128 | kiln | 235 | 546 | 29.2 (29.2 to 29.2) | 34 / 38 | 1,014 |
| 1 | 128 | llama.cpp | 321 | 399 | 28.5 (28.3 to 28.5) | not reported | 1,085 |
| 1 | 128 | transformers | 437 | 293 | 8.2 (7.9 to 8.5) | 119 / 135 | 2,420 |
| 1 | 512 | kiln | 959 | 534 | 28.1 (28.0 to 28.1) | 35 / 39 | 1,046 |
| 1 | 512 | llama.cpp | 1,312 | 390 | 27.6 (26.4 to 27.8) | not reported | 1,124 |
| 1 | 512 | transformers | 1,698 | 302 | 8.2 (7.9 to 8.3) | 121 / 134 | 2,467 |
| 2 | 128 | kiln | 461 | 556 | 58.4 (58.3 to 58.5) | 34 / 37 | 1,026 |
| 2 | 128 | llama.cpp | 647 | 396 | 56.0 (55.7 to 56.5) | not reported | 1,100 |
| 2 | 128 | transformers | 737 | 347 | 24.9 (24.8 to 25.3) | 79 / 94 | 2,467 |
| 4 | 128 | kiln | 915 | 559 | 114.8 (113.8 to 115.1) | 34 / 39 | 1,050 |
| 4 | 128 | llama.cpp | 1,302 | 393 | 111.6 (111.2 to 111.9) | not reported | 1,131 |
| 4 | 128 | transformers | 1,632 | 314 | 19.4 (19.3 to 19.4) | 204 / 228 | 2,471 |
| 8 | 128 | kiln | 1,934 | 529 | 207.1 (196.7 to 208.7) | 38 / 49 | 1,098 |
| 8 | 128 | llama.cpp | 2,634 | 389 | 193.3 (193.0 to 198.8) | not reported | 1,155 |
| 8 | 128 | transformers | 3,239 | 316 | 21.6 (21.5 to 21.7) | 366 / 439 | 2,571 |
<!-- table:end -->

## Reading the results

- **Against llama.cpp at equal precision, kiln ties on decode and wins on prefill.** kiln's decode
  is 2 to 7% ahead in every cell, inside the noise: both engines read 16-bit weights and widen them in
  AVX2 kernels, so both hit the same memory limit. Prefill is not a tie. kiln is 28 to 42% faster in
  every cell, so its time to first token is lower throughout (959 against 1,312 ms for a 512-token
  prompt). I have not profiled llama.cpp to explain the gap. llama.cpp's advantage is at 4 bits; see
  Quantization below.
- **Batching is nearly free until arithmetic catches up.** At batch 1 a decode step streams about
  1 GB of weights to produce one token. At batch 8 the same stream serves eight, and throughput
  rises 7.1x while the median step grows by 13% (34 to 38 ms).
- **transformers trails everywhere.** Its prefill runs at 33% of kiln's rate with a 32-token prompt
  and at 54 to 62% from 128 tokens up, so fixed overhead matters most for short prompts. Its decode is
  2.3 to 9.6x slower: it reads f32 weights, twice the bytes, and pays framework overhead on each step.
  Its batch-2 decode (24.9 tok/s) is faster than its batch-4 and batch-8 results (19.4 and 21.6);
  I have not established why.
- **Memory:** kiln and llama.cpp are both dominated by the 1 GB of weights. The transformers figure
  is a high-water mark over a shared process and includes f32 weights.

## KV cache

`python bench/kv_cache.py`, 16-token prompt:

| New tokens | Cached | Recomputed | Speedup |
|--:|--:|--:|--:|
| 16 | 0.74 s | 1.31 s | 1.8x |
| 32 | 1.28 s | 3.06 s | 2.4x |
| 64 | 2.39 s | 8.35 s | 3.5x |
| 128 | 4.60 s | 26.39 s | 5.7x |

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
+0.6% per decode step and -0.4% on prefill. Both are under 1%, but neither is noise: all four paged
decode steps were slower than all four contiguous ones, and all four paged prefills were faster. I
have not established the cause of either.

## Continuous batching

`./build/bench_scheduler <static|continuous>` replays one trace in real time: 40 requests, Poisson
arrivals at 4 per second, lognormal lengths (median 48 prompt and 48 output tokens), batch limit 8.
That rate is more than the machine can serve, so a queue builds up. Two runs each, order swapped:

| | Static | Continuous |
|---|--:|--:|
| Output tok/s | 74.1, 74.4 | **111.5, 112.3** |
| Mean sequences decoding per step | 3.0 | 5.4 |
| TTFT p50 | 8.9 s, 8.7 s | **2.5 s, 2.4 s** |
| TTFT p99 | 19.0 s, 18.9 s | **6.6 s, 6.4 s** |
| Time per output token p50 | **42 ms, 43 ms** | 53 ms, 53 ms |
| Request latency p50 | 12.1 s, 11.9 s | **5.6 s, 5.5 s** |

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
| kiln bf16 | 29.2 | 207.1 | 534 | 1,014 |
| kiln int8 | 44.6 | 212.7 | 349 | 583 |
| kiln int4 | 55.3 | 212.8 | 354 | 456 |
| llama.cpp f16 | 28.5 | 193.3 | 390 | 1,085 |
| llama.cpp q8_0 | 54.8 | 154.7 | 257 | 621 |
| llama.cpp q4_0 | 79.0 | 214.7 | 447 | 643 |

The decode and memory columns use 128-token prompts; prefill uses a single 512-token prompt.

At batch 1 int8 cuts the bytes per token by 44% but makes decode only 1.5x faster. int4 adds another
24%, much less than its byte savings, because kiln's kernel stops being limited by memory: each
weight is widened to f32 and multiplied in f32, about five instructions per eight weights.
llama.cpp quantizes the activations to int8 as well and multiplies integers, 32 at a time, so at
batch 1 its q4_0 is 1.4x faster than kiln int4 and its q8_0 1.2x faster than kiln int8.

At batch 8 the picture changes. All three kiln formats land at 207 to 213 tok/s, because the
arithmetic is the same f32 work, so quantization buys kiln memory there, not speed. That ties
llama.cpp's q4_0 (214.7) and beats its q8_0 (154.7, although its three repeats spread from 152 to
187). On prefill kiln int8 beats q8_0 (349 against 257 tok/s), but int4 trails q4_0 (354 against
447). kiln int4 uses the least memory: llama.cpp keeps a second, repacked copy of the q4_0 weights.

Quantized prefill is about a third slower than bf16 (349 and 354 against 534 tok/s at 512 tokens).
Prefill is compute-bound, and unpacking int8 or int4 groups most likely costs instructions that
widening bf16 (a shift) does not; I have not profiled it. These numbers include one fix: quantized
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
| 128 | 12.1 µs | 6.3 µs | 1.9x |
| 512 | 47.7 µs | 24.8 µs | 1.9x |
| 2,048 | 196 µs | 79 µs | 2.5x |
| 8,192 | 783 µs | 325 µs | 2.4x |
| 32,768 | 4,587 µs | 1,540 µs | 3.0x |

End to end (`python bench/fused_attention.py`, 2,048-token prompt, 8 threads, 2 interleaved runs):
prefill went from 7.67 s to 6.16 s (20% less) and decode steps from 46.3 ms to 41.1 ms (11% less).

Writing the kernel took two attempts. The first, with one dot product per score, was only 1.3x to
1.8x faster: each dot ends in a horizontal sum, and the 7 heads re-read every key from L1. (That
figure is historical: the first version is no longer in the repo.) Computing scores with the tile
kernel made it 1.9x to 3.0x.

## HTTP server under load

`./build/kiln serve --max-batch 16`, then `python scripts/loadtest.py --concurrency 1 4 8 16`: each
client keeps one streaming chat request in flight, 64 output tokens, temperature 0.7. Times are
measured by the client and include HTTP and JSON.

| Concurrent clients | Output tok/s | TTFT p50 / p99 | Inter-token p50 / p99 | Errors |
|--:|--:|--:|--:|--:|
| 1 | 26.6 | 129 / 226 ms | 36 / 39 ms | 0 |
| 4 | 84.8 | 426 / 432 ms | 41 / 48 ms | 0 |
| 8 | 124.2 | 533 / 836 ms | 52 / 236 ms | 0 |
| 16 | 146.9 | 710 / 1,777 ms | 84 / 340 ms | 0 |

Throughput is below the `kiln bench` figures at the same batch size (124 against 207 tok/s at 8)
because new prompts keep arriving: each pass carries up to 128 prompt tokens alongside the decodes.
That is the likely source of the inter-token p99 from 8 clients up. At kiln's measured 530 to 560
tok/s prefill, a 128-token chunk alone takes about 0.23 to 0.24 s, close to the 236 ms p99 at 8
clients, and every stream in that pass waits. A smaller `step_tokens` would trade time to first
token for steadier streams.

## Speculative decoding

`python bench/speculative.py`: target Qwen2.5-1.5B-Instruct at int8, draft Qwen2.5-0.5B-Instruct, greedy,
two chat prompts with 96 output tokens each. Decode time only (prefill is excluded); one run per
configuration. Every configuration produced exactly the target's own greedy tokens, which the script
asserts.

| Draft | Draft tokens accepted | Decode tok/s | vs no draft |
|---|--:|--:|--:|
| none | | 15.6 | 1.00x |
| 0.5B int8, k = 2 | 67% | **20.4** | **1.30x** |
| 0.5B int8, k = 4 | 55% | 18.1 | 1.16x |
| 0.5B int8, k = 6 | 46% | 15.4 | 0.99x |
| 0.5B int4, k = 4 | 58% | **20.5** | **1.31x** |

The best gain is 1.3x, and two configurations tie for it: the int8 draft at k = 2 and the cheaper
int4 draft at k = 4. Longer int8 drafts lose ground, because acceptance falls while their cost
rises linearly, and at k = 6 the gain is gone.

A simple cost model gets the direction right but overestimates the size. The int8 0.5B model's
batch-1 decode step takes 22.2 ms (`kiln-int8.json`) against 63.9 ms per target token here, so a
draft step costs c = 0.35 of a target step; at int4 (18.2 ms) c = 0.28. A round that drafts k tokens
and accepts a fraction f of them yields 1 + f·k tokens for k·c + 1 target steps. That predicts 1.38x,
1.34x and 1.21x for the int8 draft at k = 2, 4 and 6, and 1.55x for int4 at k = 4, against 1.30x,
1.16x, 0.99x and 1.31x measured. The error grows with k, so something that scales with k costs more
than the model counts, such as the target's verification pass over k + 1 tokens. I have not
measured which. Speculation pays most when the draft is far cheaper than the target, for example
0.5B drafting for 7B (c below 0.1), which I have not tried on this 16 GB machine.

## Reproducing

Fetch the models, baselines and eval set once, then rerun everything from a clean commit:

```sh
python scripts/fetch_model.py && python scripts/fetch_model.py qwen2.5-1.5b
python scripts/fetch_baselines.py && python scripts/fetch_baselines.py q8_0 q4_0
python scripts/fetch_wikitext.py
bench/run_all.sh            # about 25 minutes; bench/run_all.sh --resume after a failure
```

The script refuses to start with a dirty working tree, stamps every result with the one commit it
started from (in `bench/results/run_all.json` and each engine's `env.commit`), prints the CPU load
and free RAM first, and keeps its log in `~/kiln-bench/`. The individual steps:

```sh
python bench/run.py kiln          # one engine at a time
python bench/run.py llama.cpp
python bench/run.py transformers
python bench/charts.py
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
for e in kiln-int8 kiln-int4 llama.cpp-q8_0 llama.cpp-q4_0; do python bench/run.py $e; done
```
