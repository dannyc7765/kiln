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

**These are laptop numbers with a desktop session open.** Before each run 9 to 19% of the CPU was
already busy, and engines ran one after another rather than interleaved. Read gaps under about 15%
as a tie.

## Results

![Decode throughput by batch size](docs/img/decode_throughput.png)
![Time to first token by prompt length](docs/img/ttft.png)
![Peak memory by batch size](docs/img/memory.png)

<!-- table:begin -->
| Batch | Prompt | Engine | TTFT ms | Prefill tok/s | Decode tok/s (min to max) | Step p50 / p99 ms | Peak MB |
|--:|--:|---|--:|--:|--:|--:|--:|
| 1 | 32 | kiln | 151 | 212 | 20.0 (19.6 to 20.3) | 50 / 64 | 1,006 |
| 1 | 32 | llama.cpp | 148 | 217 | 21.7 (20.5 to 23.7) | not reported | 1,076 |
| 1 | 32 | transformers | 326 | 98 | 5.9 (5.4 to 6.3) | 166 / 243 | 2,419 |
| 1 | 128 | kiln | 509 | 251 | 21.7 (17.3 to 21.7) | 47 / 81 | 1,014 |
| 1 | 128 | llama.cpp | 527 | 243 | 19.8 (19.7 to 23.5) | not reported | 1,085 |
| 1 | 128 | transformers | 635 | 202 | 6.4 (5.8 to 6.6) | 155 / 236 | 2,419 |
| 1 | 512 | kiln | 2,073 | 247 | 24.6 (24.5 to 25.5) | 39 / 53 | 1,046 |
| 1 | 512 | llama.cpp | 2,156 | 237 | 18.5 (18.3 to 19.8) | not reported | 1,124 |
| 1 | 512 | transformers | 2,353 | 218 | 6.3 (5.1 to 7.1) | 160 / 252 | 2,479 |
| 2 | 128 | kiln | 1,061 | 241 | 36.6 (34.0 to 42.0) | 53 / 77 | 1,026 |
| 2 | 128 | llama.cpp | 967 | 265 | 47.3 (44.9 to 47.7) | not reported | 1,100 |
| 2 | 128 | transformers | 1,029 | 249 | 19.9 (19.9 to 20.1) | 99 / 122 | 2,479 |
| 4 | 128 | kiln | 1,872 | 273 | 88.2 (85.0 to 91.6) | 44 / 59 | 1,050 |
| 4 | 128 | llama.cpp | 1,958 | 262 | 83.2 (71.2 to 97.8) | not reported | 1,131 |
| 4 | 128 | transformers | 2,070 | 247 | 15.7 (15.5 to 15.7) | 253 / 310 | 2,479 |
| 8 | 128 | kiln | 4,002 | 256 | 124.9 (120.5 to 125.2) | 63 / 85 | 1,098 |
| 8 | 128 | llama.cpp | 4,128 | 248 | 127.1 (121.9 to 147.9) | not reported | 1,155 |
| 8 | 128 | transformers | 4,013 | 255 | 17.2 (16.9 to 18.5) | 453 / 558 | 2,561 |
<!-- table:end -->

## Reading the results

- **Against llama.cpp it is a tie at equal precision.** Each engine wins some cells. Both read
  16-bit weights and widen them in AVX2 kernels, so both hit the same memory limit. Two decode
  gaps exceed the noise: llama.cpp is 29% faster at batch 2, and kiln is 33% faster after a 512-token
  prompt. llama.cpp's larger advantage is not in this table: it ships quantized formats,
  which kiln does not have yet, and those read far fewer bytes per token.
- **Batching is nearly free until arithmetic catches up.** At batch 1 a decode step streams about
  1 GB of weights to produce one token. At batch 8 the same stream serves eight, and throughput
  rises about sixfold while the median step grows by about a third.
- **transformers matches on large prefills and trails on decode.** It is level from 256 prompt tokens
  up, and about half as fast at 32, where fixed overhead shows. Prefill is a large matrix multiply, which
  PyTorch's backend does well. In decode it reads f32 weights, twice the bytes, and pays framework
  overhead on each step. Its batch-2 result is faster than its batch-4 and batch-8 results; I have
  not established why.
- **Memory:** kiln and llama.cpp are both dominated by the 1 GB of weights. The transformers figure
  is a high-water mark over a shared process and includes f32 weights.

## KV cache

`python bench/kv_cache.py`, 16-token prompt:

| New tokens | Cached | Recomputed | Speedup |
|--:|--:|--:|--:|
| 16 | 0.82 s | 1.75 s | 2.1x |
| 32 | 1.44 s | 4.39 s | 3.0x |
| 64 | 2.62 s | 13.23 s | 5.0x |
| 128 | 5.02 s | 40.38 s | 8.0x |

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
-0.3% per decode step and +2.5% on prefill. Both are inside the run-to-run spread.

## Continuous batching

`./build/bench_scheduler <static|continuous>` replays one trace in real time: 40 requests, Poisson
arrivals at 4 per second, lognormal lengths (median 48 prompt and 48 output tokens), batch limit 8.
That rate is more than the machine can serve, so a queue builds up. Two runs each, order swapped:

| | Static | Continuous |
|---|--:|--:|
| Output tok/s | 51.0, 50.2 | **69.2, 67.1** |
| Mean sequences decoding per step | 2.9 | 5.6 |
| TTFT p50 | 13.6 s, 12.4 s | **5.6 s, 5.2 s** |
| TTFT p99 | 32.2 s, 31.5 s | **16.1 s, 18.9 s** |
| Time per output token p50 | **61 ms, 61 ms** | 87 ms, 100 ms |
| Request latency p50 | 16.6 s, 15.4 s | **10.8 s, 11.2 s** |

Continuous batching is about 1.35x faster because finished sequences are replaced at once. Static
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
| kiln bf16 | 22 | 125 | 247 | 1,014 |
| kiln int8 | 39 | 122 | 241 | 582 |
| kiln int4 | 45 | 130 | 240 | 456 |
| llama.cpp f16 | 20 | 127 | 237 | 1,085 |
| llama.cpp q8_0 | 43 | 143 | 248 | 621 |
| llama.cpp q4_0 | 67 | 182 | 337 | 643 |

At batch 1 int8 nearly halves the bytes per token and nearly doubles decode speed. int4 gains much
less, because kiln's kernel stops being limited by memory: each weight is widened to f32 and
multiplied in f32, about five instructions per eight weights. llama.cpp quantizes the activations
to int8 as well and multiplies integers, 32 at a time, so its q4_0 is 1.5x faster at batch 1 and
1.4x at batch 8. It also prefills faster. At batch 8, kiln's quantized formats are no faster than
bf16, since the arithmetic is the same f32 work. kiln int4 uses the least memory: llama.cpp keeps a
second, repacked copy of the q4_0 weights.

The prefill numbers above already include one fix. At first, quantized prefill ran at 151 tok/s,
because each group of three tokens unpacked the weights again. Four rows are now unpacked once per
pass and reused for every token, with identical arithmetic: 225 to 240 tok/s.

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
| 128 | 15.0 µs | 6.7 µs | 2.2x |
| 512 | 52.1 µs | 30.0 µs | 1.7x |
| 2,048 | 228 µs | 91 µs | 2.5x |
| 8,192 | 947 µs | 365 µs | 2.6x |
| 32,768 | 6,448 µs | 2,487 µs | 2.6x |

End to end (`python bench/fused_attention.py`, 2,048-token prompt, 8 threads, 2 interleaved runs):
prefill 10.9 s to 8.6 s and decode steps 60 ms to 47 ms, both 21% less. At 128 tokens the
difference is lost in the noise, because attention is a small share of the step.

Writing the kernel took two attempts. The first, with one dot product per score, was only 1.3x to
1.8x faster: each dot ends in a horizontal sum, and the 7 heads re-read every key from L1. Computing
scores with the tile kernel made it 2.2x to 2.6x.

## HTTP server under load

`./build/kiln serve --max-batch 16`, then `python scripts/loadtest.py --concurrency 1 4 8 16`: each
client keeps one streaming chat request in flight, 64 output tokens, temperature 0.7. Times are
measured by the client and include HTTP and JSON.

| Concurrent clients | Output tok/s | TTFT p50 / p99 | Inter-token p50 / p99 | Errors |
|--:|--:|--:|--:|--:|
| 1 | 19.3 | 182 / 198 ms | 47 / 70 ms | 0 |
| 4 | 59.5 | 531 / 639 ms | 56 / 195 ms | 0 |
| 8 | 80.7 | 717 / 1,405 ms | 77 / 499 ms | 0 |
| 16 | 98.9 | 1,117 / 2,658 ms | 123 / 549 ms | 0 |

Throughput is below the `kiln bench` figures at the same batch size because new prompts keep
arriving: each pass carries up to 128 prompt tokens alongside the decodes. That is also the source of
the inter-token p99. A pass with a full prompt chunk takes about 0.5 s, and every stream in it waits.
A smaller `step_tokens` would trade time to first token for steadier streams.

## Speculative decoding

`python bench/speculative.py`: target Qwen2.5-1.5B-Instruct at int8, draft Qwen2.5-0.5B-Instruct, greedy,
two chat prompts with 96 output tokens each. Decode time only (prefill is excluded); one run per
configuration. Every configuration produced exactly the target's own greedy tokens, which the script
asserts.

| Draft | Draft tokens accepted | Decode tok/s | vs no draft |
|---|--:|--:|--:|
| none | | 13.8 | 1.00x |
| 0.5B int8, k = 2 | 67% | **15.5** | **1.12x** |
| 0.5B int8, k = 4 | 55% | 13.4 | 0.97x |
| 0.5B int8, k = 6 | 46% | 11.0 | 0.80x |
| 0.5B int4, k = 4 | 58% | 14.7 | 1.06x |

The gain is small, and the arithmetic predicts that. On this CPU decode time scales with weight
bytes, so a 0.5B draft step costs about c = 0.36 of a 1.5B target step (26 ms against 72 ms). With
per-token acceptance a, a round yields (1 - a^(k+1)) / (1 - a) tokens at a cost of k·c + 1 target
steps: about 2.1 / 1.72 = 1.2x for k = 2 and a = 0.67. Longer drafts lose because acceptance falls
while their cost rises linearly. Speculation pays when the draft is far cheaper than the target, for
example 0.5B drafting for 7B (c below 0.1), which would not fit in this machine's free memory beside
a desktop session. The int4 draft is cheaper but accepts fewer tokens, so it is not faster here.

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
