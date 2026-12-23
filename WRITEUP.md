# Building an LLM inference engine from scratch on a laptop CPU

*What I learned writing kiln: a C++20 engine with paged attention, continuous batching, quantization,
fused kernels and speculative decoding, and no ML framework underneath.*

I built kiln to understand the systems behind LLM serving properly, not to reach for an API. The
rules: no PyTorch, no BLAS, no tokenizer library, no HTTP framework. Everything from the safetensors
parser to the server's SSE stream is in this repo. The target was a 2021 laptop: a Ryzen 7 5825U
with 8 cores, AVX2 and 16 GB of DDR4, and no usable GPU. The model is Qwen2.5-0.5B-Instruct.

This post covers the decisions that shaped the engine, what each optimization was worth in measured
numbers, and two places where my first attempt was wrong.

## The constraint that shapes everything: bytes per token

Generating one token means multiplying a vector by every weight matrix in the model. Qwen2.5-0.5B
has 494 million parameters, about 1 GB in bf16, and each decode step reads all of it while doing only
about two floating-point operations per weight. This laptop can do several hundred GFLOP/s but
read only about 51 GB/s in theory, so one decode step is bandwidth-bound: at 1 GB per token the
ceiling is in the forties of tokens per second, and kiln's measured batch-1 decode is 29 tok/s.

Almost every optimization in kiln, and in vLLM and llama.cpp too, is a way around that limit:

- **Read fewer bytes per token**: quantization.
- **Make each pass over the weights serve more tokens**: batching, continuous batching, speculative
  decoding.
- **Don't waste the memory that makes batching possible**: the paged KV cache.

## Step 1: be exactly right first

Before any speed work I wanted proof of correctness, because inference bugs are rarely crashes.
A wrong RoPE convention or an off-by-one in the causal mask gives fluent text that is slightly wrong.

The reference is Hugging Face transformers in f32, driven by a plain argmax loop. I didn't use
`generate()`, because Qwen's `generation_config.json` enables a repetition penalty that would quietly
change the reference. Over five prompts, including code, CJK text and a 200-token passage, kiln's
logits differ from the reference by at most 2e-4, against a logit standard deviation of about 3.
Its 64 greedy tokens per prompt match exactly. The tokenizer, a byte-level BPE with a custom
matcher for the two pre-tokenizer regexes and NFC normalization from generated Unicode tables, agrees
with the `tokenizers` library on 5,000 fuzzed strings per model.

Two details are easy to get wrong. Hugging Face's RoPE rotates dimension *i* with
*i + d/2*, not with *i + 1* as in the original paper. And SmolLM2's pre-tokenizer splits digits
*before* applying its regex, so the regex's end-of-text lookahead (`\s+(?!\S)`) fires at every digit
boundary. Hand-picked examples rarely hit cases like that; the fuzz test is what guards them.

## The decision that paid off most: bit-identical batching

The design choice I would repeat first: **every output element is computed by the same sequence of
floating-point operations no matter how the work is batched or tiled.**

The matmul kernel computes a tile of 4 weight rows by 3 tokens: 12 AVX2 accumulators, 3 input
registers and 1 weight register, exactly the 16 YMM registers. Each output keeps one accumulator
whatever the tile shape, so a token processed alone, inside a prompt or in a batch of 16 goes
through the same FMAs in the same order. Threads split the work by output rows, never along the
reduction.

That costs a little single-token performance: splitting each dot product across several
accumulators would give more instruction-level parallelism. What it buys is a test oracle. Every
later feature can be checked against a simpler path with exact equality instead of a tolerance:

- cached vs recomputed logits: byte-equal
- paged vs contiguous cache: byte-equal
- continuous batching with chunked prefill and preemption vs one request at a time: identical tokens
- speculative decoding vs plain greedy: identical tokens

A tolerance-based test passes a bug that shifts a logit by 1e-4. An equality test does not.

## KV cache: 5.7x, and a flat batch with no padding

Without a cache, generating token *n* reruns the whole model over all *n* previous tokens. With one,
each new token computes only its own keys and values and attends to the stored ones. On a 16-token
prompt the cache made generation 1.8x faster at 16 new tokens and 5.7x faster at 128, and the gap
keeps growing because the uncached cost is quadratic.

The more consequential decision was the forward pass's interface. `Model::forward` takes a list of
*segments*, each a run of new tokens with a pointer to its sequence's cache. The matmuls see one flat
list of tokens; only attention knows where each sequence begins. A 300-token prefill, a single
decode token, and a mix of both from twelve different requests are the same call, with no padding.
Later milestones built on this without changing the model code.

## Benchmarking honestly

The harness measures time to first token, prefill and decode throughput, per-step p50/p99 latency and
peak memory across batch sizes 1-8 and prompts of 32-512 tokens, for kiln, llama.cpp (pinned release
build b13581, official GGUF) and transformers.

Every engine runs in each configuration it supports that could be its fastest, and each is
compared at its best. That mattered: my first comparison gave llama.cpp 8 prefill threads, and
with the 16 it supports, its prefill was about 30% faster. kiln has one thread setting, and 16
threads made it slower; transformers' fastest decode turned out to be bf16 weights, even though this
CPU emulates bf16.

At equal 16-bit precision kiln and llama.cpp decode at the same speed up to batch 4: 28.8 vs
29.0 tok/s at batch 1, within 3% in every cell. At batch 8 kiln is 11% ahead (193 vs 174). kiln
prefills 14-18% faster up to batch 4, and level at batch 8. transformers trails on both. Its
fastest prefill runs at 35-74% of kiln's rate, and its fastest decode reaches 19 tok/s at batch 1
and 31 at batch 8: it pays framework overhead on each step, and its batched decode scales poorly.

Batching is the clearest result. At batch 8 the same pass over 1 GB of weights produces 8 tokens:
throughput rises 6.7x while the median step slows by 19%.

The benchmarks ran on my laptop with a desktop session open, with 1.3-2.5% of the CPU busy before
most runs and 12.5% before one. BENCHMARKS.md says so, reports the spread of each cell, and treats
gaps under ~10% as ties. Numbers also move between sessions, so every comparison is within one run.

## Paged KV cache: twice the concurrent sequences

Batching needs memory for each sequence's KV cache, and the naive allocator wastes most of it. A
contiguous cache has to reserve the *maximum* length up front, because the output length is unknown
and the buffer can't grow in place.

The paged cache is the PagedAttention idea applied to a CPU: a fixed pool of 16-token blocks, a
block table per sequence, and blocks allocated as tokens arrive. A block holds K and V for *all*
layers (384 KiB for Qwen), so a sequence has one table and the scheduler one allocation decision per
16 tokens. Blocks are reference counted, and the partly filled tail is copied on write, so forked
sequences can share a prefix.

I measured with the real allocator driving 2,000 synthetic requests in a 512 MB budget. Contiguous
reservation averaged 30.0 concurrent sequences with 42.5% of reserved memory holding real tokens;
paging averaged 65.4 sequences at 97.5%. Block size is a trade-off between internal fragmentation and
churn: 8-token blocks fit slightly more but caused 36 preemptions to 16's 5.

On a GPU, paging needs a special attention kernel. On a CPU it costs almost nothing: attention walks
the cache as a list of contiguous runs, and one pointer per 16 tokens is invisible. The measured
difference was -0.3% per decode step, inside the run-to-run spread.

## Continuous batching: 1.5x, and a latency trade-off

Static batching admits a batch and waits for all of it to finish; slots free up early but stay idle.
kiln's scheduler re-plans before every forward pass:

1. Admit waiting requests in order (never skipping ahead, so large requests can't starve) while blocks
   remain, keeping one spare block per running sequence.
2. Guarantee room for each running sequence's next token. If blocks run out, preempt the newest
   sequence: free its cache and requeue it at the front with its tokens, to be recomputed later.
   Recomputing beats swapping on a CPU, because the cache would be swapped to the RAM it already
   lives in.
3. Build one pass of at most 128 tokens: every decoding sequence first, one token each, then chunks of
   pending prompts.

`submit` rejects any request that couldn't finish with the whole pool to itself, so the oldest
sequence can always make progress and preemption can't livelock.

On a replayed trace of 40 requests with Poisson arrivals, continuous batching delivered 1.5x the
throughput of static batching (112 vs 74 tok/s) and cut median time to first token from 8.9 s to
2.4 s. Static batching had the better time per output token (44 vs 53 ms): its batch drains, so its
steps get lighter, and no prompt chunks run between its decode steps. The server load test shows the
same tension, with an inter-token p99 of 286-344 ms at 8-16 clients when 128-token prompt chunks
share passes with streams. The chunk budget sets that balance, and I documented it rather than tuning the benchmark to
hide it.

## Quantization: int8 is free; int4 needed a recipe

Weight-only quantization in groups of 32 weights with an f32 scale costs 1.125 bytes per weight at
int8 and 0.625 at int4. Conversion runs once (`kiln quantize`) into a safetensors file with two
custom dtypes, so loading is still a zero-copy mmap.

To keep the bit-identical property, the kernel applies the scale to the *weights* before the FMA
instead of scaling per-group partial sums, so there is still one accumulator per output.

Perplexity over 16,352 tokens of WikiText-2, using paired per-window differences to separate signal
from noise:

- **int8**: 17.57 vs 17.60 for bf16, no measurable loss. Decode at batch 1 went from 29 to 45 tok/s,
  peak memory from 1,014 to 583 MB.
- **int4, naive**: +14.6% perplexity. Too much.

*The naive int4 figure and the variants in the next paragraph are a historical experiment: they ran
on temporary code that is no longer in the repo, so the current code can't reproduce them. The
results are kept in `bench/results/int4_variants.json`.*

Here my intuition was wrong, and the measurements showed it. I assumed the problem was the
quantizer: with 16 levels, one outlier sets the scale and coarsens the other 31 weights. So I
implemented a least-squares scale search, then an x²-weighted one. Neither helped beyond noise
(+0.140 and +0.135 nats against +0.147). What worked was protecting the right *matrix*: keeping
`down_proj`, whose inputs carry the model's largest activation outliers, at int8 removed a third of
the loss (+0.104) for 14% more bytes. The shipped int4 recipe costs +9.7% perplexity at 456 MB
of peak memory, 45% of bf16's 1,014 MB.

The speed results include a loss to llama.cpp, which I report: at batch 1 its q4_0 decodes at
79 tok/s against kiln int4's 55. kiln widens each weight to f32 and multiplies in f32, about five
instructions per eight weights, so at int4 it is limited by instruction throughput, not memory.
llama.cpp also quantizes the activations and uses integer dot products, 32 lanes at once. That is
the next kernel family to write. At batch 8 the gap narrows but remains: with 16 batch threads
llama.cpp's q4_0 is 12% faster (238 vs 212 tok/s), while kiln's int8 beats its q8_0 by 12% (216 vs
193).

Quantized prefill is still slower than bf16 in kiln: 350-361 tok/s against 462. One fix did land.
Each group of three tokens used to unpack the weights again; now four rows are unpacked once per
pass and reused for every token, with identical arithmetic. Before the fix, quantized prefill ran at
151 tok/s in an earlier run. That figure is historical, since the old code is gone. The remaining
gap is most likely the cost of unpacking in a compute-bound phase, but I have not profiled it.

## Fused attention: the second attempt was the right one

The baseline attention ran three passes per query head: compute every score, softmax, weighted sum of
values. The fused kernel does one pass with an online softmax, keeping a running max and sum and
rescaling the partial output when the max rises. It processes keys in chunks of 16 and handles the 7
query heads that share each KV head together, so each K and V row is read once instead of seven
times.

My first version gave only 1.3-1.8x (a historical figure; that version is no longer in the repo).
The cause was obvious in hindsight: each score was
a separate dot product ending in a horizontal sum, the most expensive part of a short dot product.
But scores for 16 keys × 7 heads are just a small matmul, and I already had a register-blocked
matmul kernel. Using it raised the speedup to **1.9-3.1x** from 128 to 32k context. End to end at a
2,048-token context, prefill time fell 19% and decode step time 13%.

One subtlety: online softmax sums in a different order, so fused and unfused attention agree only to
rounding. To keep the paged and contiguous caches bit-identical, the chunks are aligned to absolute
positions (multiples of 16), not to wherever a run happens to start.

## Speculative decoding: correct by construction, 1.3x by measurement

A small model drafts *k* tokens; the large one scores all *k* in one pass and keeps the prefix it
agrees with, plus one token of its own. The batching invariant makes this provably exact: the
verification pass gives each position the same bits a single step would, so a draft token is accepted
only when greedy decoding would have produced it. The test asserts identical output even with an
int4 self-draft that disagrees 40% of the time.

Qwen2.5-1.5B at int8 gains 1.28x with an int8 0.5B draft at *k* = 2, and 1.29x with a cheaper int4
draft at *k* = 4. Longer int8 drafts lose ground, and at *k* = 6 speculation is slower than none. On a
bandwidth-bound CPU a 0.5B draft step costs about a third of a 1.5B target step (0.35 at int8),
which caps the gain. My cost model, (1 + f·*k*) tokens per round for *k*·c + 1 target steps, gets
the direction right but overestimates every configuration, and more as *k* grows (1.33x predicted
against 1.15x measured at *k* = 4). Something that scales with *k*, such as the verification pass,
costs more than the model counts, and I haven't measured what. Speculation pays most when the draft
is far cheaper than the target, such as 0.5B drafting for 7B, which I haven't tried on this 16 GB
laptop.

## What each optimization bought

| Change | Metric | Before | After |
|---|---|--:|--:|
| KV cache | 128-token generation | 26.3 s | 4.6 s |
| Batch 8 instead of 1 | decode tok/s | 29 | 193 |
| Paged KV cache | concurrent sequences in 512 MB | 30 | 65 |
| Continuous batching | tok/s on a Poisson trace | 74 | 112 |
| int8 weights | decode tok/s, batch 1 | 29 | 45 |
| int4 weights | peak memory | 1,014 MB | 456 MB |
| Fused attention | decode step at 2k context | 47 ms | 41 ms |
| Speculative decoding (1.5B target) | decode tok/s | 15.9 | 20.5 |

## What I would do next

1. **Integer dot-product kernels** (int8 activations × int4 weights via `vpmaddubsw`): the measured
   1.4x gap to llama.cpp at 4 bits and batch 1, 1.1x at batch 8.
2. **Prefix caching**: the refcounted, copy-on-write blocks already support sharing; a hash from
   token prefixes to blocks would let repeated system prompts skip prefill.
3. **Rejection-sampling speculation** for temperature > 0.

The broader lesson: the techniques with famous names (paging, continuous batching, speculation) are
easy to describe and fiddly to get exactly right. The ability to test each one against a simpler
path with `==` is what made it possible to build them all and trust the result.
