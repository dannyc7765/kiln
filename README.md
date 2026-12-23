# kiln

**An LLM inference engine written from scratch in C++20 (no ML framework, BLAS or tokenizer library)
that matches Hugging Face transformers token for token and keeps pace with llama.cpp on a laptop CPU.**

![Decode throughput by batch size: kiln 193 tok/s, llama.cpp 174, transformers 31 at batch 8](docs/img/decode_throughput.png)

Qwen2.5-0.5B on a Ryzen 7 5825U laptop, every engine in its fastest configuration. At equal 16-bit
precision kiln decodes level with llama.cpp up to batch 4 and 11% faster at batch 8, prefills 14-18%
faster up to batch 4, and decodes 6.2x faster than transformers at batch 8. At 4 bits llama.cpp is
faster: 1.4x at batch 1 and 1.1x at batch 8. [BENCHMARKS.md](BENCHMARKS.md) has every number,
including those.

## What's inside

| | What | Measured |
|---|---|---|
| **Correctness** | Greedy output identical to transformers; kernels bit-identical across batch shapes | max logit error 2e-4; 0 differences in 5,000 fuzzed tokenizations |
| **KV cache** | Contiguous and paged caches behind one interface | 5.7x faster at 128 tokens |
| **Paged KV cache** | PagedAttention-style 16-token blocks, refcounted, copy-on-write | 2.2x more concurrent sequences in the same memory |
| **Continuous batching** | Chunked prefill, decode priority, preemption by recompute | 1.5x throughput, 3.7x lower median TTFT than static batching |
| **Quantization** | Weight-only int8/int4 in groups of 32, offline conversion | int8 lossless; int4 +9.7% perplexity at 45% of the memory |
| **Fused attention** | Single pass, online softmax, grouped-query heads share K/V reads | 1.9-3.1x faster kernel; at 2k context, prefill time -19% and decode step -13% |
| **Server** | OpenAI-compatible, SSE streaming, cancel on disconnect, metrics | 148 tok/s across 16 concurrent streams, 0 errors |
| **Speculative decoding** | 0.5B draft for 1.5B target; exactly the target's greedy output | 1.29x, with a cost model of why not more |
| **Tokenizer, JSON, safetensors, HTTP** | All written here | |

About 3,500 lines of C++ in [src/](src/), checked by C++ unit tests and Python tests that compare
against the reference implementation.

## Quickstart

Needs Python 3, CMake 3.20+ and Clang with C++20 support (the compiler CI and development use). The default
build targets x86-64 CPUs with AVX2 and FMA; add `-DKILN_SCALAR=ON` to build the portable scalar kernels instead.

```sh
python scripts/fetch_model.py                     # Qwen2.5-0.5B-Instruct, 1 GB
cmake -S . -B build -DCMAKE_CXX_COMPILER=clang++ && cmake --build build -j  # Release by default
./build/kiln serve                                # OpenAI API on http://127.0.0.1:8000
```

```sh
curl -N http://127.0.0.1:8000/v1/chat/completions -d '{"messages":[{"role":"user","content":"Why is the sky blue?"}],"stream":true}'
./build/kiln generate --chat --prompt "Why is the sky blue?"       # or straight from the CLI
```

Any OpenAI client works by pointing `base_url` at `http://127.0.0.1:8000/v1`. On Windows, CMake's
default generator needs MSVC, so add Ninja (`pip install cmake ninja` provides
both build tools; [scripts/env.sh](scripts/env.sh) puts the winget LLVM-MinGW toolchain on PATH in Git Bash):

```sh
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=clang++ && cmake --build build
```

## Demo

![Demo: the server streaming a chat completion, a load test with 8 concurrent clients, and int4 generation](docs/demo.gif)

Recorded from real runs by [scripts/demo.py](scripts/demo.py) (idle time compressed); the raw
recording is [docs/demo.cast](docs/demo.cast).

## Architecture

```mermaid
flowchart LR
  C[HTTP clients] -->|"POST /v1/chat/completions"| S["server.cpp<br/>thread per connection<br/>tokenize, stop strings, SSE"]
  S -->|command queue| E["engine.cpp<br/>continuous batching scheduler"]
  E -->|token channel| S
  E -->|"segments: (tokens, cache)"| M["model.cpp<br/>Llama / Qwen2 forward pass"]
  E <-->|"reserve, preempt"| P["kv_cache.cpp<br/>block pool, paged caches"]
  M --> K["kernels.cpp<br/>AVX2 matmul tiles, bf16/int8/int4<br/>fused attention"]
  M -->|reads K/V by runs| P
  K --> W[("mmapped weights<br/>safetensors")]
  M --> T["threadpool.cpp"]
```

One engine thread owns the scheduler. Each step it admits waiting requests if KV blocks allow,
guarantees room for every running sequence (preempting the newest if not), and runs **one forward
pass** over a flat list of tokens: one per decoding sequence plus chunks of new prompts. There is no
padding, because only attention needs to know which sequence a token belongs to.

The key design choice: every matmul output is computed by the same sequence of floating-point
operations regardless of batch size, tiling or thread count. A token's logits are therefore the same
bits alone, in a prompt or in a batch of 16. The tests use that to compare cached with uncached,
paged with contiguous, batched with sequential, preempted with uninterrupted and speculative with
greedy, all with `==`. [WRITEUP.md](WRITEUP.md) explains why this matters, and the design decisions
are in [DECISIONS.md](DECISIONS.md).

## Testing

```sh
./build/unit_tests                  # kernels, allocator, parser, thread pool: no model needed
python -m pytest -k smollm2         # vs transformers, tokenizer fuzzing, server over real sockets
python -m pytest -k qwen            # the same for Qwen2.5-0.5B
```

[CI](.github/workflows/ci.yml) builds AVX2, scalar and sanitizer configurations and runs the
transformers comparison with SmolLM2-135M on every push.

## Docs

- [BENCHMARKS.md](BENCHMARKS.md): methodology, all charts, and where the baselines win
- [WRITEUP.md](WRITEUP.md): how it was built and what each optimization bought
- [DECISIONS.md](DECISIONS.md): the reasoning behind the design

Models: Qwen2.5 and SmolLM2 (Apache 2.0). The engine is MIT licensed ([LICENSE](LICENSE)).

Built with Claude Code.
