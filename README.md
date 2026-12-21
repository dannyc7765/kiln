# kiln

A from-scratch LLM inference engine in C++20: no ML framework, no BLAS, no tokenizer library.

**Status: milestone 4 of 9.** Weight loading and greedy generation with a KV cache, checked token for
token against Hugging Face transformers. The cache makes a 128-token completion 8.0x faster
(`python bench/kv_cache.py`) without changing a bit of the logits. 

![Decode throughput](docs/img/decode_throughput.png)

Level with llama.cpp at 16-bit precision, and ahead of transformers; [BENCHMARKS.md](BENCHMARKS.md) has
the method and the caveats.

See
[DECISIONS.md](DECISIONS.md) for the reasoning behind the design.

```sh
python scripts/fetch_model.py
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=clang++ && cmake --build build
./build/kiln generate --chat --prompt "Why is the sky blue?"
```
