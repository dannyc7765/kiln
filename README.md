# kiln

A from-scratch LLM inference engine in C++20: no ML framework, no BLAS, no tokenizer library.

**Status: milestone 1 of 9.** Weight loading and naive (cacheless) greedy generation, checked token
for token against Hugging Face transformers. See
[DECISIONS.md](DECISIONS.md) for the reasoning behind the design.

```sh
python scripts/fetch_model.py
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=clang++ && cmake --build build
./build/kiln generate --chat --prompt "Why is the sky blue?"
```
