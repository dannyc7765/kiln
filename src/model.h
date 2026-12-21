// Llama-family decoder (Llama, Qwen2): RMSNorm, RoPE, grouped-query attention, SwiGLU.
#pragma once
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "config.h"
#include "kernels.h"
#include "kv_cache.h"
#include "safetensors.h"
#include "threadpool.h"

namespace kiln {

// A run of new tokens for one sequence. They are placed after the kv->size() tokens
// the cache already holds, and are added to it.
struct Segment {
  const int* tokens;
  size_t n;
  KVCache* kv;
  bool want_logits = true;  // false for a prompt chunk that is not the last
};

class Model {
 public:
  // `weights` is a file name within dir, such as one written by quantize_model.
  Model(const std::string& dir, ThreadPool& pool, const std::string& weights = "model.safetensors");

  const ModelConfig& config() const { return cfg_; }
  void set_fused_attention(bool on) { fused_attention_ = on; }
  ThreadPool& pool() { return pool_; }

  // Runs every segment in one pass. Segments may differ in length and in cache size, and
  // are not padded: the matmuls see one flat list of tokens, and only attention knows
  // where each sequence starts. Returns logits, valid until the next call:
  // one row of [vocab] for the last token of each segment that wants logits, or [tokens, vocab] if all_logits.
  const float* forward(std::span<const Segment> segments, bool all_logits = false);

 private:
  struct Layer {
    const float *input_norm, *post_norm;
    Matrix q, k, v, o, gate, up, down;
    const float *qb, *kb, *vb;  // nullptr when absent
  };

  Matrix matrix(const std::string& name, size_t rows, size_t cols) const;
  const float* vector(const std::string& name, size_t n);  // widened to f32, owned
  void rope(float* x, size_t pos) const;
  void attention(const Layer& l, size_t layer, size_t n);  // h_ -> r_
  void mlp(const Layer& l, size_t n);                      // h_ -> r_

  ModelConfig cfg_;
  bool fused_attention_ = true;
  ThreadPool& pool_;
  SafeTensors st_;
  std::vector<std::unique_ptr<std::vector<float>>> owned_;
  std::vector<Layer> layers_;
  Matrix embed_, lm_head_;
  const float* final_norm_ = nullptr;
  std::vector<float> rope_cos_, rope_sin_;  // [position, head_dim / 2]

  // Scratch for the pass in progress. Kept between calls so decoding does not allocate.
  struct Slot { KVCache* kv; size_t pos; };
  std::vector<Slot> slots_;  // one per token
  std::vector<float> x_, h_, r_, q_, k_, v_, ctx_, gate_, up_, logits_;
};

// Writes dir/model.int8.safetensors or dir/model.int4.safetensors and returns its path. In
// int4 mode two kinds of matrix stay at int8: the embedding, which is also the output layer, so
// its errors land on the logits directly; and down_proj, whose inputs have the largest outliers.
// Keeping down_proj at int8 costs 14% more bytes and removes a third of the perplexity loss.
std::string quantize_model(const std::string& dir, int bits, ThreadPool& pool);

int argmax(const float* x, size_t n);

}  // namespace kiln
