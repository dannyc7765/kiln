// Llama-family decoder (Llama, Qwen2): RMSNorm, RoPE, grouped-query attention, SwiGLU.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "kernels.h"
#include "safetensors.h"
#include "threadpool.h"

namespace kiln {

struct ModelConfig {
  std::string model_type;
  size_t vocab_size, hidden, intermediate, layers, heads, kv_heads, head_dim, max_positions;
  float norm_eps;
  double rope_theta;
  bool tie_embeddings;
  bool qkv_bias;  // Qwen2 has biases on q, k and v only
  std::vector<int> eos;

  static ModelConfig load(const std::string& dir);
};

class Model {
 public:
  Model(const std::string& dir, ThreadPool& pool);

  const ModelConfig& config() const { return cfg_; }

  // Runs the whole sequence through the network and returns logits:
  // [tokens, vocab] if all_logits, otherwise [vocab] for the last position.
  std::vector<float> forward(const std::vector<int>& tokens, bool all_logits = false);

 private:
  struct Layer {
    const float *input_norm, *post_norm;
    Matrix q, k, v, o, gate, up, down;
    const float *qb, *kb, *vb;  // nullptr when absent
  };

  Matrix matrix(const std::string& name, size_t rows, size_t cols) const;
  const float* vector(const std::string& name, size_t n);  // widened to f32, owned
  void rope(float* x, size_t pos) const;
  void attention(const Layer& l, const float* x, size_t n, float* out);
  void mlp(const Layer& l, const float* x, size_t n, float* out);

  ModelConfig cfg_;
  ThreadPool& pool_;
  SafeTensors st_;
  std::vector<std::unique_ptr<std::vector<float>>> owned_;
  std::vector<Layer> layers_;
  Matrix embed_, lm_head_;
  const float* final_norm_ = nullptr;
  std::vector<float> rope_cos_, rope_sin_;  // [position, head_dim / 2]
};

int argmax(const float* x, size_t n);

}  // namespace kiln
