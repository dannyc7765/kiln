#pragma once
#include <cstddef>
#include <string>
#include <vector>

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

}  // namespace kiln
