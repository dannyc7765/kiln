#include "model.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "json.h"

namespace kiln {

static std::vector<int> int_or_list(const Json& j) {
  if (!j.is_array()) return {int(j.integer())};
  std::vector<int> out;
  for (const Json& v : j.array()) out.push_back(int(v.integer()));
  return out;
}

// Anything this engine does not implement is rejected here, because running it anyway
// would produce plausible but wrong output.
ModelConfig ModelConfig::load(const std::string& dir) {
  const Json j = Json::parse(read_file(dir + "/config.json"));
  auto size = [&](const char* key) {
    int64_t v = j.at(key).integer();
    if (v <= 0) throw std::runtime_error(std::string("config: bad ") + key);
    return size_t(v);
  };
  auto flag = [&](const char* key) {
    const Json* v = j.get(key);
    return v && v->boolean();
  };
  ModelConfig c;
  c.model_type = j.at("model_type").str();
  if (c.model_type != "llama" && c.model_type != "qwen2")
    throw std::runtime_error("config: unsupported model_type " + c.model_type);
  if (j.at("hidden_act").str() != "silu") throw std::runtime_error("config: unsupported hidden_act");
  if (j.get("rope_scaling")) throw std::runtime_error("config: rope_scaling is not supported");
  if (flag("use_sliding_window")) throw std::runtime_error("config: sliding window is not supported");
  if (flag("attention_bias") || flag("mlp_bias"))
    throw std::runtime_error("config: attention_bias/mlp_bias are not supported");

  c.vocab_size = size("vocab_size");
  c.hidden = size("hidden_size");
  c.intermediate = size("intermediate_size");
  c.layers = size("num_hidden_layers");
  c.heads = size("num_attention_heads");
  c.kv_heads = j.get("num_key_value_heads") ? size("num_key_value_heads") : c.heads;
  c.head_dim = j.get("head_dim") ? size("head_dim") : c.hidden / c.heads;
  c.max_positions = size("max_position_embeddings");
  c.norm_eps = float(j.at("rms_norm_eps").number());
  c.rope_theta = j.at("rope_theta").number();
  c.tie_embeddings = flag("tie_word_embeddings");
  c.qkv_bias = c.model_type == "qwen2";
  if (c.heads % c.kv_heads != 0 || c.head_dim % 2 != 0)
    throw std::runtime_error("config: inconsistent attention shape");

  // Chat models stop on more ids than config.json lists.
  c.eos = int_or_list(j.at("eos_token_id"));
  try {
    const Json g = Json::parse(read_file(dir + "/generation_config.json"));
    if (const Json* e = g.get("eos_token_id")) c.eos = int_or_list(*e);
  } catch (const std::runtime_error&) {
    // The file is optional.
  }
  return c;
}

Matrix Model::matrix(const std::string& name, size_t rows, size_t cols) const {
  const TensorView& t = st_.get(name, {int64_t(rows), int64_t(cols)});
  return {t.dtype, rows, cols, t.data};
}

const float* Model::vector(const std::string& name, size_t n) {
  const TensorView& t = st_.get(name, {int64_t(n)});
  owned_.push_back(std::make_unique<std::vector<float>>(n));
  copy_row({t.dtype, 1, n, t.data}, 0, owned_.back()->data());
  return owned_.back()->data();
}

Model::Model(const std::string& dir, ThreadPool& pool)
    : cfg_(ModelConfig::load(dir)), pool_(pool), st_(dir + "/model.safetensors") {
  const size_t d = cfg_.hidden, qd = cfg_.heads * cfg_.head_dim, kd = cfg_.kv_heads * cfg_.head_dim;
  embed_ = matrix("model.embed_tokens.weight", cfg_.vocab_size, d);
  lm_head_ = cfg_.tie_embeddings ? embed_ : matrix("lm_head.weight", cfg_.vocab_size, d);
  final_norm_ = vector("model.norm.weight", d);
  for (size_t i = 0; i < cfg_.layers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    const std::string a = p + "self_attn.", m = p + "mlp.";
    Layer l{};
    l.input_norm = vector(p + "input_layernorm.weight", d);
    l.post_norm = vector(p + "post_attention_layernorm.weight", d);
    l.q = matrix(a + "q_proj.weight", qd, d);
    l.k = matrix(a + "k_proj.weight", kd, d);
    l.v = matrix(a + "v_proj.weight", kd, d);
    l.o = matrix(a + "o_proj.weight", d, qd);
    if (cfg_.qkv_bias) {
      l.qb = vector(a + "q_proj.bias", qd);
      l.kb = vector(a + "k_proj.bias", kd);
      l.vb = vector(a + "v_proj.bias", kd);
    }
    l.gate = matrix(m + "gate_proj.weight", cfg_.intermediate, d);
    l.up = matrix(m + "up_proj.weight", cfg_.intermediate, d);
    l.down = matrix(m + "down_proj.weight", d, cfg_.intermediate);
    layers_.push_back(l);
  }

  // Computed in f32, like the reference, so that large positions round the same way.
  const size_t half = cfg_.head_dim / 2;
  rope_cos_.resize(cfg_.max_positions * half);
  rope_sin_.resize(cfg_.max_positions * half);
  for (size_t k = 0; k < half; ++k) {
    const float inv = 1.0f / float(std::pow(cfg_.rope_theta, double(2 * k) / double(cfg_.head_dim)));
    for (size_t pos = 0; pos < cfg_.max_positions; ++pos) {
      rope_cos_[pos * half + k] = std::cos(float(pos) * inv);
      rope_sin_[pos * half + k] = std::sin(float(pos) * inv);
    }
  }
}

// Hugging Face pairs dimension k with k + head_dim/2, not with k + 1.
void Model::rope(float* x, size_t pos) const {
  const size_t half = cfg_.head_dim / 2;
  const float *c = &rope_cos_[pos * half], *s = &rope_sin_[pos * half];
  for (size_t k = 0; k < half; ++k) {
    const float a = x[k], b = x[k + half];
    x[k] = a * c[k] - b * s[k];
    x[k + half] = b * c[k] + a * s[k];
  }
}

void Model::attention(const Layer& l, const float* x, size_t n, float* out) {
  const size_t hd = cfg_.head_dim, H = cfg_.heads, KH = cfg_.kv_heads, group = H / KH;
  std::vector<float> q(n * H * hd), k(n * KH * hd), v(n * KH * hd), ctx(n * H * hd);
  linear(pool_, l.q, l.qb, x, n, q.data());
  linear(pool_, l.k, l.kb, x, n, k.data());
  linear(pool_, l.v, l.vb, x, n, v.data());
  pool_.parallel_for(n, 8, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) {
      for (size_t h = 0; h < H; ++h) rope(&q[(t * H + h) * hd], t);
      for (size_t h = 0; h < KH; ++h) rope(&k[(t * KH + h) * hd], t);
    }
  });

  const float scale = 1.0f / std::sqrt(float(hd));
  pool_.parallel_for(n * H, 4, [&](size_t b, size_t e) {
    std::vector<float> score(n);
    for (size_t i = b; i < e; ++i) {
      const size_t t = i / H, h = i % H, kh = h / group;
      const float* qv = &q[i * hd];
      float* c = &ctx[i * hd];
      for (size_t s = 0; s <= t; ++s) score[s] = dot(qv, &k[(s * KH + kh) * hd], hd) * scale;
      softmax(score.data(), t + 1);
      std::fill(c, c + hd, 0.0f);
      for (size_t s = 0; s <= t; ++s) axpy(score[s], &v[(s * KH + kh) * hd], c, hd);
    }
  });
  linear(pool_, l.o, nullptr, ctx.data(), n, out);
}

void Model::mlp(const Layer& l, const float* x, size_t n, float* out) {
  const size_t m = cfg_.intermediate;
  std::vector<float> gate(n * m), up(n * m);
  linear(pool_, l.gate, nullptr, x, n, gate.data());
  linear(pool_, l.up, nullptr, x, n, up.data());
  pool_.parallel_for(n, 1, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) silu_mul(&gate[t * m], &up[t * m], m, &gate[t * m]);
  });
  linear(pool_, l.down, nullptr, gate.data(), n, out);
}

std::vector<float> Model::forward(const std::vector<int>& tokens, bool all_logits) {
  const size_t n = tokens.size(), d = cfg_.hidden;
  if (n == 0) throw std::runtime_error("forward: empty input");
  if (n > cfg_.max_positions) throw std::runtime_error("forward: sequence too long");
  std::vector<float> x(n * d), h(n * d), r(n * d);
  for (size_t t = 0; t < n; ++t) {
    if (tokens[t] < 0 || size_t(tokens[t]) >= cfg_.vocab_size)
      throw std::runtime_error("forward: token id out of range");
    copy_row(embed_, size_t(tokens[t]), &x[t * d]);
  }

  auto norm = [&](const float* w) {
    pool_.parallel_for(n, 8, [&](size_t b, size_t e) {
      for (size_t t = b; t < e; ++t) rms_norm(&x[t * d], w, cfg_.norm_eps, d, &h[t * d]);
    });
  };
  auto residual = [&] { for (size_t i = 0; i < n * d; ++i) x[i] += r[i]; };
  for (const Layer& l : layers_) {
    norm(l.input_norm);
    attention(l, h.data(), n, r.data());
    residual();
    norm(l.post_norm);
    mlp(l, h.data(), n, r.data());
    residual();
  }
  norm(final_norm_);

  const size_t first = all_logits ? 0 : n - 1;
  std::vector<float> logits((n - first) * cfg_.vocab_size);
  linear(pool_, lm_head_, nullptr, &h[first * d], n - first, logits.data());
  return logits;
}

int argmax(const float* x, size_t n) { return int(std::max_element(x, x + n) - x); }

}  // namespace kiln
