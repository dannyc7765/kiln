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

Model::Model(const std::string& dir, ThreadPool& pool, const std::string& weights)
    : cfg_(ModelConfig::load(dir)), pool_(pool), st_(dir + "/" + weights) {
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

void Model::attention(const Layer& l, size_t layer, size_t n) {
  const size_t hd = cfg_.head_dim, H = cfg_.heads, KH = cfg_.kv_heads, group = H / KH;
  linear(pool_, l.q, l.qb, h_.data(), n, q_.data());
  linear(pool_, l.k, l.kb, h_.data(), n, k_.data());
  linear(pool_, l.v, l.vb, h_.data(), n, v_.data());
  pool_.parallel_for(n, 8, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) {
      auto [kv, pos] = slots_[t];
      for (size_t h = 0; h < H; ++h) rope(&q_[(t * H + h) * hd], pos);
      for (size_t h = 0; h < KH; ++h) {
        const size_t src = (t * KH + h) * hd;
        rope(&k_[src], pos);
        std::copy_n(&k_[src], hd, kv->key(layer, h, pos));
        std::copy_n(&v_[src], hd, kv->value(layer, h, pos));
      }
    }
  });

  // Every key this pass needs is now cached, including those of its own earlier tokens.
  const float scale = 1.0f / std::sqrt(float(hd));
  pool_.parallel_for(n * H, 4, [&](size_t b, size_t e) {
    thread_local std::vector<float> score;
    for (size_t i = b; i < e; ++i) {
      const auto [kv, pos] = slots_[i / H];
      const size_t kh = i % H / group, len = pos + 1;
      const float* q = &q_[i * hd];
      if (score.size() < len) score.resize(len * 2);
      for (size_t s = 0; s < len;) {
        const float* keys = kv->key(layer, kh, s);
        for (const size_t end = std::min(len, s + kv->run(s)); s < end; ++s, keys += hd)
          score[s] = dot(q, keys, hd) * scale;
      }
      softmax(score.data(), len);
      float* c = &ctx_[i * hd];
      std::fill_n(c, hd, 0.0f);
      for (size_t s = 0; s < len;) {
        const float* vals = kv->value(layer, kh, s);
        for (const size_t end = std::min(len, s + kv->run(s)); s < end; ++s, vals += hd)
          axpy(score[s], vals, c, hd);
      }
    }
  });
  linear(pool_, l.o, nullptr, ctx_.data(), n, r_.data());
}

void Model::mlp(const Layer& l, size_t n) {
  const size_t m = cfg_.intermediate;
  linear(pool_, l.gate, nullptr, h_.data(), n, gate_.data());
  linear(pool_, l.up, nullptr, h_.data(), n, up_.data());
  pool_.parallel_for(n, 1, [&](size_t b, size_t e) {
    for (size_t t = b; t < e; ++t) silu_mul(&gate_[t * m], &up_[t * m], m, &gate_[t * m]);
  });
  linear(pool_, l.down, nullptr, gate_.data(), n, r_.data());
}

const float* Model::forward(std::span<const Segment> segments, bool all_logits) {
  const size_t d = cfg_.hidden;
  // Validate everything first, so that a bad request leaves no cache half-updated.
  slots_.clear();
  for (const Segment& s : segments) {
    if (s.n == 0) throw std::runtime_error("forward: empty segment");
    if (s.kv->size() + s.n > std::min(s.kv->capacity(), cfg_.max_positions))
      throw std::runtime_error("forward: sequence too long");
    for (size_t i = 0; i < s.n; ++i) {
      if (s.tokens[i] < 0 || size_t(s.tokens[i]) >= cfg_.vocab_size)
        throw std::runtime_error("forward: token id out of range");
      slots_.push_back({s.kv, s.kv->size() + i});
    }
  }
  const size_t n = slots_.size();
  if (n == 0) throw std::runtime_error("forward: empty batch");

  auto reserve = [](std::vector<float>& v, size_t size) { if (v.size() < size) v.resize(size); };
  for (auto* v : {&x_, &h_, &r_}) reserve(*v, n * d);
  for (auto* v : {&q_, &ctx_}) reserve(*v, n * cfg_.heads * cfg_.head_dim);
  for (auto* v : {&k_, &v_}) reserve(*v, n * cfg_.kv_heads * cfg_.head_dim);
  for (auto* v : {&gate_, &up_}) reserve(*v, n * cfg_.intermediate);

  size_t t = 0;
  for (const Segment& s : segments)
    for (size_t i = 0; i < s.n; ++i) copy_row(embed_, size_t(s.tokens[i]), &x_[t++ * d]);

  auto norm = [&](const float* w) {
    pool_.parallel_for(n, 8, [&](size_t b, size_t e) {
      for (size_t i = b; i < e; ++i) rms_norm(&x_[i * d], w, cfg_.norm_eps, d, &h_[i * d]);
    });
  };
  auto residual = [&] { for (size_t i = 0; i < n * d; ++i) x_[i] += r_[i]; };
  for (size_t i = 0; i < layers_.size(); ++i) {
    norm(layers_[i].input_norm);
    attention(layers_[i], i, n);
    residual();
    norm(layers_[i].post_norm);
    mlp(layers_[i], n);
    residual();
  }
  norm(final_norm_);

  // The output layer is over a quarter of Qwen's weights, so skip rows nobody reads.
  size_t rows = n;
  if (!all_logits) {
    rows = 0;
    t = 0;
    for (const Segment& s : segments) {
      t += s.n;
      if (s.want_logits) std::copy_n(&h_[(t - 1) * d], d, &h_[rows++ * d]);
    }
  }
  reserve(logits_, rows * cfg_.vocab_size);
  linear(pool_, lm_head_, nullptr, h_.data(), rows, logits_.data());
  for (const Segment& s : segments) s.kv->advance(s.n);
  return logits_.data();
}

std::string quantize_model(const std::string& dir, int bits, ThreadPool& pool) {
  if (bits != 4 && bits != 8) throw std::runtime_error("quantize: bits must be 4 or 8");
  const SafeTensors in(dir + "/model.safetensors");
  std::vector<uint8_t> buf;
  std::vector<TensorOut> out;
  for (const auto& [name, t] : in.all()) {
    if (t.shape.size() != 2 || t.shape[1] % int64_t(kGroup) != 0) {
      out.push_back({name, t.dtype, t.shape, [data = t.data] { return data; }});
      continue;
    }
    const bool keep8 = name == "model.embed_tokens.weight" || name == "lm_head.weight" ||
                       name.find("down_proj") != std::string::npos;
    const DType to = bits == 8 || keep8 ? DType::Q8 : DType::Q4;
    const Matrix m{t.dtype, size_t(t.shape[0]), size_t(t.shape[1]), t.data};
    out.push_back({name, to, t.shape, [m, to, &buf, &pool]() -> const void* {
      const size_t stride = row_bytes(to, m.cols);
      buf.resize(m.rows * stride);
      pool.parallel_for(m.rows, 64, [&](size_t b, size_t e) {
        std::vector<float> row(m.cols);
        for (size_t r = b; r < e; ++r) {
          copy_row(m, r, row.data());
          quantize_row(row.data(), m.cols, to, &buf[r * stride]);
        }
      });
      return buf.data();
    }});
  }
  std::sort(out.begin(), out.end(), [](auto& a, auto& b) { return a.name < b.name; });
  const std::string path = dir + "/model.int" + std::to_string(bits) + ".safetensors";
  write_safetensors(path, out);
  return path;
}

int argmax(const float* x, size_t n) { return int(std::max_element(x, x + n) - x); }

}  // namespace kiln
