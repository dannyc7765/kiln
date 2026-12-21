// Per-sequence key/value storage.
#pragma once
#include <cstddef>
#include <memory>
#include <stdexcept>

#include "config.h"

namespace kiln {

// One allocation of fixed capacity, laid out [layer][kv_head][token][head_dim] so that a
// head's keys are contiguous when attention scans them.
class KVCache {
 public:
  KVCache(const ModelConfig& c, size_t capacity)
      : heads_(c.kv_heads), dim_(c.head_dim), capacity_(capacity),
        // Left uninitialized: the OS commits pages only as tokens are written.
        k_(new float[floats(c, capacity)]), v_(new float[floats(c, capacity)]),
        bytes_(2 * floats(c, capacity) * sizeof(float)) {}

  float* key(size_t layer, size_t head, size_t pos) { return &k_[offset(layer, head, pos)]; }
  float* value(size_t layer, size_t head, size_t pos) { return &v_[offset(layer, head, pos)]; }

  size_t size() const { return size_; }
  size_t capacity() const { return capacity_; }
  size_t bytes() const { return bytes_; }
  void advance(size_t n) { size_ += n; }
  void truncate(size_t n) {
    if (n > size_) throw std::runtime_error("kv cache: truncate past end");
    size_ = n;
  }

 private:
  static size_t floats(const ModelConfig& c, size_t capacity) {
    return c.layers * c.kv_heads * capacity * c.head_dim;
  }
  size_t offset(size_t layer, size_t head, size_t pos) const {
    return ((layer * heads_ + head) * capacity_ + pos) * dim_;
  }
  size_t heads_, dim_, capacity_, size_ = 0;
  std::unique_ptr<float[]> k_, v_;
  size_t bytes_;
};

}  // namespace kiln
