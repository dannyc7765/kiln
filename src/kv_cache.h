// Per-sequence key/value storage, contiguous or paged.
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

#include "config.h"

namespace kiln {

// What the forward pass needs from a cache. Tokens of one head are contiguous within a
// run; attention walks the runs, so it never needs to know which layout it is reading.
class KVCache {
 public:
  virtual ~KVCache() = default;
  virtual float* key(size_t layer, size_t head, size_t pos) = 0;
  virtual float* value(size_t layer, size_t head, size_t pos) = 0;
  virtual size_t run(size_t pos) const = 0;  // contiguous tokens starting at pos
  virtual size_t capacity() const = 0;       // tokens that fit without reserving more

  size_t size() const { return size_; }
  void advance(size_t n) { size_ += n; }
  // Forgets tokens from position n on; their slots are overwritten by later tokens.
  virtual void truncate(size_t n) {
    if (n > size_) throw std::runtime_error("kv cache: truncate past end");
    size_ = n;
  }

 protected:
  size_t size_ = 0;
};

// One allocation of fixed capacity: [layer][kv_head][token][head_dim].
class ContiguousCache final : public KVCache {
 public:
  ContiguousCache(const ModelConfig& c, size_t capacity);
  float* key(size_t l, size_t h, size_t pos) override { return &k_[offset(l, h, pos)]; }
  float* value(size_t l, size_t h, size_t pos) override { return &v_[offset(l, h, pos)]; }
  size_t run(size_t pos) const override { return capacity_ - pos; }
  size_t capacity() const override { return capacity_; }
  void clear() { truncate(0); }

 private:
  size_t offset(size_t l, size_t h, size_t pos) const {
    return ((l * heads_ + h) * capacity_ + pos) * dim_;
  }
  size_t heads_, dim_, capacity_;
  std::unique_ptr<float[]> k_, v_;
};

// Fixed set of equal blocks. A block holds K and V of `block_tokens` consecutive tokens for
// every layer, so a sequence needs one table and one allocation per block_tokens tokens.
// Blocks are reference counted, which lets sequences share a common prefix.
// Not thread safe: allocation happens between forward passes, on the scheduler's thread.
class BlockPool {
 public:
  BlockPool(const ModelConfig& c, size_t blocks, size_t block_tokens = 16);
  BlockPool(const BlockPool&) = delete;
  BlockPool& operator=(const BlockPool&) = delete;

  size_t block_tokens() const { return block_tokens_; }
  size_t total() const { return refs_.size(); }
  size_t available() const { return free_.size(); }
  size_t block_bytes() const { return block_floats_ * sizeof(float); }
  size_t blocks_for(size_t tokens) const { return (tokens + block_tokens_ - 1) / block_tokens_; }
  static size_t bytes_per_token(const ModelConfig& c) {
    return 2 * c.layers * c.kv_heads * c.head_dim * sizeof(float);
  }

 private:
  friend class PagedCache;
  int allocate();  // free() must be non-empty
  void retain(int b) { ++refs_[b]; }
  void release(int b);
  float* data(int b) { return &data_[size_t(b) * block_floats_]; }

  size_t heads_, dim_, block_tokens_, block_floats_;
  std::unique_ptr<float[]> data_;
  std::vector<uint32_t> refs_;
  std::vector<int> free_;  // a stack, so recently used (cache-warm) blocks go out first
};

class PagedCache final : public KVCache {
 public:
  explicit PagedCache(BlockPool& pool) : pool_(&pool) {}
  ~PagedCache() override { clear(); }
  PagedCache(PagedCache&& o) noexcept;
  PagedCache& operator=(PagedCache&&) = delete;

  // Makes room for n more tokens, or returns false and changes nothing. If the block about
  // to be written is shared, it is copied first.
  bool reserve(size_t n);
  // A second sequence with the same tokens so far, sharing every block.
  PagedCache fork() const;
  void truncate(size_t n) override;  // also frees blocks no longer needed
  void clear() { truncate(0); }

  float* key(size_t l, size_t h, size_t pos) override { return at(l * 2, h, pos); }
  float* value(size_t l, size_t h, size_t pos) override { return at(l * 2 + 1, h, pos); }
  size_t run(size_t pos) const override {
    return pool_->block_tokens_ - pos % pool_->block_tokens_;
  }
  size_t capacity() const override { return table_.size() * pool_->block_tokens_; }
  size_t blocks() const { return table_.size(); }

 private:
  float* at(size_t plane, size_t h, size_t pos) {
    const size_t bt = pool_->block_tokens_;
    return pool_->data(table_[pos / bt]) +
           ((plane * pool_->heads_ + h) * bt + pos % bt) * pool_->dim_;
  }
  BlockPool* pool_;
  std::vector<int> table_;
};

}  // namespace kiln
