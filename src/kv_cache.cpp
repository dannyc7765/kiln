#include "kv_cache.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace kiln {

// Both layouts leave their memory uninitialized: the OS backs pages as tokens are written.
ContiguousCache::ContiguousCache(const ModelConfig& c, size_t capacity)
    : heads_(c.kv_heads), dim_(c.head_dim), capacity_(capacity),
      k_(new float[c.layers * c.kv_heads * capacity * c.head_dim]),
      v_(new float[c.layers * c.kv_heads * capacity * c.head_dim]) {}

BlockPool::BlockPool(const ModelConfig& c, size_t blocks, size_t block_tokens)
    : heads_(c.kv_heads), dim_(c.head_dim), block_tokens_(block_tokens),
      block_floats_(2 * c.layers * c.kv_heads * block_tokens * c.head_dim),
      data_(new float[blocks * block_floats_]), refs_(blocks) {
  for (size_t b = blocks; b-- > 0;) free_.push_back(int(b));
}

int BlockPool::allocate() {
  int b = free_.back();
  free_.pop_back();
  refs_[b] = 1;
  return b;
}

void BlockPool::release(int b) {
  if (--refs_[b] == 0) free_.push_back(b);
}

PagedCache::PagedCache(PagedCache&& o) noexcept
    : pool_(o.pool_), table_(std::exchange(o.table_, {})) {
  size_ = std::exchange(o.size_, 0);
}

bool PagedCache::reserve(size_t n) {
  const size_t bt = pool_->block_tokens_;
  const size_t want = pool_->blocks_for(size_ + n);
  const size_t fresh = want > table_.size() ? want - table_.size() : 0;
  // Only the partly filled tail can be both shared and written to: full blocks are never
  // written again, and reserved-but-empty blocks are private.
  const size_t tail = size_ / bt;
  const bool copy = n > 0 && size_ % bt != 0 && pool_->refs_[table_[tail]] > 1;
  if (fresh + copy > pool_->available()) return false;
  if (copy) {
    int b = pool_->allocate();
    std::copy_n(pool_->data(table_[tail]), pool_->block_floats_, pool_->data(b));
    pool_->release(table_[tail]);
    table_[tail] = b;
  }
  for (size_t i = 0; i < fresh; ++i) table_.push_back(pool_->allocate());
  return true;
}

PagedCache PagedCache::fork() const {
  PagedCache f(*pool_);
  f.size_ = size_;
  f.table_.assign(table_.begin(), table_.begin() + std::ptrdiff_t(pool_->blocks_for(size_)));
  for (int b : f.table_) pool_->retain(b);
  return f;
}

void PagedCache::truncate(size_t n) {
  if (n > size_) throw std::runtime_error("kv cache: truncate past end");
  size_ = n;
  for (const size_t keep = pool_->blocks_for(n); table_.size() > keep; table_.pop_back())
    pool_->release(table_.back());
}

}  // namespace kiln
