#include "threadpool.h"

#include <algorithm>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define KILN_PAUSE() _mm_pause()
#else
#define KILN_PAUSE() std::this_thread::yield()
#endif

namespace kiln {

// Regions inside a forward pass arrive microseconds apart, far less than an OS wake-up,
// so workers spin briefly before sleeping.
static constexpr int kSpins = 4000;

template <class T>
static void wait_while_equal(std::atomic<T>& a, T old) {
  for (int i = 0; i < kSpins; ++i) {
    if (a.load(std::memory_order_acquire) != old) return;
    KILN_PAUSE();
  }
  a.wait(old, std::memory_order_acquire);
}

int ThreadPool::default_threads() {
  return std::max(1, int(std::thread::hardware_concurrency()) / 2);
}

ThreadPool::ThreadPool(int n_threads) {
  for (int i = 1; i < n_threads; ++i) workers_.emplace_back([this] { worker(); });
}

ThreadPool::~ThreadPool() {
  stop_ = true;
  epoch_.fetch_add(1, std::memory_order_release);
  epoch_.notify_all();
  for (auto& t : workers_) t.join();
}

void ThreadPool::drain() {
  for (;;) {
    size_t b = next_.fetch_add(grain_, std::memory_order_relaxed);
    if (b >= n_) return;
    fn_(ctx_, b, std::min(b + grain_, n_));
  }
}

void ThreadPool::run(size_t n, size_t grain, Thunk fn, void* ctx) {
  n_ = n;
  grain_ = grain;
  fn_ = fn;
  ctx_ = ctx;
  next_.store(0, std::memory_order_relaxed);
  active_.store(int(workers_.size()), std::memory_order_relaxed);
  epoch_.fetch_add(1, std::memory_order_release);  // publishes the job
  epoch_.notify_all();
  drain();
  // Every worker must check out, even one that found no work: the job fields are
  // about to be reused.
  for (int left; (left = active_.load(std::memory_order_acquire)) != 0;)
    wait_while_equal(active_, left);
}

void ThreadPool::worker() {
  unsigned seen = 0;
  for (;;) {
    wait_while_equal(epoch_, seen);
    unsigned now = epoch_.load(std::memory_order_acquire);
    if (now == seen) continue;  // spurious wake
    seen = now;
    if (stop_) return;
    drain();
    if (active_.fetch_sub(1, std::memory_order_acq_rel) == 1) active_.notify_one();
  }
}

}  // namespace kiln
