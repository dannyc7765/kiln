// Fork-join pool. Work is claimed in chunks from an atomic counter, so a core that
// the OS steals mid-region delays one chunk rather than a fixed 1/N of the work.
#pragma once
#include <atomic>
#include <cstddef>
#include <thread>
#include <type_traits>
#include <vector>

namespace kiln {

class ThreadPool {
 public:
  explicit ThreadPool(int n_threads);  // counts the calling thread
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int size() const { return int(workers_.size()) + 1; }

  // Calls f(begin, end) over disjoint ranges covering [0, n), each at most `grain`
  // long and starting at a multiple of it. f must not throw. One caller at a time.
  template <class F>
  void parallel_for(size_t n, size_t grain, F&& f) {
    if (n == 0) return;
    if (workers_.empty() || n <= grain) {
      for (size_t b = 0; b < n; b += grain) f(b, b + grain < n ? b + grain : n);
      return;
    }
    using Fn = std::remove_reference_t<F>;
    run(n, grain, [](void* ctx, size_t b, size_t e) { (*static_cast<Fn*>(ctx))(b, e); },
        const_cast<void*>(static_cast<const void*>(&f)));
  }

  static int default_threads();  // physical cores, assuming 2-way SMT

 private:
  using Thunk = void (*)(void*, size_t, size_t);
  void run(size_t n, size_t grain, Thunk fn, void* ctx);
  void drain();
  void worker();

  std::vector<std::thread> workers_;
  size_t n_ = 0, grain_ = 1;
  Thunk fn_ = nullptr;
  void* ctx_ = nullptr;
  bool stop_ = false;
  alignas(64) std::atomic<size_t> next_{0};
  alignas(64) std::atomic<unsigned> epoch_{0};
  alignas(64) std::atomic<int> active_{0};
};

}  // namespace kiln
