// Microbenchmark: fused against unfused attention for one decode step of Qwen2.5-0.5B's
// shape (7 query heads per KV head, head dim 64), as context grows. Single thread.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "kernels.h"

using namespace kiln;
using Clock = std::chrono::steady_clock;

int main() {
  const size_t heads = 7, dim = 64, block = 16;
  std::mt19937 rng(0);
  std::normal_distribution<float> nd;
  std::printf("{\"heads\":%zu,\"dim\":%zu,\"rows\":[\n", heads, dim);
  const size_t lens[] = {128, 512, 2048, 8192, 32768};
  for (size_t len : lens) {
    std::vector<float> q(heads * dim), k(len * dim), v(len * dim), out(heads * dim);
    for (auto* vec : {&q, &k, &v})
      for (float& x : *vec) x = nd(rng);
    std::vector<KVRun> runs;  // paged layout: one run per block
    for (size_t s = 0; s < len; s += block) runs.push_back({&k[s * dim], &v[s * dim], block});

    auto time = [&](auto fn) {
      // Enough repetitions for about 0.3 s, best of 5 rounds to shed interruptions.
      const size_t reps = std::max<size_t>(3, 2000000 / len);
      double best = 1e9;
      for (int round = 0; round < 5; ++round) {
        const auto t = Clock::now();
        for (size_t r = 0; r < reps; ++r) fn(q.data(), heads, dim, runs.data(), len, 0.125f, out.data());
        best = std::min(best, std::chrono::duration<double>(Clock::now() - t).count() / double(reps));
      }
      return best;
    };
    const double unfused = time(attend_unfused), fused = time(attend);
    const double bytes = 2.0 * double(len * dim) * sizeof(float);  // K and V, read once
    std::printf(" {\"context\":%zu,\"unfused_us\":%.2f,\"fused_us\":%.2f,\"speedup\":%.2f,"
                "\"fused_gb_s\":%.1f}%s\n", len, unfused * 1e6, fused * 1e6, unfused / fused,
                bytes / fused / 1e9, len == lens[4] ? "" : ",");
  }
  std::printf("]}\n");
}
