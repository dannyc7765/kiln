// How many sequences fit in a fixed KV budget: paged against contiguous reservation.
//
// Drives the real block allocator with a synthetic workload; no model runs. Each step adds
// one token to every live sequence, finished ones leave, and waiting ones are admitted in
// order. A contiguous cache must reserve a sequence's maximum length up front, because it
// cannot grow in place and the output length is not known in advance.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <deque>
#include <random>
#include <string>

#include "kv_cache.h"

using namespace kiln;

struct Request { size_t prompt, output; };

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "models/qwen2.5-0.5b";
  const ModelConfig cfg = ModelConfig::load(dir);
  const size_t budget = 512u << 20, max_output = 512, requests = 2000;
  const size_t per_token = BlockPool::bytes_per_token(cfg);

  std::mt19937 rng(0);
  auto lognormal = [&](double median, double sigma, size_t lo, size_t hi) {
    // Box-Muller on raw engine output: std:: distributions differ between libraries.
    double u = (rng() + 1.0) / 4294967297.0, v = rng() / 4294967296.0;
    double z = std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * v);
    return std::clamp(size_t(median * std::exp(sigma * z)), lo, hi);
  };
  std::deque<Request> work;
  for (size_t i = 0; i < requests; ++i)
    work.push_back({lognormal(128, 0.8, 8, 1024), lognormal(96, 0.8, 4, max_output)});

  std::printf("{\"budget_mb\":%zu,\"bytes_per_token\":%zu,\"requests\":%zu,\"rows\":[\n",
              budget >> 20, per_token, requests);
  auto report = [&](const char* name, size_t block, double seqs, double util, size_t steps,
                    size_t preempted, bool last) {
    std::printf(" {\"cache\":\"%s\",\"block_tokens\":%zu,\"mean_sequences\":%.1f,"
                "\"utilization\":%.4f,\"steps\":%zu,\"preempted\":%zu}%s\n",
                name, block, seqs, util, steps, preempted, last ? "" : ",");
  };

  {  // Contiguous: account for reservations of prompt + max_output tokens.
    struct Live { size_t len, end, reserved; };
    std::deque<Request> wait = work;
    std::vector<Live> live;
    size_t reserved = 0, steps = 0;
    double seqs = 0, util = 0;
    const size_t cap = budget / per_token;
    while (!wait.empty() || !live.empty()) {
      while (!wait.empty() && reserved + wait.front().prompt + max_output <= cap) {
        const Request r = wait.front();
        wait.pop_front();
        live.push_back({r.prompt, r.prompt + r.output, r.prompt + max_output});
        reserved += r.prompt + max_output;
      }
      size_t used = 0;
      for (Live& s : live) used += ++s.len;
      ++steps;
      seqs += double(live.size());
      util += double(used) / double(reserved);
      std::erase_if(live, [&](const Live& s) {
        if (s.len < s.end) return false;
        reserved -= s.reserved;
        return true;
      });
    }
    report("contiguous", 0, seqs / double(steps), util / double(steps), steps, 0, false);
  }

  const size_t sizes[] = {8, 16, 32, 64, 128};
  for (size_t bt : sizes) {
    struct Live { PagedCache kv; Request r; size_t end; };
    BlockPool pool(cfg, budget / (per_token * bt), bt);
    std::deque<Request> wait = work;
    std::vector<std::unique_ptr<Live>> live;  // oldest first
    size_t steps = 0, preempted = 0;
    double seqs = 0, util = 0;
    while (!wait.empty() || !live.empty()) {
      while (!wait.empty()) {
        // Keep one spare block per live sequence, so that admission rarely forces a preemption.
        const Request r = wait.front();
        if (pool.blocks_for(r.prompt + 1) + live.size() > pool.available()) break;
        live.push_back(std::make_unique<Live>(Live{PagedCache(pool), r, r.prompt + r.output}));
        live.back()->kv.reserve(r.prompt);
        live.back()->kv.advance(r.prompt);
        wait.pop_front();
      }
      for (size_t i = 0; i < live.size(); ++i) {
        while (i < live.size() && !live[i]->kv.reserve(1)) {  // out of blocks: evict the newest
          wait.push_front(live.back()->r);
          live.pop_back();
          ++preempted;
        }
        if (i < live.size()) live[i]->kv.advance(1);
      }
      size_t used = 0;
      for (auto& s : live) used += s->kv.size();
      ++steps;
      seqs += double(live.size());
      util += double(used) / double((pool.total() - pool.available()) * bt);
      std::erase_if(live, [](const auto& s) { return s->kv.size() >= s->end; });
    }
    report("paged", bt, seqs / double(steps), util / double(steps), steps, preempted,
           bt == sizes[4]);
  }
  std::printf("]}\n");
}
