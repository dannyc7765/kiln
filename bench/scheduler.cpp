// Serves a timed arrival trace through the engine and reports throughput and latency.
//   bench_scheduler <continuous|static> [model dir] [requests] [arrivals per second]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "engine.h"

using namespace kiln;
using Clock = std::chrono::steady_clock;

static double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[size_t(std::lround(p * double(v.size() - 1)))];
}

int main(int argc, char** argv) try {
  const std::string policy = argc > 1 ? argv[1] : "continuous";
  if (policy != "continuous" && policy != "static") throw std::runtime_error("bad policy");
  const std::string dir = argc > 2 ? argv[2] : "models/qwen2.5-0.5b";
  const size_t n = argc > 3 ? std::stoul(argv[3]) : 40;
  const double rate = argc > 4 ? std::stod(argv[4]) : 4.0;

  ThreadPool pool(ThreadPool::default_threads());
  Model model(dir, pool);
  EngineConfig cfg;
  cfg.max_batch = 8;
  cfg.static_batching = policy == "static";
  Engine engine(model, cfg);

  // The same trace for both policies: Poisson arrivals, lognormal lengths.
  std::mt19937 rng(0);
  auto uniform = [&] { return (rng() + 1.0) / 4294967297.0; };
  auto lognormal = [&](double median, double sigma, double lo, double hi) {
    const double z = std::sqrt(-2 * std::log(uniform())) * std::cos(6.283185307179586 * uniform());
    return size_t(std::clamp(median * std::exp(sigma * z), lo, hi));
  };
  struct Trace {
    double arrive, first = 0, last = 0;
    size_t prompt, output;
  };
  std::vector<Trace> trace(n);
  double at = 0;
  size_t output_tokens = 0;
  for (Trace& t : trace) {
    t.arrive = at;
    at += -std::log(uniform()) / rate;
    t.prompt = lognormal(48, 0.7, 8, 256);
    t.output = lognormal(48, 0.8, 4, 192);
    output_tokens += t.output;
  }

  {  // Fault the weights in before the clock starts.
    Request warm;
    warm.prompt.assign(16, 1000);
    warm.max_new = 4;
    engine.submit(std::move(warm));
    while (engine.step()) {}
  }
  const EngineStats before = engine.stats();
  const auto start = Clock::now();
  auto now = [&] { return std::chrono::duration<double>(Clock::now() - start).count(); };
  size_t next = 0;
  for (;;) {
    for (; next < n && trace[next].arrive <= now(); ++next) {
      Trace& t = trace[next];
      Request r;
      for (size_t i = 0; i < t.prompt; ++i) r.prompt.push_back(int(1000 + (next * 7919 + i * 31) % 10000));
      r.max_new = t.output;
      r.ignore_eos = true;
      r.on_token = [&t, &now](int, Finish) {
        t.last = now();
        if (t.first == 0) t.first = t.last;
      };
      engine.submit(std::move(r));
    }
    if (!engine.step()) {
      if (next == n) break;
      std::this_thread::sleep_for(std::chrono::duration<double>(trace[next].arrive - now()));
    }
  }

  const double wall = now();
  std::vector<double> ttft, tpot, e2e;
  for (const Trace& t : trace) {
    ttft.push_back(t.first - t.arrive);
    e2e.push_back(t.last - t.arrive);
    tpot.push_back((t.last - t.first) / double(t.output - 1));
  }
  const EngineStats& s = engine.stats();
  const double steps = double(s.steps - before.steps);
  std::printf("{\"policy\":\"%s\",\"requests\":%zu,\"arrivals_per_s\":%.2f,\"max_batch\":%zu,"
              "\"output_tokens\":%zu,\"wall_s\":%.2f,\"output_tok_s\":%.1f,"
              "\"mean_decode_batch\":%.2f,"
              "\"ttft_p50_s\":%.2f,\"ttft_p99_s\":%.2f,\"tpot_p50_ms\":%.1f,\"tpot_p99_ms\":%.1f,"
              "\"e2e_p50_s\":%.2f,\"e2e_p99_s\":%.2f}\n",
              policy.c_str(), n, rate, cfg.max_batch, output_tokens, wall,
              double(output_tokens) / wall, double(s.decode_tokens - before.decode_tokens) / steps,
              percentile(ttft, .5), percentile(ttft, .99), 1e3 * percentile(tpot, .5),
              1e3 * percentile(tpot, .99), percentile(e2e, .5), percentile(e2e, .99));
  return 0;
} catch (const std::exception& e) {
  std::fprintf(stderr, "error: %s\n", e.what());
  return 1;
}
