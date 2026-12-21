// Continuous batching: requests join and leave the running batch between forward passes.
#pragma once
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <random>
#include <vector>

#include "kv_cache.h"
#include "model.h"

namespace kiln {

enum class Finish { None, Stop, Length };

// temperature 0 means greedy. Otherwise sampling keeps the top_k most likely tokens (all if
// 0), then the smallest set whose probability reaches top_p. For speed, top_p looks at no more
// than the 1,024 most likely tokens.
struct Sampling {
  float temperature = 0, top_p = 1;
  size_t top_k = 0;
  uint64_t seed = 0;
};

struct Request {
  std::vector<int> prompt;
  size_t max_new = 64;
  bool ignore_eos = false;
  Sampling sampling;
  // Called for each new token, on the thread that runs step(). An end-of-sequence token is
  // reported with Finish::Stop and is not part of the output.
  std::function<void(int token, Finish)> on_token;
};

struct EngineConfig {
  size_t max_batch = 16;
  size_t step_tokens = 128;   // most tokens in one pass; long prompts are split to fit
  size_t kv_blocks = 1024;
  size_t block_tokens = 16;
  bool static_batching = false;  // baseline: admit only when the previous batch has drained
};

struct EngineStats {
  uint64_t steps = 0, prefill_tokens = 0, decode_tokens = 0, preemptions = 0;
};

// Not thread safe: one thread owns the engine and calls everything on it.
int sample(const float* logits, size_t vocab, const Sampling& p, std::mt19937_64& rng);

class Engine {
 public:
  Engine(Model& model, const EngineConfig& cfg);

  uint64_t submit(Request r);  // throws if the request could never fit
  // The checks submit makes, without touching the engine's state: safe from any thread.
  void validate(const Request& r) const;
  bool cancel(uint64_t id);    // false if it already finished; must not be called from on_token
  bool contains(uint64_t id) const;  // waiting or running
  bool step();                 // one forward pass; false when there is nothing to do

  size_t running() const { return running_.size(); }
  size_t waiting() const { return waiting_.size(); }
  const EngineStats& stats() const { return stats_; }

 private:
  struct Sequence {
    uint64_t id;
    Request req;
    std::vector<int> tokens;  // prompt and output
    PagedCache kv;
    std::mt19937_64 rng;
    size_t pending() const { return tokens.size() - kv.size(); }
  };

  void admit();
  void reserve_or_preempt();

  Model& model_;
  EngineConfig cfg_;
  BlockPool pool_;  // outlives the sequences below
  std::deque<std::unique_ptr<Sequence>> waiting_;
  std::vector<std::unique_ptr<Sequence>> running_;  // oldest first
  EngineStats stats_;
  uint64_t next_id_ = 1;
};

}  // namespace kiln
