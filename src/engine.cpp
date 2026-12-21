#include "engine.h"

#include <algorithm>
#include <stdexcept>

namespace kiln {

Engine::Engine(Model& model, const EngineConfig& cfg)
    : model_(model), cfg_(cfg), pool_(model.config(), cfg.kv_blocks, cfg.block_tokens) {
  if (cfg.step_tokens < cfg.max_batch || cfg.max_batch == 0)
    throw std::runtime_error("engine: step_tokens must cover one token per sequence");
}

uint64_t Engine::submit(Request r) {
  if (r.prompt.empty() || r.max_new == 0) throw std::runtime_error("engine: empty request");
  for (int t : r.prompt)
    if (t < 0 || size_t(t) >= model_.config().vocab_size)
      throw std::runtime_error("engine: token id out of range");
  // A request that fits the empty pool can always finish, because preemption frees
  // everything that newer sequences hold. This check is what rules out livelock.
  const size_t total = r.prompt.size() + r.max_new;
  if (total > model_.config().max_positions || pool_.blocks_for(total) > pool_.total())
    throw std::runtime_error("engine: request exceeds the context or KV cache size");
  std::vector<int> tokens = r.prompt;
  waiting_.push_back(std::make_unique<Sequence>(
      Sequence{next_id_, std::move(r), std::move(tokens), PagedCache(pool_)}));
  return next_id_++;
}

bool Engine::cancel(uint64_t id) {
  auto match = [&](const auto& s) { return s->id == id; };
  return std::erase_if(waiting_, match) + std::erase_if(running_, match) > 0;
}

// First come, first served, never skipping ahead: a large request cannot be starved by a
// stream of small ones. Blocks for the whole prompt are reserved here.
void Engine::admit() {
  if (cfg_.static_batching && !running_.empty()) return;
  while (!waiting_.empty() && running_.size() < cfg_.max_batch) {
    Sequence& s = *waiting_.front();
    // Leave each running sequence a block to grow into, or admitting would soon preempt.
    if (pool_.blocks_for(s.tokens.size()) + running_.size() > pool_.available()) return;
    s.kv.reserve(s.tokens.size());
    running_.push_back(std::move(waiting_.front()));
    waiting_.pop_front();
  }
}

// Guarantees room for every decoding sequence's next token. When blocks run out, the newest
// sequence gives up its cache and goes back to the head of the queue; its tokens are kept
// and recomputed on readmission. Recomputing beats swapping here because the cache already
// lives in the RAM it would be swapped to.
void Engine::reserve_or_preempt() {
  for (size_t i = 0; i < running_.size(); ++i) {
    while (i < running_.size() && !running_[i]->kv.reserve(running_[i]->pending())) {
      running_.back()->kv.clear();
      waiting_.push_front(std::move(running_.back()));
      running_.pop_back();
      ++stats_.preemptions;
    }
  }
}

bool Engine::step() {
  admit();
  reserve_or_preempt();
  if (running_.empty()) return false;

  // Decoding sequences go first, one token each, so a long prompt cannot stall them. What is
  // left of the budget goes to prompts, oldest first.
  std::vector<Segment> segs;
  std::vector<Sequence*> who;
  size_t budget = cfg_.step_tokens;
  auto add = [&](Sequence& s, size_t n) {
    segs.push_back({&s.tokens[s.kv.size()], n, &s.kv, n == s.pending()});
    who.push_back(&s);
    budget -= n;
  };
  for (auto& s : running_)
    if (s->pending() == 1) add(*s, 1), ++stats_.decode_tokens;
  for (auto& s : running_)
    if (s->pending() > 1 && budget > 0) {
      const size_t n = std::min(budget, s->pending());
      add(*s, n);
      stats_.prefill_tokens += n;
    }

  const size_t vocab = model_.config().vocab_size;
  const float* logits = model_.forward(segs);
  ++stats_.steps;

  std::vector<Sequence*> done;
  const auto& eos = model_.config().eos;
  for (size_t i = 0; i < segs.size(); ++i) {
    if (!segs[i].want_logits) continue;  // prompt not finished yet
    Sequence& s = *who[i];
    const int token = argmax(logits, vocab);
    logits += vocab;
    s.tokens.push_back(token);
    Finish f = Finish::None;
    if (!s.req.ignore_eos && std::count(eos.begin(), eos.end(), token)) f = Finish::Stop;
    else if (s.tokens.size() - s.req.prompt.size() >= s.req.max_new) f = Finish::Length;
    if (s.req.on_token) s.req.on_token(token, f);
    if (f != Finish::None) done.push_back(&s);
  }
  std::erase_if(running_, [&](const auto& s) { return std::count(done.begin(), done.end(), s.get()); });
  return true;
}

}  // namespace kiln
