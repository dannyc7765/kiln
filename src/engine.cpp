#include "engine.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace kiln {

int sample(const float* logits, size_t vocab, const Sampling& p, std::mt19937_64& rng) {
  if (p.temperature <= 0) return argmax(logits, vocab);
  thread_local std::vector<int> idx;
  thread_local std::vector<float> prob;
  size_t k = p.top_k ? std::min(p.top_k, vocab) : vocab;
  if (p.top_p < 1) k = std::min<size_t>(k, 1024);
  idx.resize(vocab);
  for (size_t i = 0; i < vocab; ++i) idx[i] = int(i);
  auto more_likely = [&](int a, int b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };
  if (k < vocab) {
    std::nth_element(idx.begin(), idx.begin() + std::ptrdiff_t(k), idx.end(), more_likely);
    idx.resize(k);
    std::sort(idx.begin(), idx.end(), more_likely);
  }
  prob.resize(k);
  const float top = k < vocab ? logits[idx[0]] : logits[argmax(logits, vocab)];
  double sum = 0;
  for (size_t i = 0; i < k; ++i)
    sum += prob[i] = float(std::exp(double(logits[idx[i]] - top) / p.temperature));
  if (p.top_p < 1) {  // keep the shortest prefix reaching top_p of the mass
    double mass = 0;
    size_t keep = 0;
    while (keep < k && mass < p.top_p * sum) mass += prob[keep++];
    k = std::max<size_t>(keep, 1);
    sum = mass;
  }
  // Uniform in [0, sum) from 53 random bits: the same on every standard library.
  double u = double(rng() >> 11) * 0x1.0p-53 * sum;
  for (size_t i = 0; i < k; ++i)
    if ((u -= prob[i]) < 0) return idx[i];
  return idx[k - 1];
}

Engine::Engine(Model& model, const EngineConfig& cfg)
    : model_(model), cfg_(cfg), pool_(model.config(), cfg.kv_blocks, cfg.block_tokens) {
  if (cfg.step_tokens < cfg.max_batch || cfg.max_batch == 0)
    throw std::runtime_error("engine: step_tokens must cover one token per sequence");
}

void Engine::validate(const Request& r) const {
  if (r.prompt.empty() || r.max_new == 0) throw std::runtime_error("engine: empty request");
  for (int t : r.prompt)
    if (t < 0 || size_t(t) >= model_.config().vocab_size)
      throw std::runtime_error("engine: token id out of range");
  // A request that fits the empty pool can always finish, because preemption frees
  // everything that newer sequences hold. This check is what rules out livelock.
  const size_t total = r.prompt.size() + r.max_new;
  if (total > model_.config().max_positions || pool_.blocks_for(total) > pool_.total())
    throw std::runtime_error("engine: request exceeds the context or KV cache size");
}

uint64_t Engine::submit(Request r) {
  validate(r);
  std::vector<int> tokens = r.prompt;
  const uint64_t seed = r.sampling.seed;
  waiting_.push_back(std::make_unique<Sequence>(
      Sequence{next_id_, std::move(r), std::move(tokens), PagedCache(pool_), std::mt19937_64(seed)}));
  return next_id_++;
}

bool Engine::contains(uint64_t id) const {
  auto match = [&](const auto& s) { return s->id == id; };
  return std::any_of(waiting_.begin(), waiting_.end(), match) ||
         std::any_of(running_.begin(), running_.end(), match);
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
    const int token = sample(logits, vocab, s.req.sampling, s.rng);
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
