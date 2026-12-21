#include "speculative.h"

#include <algorithm>
#include <stdexcept>

namespace kiln {

std::vector<int> speculative_generate(Model& target, Model& draft, const std::vector<int>& prompt,
                                      const SpecOptions& opt, SpecStats* stats,
                                      const std::function<void(int)>& on_token) {
  if (target.config().vocab_size < draft.config().vocab_size)
    throw std::runtime_error("speculative: the draft's vocabulary must fit in the target's");
  if (prompt.empty()) throw std::runtime_error("speculative: empty prompt");
  const size_t tv = target.config().vocab_size, dv = draft.config().vocab_size, k = opt.k;
  const size_t room = prompt.size() + opt.max_new + k + 1;
  ContiguousCache tkv(target.config(), room), dkv(draft.config(), room);
  const auto& eos = target.config().eos;
  SpecStats local;
  SpecStats& st = stats ? *stats : local;

  std::vector<int> tokens = prompt;  // everything accepted so far
  std::vector<int> out;
  // Feeds a model the tokens its cache has not seen, plus `extra`, and returns its logits:
  // the last row only, or one row per extra token and one before them if all_rows.
  auto feed = [&](Model& m, KVCache& kv, const std::vector<int>& extra, bool all_rows) {
    std::vector<int> in(tokens.begin() + std::ptrdiff_t(kv.size()), tokens.end());
    in.insert(in.end(), extra.begin(), extra.end());
    const size_t skip = in.size() - extra.size() - 1;  // rows before the first one we need
    const Segment seg{in.data(), in.size(), &kv};
    const float* logits = m.forward({&seg, 1}, all_rows);
    return all_rows ? logits + skip * m.config().vocab_size : logits;
  };
  // Appends t; returns false once generation is over.
  auto emit = [&](int t) {
    if (!opt.ignore_eos && std::count(eos.begin(), eos.end(), t)) return false;
    tokens.push_back(t);
    out.push_back(t);
    if (on_token) on_token(t);
    return out.size() < opt.max_new;
  };

  // The prompt goes through the target first; its prediction is the first output token.
  if (!emit(argmax(feed(target, tkv, {}, false), tv))) return out;
  for (;;) {
    // Draft k tokens greedily. Guesses join `tokens` for the moment, so that each feed()
    // passes the draft only what its cache lacks; afterwards its cache holds all but the last.
    std::vector<int> guess;
    for (size_t i = 0; i < k; ++i) {
      guess.push_back(argmax(feed(draft, dkv, {}, false), dv));
      tokens.push_back(guess.back());
    }
    tokens.resize(tokens.size() - k);

    // One target pass over the newest accepted token and all k guesses: k + 1 predictions.
    const float* logits = feed(target, tkv, guess, true);
    size_t j = 0;
    while (j < k && argmax(logits + j * tv, tv) == guess[j]) ++j;
    const int next = argmax(logits + j * tv, tv);  // the correction, or a bonus if all matched
    ++st.rounds;
    st.drafted += k;
    st.accepted += j;

    // Roll both caches back to the accepted prefix. Rejected entries are simply overwritten.
    const size_t base = tokens.size();  // accepted tokens before this round
    tkv.truncate(base + j);
    dkv.truncate(std::min(dkv.size(), base + j));
    for (size_t i = 0; i < j; ++i)
      if (!emit(guess[i])) return out;
    if (!emit(next)) return out;
  }
}

}  // namespace kiln
