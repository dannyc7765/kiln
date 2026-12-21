// Speculative decoding: a small model proposes k tokens, the large one checks them in one pass.
#pragma once
#include <functional>
#include <vector>

#include "model.h"

namespace kiln {

struct SpecOptions {
  size_t k = 4;  // tokens drafted per round
  size_t max_new = 64;
  bool ignore_eos = false;
};

struct SpecStats {
  size_t rounds = 0, drafted = 0, accepted = 0;
};

// Greedy only. The output is exactly the target's own greedy output: the verification pass
// computes each position with the same bits a single-token step would (see kernels.h), so a
// draft token is accepted only if the target would have produced it anyway.
std::vector<int> speculative_generate(Model& target, Model& draft, const std::vector<int>& prompt,
                                      const SpecOptions& opt, SpecStats* stats = nullptr,
                                      const std::function<void(int)>& on_token = {});

}  // namespace kiln
