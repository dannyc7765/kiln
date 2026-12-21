#pragma once
#include <string>

#include "model.h"
#include "tokenizer.h"

namespace kiln {

struct ServerOptions {
  std::string host = "127.0.0.1";
  int port = 8000;
  size_t max_batch = 16;
  size_t kv_mb = 512;        // KV cache budget
  size_t max_connections = 64;
  std::string model_name;
};

// Serves /v1/chat/completions, /v1/completions (both with "stream"), /v1/models, /health and
// /metrics until the process is killed.
int serve(Model& model, const Tokenizer& tok, const ServerOptions& opt);

}  // namespace kiln
