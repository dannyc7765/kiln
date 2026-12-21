// Command-line front end.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "engine.h"
#include "json.h"
#include "server.h"
#include "speculative.h"
#include "model.h"
#include "tokenizer.h"
#include "unicode.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#endif

using namespace kiln;
using Clock = std::chrono::steady_clock;

static double seconds_since(Clock::time_point t) {
  return std::chrono::duration<double>(Clock::now() - t).count();
}

static const char* kUsage = R"(usage: kiln <command> [options]

  generate   greedy generation
      --prompt TEXT | --ids 1,2,3    the input
      --chat                         wrap --prompt in the ChatML template
      --n N                          tokens to generate (default 64)
      --no-cache                     recompute the whole sequence for every token
      --draft DIR [--draft-quant int8|int4] [--k K]
                                     speculative decoding with a smaller model (greedy)
      --ignore-eos                   keep going past end-of-sequence
      --json                         print ids and the time of each token instead of text
  logits     write logits for every input position as raw little-endian f32
      --ids 1,2,3  --out FILE
      --chunk N                      feed the input N tokens at a time through the KV cache
      --paged                        use the paged cache
      --unfused                      use the unfused attention kernel
  bench      time one prefill and N decode steps for a batch of equal-length prompts
      --batch B  --prompt-len P  --n N  --repeat R  --paged  --unfused
  batch      run requests through the scheduler; JSON on stdin:
      {"requests":[{"ids":[1,2],"max_new":8}],"max_batch":4,"step_tokens":64,"kv_blocks":99}
  serve      OpenAI-compatible HTTP server (src/server.cpp)
      --host 127.0.0.1  --port 8000  --max-batch 16  --kv-mb 512
  tokenize   JSON array of strings on stdin -> JSON array of {ids, text}

  quantize   write int8 or int4 weights beside the originals
      --bits 8|4
  perplexity score a text file in independent 512-token windows
      --file FILE  --windows N (default 32)

  common:  --model DIR (default models/qwen2.5-0.5b)   --threads N
           --quant int8|int4 (needs `kiln quantize` first)
)";

struct Args {
  std::map<std::string, std::string> opt;
  bool has(const std::string& k) const { return opt.count(k) != 0; }
  std::string str(const std::string& k, const std::string& fallback) const {
    auto it = opt.find(k);
    return it == opt.end() ? fallback : it->second;
  }
  int num(const std::string& k, int fallback) const {
    return has(k) ? std::stoi(opt.at(k)) : fallback;
  }
};

static Args parse_args(int argc, char** argv) {
  const std::vector<std::string> flags = {"chat", "ignore-eos", "json", "no-cache", "paged", "unfused"};
  const std::vector<std::string> values = {"prompt", "ids", "n", "out", "chunk", "batch", "prompt-len", "repeat", "bits", "file", "windows", "quant", "draft", "draft-quant", "k", "host", "port", "max-batch", "kv-mb", "model", "threads"};
  Args a;
  for (int i = 2; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) == 0) k = k.substr(2);
    if (std::count(flags.begin(), flags.end(), k)) a.opt[k] = "1";
    else if (std::count(values.begin(), values.end(), k) && i + 1 < argc) a.opt[k] = argv[++i];
    else throw std::runtime_error("bad argument: " + std::string(argv[i]));
  }
  return a;
}

static std::vector<int> parse_ids(const std::string& s) {
  std::vector<int> out;
  for (size_t i = 0; i < s.size();) {
    size_t used = 0;
    out.push_back(std::stoi(s.substr(i), &used));
    i += used;
    if (i < s.size() && s[i++] != ',') throw std::runtime_error("bad --ids");
  }
  return out;
}

static std::string ids_json(const std::vector<int>& ids) {
  std::string s = "[";
  for (size_t i = 0; i < ids.size(); ++i) s += (i ? "," : "") + std::to_string(ids[i]);
  return s + "]";
}

static int cmd_tokenize(const std::string& dir) {
  Tokenizer tok(dir + "/tokenizer.json");
  std::string in{std::istreambuf_iterator<char>(std::cin), {}};
  const Json doc = Json::parse(in);
  std::cout << "[";
  bool first = true;
  for (const Json& s : doc.array()) {
    std::vector<int> ids = tok.encode(s.str());
    std::cout << (first ? "" : ",\n") << "{\"ids\":" << ids_json(ids)
              << ",\"text\":" << Json::quote(tok.decode(ids)) << "}";
    first = false;
  }
  std::cout << "]\n";
  return 0;
}

// A cache with room for `tokens`. Paged caches draw on `pool`, created on first use.
static std::unique_ptr<KVCache> make_cache(const Args& a, const ModelConfig& c, size_t tokens,
                                           size_t sequences, std::unique_ptr<BlockPool>& pool) {
  if (!a.has("paged")) return std::make_unique<ContiguousCache>(c, tokens);
  if (!pool) pool = std::make_unique<BlockPool>(c, sequences * (tokens / 16 + 1), 16);
  auto kv = std::make_unique<PagedCache>(*pool);
  if (!kv->reserve(tokens)) throw std::runtime_error("block pool exhausted");
  return kv;
}

static int cmd_logits(const Args& a, Model& model) {
  const std::vector<int> ids = parse_ids(a.str("ids", ""));
  const size_t chunk = size_t(std::max(1, a.num("chunk", int(ids.size()))));
  std::unique_ptr<BlockPool> pool;
  auto kv = make_cache(a, model.config(), ids.size(), 1, pool);
  std::ofstream f(a.str("out", "logits.bin"), std::ios::binary);
  for (size_t i = 0; i < ids.size(); i += chunk) {
    const Segment seg{&ids[i], std::min(chunk, ids.size() - i), kv.get()};
    const float* logits = model.forward({&seg, 1}, true);
    f.write(reinterpret_cast<const char*>(logits),
            std::streamsize(seg.n * model.config().vocab_size * sizeof(float)));
  }
  if (!f.flush()) throw std::runtime_error("cannot write logits");
  return 0;
}

// Prints one JSON line per repeat: prefill time, then the time of each decode step.
static int cmd_bench(const Args& a, Model& model) {
  const size_t batch = size_t(std::max(1, a.num("batch", 1)));
  const size_t prompt = size_t(std::max(1, a.num("prompt-len", 128)));
  std::unique_ptr<BlockPool> pool;
  const int n = std::max(1, a.num("n", 64)), vocab = int(model.config().vocab_size);
  for (int r = -1; r < a.num("repeat", 3); ++r) {  // round -1 warms up and is not reported
    std::vector<std::vector<int>> seq(batch);
    std::vector<std::unique_ptr<KVCache>> kv;
    std::vector<Segment> segs;
    for (size_t b = 0; b < batch; ++b) {
      for (size_t i = 0; i < prompt; ++i) seq[b].push_back(int(1000 + (b * 7919 + i * 31) % 10000));
      kv.push_back(make_cache(a, model.config(), prompt + size_t(n), batch, pool));
    }
    std::vector<double> took;
    const int steps = r < 0 ? 2 : n;
    for (int i = 0; i < steps; ++i) {
      segs.clear();
      for (size_t b = 0; b < batch; ++b)
        segs.push_back({&seq[b][kv[b]->size()], seq[b].size() - kv[b]->size(), kv[b].get()});
      const auto start = Clock::now();
      const float* logits = model.forward(segs);
      for (size_t b = 0; b < batch; ++b) seq[b].push_back(argmax(logits + b * vocab, vocab));
      took.push_back(seconds_since(start));
    }
    if (r < 0) continue;
    std::printf("{\"prefill_s\":%.6f,\"steps_s\":[", took[0]);
    for (size_t i = 1; i < took.size(); ++i) std::printf("%s%.6f", i > 1 ? "," : "", took[i]);
    std::printf("]}\n");
    std::fflush(stdout);
  }
  return 0;
}

static int cmd_perplexity(const Args& a, const std::string& dir, Model& model) {
  constexpr size_t kWindow = 512, kChunk = 64;  // chunked because a row of logits is ~600 KB
  const Tokenizer tok(dir + "/tokenizer.json");
  const std::vector<int> ids = tok.encode(read_file(a.str("file", "")), false);
  const size_t vocab = model.config().vocab_size, limit = size_t(std::max(1, a.num("windows", 32)));
  ContiguousCache kv(model.config(), kWindow);
  std::vector<double> window_nll;  // summed over each window
  size_t scored = 0;
  const auto start = Clock::now();
  for (size_t w = 0; w < limit && w * kWindow + 1 < ids.size(); ++w) {
    const int* s = &ids[w * kWindow];
    const size_t len = std::min(kWindow, ids.size() - w * kWindow);
    kv.clear();
    double nll = 0;
    for (size_t i = 0; i < len; i += kChunk) {
      const Segment seg{s + i, std::min(kChunk, len - i), &kv};
      const float* logits = model.forward({&seg, 1}, true);
      for (size_t t = i; t < i + seg.n && t + 1 < len; ++t, ++scored) {
        const float* l = logits + (t - i) * vocab;
        const float mx = *std::max_element(l, l + vocab);
        double sum = 0;
        for (size_t v = 0; v < vocab; ++v) sum += std::exp(double(l[v] - mx));
        nll += std::log(sum) - double(l[s[t + 1]] - mx);
      }
    }
    window_nll.push_back(nll);
  }
  double total = 0;
  for (double v : window_nll) total += v;
  std::printf("{\"tokens\":%zu,\"nll\":%.6f,\"perplexity\":%.4f,\"seconds\":%.1f,\"window_nll\":[",
              scored, total / double(scored), std::exp(total / double(scored)), seconds_since(start));
  for (size_t i = 0; i < window_nll.size(); ++i) std::printf("%s%.4f", i ? "," : "", window_nll[i]);
  std::printf("]}\n");
  return 0;
}

static int cmd_batch(Model& model) {
  const std::string in{std::istreambuf_iterator<char>(std::cin), {}};
  const Json doc = Json::parse(in);
  EngineConfig cfg;
  auto opt = [&](const char* key, size_t& v) {
    if (const Json* j = doc.get(key)) v = size_t(std::max<int64_t>(0, j->integer()));
  };
  opt("max_batch", cfg.max_batch);
  opt("step_tokens", cfg.step_tokens);
  opt("kv_blocks", cfg.kv_blocks);
  Engine engine(model, cfg);
  const auto& reqs = doc.at("requests").array();
  std::vector<std::vector<int>> out(reqs.size());
  for (size_t i = 0; i < reqs.size(); ++i) {
    Request r;
    for (const Json& t : reqs[i].at("ids").array()) r.prompt.push_back(int(t.integer()));
    r.max_new = size_t(std::max<int64_t>(0, reqs[i].at("max_new").integer()));
    r.ignore_eos = true;
    r.on_token = [&out, i](int token, Finish) { out[i].push_back(token); };
    engine.submit(std::move(r));
  }
  while (engine.step()) {}
  std::printf("{\"outputs\":[");
  for (size_t i = 0; i < out.size(); ++i) std::printf("%s%s", i ? "," : "", ids_json(out[i]).c_str());
  const EngineStats& s = engine.stats();
  std::printf("],\"steps\":%llu,\"preemptions\":%llu}\n", (unsigned long long)s.steps,
              (unsigned long long)s.preemptions);
  return 0;
}

static int cmd_speculative(const Args& a, const Tokenizer& tok, Model& target,
                           const std::vector<int>& prompt) {
  ThreadPool& pool = target.pool();
  const std::string dq = a.str("draft-quant", "");
  Model draft(a.str("draft", ""), pool, dq.empty() ? "model.safetensors" : "model." + dq + ".safetensors");
  draft.set_fused_attention(!a.has("unfused"));
  SpecOptions o;
  o.k = size_t(std::max(1, a.num("k", 4)));
  o.max_new = size_t(std::max(1, a.num("n", 64)));
  o.ignore_eos = a.has("ignore-eos");
  const auto start = Clock::now();
  SpecStats stats;
  std::vector<double> at;
  std::string pending;
  const std::vector<int> out = speculative_generate(target, draft, prompt, o, &stats, [&](int t) {
    at.push_back(seconds_since(start));
    if (a.has("json")) return;
    pending += tok.decode(t, true);
    const size_t ready = complete_utf8_prefix(pending);
    std::fwrite(pending.data(), 1, ready, stdout);
    std::fflush(stdout);
    pending.erase(0, ready);
  });
  const double total = seconds_since(start);
  if (a.has("json")) {
    std::printf("{\"ids\":%s,\"total_s\":%.6f,\"rounds\":%zu,\"drafted\":%zu,\"accepted\":%zu,\"at_s\":[",
                ids_json(out).c_str(), total, stats.rounds, stats.drafted, stats.accepted);
    for (size_t i = 0; i < at.size(); ++i) std::printf("%s%.6f", i ? "," : "", at[i]);
    std::printf("]}\n");
  } else {
    std::fwrite(pending.data(), 1, pending.size(), stdout);
    std::fprintf(stderr, "\n[%zu tokens in %.2f s, %.1f tok/s; %zu of %zu drafted tokens accepted, %.2f tokens per target pass]\n",
                 out.size(), total, double(out.size()) / total, stats.accepted, stats.drafted,
                 double(out.size()) / double(std::max<size_t>(1, stats.rounds)));
  }
  return 0;
}

static int cmd_generate(const Args& a, const std::string& dir, Model& model) {
  Tokenizer tok(dir + "/tokenizer.json");
  std::vector<int> ids;
  if (a.has("ids")) {
    ids = parse_ids(a.str("ids", ""));
  } else {
    std::string p = a.str("prompt", "The capital of France is");
    if (a.has("chat")) p = "<|im_start|>user\n" + p + "<|im_end|>\n<|im_start|>assistant\n";
    ids = tok.encode(p);
  }
  const bool json = a.has("json");
  const auto& eos = model.config().eos;
  std::vector<int> out;
  std::string pending;
  std::vector<double> at;  // seconds from the start to each token
  if (a.has("draft")) return cmd_speculative(a, tok, model, ids);
  const int n = std::max(0, a.num("n", 64));
  const bool cached = !a.has("no-cache");
  ContiguousCache kv(model.config(), ids.size() + size_t(n));
  const auto start = Clock::now();
  for (int i = 0; i < n; ++i) {
    if (!cached) kv.clear();
    const Segment seg{&ids[kv.size()], ids.size() - kv.size(), &kv};
    int next = argmax(model.forward({&seg, 1}), model.config().vocab_size);
    at.push_back(seconds_since(start));
    if (!a.has("ignore-eos") && std::count(eos.begin(), eos.end(), next)) break;
    ids.push_back(next);
    out.push_back(next);
    if (!json) {
      pending += tok.decode(next, true);
      size_t ready = complete_utf8_prefix(pending);
      std::fwrite(pending.data(), 1, ready, stdout);
      std::fflush(stdout);
      pending.erase(0, ready);
    }
  }
  const double first = at.empty() ? 0 : at.front(), total = at.empty() ? 0 : at.back();
  if (json) {
    std::printf("{\"ids\":%s,\"at_s\":[", ids_json(out).c_str());
    for (size_t i = 0; i < at.size(); ++i) std::printf("%s%.6f", i ? "," : "", at[i]);
    std::printf("]}\n");
  } else {
    std::fwrite(pending.data(), 1, pending.size(), stdout);
    std::fprintf(stderr, "\n[%zu tokens, first %.0f ms, %.1f tok/s after, %s]\n", out.size(),
                 first * 1e3, at.size() > 1 ? double(at.size() - 1) / (total - first) : 0.0,
                 simd_name());
  }
  return 0;
}

int main(int argc, char** argv) {
#ifdef _WIN32
  _setmode(_fileno(stdout), _O_BINARY);
  _setmode(_fileno(stdin), _O_BINARY);
  SetConsoleOutputCP(CP_UTF8);
#endif
  const std::string cmd = argc > 1 ? argv[1] : "";
  if (cmd != "generate" && cmd != "logits" && cmd != "tokenize" && cmd != "bench" &&
      cmd != "batch" && cmd != "quantize" && cmd != "perplexity" &&
      cmd != "serve") {
    std::fputs(kUsage, stderr);
    return cmd == "--help" || cmd == "help" ? 0 : 2;
  }
  try {
    const Args a = parse_args(argc, argv);
    const std::string dir = a.str("model", "models/qwen2.5-0.5b");
    if (cmd == "tokenize") return cmd_tokenize(dir);
    ThreadPool pool(a.num("threads", ThreadPool::default_threads()));
    if (cmd == "quantize") {
      std::printf("%s\n", quantize_model(dir, a.num("bits", 8), pool).c_str());
      return 0;
    }
    const std::string quant = a.str("quant", "");
    if (!quant.empty() && quant != "int8" && quant != "int4")
      throw std::runtime_error("--quant must be int8 or int4");
    Model model(dir, pool, quant.empty() ? "model.safetensors" : "model." + quant + ".safetensors");
    model.set_fused_attention(!a.has("unfused"));
    if (cmd == "serve") {
      ServerOptions o;
      o.host = a.str("host", o.host);
      o.port = a.num("port", o.port);
      o.max_batch = size_t(std::max(1, a.num("max-batch", int(o.max_batch))));
      o.kv_mb = size_t(std::max(16, a.num("kv-mb", int(o.kv_mb))));
      o.model_name = std::filesystem::path(dir).filename().string();
      return serve(model, Tokenizer(dir + "/tokenizer.json"), o);
    }
    if (cmd == "perplexity") return cmd_perplexity(a, dir, model);
    if (cmd == "batch") return cmd_batch(model);
    if (cmd == "bench") return cmd_bench(a, model);
    return cmd == "logits" ? cmd_logits(a, model) : cmd_generate(a, dir, model);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
