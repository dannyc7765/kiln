// OpenAI-compatible HTTP server on plain sockets.
//
// Threads: one accept loop, one thread per connection, and one engine thread that owns the
// scheduler. Connections talk to the engine through a command queue; the engine sends tokens
// back through a per-request channel. Detokenizing and stop strings happen on the connection
// thread, so the engine thread only runs forward passes.
#include "server.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cctype>
#include <cstring>
#include <deque>
#include <unordered_map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include "engine.h"
#include "json.h"
#include "unicode.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
using Socket = SOCKET;
static void close_socket(Socket s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>
using Socket = int;
static constexpr Socket INVALID_SOCKET = -1;
static void close_socket(Socket s) { close(s); }
#endif

namespace kiln {
namespace {

// Tokens for one request, from the engine thread to a connection thread.
struct Channel {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<int> tokens;
  Finish finish = Finish::None;
  bool closed = false;  // set with finish, or if the engine dropped the request
};

struct Command {
  enum Kind { Submit, Cancel } kind;
  uint64_t key;  // the server's id for the request, not the engine's
  Request req;
};

struct Metrics {
  std::atomic<uint64_t> requests{0}, rejected{0}, cancelled{0}, prompt_tokens{0},
      completion_tokens{0};
  std::atomic<size_t> running{0}, waiting{0}, connections{0};
};

class EngineThread {
 public:
  EngineThread(Model& model, const EngineConfig& cfg, Metrics& m)
      : engine_(model, cfg), metrics_(m), thread_([this] { loop(); }) {}
  ~EngineThread() {
    {
      std::lock_guard lock(mu_);
      stop_ = true;
    }
    cv_.notify_one();
    thread_.join();
  }

  void validate(const Request& r) const { engine_.validate(r); }

  // Returns the request's key; tokens arrive on `out`.
  uint64_t submit(Request r, std::shared_ptr<Channel> out) {
    r.on_token = [out](int token, Finish f) {
      {
        std::lock_guard lock(out->mu);
        out->tokens.push_back(token);
        if (f != Finish::None) out->finish = f, out->closed = true;
      }
      out->cv.notify_one();
    };
    std::lock_guard lock(mu_);
    const uint64_t key = next_key_++;
    commands_.push_back({Command::Submit, key, std::move(r)});
    cv_.notify_one();
    return key;
  }

  void cancel(uint64_t key) {
    std::lock_guard lock(mu_);
    commands_.push_back({Command::Cancel, key, {}});
    cv_.notify_one();
  }

 private:
  void loop() {
    std::unordered_map<uint64_t, uint64_t> ids;  // key -> engine id
    for (;;) {
      std::deque<Command> batch;
      {
        std::unique_lock lock(mu_);
        // Sleep only when the engine has nothing to do.
        cv_.wait(lock, [&] { return stop_ || !commands_.empty() || engine_.running() || engine_.waiting(); });
        if (stop_) return;
        batch.swap(commands_);
      }
      for (Command& c : batch) {
        if (c.kind == Command::Submit) {
          ids[c.key] = engine_.submit(std::move(c.req));  // validated by the caller
        } else if (auto it = ids.find(c.key); it != ids.end()) {
          engine_.cancel(it->second);
          ids.erase(it);
        }
      }
      engine_.step();
      metrics_.running = engine_.running();
      metrics_.waiting = engine_.waiting();
      if (ids.size() > 2 * (engine_.running() + engine_.waiting()) + 64)  // forget finished ones
        std::erase_if(ids, [&](const auto& kv) { return !engine_.contains(kv.second); });
    }
  }

  Engine engine_;
  Metrics& metrics_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Command> commands_;
  uint64_t next_key_ = 1;
  bool stop_ = false;
  std::thread thread_;  // last, so that it starts after everything it uses
};

struct HttpError {
  int status;
  std::string message;
};

struct HttpRequest {
  std::string method, path, body;
};

bool send_all(Socket s, std::string_view data) {
  while (!data.empty()) {
    const int n = send(s, data.data(), int(std::min<size_t>(data.size(), 1 << 20)), 0);
    if (n <= 0) return false;
    data.remove_prefix(size_t(n));
  }
  return true;
}

const char* reason(int status) {
  switch (status) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 503: return "Service Unavailable";
    default: return "Internal Server Error";
  }
}

void send_response(Socket s, int status, const std::string& body,
                   const char* type = "application/json") {
  send_all(s, "HTTP/1.1 " + std::to_string(status) + " " + reason(status) +
                  "\r\nContent-Type: " + type + "\r\nContent-Length: " +
                  std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body);
}

void send_error(Socket s, int status, const std::string& message) {
  send_response(s, status, "{\"error\":{\"message\":" + Json::quote(message) +
                               ",\"type\":\"invalid_request_error\"}}");
}

HttpRequest read_request(Socket s) {
  constexpr size_t kMaxHeader = 16 << 10, kMaxBody = 4 << 20;
  std::string buf;
  size_t header_end;
  char chunk[8192];
  while ((header_end = buf.find("\r\n\r\n")) == std::string::npos) {
    if (buf.size() > kMaxHeader) throw HttpError{413, "headers too large"};
    const int n = recv(s, chunk, sizeof chunk, 0);
    if (n <= 0) throw HttpError{0, ""};  // the client went away; nothing to answer
    buf.append(chunk, size_t(n));
  }
  HttpRequest r;
  const std::string head = buf.substr(0, header_end);
  const size_t sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1);
  if (sp1 == std::string::npos || sp2 == std::string::npos) throw HttpError{400, "bad request line"};
  r.method = head.substr(0, sp1);
  r.path = head.substr(sp1 + 1, sp2 - sp1 - 1);
  size_t length = 0;
  for (size_t at = head.find("\r\n"); at != std::string::npos; at = head.find("\r\n", at + 2)) {
    const size_t colon = head.find(':', at);
    const size_t eol = std::min(head.find("\r\n", at + 2), head.size());
    if (colon == std::string::npos || colon > eol) continue;
    std::string name = head.substr(at + 2, colon - at - 2);
    for (char& c : name) c = char(std::tolower(uint8_t(c)));
    if (name == "content-length") {
      try {
        length = std::stoul(head.substr(colon + 1, eol - colon - 1));
      } catch (const std::exception&) {
        throw HttpError{400, "bad Content-Length"};
      }
    } else if (name == "transfer-encoding") {
      throw HttpError{400, "chunked request bodies are not supported"};
    }
  }
  if (length > kMaxBody) throw HttpError{413, "body too large"};
  r.body = buf.substr(header_end + 4);
  while (r.body.size() < length) {
    const int n = recv(s, chunk, int(std::min(sizeof chunk, length - r.body.size())), 0);
    if (n <= 0) throw HttpError{0, ""};
    r.body.append(chunk, size_t(n));
  }
  r.body.resize(length);
  return r;
}

// ChatML, which both supported models use, with each model's default system prompt. Tested
// against the Hugging Face chat templates in tests/test_server.py.
std::string chat_prompt(const Json& messages, const std::string& model_type) {
  if (!messages.is_array() || messages.array().empty())
    throw HttpError{400, "messages must be a non-empty array"};
  std::string p;
  const auto& list = messages.array();
  if (list[0].at("role").str() != "system")
    p += model_type == "qwen2"
             ? "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
               "assistant.<|im_end|>\n"
             : "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, trained by "
               "Hugging Face<|im_end|>\n";
  for (const Json& m : list) {
    const std::string& role = m.at("role").str();
    if (role != "system" && role != "user" && role != "assistant")
      throw HttpError{400, "unsupported role: " + role};
    p += "<|im_start|>" + role + "\n" + m.at("content").str() + "<|im_end|>\n";
  }
  return p + "<|im_start|>assistant\n";
}

class Connection {
 public:
  Connection(Socket s, EngineThread& engine, const Tokenizer& tok, const ModelConfig& cfg,
             const ServerOptions& opt, Metrics& m)
      : s_(s), engine_(engine), tok_(tok), cfg_(cfg), opt_(opt), metrics_(m) {}

  void run() {
    try {
      const HttpRequest r = read_request(s_);
      route(r);
    } catch (const HttpError& e) {
      if (e.status) send_error(s_, e.status, e.message);
    } catch (const std::exception& e) {
      // Malformed JSON and missing fields arrive here as runtime errors.
      send_error(s_, 400, e.what());
    }
  }

 private:
  void route(const HttpRequest& r) {
    const std::string path = r.path.substr(0, r.path.find('?'));
    if (path == "/health") return send_response(s_, 200, "{\"status\":\"ok\"}");
    if (path == "/metrics") return send_response(s_, 200, metrics(), "text/plain; version=0.0.4");
    if (path == "/v1/models")
      return send_response(s_, 200, "{\"object\":\"list\",\"data\":[{\"id\":" +
                                        Json::quote(opt_.model_name) +
                                        ",\"object\":\"model\",\"owned_by\":\"kiln\"}]}");
    const bool chat = path == "/v1/chat/completions";
    if (!chat && path != "/v1/completions") throw HttpError{404, "no route for " + path};
    if (r.method != "POST") throw HttpError{405, "use POST"};
    complete(Json::parse(r.body), chat);
  }

  std::string metrics() const {
    std::string out;
    auto line = [&](const char* name, uint64_t v) { out += std::string(name) + " " + std::to_string(v) + "\n"; };
    line("kiln_requests_total", metrics_.requests);
    line("kiln_requests_rejected_total", metrics_.rejected);
    line("kiln_requests_cancelled_total", metrics_.cancelled);
    line("kiln_prompt_tokens_total", metrics_.prompt_tokens);
    line("kiln_completion_tokens_total", metrics_.completion_tokens);
    line("kiln_running_sequences", metrics_.running);
    line("kiln_waiting_sequences", metrics_.waiting);
    line("kiln_open_connections", metrics_.connections);
    return out;
  }

  void complete(const Json& body, bool chat) {
    if (!body.is_object()) throw HttpError{400, "body must be a JSON object"};
    Request req;
    const std::string prompt = chat ? chat_prompt(body.at("messages"), cfg_.model_type)
                                    : body.at("prompt").str();
    // Only the chat template may contain special tokens; user text is plain text.
    req.prompt = chat ? tok_.encode(prompt, true) : tok_.encode(prompt, false);
    auto number = [&](const char* key, double fallback, double lo, double hi) {
      const Json* v = body.get(key);
      const double x = v ? v->number() : fallback;
      if (!(x >= lo && x <= hi)) throw HttpError{400, std::string(key) + " is out of range"};
      return x;
    };
    const size_t room = cfg_.max_positions > req.prompt.size() ? cfg_.max_positions - req.prompt.size() : 0;
    req.max_new = size_t(number(body.get("max_completion_tokens") ? "max_completion_tokens" : "max_tokens",
                                double(std::min<size_t>(256, room)), 1, 1e9));
    req.sampling.temperature = float(number("temperature", 1.0, 0, 2));
    req.sampling.top_p = float(number("top_p", 1.0, 1e-6, 1));
    req.sampling.top_k = size_t(number("top_k", 0, 0, 1e9));
    req.sampling.seed = body.get("seed") ? uint64_t(body.at("seed").integer())
                                         : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
    std::vector<std::string> stops;
    if (const Json* st = body.get("stop")) {
      if (st->is_string()) stops.push_back(st->str());
      else for (const Json& x : st->array()) stops.push_back(x.str());
      std::erase(stops, std::string());
    }
    if (const Json* n = body.get("n"); n && n->integer() != 1) throw HttpError{400, "only n=1 is supported"};
    const bool stream = body.get("stream") && body.at("stream").boolean();
    try {
      engine_.validate(req);
    } catch (const std::runtime_error& e) {
      ++metrics_.rejected;
      throw HttpError{400, e.what()};
    }

    ++metrics_.requests;
    metrics_.prompt_tokens += req.prompt.size();
    const size_t prompt_tokens = req.prompt.size();
    auto channel = std::make_shared<Channel>();
    const uint64_t key = engine_.submit(std::move(req), channel);

    static std::atomic<uint64_t> counter{0};
    const std::string id = (chat ? "chatcmpl-" : "cmpl-") + std::to_string(++counter);
    const std::string created = std::to_string(
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    const std::string head = "{\"id\":\"" + id + "\",\"object\":\"" +
                             (chat ? (stream ? "chat.completion.chunk" : "chat.completion") : "text_completion") +
                             "\",\"created\":" + created + ",\"model\":" + Json::quote(opt_.model_name) +
                             ",\"choices\":[{\"index\":0,";
    auto piece = [&](const std::string& text, const char* finish) {
      std::string c = head;
      if (chat) c += stream ? "\"delta\":{\"content\":" + Json::quote(text) + "}" : "";
      else c += "\"text\":" + Json::quote(text);
      return c + ",\"finish_reason\":" + (finish ? Json::quote(finish) : "null") + "}]}";
    };

    if (stream) {
      const std::string headers = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                                  "Cache-Control: no-cache\r\nConnection: close\r\n\r\n";
      std::string first = head;
      if (chat) first += "\"delta\":{\"role\":\"assistant\",\"content\":\"\"},\"finish_reason\":null}]}";
      if (!send_all(s_, headers) || (chat && !send_all(s_, "data: " + first + "\n\n"))) {
        engine_.cancel(key);
        ++metrics_.cancelled;
        return;
      }
    }

    // Text is held back while it could still be the start of a stop string, and while it
    // ends inside a UTF-8 sequence.
    size_t hold = 0;
    for (const std::string& st : stops) hold = std::max(hold, st.size() - 1);
    std::string text, pending;
    size_t completion = 0;
    const char* finish = nullptr;
    for (bool open = true; open;) {
      std::deque<int> got;
      Finish f;
      {
        std::unique_lock lock(channel->mu);
        channel->cv.wait(lock, [&] { return !channel->tokens.empty() || channel->closed; });
        got.swap(channel->tokens);
        f = channel->finish;
        open = !channel->closed;
      }
      for (size_t i = 0; i < got.size(); ++i) {
        const bool eos = f == Finish::Stop && !open && i + 1 == got.size();
        if (!eos) {
          ++completion;
          pending += tok_.decode(got[i], true);
        }
      }
      if (!open) finish = f == Finish::Stop ? "stop" : "length";
      for (const std::string& st : stops)
        if (size_t at = pending.find(st); at != std::string::npos) {
          pending.resize(at);
          finish = "stop";
          if (open) engine_.cancel(key);
          open = false;
        }
      size_t ready = open ? (pending.size() > hold ? pending.size() - hold : 0) : pending.size();
      ready = open ? complete_utf8_prefix(std::string_view(pending).substr(0, ready)) : ready;
      const std::string out = pending.substr(0, ready);
      pending.erase(0, ready);
      text += out;
      if (stream && (!out.empty() || finish)) {
        bool ok = out.empty() || send_all(s_, "data: " + piece(out, nullptr) + "\n\n");
        if (ok && finish) ok = send_all(s_, "data: " + piece("", finish) + "\n\ndata: [DONE]\n\n");
        if (!ok) {  // the client hung up: stop spending compute on it
          if (open) engine_.cancel(key);
          ++metrics_.cancelled;
          metrics_.completion_tokens += completion;
          return;
        }
      }
    }
    metrics_.completion_tokens += completion;
    if (stream) return;
    std::string body_out = head;
    if (chat) body_out += "\"message\":{\"role\":\"assistant\",\"content\":" + Json::quote(text) + "}";
    else body_out += "\"text\":" + Json::quote(text);
    body_out += std::string(",\"finish_reason\":\"") + finish + "\"}],\"usage\":{\"prompt_tokens\":" +
                std::to_string(prompt_tokens) + ",\"completion_tokens\":" + std::to_string(completion) +
                ",\"total_tokens\":" + std::to_string(prompt_tokens + completion) + "}}";
    send_response(s_, 200, body_out);
  }

  Socket s_;
  EngineThread& engine_;
  const Tokenizer& tok_;
  const ModelConfig& cfg_;
  const ServerOptions& opt_;
  Metrics& metrics_;
};

}  // namespace

int serve(Model& model, const Tokenizer& tok, const ServerOptions& opt) {
#ifdef _WIN32
  WSADATA wsa;
  if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) throw std::runtime_error("WSAStartup failed");
#else
  signal(SIGPIPE, SIG_IGN);  // a closed client must not kill the server
#endif
  EngineConfig cfg;
  cfg.max_batch = opt.max_batch;
  cfg.step_tokens = std::max<size_t>(128, opt.max_batch);
  cfg.kv_blocks = (opt.kv_mb << 20) / (BlockPool::bytes_per_token(model.config()) * cfg.block_tokens);
  Metrics metrics;
  EngineThread engine(model, cfg, metrics);

  Socket listener = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (listener == INVALID_SOCKET) throw std::runtime_error("socket() failed");
  int yes = 1;
  setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof yes);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(uint16_t(opt.port));
  if (inet_pton(AF_INET, opt.host.c_str(), &addr.sin_addr) != 1)
    throw std::runtime_error("bad --host: " + opt.host);
  if (bind(listener, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 || listen(listener, 128) != 0)
    throw std::runtime_error("cannot listen on " + opt.host + ":" + std::to_string(opt.port));
  std::fprintf(stderr, "kiln serving %s on http://%s:%d (%zu KV blocks, batch up to %zu)\n",
               opt.model_name.c_str(), opt.host.c_str(), opt.port, cfg.kv_blocks, cfg.max_batch);

  for (;;) {
    Socket s = accept(listener, nullptr, nullptr);
    if (s == INVALID_SOCKET) continue;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&yes), sizeof yes);
    if (metrics.connections >= opt.max_connections) {
      send_error(s, 503, "too many connections");
      close_socket(s);
      continue;
    }
    ++metrics.connections;
    std::thread([s, &engine, &tok, &model, &opt, &metrics] {
      Connection(s, engine, tok, model.config(), opt, metrics).run();
      close_socket(s);
      --metrics.connections;
    }).detach();
  }
}

}  // namespace kiln
