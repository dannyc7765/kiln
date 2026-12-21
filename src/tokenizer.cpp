#include "tokenizer.h"

#include <algorithm>
#include <queue>
#include <stdexcept>
#include <tuple>

#include "json.h"
#include "safetensors.h"
#include "unicode.h"

namespace kiln {
namespace {

constexpr std::string_view kQwenPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// GPT-2 writes vocab entries with printable stand-ins for raw bytes. Returns the byte
// that a stand-in code point denotes, or -1.
int standin_to_byte(uint32_t cp) {
  static const std::vector<int> table = [] {
    std::vector<int> t(512, -1);
    int next = 256;
    for (int b = 0; b < 256; ++b) {
      bool printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE;
      t[printable ? b : next++] = b;
    }
    return t;
  }();
  return cp < table.size() ? table[cp] : -1;
}

std::string token_bytes(std::string_view token) {
  std::string out;
  for (uint32_t cp : decode_utf8(token)) {
    int b = standin_to_byte(cp);
    if (b < 0) throw std::runtime_error("tokenizer: not a byte-level vocabulary");
    out += char(b);
  }
  return out;
}

uint64_t pair_key(int a, int b) { return uint64_t(uint32_t(a)) << 32 | uint32_t(b); }

}  // namespace

Tokenizer::Tokenizer(const std::string& path) {
  const Json root = Json::parse(read_file(path));
  const Json& model = root.at("model");
  if (model.at("type").str() != "BPE") throw std::runtime_error("tokenizer: only BPE is supported");

  if (const Json* n = root.get("normalizer")) {
    if (n->at("type").str() != "NFC") throw std::runtime_error("tokenizer: unsupported normalizer");
    nfc_ = true;
  }

  const auto& pre = root.at("pre_tokenizer").at("pretokenizers").array();
  const std::string& kind = pre.at(0).at("type").str();
  if (kind == "Split" && pre[0].at("pattern").at("Regex").str() == kQwenPattern)
    split_ = Split::Qwen;
  else if (kind == "Digits" && pre[0].at("individual_digits").boolean() && pre.size() == 2 &&
           pre[1].at("use_regex").boolean())
    split_ = Split::Gpt2Digits;
  else
    throw std::runtime_error("tokenizer: unsupported pre-tokenizer");

  auto put = [&](int64_t id, std::string bytes) {
    if (id < 0 || id > (1 << 24)) throw std::runtime_error("tokenizer: bad token id");
    if (size_t(id) >= id_to_bytes_.size()) {
      id_to_bytes_.resize(id + 1);
      special_.resize(id + 1);
    }
    id_to_bytes_[id] = std::move(bytes);
  };

  const auto& added = root.at("added_tokens").array();
  std::unordered_map<std::string, int> added_ids;
  for (const Json& t : added) added_ids[t.at("content").str()] = int(t.at("id").integer());

  for (const auto& [token, id] : model.at("vocab").object()) {
    if (added_ids.count(token)) continue;  // stored as literal text, handled below
    std::string bytes = token_bytes(token);
    token_to_id_[bytes] = int(id.integer());
    put(id.integer(), std::move(bytes));
  }
  std::fill(std::begin(byte_id_), std::end(byte_id_), -1);
  for (int b = 0; b < 256; ++b)
    if (auto it = token_to_id_.find(std::string(1, char(b))); it != token_to_id_.end())
      byte_id_[b] = it->second;

  int rank = 0;
  for (const Json& m : model.at("merges").array()) {
    std::string a, b;
    if (m.is_string()) {
      size_t sp = m.str().find(' ');
      if (sp == std::string::npos) throw std::runtime_error("tokenizer: bad merge");
      a = token_bytes(m.str().substr(0, sp));
      b = token_bytes(m.str().substr(sp + 1));
    } else {
      a = token_bytes(m.array().at(0).str());
      b = token_bytes(m.array().at(1).str());
    }
    merges_[pair_key(token_to_id_.at(a), token_to_id_.at(b))] = {rank++, token_to_id_.at(a + b)};
  }

  for (const Json& t : added) {
    int id = int(t.at("id").integer());
    if (t.at("content").str().rfind('<', 0) != 0)
      throw std::runtime_error("tokenizer: added tokens must start with '<'");
    put(id, t.at("content").str());
    special_[id] = t.at("special").boolean();
    added_.emplace_back(t.at("content").str(), id);
    token_to_id_[t.at("content").str()] = id;
  }
  // Longest first, so that no token shadows another that extends it.
  std::stable_sort(added_.begin(), added_.end(),
                   [](auto& a, auto& b) { return a.first.size() > b.first.size(); });
}

int Tokenizer::token_id(std::string_view token) const {
  auto it = token_to_id_.find(std::string(token));
  return it == token_to_id_.end() ? -1 : it->second;
}

std::vector<int> Tokenizer::encode(std::string_view text, bool parse_special) const {
  std::vector<int> out;
  size_t start = 0;
  if (parse_special) {
    for (size_t i = 0; i < text.size(); ++i) {
      if (text[i] != '<') continue;  // checked in the constructor
      for (const auto& [token, id] : added_) {
        if (text.compare(i, token.size(), token) != 0) continue;
        encode_text(text.substr(start, i - start), out);
        out.push_back(id);
        start = i + token.size();
        i = start - 1;
        break;
      }
    }
  }
  encode_text(text.substr(start), out);
  return out;
}

void Tokenizer::encode_text(std::string_view text, std::vector<int>& out) const {
  std::vector<uint32_t> s = decode_utf8(text);
  if (nfc_) s = nfc(s);
  std::string word;
  auto emit = [&](size_t b, size_t e) {
    word.clear();
    for (size_t i = b; i < e; ++i) append_utf8(word, s[i]);
    bpe(word, out);
  };
  auto run_regex = [&](size_t b, size_t e) {
    while (b < e) {
      size_t next = match(s, b, e);
      emit(b, next);
      b = next;
    }
  };
  if (split_ == Split::Qwen) {
    run_regex(0, s.size());
    return;
  }
  // Digits are isolated first; the regex then sees each remaining piece on its own,
  // so its end-of-text lookahead fires at every digit boundary.
  size_t b = 0;
  for (size_t i = 0; i < s.size(); ++i) {
    if (!is_number(s[i])) continue;
    run_regex(b, i);
    emit(i, i + 1);
    b = i + 1;
  }
  run_regex(b, s.size());
}

// Hand-written matcher for the two split regexes. Returns the end of the match at i;
// alternatives are tried in the order the pattern lists them.
size_t Tokenizer::match(const std::vector<uint32_t>& s, size_t i, size_t end) const {
  const bool qwen = split_ == Split::Qwen;
  auto at = [&](size_t k) { return k < end ? s[k] : 0u; };
  auto other = [&](size_t k) {  // [^\s\p{L}\p{N}]
    return k < end && !is_space(s[k]) && !is_letter(s[k]) && !is_number(s[k]);
  };
  auto newline = [](uint32_t c) { return c == '\r' || c == '\n'; };
  const uint32_t c = s[i];

  if (c == '\'') {
    auto low = [&](size_t k) {
      uint32_t v = at(k);
      return qwen && v >= 'A' && v <= 'Z' ? v + 32 : v;
    };
    uint32_t a = low(i + 1), b = low(i + 2);
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return i + 2;
    if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
  }

  size_t k = i;  // letters, with one optional leading character
  if (qwen ? (!newline(c) && !is_letter(c) && !is_number(c)) : c == ' ') ++k;
  if (k < end && is_letter(s[k])) {
    while (k < end && is_letter(s[k])) ++k;
    return k;
  }

  if (is_number(c)) return i + 1;

  k = i + (c == ' ');  // punctuation and symbols
  if (other(k)) {
    while (other(k)) ++k;
    if (qwen)
      while (k < end && newline(s[k])) ++k;
    return k;
  }

  size_t e = i;  // whitespace
  while (e < end && is_space(s[e])) ++e;
  if (qwen)
    for (size_t j = e; j > i; --j)
      if (newline(s[j - 1])) return j;
  if (e < end && e - i > 1) return e - 1;  // \s+(?!\S) leaves one for the next word
  return e;
}

// Lowest-rank-first merging over a linked list with a heap: O(n log n), so a long
// unbroken run of characters cannot stall the server.
void Tokenizer::bpe(std::string_view word, std::vector<int>& out) const {
  struct Node { int id, prev, next; };
  std::vector<Node> n;
  n.reserve(word.size());
  for (char ch : word) {
    int id = byte_id_[uint8_t(ch)];
    if (id >= 0) n.push_back({id, int(n.size()) - 1, int(n.size()) + 1});
  }
  if (n.empty()) return;
  n.back().next = -1;

  using Item = std::tuple<int, int, int, int>;  // rank, left index, left id, right id
  std::priority_queue<Item, std::vector<Item>, std::greater<>> heap;
  auto push = [&](int i) {
    if (i < 0 || n[i].next < 0) return;
    int a = n[i].id, b = n[n[i].next].id;
    if (auto it = merges_.find(pair_key(a, b)); it != merges_.end())
      heap.emplace(it->second.rank, i, a, b);
  };
  for (int i = 0; i < int(n.size()); ++i) push(i);
  while (!heap.empty()) {
    auto [rank, i, a, b] = heap.top();
    heap.pop();
    int j = n[i].next;
    if (n[i].id != a || j < 0 || n[j].id != b) continue;  // stale entry
    n[i].id = merges_.at(pair_key(a, b)).id;
    n[i].next = n[j].next;
    n[j].id = -1;
    if (n[i].next >= 0) n[n[i].next].prev = i;
    push(n[i].prev);
    push(i);
  }
  for (int i = 0; i >= 0; i = n[i].next) out.push_back(n[i].id);
}

std::string Tokenizer::decode(int id, bool skip_special) const {
  if (id < 0 || size_t(id) >= id_to_bytes_.size() || (skip_special && special_[id])) return {};
  return id_to_bytes_[id];
}

std::string Tokenizer::decode(const std::vector<int>& ids, bool skip_special) const {
  std::string out;
  for (int id : ids) out += decode(id, skip_special);
  return out;
}

}  // namespace kiln
