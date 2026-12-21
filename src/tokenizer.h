// Byte-level BPE tokenizer loaded from a Hugging Face tokenizer.json.
#pragma once
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace kiln {

class Tokenizer {
 public:
  explicit Tokenizer(const std::string& path);

  // Added tokens such as <|im_start|> are matched in the text unless
  // parse_special is false, which untrusted input should use.
  std::vector<int> encode(std::string_view text, bool parse_special = true) const;
  std::string decode(int id, bool skip_special = false) const;  // raw bytes
  std::string decode(const std::vector<int>& ids, bool skip_special = false) const;
  int token_id(std::string_view token) const;  // -1 if absent
  size_t size() const { return id_to_bytes_.size(); }

 private:
  // The two pre-tokenization rules in use by the supported models.
  enum class Split { Gpt2Digits, Qwen };
  struct Merge { int rank, id; };

  void encode_text(std::string_view text, std::vector<int>& out) const;
  size_t match(const std::vector<uint32_t>& s, size_t i, size_t end) const;
  void bpe(std::string_view word, std::vector<int>& out) const;

  Split split_;
  bool nfc_ = false;
  std::vector<std::string> id_to_bytes_;
  std::vector<bool> special_;
  std::unordered_map<std::string, int> token_to_id_;
  std::unordered_map<uint64_t, Merge> merges_;  // (left id, right id) -> result
  std::vector<std::pair<std::string, int>> added_;
  int byte_id_[256];
};

}  // namespace kiln
