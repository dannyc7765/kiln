// Minimal JSON reader: enough for config.json, tokenizer.json, safetensors headers
// and HTTP request bodies. Strict on structure, depth-limited, throws on bad input.
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kiln {

class Json {
 public:
  enum class Type { Null, Bool, Number, String, Array, Object };
  using Member = std::pair<std::string, Json>;

  static Json parse(std::string_view text);
  static std::string quote(std::string_view s);  // "..." with escapes

  Type type() const { return type_; }
  bool is_null() const { return type_ == Type::Null; }
  bool is_string() const { return type_ == Type::String; }
  bool is_array() const { return type_ == Type::Array; }
  bool is_object() const { return type_ == Type::Object; }
  bool is_number() const { return type_ == Type::Number; }

  bool boolean() const { need(Type::Bool, "bool"); return num_ != 0; }
  double number() const { need(Type::Number, "number"); return num_; }
  int64_t integer() const;
  const std::string& str() const { need(Type::String, "string"); return str_; }
  const std::vector<Json>& array() const { need(Type::Array, "array"); return arr_; }
  const std::vector<Member>& object() const { need(Type::Object, "object"); return obj_; }

  const Json* find(std::string_view key) const;     // nullptr if absent
  const Json& at(std::string_view key) const;       // throws if absent
  const Json* get(std::string_view key) const {     // nullptr if absent or null
    const Json* v = find(key);
    return v && !v->is_null() ? v : nullptr;
  }

 private:
  friend class JsonParser;
  void need(Type t, const char* what) const {
    if (type_ != t) throw std::runtime_error(std::string("json: expected ") + what);
  }
  Type type_ = Type::Null;
  double num_ = 0;
  std::string str_;
  std::vector<Json> arr_;
  std::vector<Member> obj_;
};

void append_utf8(std::string& out, uint32_t cp);

}  // namespace kiln
