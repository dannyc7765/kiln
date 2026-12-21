#include "json.h"

#include <charconv>
#include <cmath>
#include <cstdio>

namespace kiln {

void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) {
    out += char(cp);
  } else if (cp < 0x800) {
    out += char(0xC0 | cp >> 6);
    out += char(0x80 | (cp & 63));
  } else if (cp < 0x10000) {
    out += char(0xE0 | cp >> 12);
    out += char(0x80 | (cp >> 6 & 63));
    out += char(0x80 | (cp & 63));
  } else {
    out += char(0xF0 | cp >> 18);
    out += char(0x80 | (cp >> 12 & 63));
    out += char(0x80 | (cp >> 6 & 63));
    out += char(0x80 | (cp & 63));
  }
}

class JsonParser {
 public:
  explicit JsonParser(std::string_view s) : p_(s.data()), begin_(p_), end_(p_ + s.size()) {}

  Json document() {
    Json v = value(0);
    ws();
    if (p_ != end_) fail("trailing characters");
    return v;
  }

 private:
  static constexpr int kMaxDepth = 64;

  [[noreturn]] void fail(const char* msg) const {
    throw std::runtime_error("json: " + std::string(msg) + " at byte " +
                             std::to_string(p_ - begin_));
  }
  void ws() {
    while (p_ != end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
  }
  bool eat(char c) {
    ws();
    if (p_ == end_ || *p_ != c) return false;
    ++p_;
    return true;
  }
  void expect(char c, const char* msg) {
    if (!eat(c)) fail(msg);
  }
  bool literal(std::string_view word) {
    if (size_t(end_ - p_) < word.size() || std::string_view(p_, word.size()) != word) return false;
    p_ += word.size();
    return true;
  }

  Json value(int depth) {
    if (depth > kMaxDepth) fail("nested too deeply");
    ws();
    if (p_ == end_) fail("unexpected end");
    Json v;
    switch (*p_) {
      case '{': {
        ++p_;
        v.type_ = Json::Type::Object;
        if (eat('}')) return v;
        do {
          ws();
          std::string key = string();
          expect(':', "expected ':'");
          v.obj_.emplace_back(std::move(key), value(depth + 1));
        } while (eat(','));
        expect('}', "expected '}'");
        return v;
      }
      case '[': {
        ++p_;
        v.type_ = Json::Type::Array;
        if (eat(']')) return v;
        do v.arr_.push_back(value(depth + 1));
        while (eat(','));
        expect(']', "expected ']'");
        return v;
      }
      case '"':
        v.type_ = Json::Type::String;
        v.str_ = string();
        return v;
      case 't':
      case 'f':
        v.type_ = Json::Type::Bool;
        v.num_ = *p_ == 't';
        if (!literal(*p_ == 't' ? "true" : "false")) fail("bad literal");
        return v;
      case 'n':
        if (!literal("null")) fail("bad literal");
        return v;
      default: {
        // from_chars also accepts "inf" and "nan", which JSON does not.
        if (*p_ != '-' && (*p_ < '0' || *p_ > '9')) fail("unexpected character");
        v.type_ = Json::Type::Number;
        auto [next, ec] = std::from_chars(p_, end_, v.num_);
        if (ec != std::errc() || !std::isfinite(v.num_)) fail("bad number");
        p_ = next;
        return v;
      }
    }
  }

  uint32_t hex4() {
    if (end_ - p_ < 4) fail("bad \\u escape");
    uint32_t v = 0;
    auto [next, ec] = std::from_chars(p_, p_ + 4, v, 16);
    if (ec != std::errc() || next != p_ + 4) fail("bad \\u escape");
    p_ = next;
    return v;
  }

  std::string string() {
    if (p_ == end_ || *p_ != '"') fail("expected string");
    ++p_;
    std::string out;
    for (;;) {
      const char* run = p_;
      while (p_ != end_ && *p_ != '"' && *p_ != '\\' && uint8_t(*p_) >= 0x20) ++p_;
      out.append(run, p_);
      if (p_ == end_) fail("unterminated string");
      if (*p_ == '"') {
        ++p_;
        return out;
      }
      if (*p_ != '\\') fail("control character in string");
      if (++p_ == end_) fail("unterminated string");
      switch (char c = *p_++) {
        case '"': case '\\': case '/': out += c; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
          uint32_t cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00 && end_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
            const char* save = p_;
            p_ += 2;
            uint32_t lo = hex4();
            if (lo >= 0xDC00 && lo < 0xE000) cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            else p_ = save;
          }
          if (cp >= 0xD800 && cp < 0xE000) cp = 0xFFFD;  // lone surrogate
          append_utf8(out, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
  }

  const char *p_, *begin_, *end_;
};

Json Json::parse(std::string_view text) { return JsonParser(text).document(); }

int64_t Json::integer() const {
  double d = number();
  if (d != std::floor(d) || std::fabs(d) > 9007199254740992.0)
    throw std::runtime_error("json: expected integer");
  return int64_t(d);
}

const Json* Json::find(std::string_view key) const {
  need(Type::Object, "object");
  for (const Member& m : obj_)
    if (m.first == key) return &m.second;
  return nullptr;
}

const Json& Json::at(std::string_view key) const {
  if (const Json* v = find(key)) return *v;
  throw std::runtime_error("json: missing key '" + std::string(key) + "'");
}

std::string Json::quote(std::string_view s) {
  std::string out = "\"";
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (uint8_t(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof buf, "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out + '"';
}

}  // namespace kiln
