#include "unicode.h"

#include <algorithm>
#include <iterator>

namespace kiln {
namespace {

struct CpRange { uint32_t lo, hi; };
struct CpClass { uint32_t cp; uint8_t ccc; };
struct CpDecomp { uint32_t cp, a, b; };
struct CpPair { uint32_t a, b, cp; };
#include "unicode_tables.inc"

template <size_t N>
bool in_ranges(const CpRange (&t)[N], uint32_t cp) {
  auto it = std::upper_bound(std::begin(t), std::end(t), cp,
                             [](uint32_t v, const CpRange& r) { return v < r.lo; });
  return it != std::begin(t) && cp <= std::prev(it)->hi;
}

uint8_t combining_class(uint32_t cp) {
  auto it = std::lower_bound(std::begin(kCombining), std::end(kCombining), cp,
                             [](const CpClass& e, uint32_t v) { return e.cp < v; });
  return it != std::end(kCombining) && it->cp == cp ? it->ccc : 0;
}

// Hangul syllables follow an arithmetic layout (Unicode standard, section 3.12).
constexpr uint32_t kS = 0xAC00, kL = 0x1100, kV = 0x1161, kT = 0x11A7;
constexpr uint32_t kLn = 19, kVn = 21, kTn = 28, kSn = kLn * kVn * kTn;

void decompose(uint32_t cp, std::vector<uint32_t>& out) {
  if (cp - kS < kSn) {
    uint32_t s = cp - kS;
    out.push_back(kL + s / (kVn * kTn));
    out.push_back(kV + s % (kVn * kTn) / kTn);
    if (s % kTn) out.push_back(kT + s % kTn);
    return;
  }
  auto it = std::lower_bound(std::begin(kDecompose), std::end(kDecompose), cp,
                             [](const CpDecomp& e, uint32_t v) { return e.cp < v; });
  if (it == std::end(kDecompose) || it->cp != cp) {
    out.push_back(cp);
    return;
  }
  decompose(it->a, out);
  if (it->b) decompose(it->b, out);
}

uint32_t compose(uint32_t a, uint32_t b) {  // 0 if the pair does not compose
  if (a - kL < kLn && b - kV < kVn) return kS + ((a - kL) * kVn + (b - kV)) * kTn;
  if (a - kS < kSn && (a - kS) % kTn == 0 && b - kT - 1 < kTn - 1) return a + (b - kT);
  auto it = std::lower_bound(std::begin(kCompose), std::end(kCompose), std::pair(a, b),
                             [](const CpPair& e, const std::pair<uint32_t, uint32_t>& v) {
                               return std::pair(e.a, e.b) < v;
                             });
  return it != std::end(kCompose) && it->a == a && it->b == b ? it->cp : 0;
}

}  // namespace

bool is_letter(uint32_t cp) {
  if (cp < 128) return (cp | 32) - 'a' < 26;
  return in_ranges(kLetter, cp);
}
bool is_number(uint32_t cp) {
  if (cp < 128) return cp - '0' < 10;
  return in_ranges(kNumber, cp);
}
bool is_space(uint32_t cp) {
  return (cp >= 9 && cp <= 13) || cp == 32 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
         (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F ||
         cp == 0x205F || cp == 0x3000;
}

std::vector<uint32_t> decode_utf8(std::string_view s) {
  std::vector<uint32_t> out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    uint8_t c = uint8_t(s[i]);
    if (c < 0x80) {
      out.push_back(c);
      ++i;
      continue;
    }
    int len = c >= 0xF0 && c < 0xF8 ? 4 : c >= 0xE0 && c < 0xF0 ? 3 : c >= 0xC0 && c < 0xE0 ? 2 : 0;
    uint32_t cp = len ? c & (0x7F >> len) : 0;
    bool ok = len && i + len <= s.size();
    for (int k = 1; ok && k < len; ++k) {
      uint8_t cc = uint8_t(s[i + k]);
      ok = (cc & 0xC0) == 0x80;
      cp = cp << 6 | (cc & 0x3F);
    }
    static constexpr uint32_t kMin[] = {0, 0, 0x80, 0x800, 0x10000};
    ok = ok && cp >= kMin[len] && cp <= 0x10FFFF && !(cp >= 0xD800 && cp < 0xE000);
    out.push_back(ok ? cp : 0xFFFD);
    i += ok ? len : 1;
  }
  return out;
}

std::vector<uint32_t> nfc(const std::vector<uint32_t>& in) {
  // Nothing below U+0300 is a combining mark or changes under NFC.
  if (std::all_of(in.begin(), in.end(), [](uint32_t c) { return c < 0x300; })) return in;
  std::vector<uint32_t> d;
  d.reserve(in.size());
  for (uint32_t cp : in) decompose(cp, d);

  for (size_t i = 0; i < d.size();) {  // canonical ordering of each run of marks
    if (!combining_class(d[i])) {
      ++i;
      continue;
    }
    size_t j = i;
    while (j < d.size() && combining_class(d[j])) ++j;
    std::stable_sort(d.begin() + i, d.begin() + j, [](uint32_t a, uint32_t b) {
      return combining_class(a) < combining_class(b);
    });
    i = j;
  }

  std::vector<uint32_t> out;
  out.reserve(d.size());
  constexpr size_t kNone = size_t(-1);
  size_t starter = kNone;
  int last_class = -1;  // class of the last mark kept after the starter, -1 if none
  for (uint32_t cp : d) {
    int cc = combining_class(cp);
    if (starter != kNone && last_class < (cc ? cc : 1) && !(cc == 0 && last_class >= 0)) {
      if (uint32_t c = compose(out[starter], cp)) {
        out[starter] = c;
        continue;
      }
    }
    if (cc == 0) {
      starter = out.size();
      last_class = -1;
    } else {
      last_class = cc;
    }
    out.push_back(cp);
  }
  return out;
}

size_t complete_utf8_prefix(std::string_view s) {
  for (size_t back = 1; back <= 3 && back <= s.size(); ++back) {
    uint8_t c = uint8_t(s[s.size() - back]);
    if ((c & 0xC0) == 0x80) continue;
    size_t need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
    return need > back ? s.size() - back : s.size();
  }
  return s.size();
}

}  // namespace kiln
