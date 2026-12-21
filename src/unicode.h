#pragma once
#include <cstdint>
#include <string_view>
#include <vector>

namespace kiln {

bool is_letter(uint32_t cp);  // \p{L}
bool is_number(uint32_t cp);  // \p{N}
bool is_space(uint32_t cp);   // White_Space

std::vector<uint32_t> decode_utf8(std::string_view s);  // invalid bytes become U+FFFD
std::vector<uint32_t> nfc(const std::vector<uint32_t>& in);

// Length of the longest prefix of s that does not end inside a UTF-8 sequence.
size_t complete_utf8_prefix(std::string_view s);

}  // namespace kiln
