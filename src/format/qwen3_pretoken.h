#pragma once

#include <string_view>
#include <vector>

namespace leaf {

inline constexpr std::string_view qwen3_pretoken_pattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

// Applies Qwen3's isolated Split to one NFC-normalized ordinary segment.
// Output views borrow the input, partition it, and are never empty.
[[nodiscard]] std::vector<std::string_view> qwen3_pretokenize(std::string_view input);

} // namespace leaf
