#pragma once

#include <string>
#include <string_view>

namespace leaf::byte_level {

// The fixed GPT-2/Qwen3 ByteLevel alphabet, applied to pre-split input.
[[nodiscard]] char32_t symbol(unsigned char byte) noexcept;
[[nodiscard]] std::string encode(std::string_view bytes);

// Inverts only ByteLevel alphabet symbols; the result can be partial UTF-8.
// A tokenizer must assemble all bytes before rendering them as text.
[[nodiscard]] std::string decode(std::string_view symbols);

} // namespace leaf::byte_level
