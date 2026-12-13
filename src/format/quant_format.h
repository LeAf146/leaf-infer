#pragma once

#include "safetensors.h"

#include <string_view>

namespace leaf::quant {

inline constexpr std::string_view w8_format = "w8a16-sym-k128-f32-v1";
inline constexpr std::int64_t group_size = 128;
inline constexpr std::string_view w4_format = "w4a16-sym-k32-lo-f32-v1";
inline constexpr std::string_view w4_ls3_format = "w4a16-sym-k32-lo-f32-ls3-v1";
inline constexpr std::int64_t w4_group_size = 32;

// Views borrow the same archive as the unquantized weights. Each output row
// starts a new set of K groups. The last group is stored without padding.
struct W8Matrix {
    const safetensors::TensorView& codes;
    const safetensors::TensorView& scales;
};

// Physical codes are [N, ceil(K/2)] U8. Every row starts at a byte
// boundary, low nibble first; a spare high nibble must be zero.
struct W4Matrix {
    const safetensors::TensorView& codes;
    const safetensors::TensorView& scales;
    std::int64_t columns;
};

void check_w8_metadata(const safetensors::Archive& archive);
void check_w4_metadata(const safetensors::Archive& archive);
void validate(W4Matrix matrix);
void validate(W8Matrix matrix);

// Host reference only; accepts unaligned little-endian safetensors data.
[[nodiscard]] std::vector<float> dequantize(W8Matrix matrix);
[[nodiscard]] std::vector<float> dequantize(W4Matrix matrix);

} // namespace leaf::quant
