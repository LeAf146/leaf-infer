#include "quant_format.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>

namespace leaf::quant {
namespace {
float scale_at(const safetensors::TensorView& scales, std::size_t i) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    float scale;
    std::memcpy(&scale, scales.bytes.data() + i * sizeof(float), sizeof(float));
    return scale;
}

void check_scales(const safetensors::TensorView& scales, std::int64_t rows, std::int64_t groups, float limit) {
    if (scales.dtype != DType::F32 || scales.shape.size() != 2 || scales.shape[0] != rows ||
        scales.shape[1] != groups || scales.bytes.size() != tensor_byte_size(scales.dtype, scales.shape))
        throw safetensors::ParseError("invalid quantized scale matrix");
    for (std::size_t i = 0; i < scales.bytes.size() / sizeof(float); ++i) {
        const auto scale = scale_at(scales, i);
        if (!(scale > 0) || !std::isfinite(scale * limit))
            throw safetensors::ParseError("invalid quantized scale value");
    }
}
} // namespace

void check_w8_metadata(const safetensors::Archive& archive) {
    const auto it = archive.metadata.find("leaf_quant");
    if (archive.metadata.size() != 1 || it == archive.metadata.end() || it->second != w8_format)
        throw safetensors::ParseError("expected leaf W8A16 symmetric K128 v1 metadata");
}

void check_w4_metadata(const safetensors::Archive& archive) {
    const auto it = archive.metadata.find("leaf_quant");
    if (archive.metadata.size() != 1 || it == archive.metadata.end() ||
        (it->second != w4_format && it->second != w4_ls3_format))
        throw safetensors::ParseError("expected leaf W4A16 symmetric K32 low-nibble-first v1 metadata");
}

void validate(W8Matrix matrix) {
    const auto& [codes, scales] = matrix;
    if (codes.dtype != DType::I8 || codes.shape.size() != 2 || codes.shape[0] <= 0 || codes.shape[1] <= 0 ||
        codes.bytes.size() != tensor_byte_size(codes.dtype, codes.shape))
        throw safetensors::ParseError("invalid W8 code matrix");
    const auto groups = 1 + (codes.shape[1] - 1) / group_size;
    check_scales(scales, codes.shape[0], groups, 127.0F);
    if (std::ranges::find(codes.bytes, std::byte{0x80}) != codes.bytes.end())
        throw safetensors::ParseError("-128 is not a symmetric W8 code");
}

void validate(W4Matrix matrix) {
    const auto& [codes, scales, k] = matrix;
    if (k <= 0 || codes.dtype != DType::U8 || codes.shape.size() != 2 || codes.shape[0] <= 0 ||
        codes.shape[1] != 1 + (k - 1) / 2 || codes.bytes.size() != tensor_byte_size(codes.dtype, codes.shape))
        throw safetensors::ParseError("invalid W4 packed matrix");
    check_scales(scales, codes.shape[0], 1 + (k - 1) / w4_group_size, 7.0F);
    for (const auto byte : codes.bytes) {
        const auto raw = std::to_integer<unsigned>(byte);
        if ((raw & 15U) == 8 || (raw >> 4) == 8)
            throw safetensors::ParseError("-8 is not a symmetric W4 code");
    }
    if (k % 2) {
        const auto stride = static_cast<std::size_t>(codes.shape[1]);
        for (std::size_t row = 0; row < codes.bytes.size(); row += stride)
            if ((codes.bytes[row + stride - 1] & std::byte{0xf0}) != std::byte{})
                throw safetensors::ParseError("nonzero W4 row padding");
    }
}

std::vector<float> dequantize(W8Matrix matrix) {
    validate(matrix);
    const auto& [codes, scales] = matrix;
    const auto k = static_cast<std::size_t>(codes.shape[1]);
    std::vector<float> result(codes.bytes.size());
    std::size_t index = 0;
    for (std::size_t row = 0; row < result.size(); row += k) {
        for (std::size_t start = row; start < row + k;) {
            const auto scale = scale_at(scales, index++);
            const auto n = std::min<std::size_t>(group_size, row + k - start);
            for (std::size_t j = 0; j < n; ++j) {
                const int raw = std::to_integer<int>(codes.bytes[start + j]);
                result[start + j] = static_cast<float>(raw < 128 ? raw : raw - 256) * scale;
            }
            start += n;
        }
    }
    return result;
}

std::vector<float> dequantize(W4Matrix matrix) {
    validate(matrix);
    const auto& [codes, scales, columns] = matrix;
    const auto k = static_cast<std::size_t>(columns);
    const auto stride = static_cast<std::size_t>(codes.shape[1]);
    const auto groups = static_cast<std::size_t>(scales.shape[1]);
    const auto n = static_cast<std::size_t>(codes.shape[0]);
    std::vector<float> result(checked_multiply(n, k));
    for (std::size_t row = 0; row < n; ++row) {
        for (std::size_t col = 0; col < k; ++col) {
            const auto byte = std::to_integer<int>(codes.bytes[row * stride + col / 2]);
            const int code = col % 2 ? byte >> 4 : byte & 15;
            const auto scale = scale_at(scales, row * groups + col / w4_group_size);
            result[row * k + col] = static_cast<float>(code < 8 ? code : code - 16) * scale;
        }
    }
    return result;
}
} // namespace leaf::quant
