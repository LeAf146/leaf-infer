#pragma once

#include "tensor.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace leaf::detail {
struct NormShape { std::size_t rows, width; };

inline NormShape check_rms_norm(const Tensor& x, const Tensor& weight, const Tensor& y,
                                float epsilon, Device device) {
    if (!std::isfinite(epsilon) || epsilon <= 0 || x.shape.empty() ||
        weight.shape.size() != 1 || weight.shape[0] != x.shape.back() ||
        !std::ranges::equal(x.shape, y.shape)) {
        throw std::invalid_argument("invalid RMSNorm shape or epsilon");
    }
    const auto size = [](const Tensor& t, DType dtype, Device device) {
        if (t.device != device || t.dtype != dtype || t.quant || !t.data ||
            reinterpret_cast<std::uintptr_t>(t.data) % dtype_size(dtype) != 0) {
            throw std::invalid_argument("invalid RMSNorm tensor descriptor");
        }
        const auto bytes = tensor_byte_size(t.dtype, t.shape);
        if (!bytes) throw std::invalid_argument("empty RMSNorm tensor");
        return bytes;
    };
    const auto input_bytes = size(x, x.dtype, device);
    const auto weight_bytes = size(weight, x.dtype, device);
    (void)size(y, x.dtype, device);
    const auto overlap = [&](const Tensor& other, std::size_t bytes) {
        const auto a = reinterpret_cast<std::uintptr_t>(y.data);
        const auto b = reinterpret_cast<std::uintptr_t>(other.data);
        return a <= b ? b - a < input_bytes : a - b < bytes;
    };
    if ((x.data != y.data && overlap(x, input_bytes)) || overlap(weight, weight_bytes)) {
        throw std::invalid_argument("invalid RMSNorm output overlap");
    }
    return {input_bytes / weight_bytes, weight_bytes / dtype_size(x.dtype)};
}
} // namespace leaf::detail
