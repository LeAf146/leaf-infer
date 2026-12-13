#pragma once

#include "tensor.h"

#include <algorithm>
#include <stdexcept>

namespace leaf::detail {
// Same-shape pointwise operations permit exact aliases but reject shifted
// output overlap, which would cause order dependence or cross-thread races.
inline std::size_t check_pointwise(const Tensor& a, const Tensor& b, const Tensor& y, Device device) {
    if (!std::ranges::equal(a.shape, b.shape) || !std::ranges::equal(a.shape, y.shape)) {
        throw std::invalid_argument("pointwise shape mismatch");
    }
    const auto bytes = tensor_byte_size(a.dtype, a.shape);
    if (!bytes) throw std::invalid_argument("empty pointwise tensor");
    for (const Tensor* t : {&a, &b, &y}) {
        if (t->device != device || t->dtype != a.dtype || t->quant || !t->data ||
            reinterpret_cast<std::uintptr_t>(t->data) % dtype_size(a.dtype) != 0) {
            throw std::invalid_argument("invalid pointwise tensor descriptor");
        }
    }
    const auto output = reinterpret_cast<std::uintptr_t>(y.data);
    for (const Tensor* t : {&a, &b}) {
        const auto input = reinterpret_cast<std::uintptr_t>(t->data);
        const auto distance = input < output ? output - input : input - output;
        if (distance != 0 && distance < bytes) throw std::invalid_argument("partial pointwise output overlap");
    }
    return bytes / dtype_size(a.dtype);
}
} // namespace leaf::detail
