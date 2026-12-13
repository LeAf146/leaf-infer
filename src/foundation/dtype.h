#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace leaf {

enum class DType : std::uint8_t { F32, F16, BF16, I32, I8, U8 };

[[nodiscard]] constexpr std::size_t dtype_size(DType dtype) {
    switch (dtype) {
    case DType::F32:
    case DType::I32: return 4;
    case DType::F16:
    case DType::BF16: return 2;
    case DType::I8:
    case DType::U8: return 1;
    }
    throw std::invalid_argument("unknown dtype");
}

[[nodiscard]] constexpr std::size_t checked_multiply(std::size_t a, std::size_t b) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error("size multiplication overflow");
    }
    return a * b;
}

[[nodiscard]] constexpr std::size_t element_count(std::span<const std::int64_t> shape) {
    bool empty = false;
    for (const auto dim : shape) {
        if (dim < 0) {
            throw std::invalid_argument("negative tensor dimension");
        }
        empty |= dim == 0;
    }
    if (empty) {
        return 0;
    }
    std::size_t count = 1; // An empty shape represents a scalar.
    for (const auto dim : shape) {
        if (!std::in_range<std::size_t>(dim)) {
            throw std::overflow_error("tensor dimension exceeds size_t");
        }
        count = checked_multiply(count, static_cast<std::size_t>(dim));
    }
    return count;
}

[[nodiscard]] constexpr std::size_t tensor_byte_size(DType dtype,
                                                     std::span<const std::int64_t> shape) {
    const auto width = dtype_size(dtype);
    return checked_multiply(element_count(shape), width);
}

} // namespace leaf
