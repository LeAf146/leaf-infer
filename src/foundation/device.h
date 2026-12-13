#pragma once

#include <cstdint>

namespace leaf {

enum class Backend : std::uint8_t { CPU, CUDA };

struct Device {
    Backend backend = Backend::CPU;
    int index = -1; // CPU has no ordinal; CUDA uses a nonnegative local ordinal.

    friend constexpr bool operator==(const Device&, const Device&) = default;
};

} // namespace leaf
