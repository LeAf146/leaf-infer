#pragma once

#include "dtype.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace leaf::safetensors {

class ParseError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct TensorView {
    DType dtype;
    std::vector<std::int64_t> shape;
    std::span<const std::byte> bytes;
};

struct Archive {
    std::map<std::string, TensorView, std::less<>> tensors;
    std::map<std::string, std::string, std::less<>> metadata;
};

// Owns names, shapes and metadata, but borrows tensor bytes from file.
// Supports the floating-point dtypes needed by the first release.
[[nodiscard]] Archive parse(std::span<const std::byte> file);

// Explicit opt-in to I8 storage. Checks container and version, not model layout.
[[nodiscard]] Archive parse_w8(std::span<const std::byte> file);
// W4 stores two signed nibbles per U8. Logical K is supplied by the model.
[[nodiscard]] Archive parse_w4(std::span<const std::byte> file);

} // namespace leaf::safetensors
