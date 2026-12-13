#include "json.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string_view>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    constexpr leaf::json::Limits limits{.max_bytes = 4096, .max_nodes = 1024, .max_depth = 32};
    const auto input = size == 0 ? std::string_view{} :
        std::string_view(reinterpret_cast<const char*>(data), size);
    try {
        (void)leaf::json::parse(input, limits);
    } catch (const leaf::json::ParseError& error) {
        if (error.offset() > input.size()) std::abort();
    }
    return 0;
}
