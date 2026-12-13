#include "safetensors.h"

#include <algorithm>
#include <cstdlib>
#include <utility>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t* data, std::size_t size) {
    if (size > 4096) return 0;
    const auto input = size == 0 ? std::span<const std::byte>{} :
        std::as_bytes(std::span<const std::uint8_t>(data, size));
    try {
        const auto archive = leaf::safetensors::parse(input);
        if (input.size() < 8) std::abort();
        // Decode the length independently and check the returned views, not just
        // that malformed inputs fail cleanly.
        std::uint64_t header_size = 0;
        for (std::size_t i = 8; i > 0; --i) {
            header_size = (header_size << 8) | std::to_integer<unsigned>(input[i - 1]);
        }
        if (header_size > input.size() - 8) std::abort();
        const auto payload = input.subspan(8 + static_cast<std::size_t>(header_size));
        const auto base = reinterpret_cast<std::uintptr_t>(payload.data());
        std::vector<std::pair<std::size_t, std::size_t>> intervals;
        for (const auto& [name, view] : archive.tensors) {
            const auto address = reinterpret_cast<std::uintptr_t>(view.bytes.data());
            if (address < base || address - base > payload.size()) std::abort();
            const auto offset = static_cast<std::size_t>(address - base);
            if (view.bytes.size() > payload.size() - offset ||
                view.bytes.size() != leaf::tensor_byte_size(view.dtype, view.shape)) std::abort();
            intervals.emplace_back(offset, offset + view.bytes.size());
        }
        std::ranges::sort(intervals);
        std::size_t cursor = 0;
        for (const auto& [begin, end] : intervals) {
            if (begin != cursor) std::abort();
            cursor = end;
        }
        if (cursor != payload.size()) std::abort();
    } catch (const leaf::safetensors::ParseError&) {
        // Expected for malformed or unsupported archives.
    }
    return 0;
}
