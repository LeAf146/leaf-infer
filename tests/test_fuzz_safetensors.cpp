#include <cstddef>
#include <cstdint>
#include <random>
#include <string_view>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t*, std::size_t);

namespace {
using Bytes = std::vector<std::uint8_t>;

Bytes container(const Bytes& header, std::size_t payload_size) {
    Bytes out;
    out.reserve(8 + header.size() + payload_size);
    const auto length = static_cast<std::uint64_t>(header.size());
    for (unsigned i = 0; i < 8; ++i) out.push_back(static_cast<std::uint8_t>(length >> (i * 8)));
    out.insert(out.end(), header.begin(), header.end());
    out.resize(out.size() + payload_size, 0x5a);
    return out;
}

void mutate(Bytes& input, std::mt19937& rng) {
    const auto pos = rng() % (input.size() + 1);
    const auto byte = static_cast<std::uint8_t>(rng());
    const auto op = rng() % 3;
    if (pos == input.size() || op == 0) input.insert(input.begin() + pos, byte);
    else if (op == 1) input.erase(input.begin() + pos);
    else input[pos] = byte;
}

void run(const Bytes& bytes) { LLVMFuzzerTestOneInput(bytes.data(), bytes.size()); }
} // namespace

int main() {
    struct Seed { std::string_view header; std::size_t payload; };
    constexpr Seed seeds[] = {
        {"{}", 0},
        {R"({"x":{"dtype":"F32","shape":[],"data_offsets":[0,4]}})", 4},
        {R"({"z":{"dtype":"F16","shape":[0],"data_offsets":[0,0]},"x":{"dtype":"BF16","shape":[1],"data_offsets":[0,2]}})", 2},
        {R"({"x":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},"y":{"dtype":"F32","shape":[],"data_offsets":[4,8]},"__metadata__":{"format":"pt"}} )", 8},
        {R"({"x":{"dtype":"F32","shape":[9223372036854775807,8],"data_offsets":[0,0]}})", 0},
    };
    std::mt19937 rng(0x5afe);
    for (const auto& seed : seeds) {
        const Bytes header(seed.header.begin(), seed.header.end());
        const auto original = container(header, seed.payload);
        for (std::size_t n = 0; n <= original.size(); ++n) {
            LLVMFuzzerTestOneInput(original.data(), n);
        }
        for (int i = 0; i < 2048; ++i) {
            auto raw = original;
            mutate(raw, rng);
            run(raw);
            auto changed = header;
            mutate(changed, rng);
            run(container(changed, i % 2 == 0 ? seed.payload : rng() % 16));
        }
    }
}
