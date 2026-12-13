#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string_view>
#include <vector>

extern "C" int LLVMFuzzerTestOneInput(const std::uint8_t*, std::size_t);

int main() {
    constexpr std::string_view seeds[] = {
        "", "null", "[true,false,-1,1.25e2]", R"({"x":1,"\u0078":2})",
        R"({"unicode":"汉\uD83D\uDE00","nested":[[],{}]})",
        "\"\xf4\x8f\xbf\xbf\"", "\"\xe0\x80\x80\"", "18446744073709551615",
    };
    std::mt19937 rng(0x1eaf);
    for (const auto seed : seeds) {
        const std::vector<std::uint8_t> original(seed.begin(), seed.end());
        for (std::size_t n = 0; n <= original.size(); ++n) {
            LLVMFuzzerTestOneInput(original.data(), n);
        }
        for (int i = 0; i < 2048; ++i) {
            auto input = original;
            const unsigned edits = 1 + rng() % 8;
            for (unsigned j = 0; j < edits; ++j) {
                const auto pos = rng() % (input.size() + 1);
                const auto byte = static_cast<std::uint8_t>(rng());
                const auto operation = rng() % 3;
                if (pos == input.size() || operation == 0) {
                    input.insert(input.begin() + pos, byte);
                } else if (operation == 1) {
                    input.erase(input.begin() + pos);
                } else {
                    input[pos] = byte;
                }
            }
            LLVMFuzzerTestOneInput(input.data(), input.size());
        }
    }
    std::vector<std::uint8_t> at_limit(4097, ' ');
    at_limit[0] = '0';
    LLVMFuzzerTestOneInput(at_limit.data(), at_limit.size() - 1);
    LLVMFuzzerTestOneInput(at_limit.data(), at_limit.size());
    std::vector<std::uint8_t> nested(66, ']');
    std::fill_n(nested.begin(), 33, '[');
    LLVMFuzzerTestOneInput(nested.data(), nested.size());
}
