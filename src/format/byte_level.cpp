#include "byte_level.h"

#include "unicode.h"

#include <array>
#include <stdexcept>

namespace leaf::byte_level {
namespace {
constexpr std::size_t alphabet_size = 256;

constexpr auto make_forward() {
    std::array<char32_t, alphabet_size> result{};
    char32_t extra = 0x100;
    for (unsigned byte = 0; byte < result.size(); ++byte) {
        const bool direct = (0x21 <= byte && byte <= 0x7e) ||
            (0xa1 <= byte && byte <= 0xac) || (0xae <= byte && byte <= 0xff);
        result[byte] = direct ? static_cast<char32_t>(byte) : extra++;
    }
    return result;
}
constexpr auto forward = make_forward();
constexpr auto make_reverse() {
    std::array<int, 2 * alphabet_size> result{};
    result.fill(-1);
    for (unsigned byte = 0; byte < forward.size(); ++byte) result[forward[byte]] = static_cast<int>(byte);
    return result;
}
constexpr auto reverse = make_reverse();
} // namespace

char32_t symbol(unsigned char byte) noexcept { return forward[byte]; }

std::string encode(std::string_view bytes) {
    std::string result;
    result.reserve(bytes.size());
    for (const unsigned char byte : bytes) unicode::append_utf8(result, forward[byte]);
    return result;
}

std::string decode(std::string_view symbols) {
    std::string result;
    result.reserve(symbols.size());
    for (std::size_t pos = 0; pos < symbols.size();) {
        const auto cp = unicode::read_utf8(symbols, pos);
        if (cp >= reverse.size() || reverse[cp] < 0) {
            throw std::invalid_argument("symbol outside the ByteLevel alphabet");
        }
        result.push_back(static_cast<char>(reverse[cp]));
    }
    return result;
}

} // namespace leaf::byte_level
