#include "unicode.h"

#include <algorithm>
#include <utility>
#include <vector>

namespace leaf::unicode {
namespace {
struct PropertyRange { char32_t first, last; unsigned flags; };
struct Decomposition { char32_t scalar, first, second; };
struct Composition { char32_t first, second, result; };
#include "unicode_data.inc"

constexpr char32_t s_base = 0xac00, l_base = 0x1100, v_base = 0x1161, t_base = 0x11a7;
constexpr unsigned l_count = 19, v_count = 21, t_count = 28;
constexpr unsigned n_count = v_count * t_count, s_count = l_count * n_count;

bool is_scalar(char32_t cp) { return cp <= 0x10ffff && !(0xd800 <= cp && cp <= 0xdfff); }

unsigned properties(char32_t cp) noexcept {
    const auto it = std::ranges::lower_bound(property_ranges, cp, {}, &PropertyRange::last);
    return it != std::end(property_ranges) && it->first <= cp ? it->flags : 0;
}
unsigned combining_class(char32_t cp) noexcept { return properties(cp) >> 3; }

struct Scalar { char32_t cp; unsigned ccc; };

void decompose(char32_t cp, std::vector<Scalar>& out) {
    if (s_base <= cp && cp < s_base + s_count) {
        const auto i = cp - s_base;
        out.push_back({l_base + i / n_count, 0});
        out.push_back({v_base + (i % n_count) / t_count, 0});
        if (const auto tail = i % t_count; tail != 0) out.push_back({t_base + tail, 0});
        return;
    }
    const auto it = std::ranges::lower_bound(decompositions, cp, {}, &Decomposition::scalar);
    if (it == std::end(decompositions) || it->scalar != cp) {
        out.push_back({cp, combining_class(cp)});
        return;
    }
    decompose(it->first, out);
    if (it->second != 0) decompose(it->second, out);
}

char32_t compose(char32_t first, char32_t second) {
    if (l_base <= first && first < l_base + l_count && v_base <= second && second < v_base + v_count) {
        return s_base + ((first - l_base) * v_count + second - v_base) * t_count;
    }
    if (s_base <= first && first < s_base + s_count && (first - s_base) % t_count == 0 &&
        t_base < second && second < t_base + t_count) {
        return first + (second - t_base);
    }
    const auto pair = std::pair{first, second};
    const auto it = std::ranges::lower_bound(compositions, pair, {}, [](const Composition& entry) {
        return std::pair{entry.first, entry.second};
    });
    return it != std::end(compositions) && it->first == first && it->second == second ? it->result : 0;
}
} // namespace

Utf8Error::Utf8Error(std::size_t offset)
    : std::runtime_error("invalid UTF-8 at byte " + std::to_string(offset)), offset_(offset) {}

char32_t read_utf8(std::string_view input, std::size_t& offset) {
    if (offset >= input.size()) throw Utf8Error(offset);
    const auto first = static_cast<unsigned char>(input[offset]);
    if (first < 0x80) { ++offset; return first; }
    char32_t cp;
    char32_t minimum;
    std::size_t count;
    if (0xc2 <= first && first <= 0xdf) { cp = first & 0x1f; minimum = 0x80; count = 2; }
    else if (0xe0 <= first && first <= 0xef) { cp = first & 0xf; minimum = 0x800; count = 3; }
    else if (0xf0 <= first && first <= 0xf4) { cp = first & 7; minimum = 0x10000; count = 4; }
    else throw Utf8Error(offset);
    if (count > input.size() - offset) throw Utf8Error(offset);
    for (std::size_t i = 1; i < count; ++i) {
        const auto b = static_cast<unsigned char>(input[offset + i]);
        if ((b & 0xc0) != 0x80) throw Utf8Error(offset + i);
        cp = (cp << 6) | (b & 0x3f);
    }
    if (cp < minimum || !is_scalar(cp)) throw Utf8Error(offset);
    offset += count;
    return cp;
}

void append_utf8(std::string& output, char32_t cp) {
    if (!is_scalar(cp)) throw std::invalid_argument("not a Unicode scalar");
    const auto byte = [&](char32_t b) { output.push_back(static_cast<char>(b)); };
    if (cp <= 0x7f) { byte(cp); return; }
    if (cp <= 0x7ff) byte(0xc0 | (cp >> 6));
    else if (cp <= 0xffff) byte(0xe0 | (cp >> 12));
    else {
        byte(0xf0 | (cp >> 18));
        byte(0x80 | ((cp >> 12) & 0x3f));
    }
    if (cp > 0x7ff) byte(0x80 | ((cp >> 6) & 0x3f));
    byte(0x80 | (cp & 0x3f));
}

std::string normalize_nfc(std::string_view input) {
    if (std::ranges::all_of(input, [](unsigned char b) { return b < 0x80; })) return std::string(input);
    std::vector<Scalar> scalars;
    for (std::size_t pos = 0; pos < input.size();) decompose(read_utf8(input, pos), scalars);

    // Reorder only non-starters within their segment. Equal classes stay in input order.
    for (auto it = scalars.begin(); it != scalars.end();) {
        if (it->ccc == 0) { ++it; continue; }
        const auto end = std::find_if(it, scalars.end(), [](const Scalar& s) { return s.ccc == 0; });
        if (end - it > 1) std::stable_sort(it, end, [](const Scalar& a, const Scalar& b) { return a.ccc < b.ccc; });
        it = end;
    }
    std::size_t count = 0;
    std::size_t starter = scalars.size();
    unsigned previous_class = 0;
    for (const auto candidate : scalars) {
        if (starter < count && (previous_class == 0 || previous_class < candidate.ccc)) {
            if (const auto joined = compose(scalars[starter].cp, candidate.cp); joined != 0) {
                scalars[starter].cp = joined;
                continue;
            }
        }
        if (candidate.ccc == 0) starter = count;
        scalars[count++] = candidate;
        previous_class = candidate.ccc;
    }
    std::string result;
    result.reserve(input.size());
    for (std::size_t i = 0; i < count; ++i) append_utf8(result, scalars[i].cp);
    return result;
}

bool is_letter(char32_t cp) noexcept { return (properties(cp) & 1U) != 0; }
bool is_number(char32_t cp) noexcept { return (properties(cp) & 2U) != 0; }
bool is_white_space(char32_t cp) noexcept { return (properties(cp) & 4U) != 0; }

} // namespace leaf::unicode
