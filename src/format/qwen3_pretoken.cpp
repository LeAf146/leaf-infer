#include "qwen3_pretoken.h"

#include "unicode.h"

#include <cstddef>

namespace leaf {
namespace {
struct Scalar {
    char32_t cp;
    std::size_t offset;
    bool letter, number, space;

    [[nodiscard]] bool newline() const { return cp == U'\r' || cp == U'\n'; }
    [[nodiscard]] bool symbol() const { return !space && !letter && !number; }
};

char32_t fold_contraction(char32_t cp) {
    // Of the ASCII contraction letters, only s has an additional non-ASCII
    // member of its Unicode simple case-folding equivalence class.
    if (cp == U'\u017f') return U's';
    return U'A' <= cp && cp <= U'Z' ? cp + (U'a' - U'A') : cp;
}

std::size_t match(const std::vector<Scalar>& chars, std::size_t pos) {
    const auto size = chars.size();
    const auto& first = chars[pos];
    if (first.cp == U'\'') {
        constexpr std::u32string_view suffixes[]{U"s", U"t", U"re", U"ve", U"m", U"ll", U"d"};
        for (auto suffix : suffixes) {
            if (suffix.size() > size - pos - 1) continue;
            std::size_t i = 0;
            while (i < suffix.size() && fold_contraction(chars[pos + 1 + i].cp) == suffix[i]) ++i;
            if (i == suffix.size()) return pos + 1 + i;
        }
    }

    // Greedy optional prefix for a following run of letters. It can be a mark,
    // symbol or whitespace, but cannot be CR/LF, a letter, or a number.
    auto end = pos;
    if (!first.letter && !first.number && !first.newline()) ++end;
    if (end < size && chars[end].letter) {
        do { ++end; } while (end < size && chars[end].letter);
        return end;
    }
    if (first.number) return pos + 1;

    end = pos + (first.cp == U' ');
    if (end < size && chars[end].symbol()) {
        do { ++end; } while (end < size && chars[end].symbol());
        while (end < size && chars[end].newline()) ++end;
        return end;
    }

    // \s*[\r\n]+ reaches the last CR/LF in this whitespace run. Otherwise
    // \s+(?!\S) keeps all trailing whitespace, or leaves the final scalar
    // before non-whitespace for the next match; \s+ is the fallback.
    end = pos;
    auto newline_end = pos;
    while (end < size && chars[end].space) {
        if (chars[end].newline()) newline_end = end + 1;
        ++end;
    }
    if (newline_end != pos) return newline_end;
    if (end == size || end == pos + 1) return end;
    return end - 1;
}
} // namespace

std::vector<std::string_view> qwen3_pretokenize(std::string_view input) {
    std::vector<Scalar> chars;
    for (std::size_t pos = 0; pos < input.size();) {
        const auto offset = pos;
        const auto cp = unicode::read_utf8(input, pos);
        chars.push_back({cp, offset, unicode::is_letter(cp), unicode::is_number(cp), unicode::is_white_space(cp)});
    }
    std::vector<std::string_view> pieces;
    for (std::size_t i = 0; i < chars.size();) {
        const auto end = match(chars, i);
        const auto end_byte = end == chars.size() ? input.size() : chars[end].offset;
        pieces.push_back(input.substr(chars[i].offset, end_byte - chars[i].offset));
        i = end;
    }
    return pieces;
}

} // namespace leaf
