#include "unicode.h"

#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace unicode = leaf::unicode;
namespace {
std::string codepoints(std::string_view text) {
    std::string result;
    for (std::size_t pos = text.find_first_not_of(' '); pos != text.npos;) {
        unsigned cp{};
        const auto start = text.data() + pos;
        const auto end = text.data() + text.size();
        const auto [p, ec] = std::from_chars(start, end, cp, 16);
        if (ec != std::errc{}) throw std::runtime_error("invalid normalization vector");
        unicode::append_utf8(result, cp);
        pos = text.find_first_not_of(' ', static_cast<std::size_t>(p - text.data()));
    }
    return result;
}

bool vectors(const char* path) {
    std::ifstream input(path);
    if (!input) return false;
    std::size_t line_no = 0, count = 0;
    for (std::string line; std::getline(input, line);) {
        ++line_no;
        if (line.empty() || line[0] == '#' || line[0] == '@' || line[0] == '\r') continue;
        std::string c[5];
        std::size_t start = 0;
        for (auto& field : c) {
            const auto end = line.find(';', start);
            if (end == line.npos) return false;
            field = codepoints(std::string_view(line).substr(start, end - start));
            start = end + 1;
        }
        if (unicode::normalize_nfc(c[0]) != c[1] || unicode::normalize_nfc(c[1]) != c[1] ||
            unicode::normalize_nfc(c[2]) != c[1] || unicode::normalize_nfc(c[3]) != c[3] ||
            unicode::normalize_nfc(c[4]) != c[3]) {
            std::cerr << "NFC mismatch on vector line " << line_no << '\n';
            return false;
        }
        ++count;
    }
    std::cout << "Checked " << count << " normalization vectors\n";
    return input.eof() && count != 0;
}
} // namespace

int main(int argc, char** argv) {
    if (unicode::normalize_nfc("e\u0301") != "\u00e9" ||
        unicode::normalize_nfc("\u1100\u1161\u11a8") != "\uac01" ||
        unicode::normalize_nfc("\u212b") != "\u00c5" ||
        unicode::normalize_nfc("\u0301\u0327") != "\u0327\u0301" ||
        unicode::normalize_nfc("A\u0305\u0301") != "A\u0305\u0301" ||
        unicode::normalize_nfc("\u0958") != "\u0915\u093c" ||
        unicode::normalize_nfc("\ufb01") != "\ufb01" ||
        unicode::normalize_nfc(std::string_view("a\0b", 3)) != std::string("a\0b", 3) ||
        !unicode::is_letter(U'汉') || !unicode::is_number(U'Ⅻ') ||
        !unicode::is_white_space(U'\u0085') || unicode::is_white_space(U'\u001c') ||
        unicode::is_number(U'a') || unicode::is_letter(U'1')) return 1;

    for (const std::string_view invalid : {"\x80", "\xc0\x80", "\xe0\x80\x80", "\xed\xa0\x80",
                                            "\xf4\x90\x80\x80", "\xf0\x9f\x98", "\xe2x\x80"}) {
        std::size_t offset = 0;
        try {
            (void)unicode::read_utf8(invalid, offset);
            return 1;
        } catch (const unicode::Utf8Error& error) {
            if (offset != 0 || error.offset() >= invalid.size()) return 1;
        }
    }
    std::string text;
    for (const auto cp : {U'\x00', U'\x7f', U'\x80', U'\u0800', U'\U00010000', U'\U0010ffff'}) {
        unicode::append_utf8(text, cp);
    }
    std::size_t offset = 0;
    for (const auto cp : {U'\x00', U'\x7f', U'\x80', U'\u0800', U'\U00010000', U'\U0010ffff'}) {
        if (unicode::read_utf8(text, offset) != cp) return 1;
    }
    if (offset != text.size() || (argc == 2 && !vectors(argv[1]))) return 1;
}
