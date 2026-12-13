#include "json.h"
#include "mapped_file.h"
#include "qwen3_pretoken.h"
#include "unicode.h"

#include <iostream>

namespace {
std::vector<std::string_view> split(std::string_view text) {
    auto pieces = leaf::qwen3_pretokenize(text);
    std::size_t offset = 0;
    for (const auto piece : pieces) {
        if (piece.empty() || piece.data() != text.data() + offset) {
            throw std::runtime_error("pieces must be nonempty and contiguous");
        }
        offset += piece.size();
    }
    if (offset != text.size()) throw std::runtime_error("pieces do not cover the input");
    return pieces;
}

bool fixture(const char* path) {
    const leaf::MappedFile file(path);
    const auto bytes = file.bytes();
    if (bytes.empty()) return false;
    const auto json = leaf::json::parse({reinterpret_cast<const char*>(bytes.data()), bytes.size()});
    using leaf::json::Value;
    const auto& cases = std::get<Value::Array>(json.data);
    std::size_t count = 0;
    for (const auto& entry : cases) {
        ++count;
        const auto& pair = std::get<Value::Array>(entry.data);
        const auto normalized = leaf::unicode::normalize_nfc(std::get<std::string>(pair.at(0).data));
        const auto actual = split(normalized);
        std::vector<std::string_view> expected;
        for (const auto& piece : std::get<Value::Array>(pair.at(1).data)) {
            expected.push_back(std::get<std::string>(piece.data));
        }
        if (actual != expected) {
            std::cerr << "pretoken mismatch in reference case " << count << '\n';
            return false;
        }
    }
    std::cout << "Checked " << count << " reference pretokenization cases\n";
    return count != 0;
}
} // namespace

int main(int argc, char** argv) {
    using Views = std::vector<std::string_view>;
    if (!split("").empty() ||
        split("we'RE  hello\t世界42!?\r\n  ") != Views{"we", "'RE", " ", " hello", "\t世界", "4", "2", "!?\r\n", "  "} ||
        split("'ſomething") != Views{"'ſ", "omething"} ||
        split("👩‍💻X é²Ⅻ") != Views{"👩‍💻", "X", " é", "²", "Ⅻ"} ||
        split("a \t\r \n \tB") != Views{"a", " \t\r \n", " ", "\tB"} ||
        split("\r\n a  !  ") != Views{"\r\n", " a", " ", " !", "  "} ||
        split(std::string_view("a\0b", 3)) != Views{"a", std::string_view("\0b", 2)}) return 1;
    bool invalid = false;
    try { (void)split("hello\xc0\x80"); }
    catch (const leaf::unicode::Utf8Error&) { invalid = true; }
    if (!invalid || (argc == 2 && !fixture(argv[1]))) return 1;
}
