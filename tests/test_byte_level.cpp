#include "byte_level.h"

#include "json.h"
#include "mapped_file.h"
#include "unicode.h"

#include <iostream>
#include <set>

namespace {
bool reference(const char* path) {
    const leaf::MappedFile file(path);
    const auto bytes = file.bytes();
    if (bytes.empty()) return false;
    const auto doc = leaf::json::parse({reinterpret_cast<const char*>(bytes.data()), bytes.size()});
    using leaf::json::Value;
    const auto& fields = std::get<Value::Object>(doc.data);
    const auto& alphabet = std::get<Value::Array>(fields.at("alphabet").data);
    std::set<char32_t> actual;
    for (unsigned i = 0; i < 256; ++i) actual.insert(leaf::byte_level::symbol(static_cast<unsigned char>(i)));
    if (alphabet.size() != actual.size()) return false;
    for (const auto& value : alphabet) {
        std::size_t offset = 0;
        const auto& text = std::get<std::string>(value.data);
        if (actual.erase(leaf::unicode::read_utf8(text, offset)) != 1 || offset != text.size()) return false;
    }
    using leaf::byte_level::decode;
    using leaf::byte_level::encode;
    const auto& cases = std::get<Value::Array>(fields.at("cases").data);
    for (const auto& entry : cases) {
        const auto& pair = std::get<Value::Array>(entry.data);
        const auto& raw = std::get<std::string>(pair.at(0).data);
        const auto& encoded = std::get<std::string>(pair.at(1).data);
        if (encode(raw) != encoded || decode(encoded) != raw) return false;
    }
    std::cout << "Checked reference ByteLevel alphabet and " << cases.size() << " cases\n";
    return actual.empty() && !cases.empty();
}
} // namespace

int main(int argc, char** argv) {
    using namespace leaf::byte_level;
    using namespace std::string_literals;
    std::string all;
    std::set<char32_t> symbols;
    for (unsigned i = 0; i < 256; ++i) {
        all.push_back(static_cast<char>(i));
        symbols.insert(symbol(static_cast<unsigned char>(i)));
    }
    if (symbols.size() != 256 || decode(encode(all)) != all || encode("") != "" || decode("") != "" ||
        encode(" \n\t\0"s) != "\u0120\u010a\u0109\u0100" ||
        symbol(0x7e) != U'~' || symbol(0xad) != U'\u0143' || symbol(0xff) != U'\u00ff') return 1;

    const auto first = decode(encode("\xe6\xb1"));
    const auto last = decode(encode("\x89"));
    if (first != "\xe6\xb1" || last != "\x89" || first + last != "汉") return 1;
    for (const std::string_view invalid : {" ", "汉", "\xc0\x80"}) {
        try { (void)decode(invalid); return 1; }
        catch (const std::invalid_argument&) {}
        catch (const leaf::unicode::Utf8Error&) {}
    }
    return argc == 2 && !reference(argv[1]) ? 1 : 0;
}
