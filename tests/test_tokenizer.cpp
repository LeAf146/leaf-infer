#include "tokenizer.h"
#include "mapped_file.h"
#include "byte_level.h"
#include "qwen3_pretoken.h"
#include "unicode.h"

#include <array>
#include <iostream>

using leaf::TokenId;
using leaf::Tokenizer;
using leaf::json::Value;

namespace {
Tokenizer miniature() {
    constexpr std::string_view byte_level = R"({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false})";
    std::string text = R"({"version":"1.0","padding":null,"truncation":null,"normalizer":{"type":"NFC"},"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","behavior":"Isolated","invert":false,"pattern":{"Regex":")";
    for (char ch : leaf::qwen3_pretoken_pattern) {
        if (ch == '\\') text += '\\';
        text += ch;
    }
    text += R"("}},)";
    text += byte_level;
    text += R"(]},"post_processor":)";
    text += byte_level;
    text += R"(,"decoder":)";
    text += byte_level;
    text += R"(,"added_tokens":[{"id":256,"content":"<S>","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false},{"id":257,"content":"<S>a","special":false,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false}],"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"merges":[],"vocab":{)";
    for (unsigned byte = 0; byte < 256; ++byte) {
        if (byte != 0) text += ',';
        text += '"';
        const auto symbol = leaf::byte_level::symbol(static_cast<unsigned char>(byte));
        if (symbol == U'"' || symbol == U'\\') text += '\\';
        leaf::unicode::append_utf8(text, symbol);
        text += "\":" + std::to_string(byte);
    }
    text += "}}}";
    return Tokenizer::parse(text, 260);
}
} // namespace

int main(int argc, char** argv) {
    const auto small = miniature();
    const auto encoded = small.encode("<S>a<S>e\u0301");
    if (encoded != std::vector<TokenId>{257, 256, 0xc3, 0xa9} ||
        small.decode(encoded) != "<S>aé" || small.decode(encoded, false) != "<S>a<S>é" ||
        small.decode(std::array<TokenId, 3>{0xe6, 0xb1, 0x89}) != "汉" ||
        small.decode(std::array<TokenId, 2>{0xe6, 0xb1}) != "\ufffd") return 1;
    try {
        (void)small.encode("\x80<S>");
        return 1;
    } catch (const leaf::unicode::Utf8Error&) {}
    try {
        (void)Tokenizer::parse("{}", 151936);
        return 1;
    } catch (const leaf::TokenizerError&) {}
    if (argc != 3) return argc == 1 ? 0 : 1;
    const auto tokenizer = Tokenizer::load(argv[1], 151936);
    if (!tokenizer.contains(151645) || tokenizer.contains(151935) ||
        tokenizer.encode("<|im_end|><think>") != std::vector<TokenId>{151645, 151667} ||
        tokenizer.decode(std::array<TokenId, 2>{151645, 151667}) != "<think>") return 1;
    try {
        (void)tokenizer.decode(std::array<TokenId, 1>{151935});
        return 1;
    } catch (const leaf::TokenizerError&) {}
    const leaf::MappedFile file(argv[2]);
    const auto bytes = file.bytes();
    const auto cases = leaf::json::parse({reinterpret_cast<const char*>(bytes.data()), bytes.size()});
    std::size_t count = 0;
    for (const auto& entry : std::get<Value::Array>(cases.data)) {
        const auto& row = std::get<Value::Array>(entry.data);
        const auto& input = std::get<std::string>(row.at(0).data);
        std::vector<TokenId> ids;
        for (const auto& id : std::get<Value::Array>(row.at(1).data)) {
            ids.push_back(static_cast<TokenId>(std::get<std::uint64_t>(id.data)));
        }
        if ((!std::holds_alternative<std::nullptr_t>(row.at(4).data) && tokenizer.encode(input) != ids) ||
            tokenizer.decode(ids, false) != std::get<std::string>(row.at(2).data) ||
            tokenizer.decode(ids, true) != std::get<std::string>(row.at(3).data)) {
            std::cerr << "Tokenizer reference mismatch at case " << count << '\n';
            return 1;
        }
        ++count;
    }
    std::cout << "Checked " << count << " tokenizer reference cases\n";
    return count == 0 ? 1 : 0;
}
