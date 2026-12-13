#include "bpe_vocabulary.h"

#include "byte_level.h"
#include "mapped_file.h"
#include "unicode.h"

#include <iostream>

namespace {
using namespace leaf;
using json::Value;

Value miniature() {
    auto model = json::parse(R"({"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":"","end_of_word_suffix":"","fuse_unk":false,"byte_fallback":false,"ignore_merges":false,"vocab":{"ab":256},"merges":[["a","b"]]})");
    auto& vocab = std::get<Value::Object>(std::get<Value::Object>(model.data).at("vocab").data);
    for (std::uint64_t i = 0; i < 256; ++i) {
        std::string symbol;
        unicode::append_utf8(symbol, byte_level::symbol(static_cast<unsigned char>(i)));
        vocab.emplace(symbol, Value{i});
    }
    return model;
}

bool rejects(const Value& model, std::string_view expected) {
    try { (void)BpeVocabulary::from_model(model, 260); }
    catch (const TokenizerError& error) {
        if (std::string_view(error.what()).find(expected) != std::string_view::npos) return true;
        std::cerr << "expected: " << expected << "; got: " << error.what() << '\n';
        return false;
    }
    std::cerr << "unexpectedly accepted " << expected << '\n';
    return false;
}

bool reference(const BpeVocabulary& vocab, const char* path) {
    const MappedFile file(path);
    const auto bytes = file.bytes();
    if (bytes.empty()) return false;
    const auto doc = json::parse({reinterpret_cast<const char*>(bytes.data()), bytes.size()});
    const auto& cases = std::get<Value::Array>(doc.data);
    std::size_t n = 0;
    for (const auto& entry : cases) {
        const auto& pair = std::get<Value::Array>(entry.data);
        const auto& input = std::get<std::string>(pair.at(0).data);
        const auto& ids = std::get<Value::Array>(pair.at(1).data);
        const auto actual = vocab.bpe().encode(input);
        std::string decoded;
        if (actual.size() != ids.size()) {
            std::cerr << "BPE length mismatch at case " << n << '\n';
            return false;
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (static_cast<std::uint64_t>(actual[i]) != std::get<std::uint64_t>(ids[i].data)) {
                std::cerr << "BPE token mismatch at case " << n << ", index " << i << '\n';
                return false;
            }
            decoded += vocab.bytes_for(actual[i]);
        }
        if (decoded != input) return false;
        ++n;
    }
    std::cout << "Checked " << n << " Qwen3 ordinary BPE pieces\n";
    return n != 0;
}
} // namespace

int main(int argc, char** argv) {
    const auto fixture = miniature();
    const auto vocab = BpeVocabulary::from_model(fixture, 260);
    if (vocab.bpe().encode("abab") != std::vector<TokenId>{256, 256} ||
        vocab.bytes_for(256) != "ab" || vocab.bytes_for(0) != std::string_view("\0", 1) ||
        vocab.contains(257) || vocab.contains(-1) || vocab.contains(260)) return 1;
    for (int i = 0; i < 7; ++i) {
        auto bad = fixture;
        auto& root = std::get<Value::Object>(bad.data);
        auto& map = std::get<Value::Object>(root.at("vocab").data);
        auto& merges = std::get<Value::Array>(root.at("merges").data);
        std::string_view expected;
        switch (i) {
        case 0: map.at("ab") = {std::uint64_t{0}}; expected = "duplicate token ID"; break;
        case 1: map.at("ab") = {std::uint64_t{260}}; expected = "outside model vocabulary"; break;
        case 2: map.erase("ab"); expected = "missing byte or merge symbol"; break;
        case 3: merges.push_back(merges.front()); expected = "duplicate BPE merge pair"; break;
        case 4: map.erase("a"); map.emplace("汉", Value{std::uint64_t{97}});
                expected = "outside ByteLevel alphabet"; break;
        case 5: root.at("byte_fallback") = {true}; expected = "unsupported when enabled"; break;
        case 6: map.erase("a"); map.emplace("aa", Value{std::uint64_t{97}});
                expected = "missing byte or merge symbol"; break;
        }
        if (!rejects(bad, expected)) return 1;
    }
    if (argc >= 2) {
        const auto actual = load_bpe_vocabulary(argv[1], 151936);
        std::size_t ordinary = 0;
        for (TokenId id = 0; id < 151936; ++id) ordinary += actual.contains(id);
        if (ordinary != 151643 || !actual.contains(151642) || actual.contains(151643) ||
            actual.bytes_for(0) != "!" || actual.bpe().encode("!") != std::vector<TokenId>{0}) return 1;
        if (argc == 3 && !reference(actual, argv[2])) return 1;
    }
}
