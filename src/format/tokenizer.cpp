#include "tokenizer.h"

#include "mapped_file.h"
#include "qwen3_pretoken.h"
#include "unicode.h"

#include <algorithm>
#include <unordered_set>
#include <utility>

namespace leaf {
namespace {
using json::Value;

[[noreturn]] void invalid(std::string_view field) {
    throw TokenizerError("unsupported or invalid tokenizer field: " + std::string(field));
}

template<class T>
const T& field(const Value::Object& obj, std::string_view key) {
    const auto it = obj.find(key);
    if (it != obj.end()) {
        if (const auto* value = std::get_if<T>(&it->second.data)) return *value;
    }
    invalid(key);
}

void check_byte_level(const Value::Object& object) {
    if (field<std::string>(object, "type") != "ByteLevel") invalid("ByteLevel type");
    for (const auto flag : {"add_prefix_space", "trim_offsets", "use_regex"}) {
        if (field<bool>(object, flag)) invalid(flag);
    }
}

// Consume the maximal valid prefix of a malformed UTF-8 sequence before
// emitting U+FFFD. This also handles incomplete sequences at the end.
std::string render(std::string_view bytes) {
    std::string text;
    text.reserve(bytes.size());
    for (std::size_t pos = 0; pos < bytes.size();) {
        const auto first = static_cast<unsigned char>(bytes[pos]);
        const std::size_t length = first < 0x80 ? 1 :
            first >= 0xc2 && first <= 0xdf ? 2 :
            first >= 0xe0 && first <= 0xef ? 3 :
            first >= 0xf0 && first <= 0xf4 ? 4 : 0;
        std::size_t count = 1;
        while (count < length && count < bytes.size() - pos) {
            const auto b = static_cast<unsigned char>(bytes[pos + count]);
            if (b < 0x80 || b > 0xbf) break;
            if (count == 1 && ((first == 0xe0 && b < 0xa0) || (first == 0xed && b > 0x9f) ||
                              (first == 0xf0 && b < 0x90) || (first == 0xf4 && b > 0x8f))) break;
            ++count;
        }
        if (count == length) text.append(bytes.substr(pos, count));
        else text.append("\xef\xbf\xbd");
        pos += count;
    }
    return text;
}
} // namespace

Tokenizer::Tokenizer(BpeVocabulary vocabulary, std::vector<AddedToken> added)
    : vocabulary_(std::move(vocabulary)), added_(std::move(added)) {}

Tokenizer Tokenizer::parse(std::string_view text, TokenId vocab_limit) {
    Value doc;
    try { doc = json::parse(text); }
    catch (const json::ParseError& e) { throw TokenizerError(e.what()); }
    const auto* root = std::get_if<Value::Object>(&doc.data);
    if (!root) invalid("tokenizer document");
    if (field<std::string>(*root, "version") != "1.0") invalid("version");
    (void)field<std::nullptr_t>(*root, "truncation");
    (void)field<std::nullptr_t>(*root, "padding");
    if (field<std::string>(field<Value::Object>(*root, "normalizer"), "type") != "NFC") invalid("normalizer");
    const auto& pre = field<Value::Object>(*root, "pre_tokenizer");
    const auto& stages = field<Value::Array>(pre, "pretokenizers");
    if (field<std::string>(pre, "type") != "Sequence" || stages.size() != 2) invalid("pre_tokenizer");
    const auto* split = std::get_if<Value::Object>(&stages[0].data);
    const auto* byte_level = std::get_if<Value::Object>(&stages[1].data);
    if (!split || !byte_level || field<std::string>(*split, "type") != "Split" ||
        field<std::string>(*split, "behavior") != "Isolated" || field<bool>(*split, "invert") ||
        field<std::string>(field<Value::Object>(*split, "pattern"), "Regex") != qwen3_pretoken_pattern) {
        invalid("pre_tokenizer Split");
    }
    check_byte_level(*byte_level);
    check_byte_level(field<Value::Object>(*root, "post_processor"));
    check_byte_level(field<Value::Object>(*root, "decoder"));
    const auto model = root->find("model");
    if (model == root->end()) invalid("model");
    auto vocabulary = BpeVocabulary::from_model(model->second, vocab_limit);
    const auto& entries = field<Value::Array>(*root, "added_tokens");
    if (entries.size() > 256) invalid("added_tokens count");
    std::vector<AddedToken> added;
    std::unordered_set<TokenId> ids;
    std::unordered_set<std::string_view> spellings;
    for (const auto& entry : entries) {
        const auto* item = std::get_if<Value::Object>(&entry.data);
        if (!item) invalid("added_tokens entry");
        for (const auto flag : {"single_word", "lstrip", "rstrip", "normalized"}) {
            if (field<bool>(*item, flag)) invalid(flag);
        }
        const auto id = field<std::uint64_t>(*item, "id");
        const auto& content = field<std::string>(*item, "content");
        // The supported snapshot uses ASCII added tokens whose spellings pass
        // through the ByteLevel decoder unchanged.
        if (id >= static_cast<std::uint64_t>(vocab_limit) || content.empty() || content.size() > 256 ||
            !std::ranges::all_of(content, [](unsigned char c) { return c >= 0x21 && c <= 0x7e; })) {
            invalid("added_tokens id or content");
        }
        const auto token = static_cast<TokenId>(id);
        if (vocabulary.contains(token) || !ids.insert(token).second || !spellings.insert(content).second) {
            invalid("added_tokens duplicate ID or content");
        }
        added.push_back({content, token, field<bool>(*item, "special")});
    }
    std::ranges::sort(added, [](const AddedToken& a, const AddedToken& b) { return a.content.size() > b.content.size(); });
    return Tokenizer(std::move(vocabulary), std::move(added));
}

Tokenizer Tokenizer::load(const std::filesystem::path& path, TokenId vocab_limit) {
    const MappedFile file(path);
    const auto bytes = file.bytes();
    return parse(bytes.empty() ? std::string_view{} :
        std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size()), vocab_limit);
}

std::vector<TokenId> Tokenizer::encode(std::string_view utf8) const {
    std::vector<TokenId> ids;
    const auto ordinary = [&](std::string_view segment) {
        if (segment.empty()) return;
        const auto normalized = unicode::normalize_nfc(segment);
        for (const auto piece : qwen3_pretokenize(normalized)) {
            const auto tokens = vocabulary_.bpe().encode(piece);
            ids.insert(ids.end(), tokens.begin(), tokens.end());
        }
    };
    std::size_t start = 0;
    for (std::size_t pos = 0; pos < utf8.size();) {
        const auto it = std::ranges::find_if(added_, [&](const AddedToken& token) {
            return utf8.substr(pos).starts_with(token.content);
        });
        if (it == added_.end()) {
            (void)unicode::read_utf8(utf8, pos);
            continue;
        }
        ordinary(utf8.substr(start, pos - start));
        ids.push_back(it->id);
        pos += it->content.size();
        start = pos;
    }
    ordinary(utf8.substr(start));
    return ids;
}

bool Tokenizer::contains(TokenId id) const noexcept {
    return vocabulary_.contains(id) || std::ranges::find(added_, id, &AddedToken::id) != added_.end();
}

std::string Tokenizer::decode(std::span<const TokenId> ids, bool skip_special) const {
    std::string bytes;
    for (const auto id : ids) {
        if (vocabulary_.contains(id)) {
            bytes.append(vocabulary_.bytes_for(id));
            continue;
        }
        const auto it = std::ranges::find(added_, id, &AddedToken::id);
        if (it == added_.end()) throw TokenizerError("unknown token ID: " + std::to_string(id));
        if (!skip_special || !it->special) bytes.append(it->content);
    }
    return render(bytes);
}

} // namespace leaf
