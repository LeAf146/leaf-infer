#include "bpe_vocabulary.h"

#include "byte_level.h"
#include "mapped_file.h"
#include "unicode.h"

#include <utility>

namespace leaf {
namespace {
using json::Value;
constexpr std::string_view prefix_keys[]{"continuing_subword_prefix", "end_of_word_suffix"};
constexpr std::string_view flags[]{"fuse_unk", "byte_fallback", "ignore_merges"};

[[noreturn]] void invalid(std::string_view field, std::string_view why) {
    throw TokenizerError(std::string(field) + ": " + std::string(why));
}

template<class T>
const T& as(const Value& value, std::string_view field) {
    if (const auto* data = std::get_if<T>(&value.data)) return *data;
    invalid(field, "unexpected JSON type");
}

const Value& required(const Value::Object& object, std::string_view field) {
    if (const auto it = object.find(field); it != object.end()) return it->second;
    invalid(field, "missing field");
}

TokenId checked_id(const Value& value, TokenId vocab_limit) {
    const auto id = as<std::uint64_t>(value, "model.vocab ID");
    if (id >= static_cast<std::uint64_t>(vocab_limit)) invalid("model.vocab ID", "outside model vocabulary");
    return static_cast<TokenId>(id);
}

TokenId lookup(const Value::Object& vocab, std::string_view symbol, TokenId limit) {
    const auto it = vocab.find(symbol);
    if (it == vocab.end()) invalid("model.vocab", "missing byte or merge symbol");
    return checked_id(it->second, limit);
}
} // namespace

BpeVocabulary::BpeVocabulary(Bpe bpe, std::vector<std::string> bytes)
    : bpe_(std::move(bpe)), bytes_(std::move(bytes)) {}

bool BpeVocabulary::contains(TokenId id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < bytes_.size() && !bytes_[id].empty();
}

std::string_view BpeVocabulary::bytes_for(TokenId id) const {
    if (!contains(id)) invalid("token ID", "not an ordinary BPE piece");
    return bytes_[id];
}

BpeVocabulary BpeVocabulary::from_model(const Value& model, TokenId vocab_limit) {
    if (vocab_limit < 256 || vocab_limit > 1'000'000) invalid("vocab_size", "unsupported bound");
    const auto& object = as<Value::Object>(model, "model");
    if (as<std::string>(required(object, "type"), "type") != "BPE") invalid("type", "expected BPE");
    (void)as<std::nullptr_t>(required(object, "dropout"), "dropout");
    (void)as<std::nullptr_t>(required(object, "unk_token"), "unk_token");
    for (const auto key : prefix_keys) {
        if (!as<std::string>(required(object, key), key).empty()) invalid(key, "expected empty string");
    }
    for (const auto key : flags) {
        if (as<bool>(required(object, key), key)) invalid(key, "unsupported when enabled");
    }

    const auto& vocab = as<Value::Object>(required(object, "vocab"), "model.vocab");
    if (vocab.size() < 256 || vocab.size() > static_cast<std::size_t>(vocab_limit)) {
        invalid("model.vocab", "unexpected number of ordinary pieces");
    }
    std::vector<std::string> bytes(static_cast<std::size_t>(vocab_limit));
    for (const auto& [symbol, id_value] : vocab) {
        const auto id = checked_id(id_value, vocab_limit);
        if (symbol.empty() || symbol.size() > 4096) invalid("model.vocab", "symbol length outside [1,4096]");
        if (!bytes[id].empty()) invalid("model.vocab", "duplicate token ID");
        try {
            bytes[id] = byte_level::decode(symbol);
        } catch (const std::invalid_argument&) {
            invalid("model.vocab", "symbol outside ByteLevel alphabet");
        } catch (const unicode::Utf8Error&) {
            invalid("model.vocab", "invalid UTF-8 symbol");
        }
    }
    Bpe::ByteIds byte_ids;
    for (std::size_t i = 0; i < byte_ids.size(); ++i) {
        std::string symbol;
        unicode::append_utf8(symbol, byte_level::symbol(static_cast<unsigned char>(i)));
        byte_ids[i] = lookup(vocab, symbol, vocab_limit);
    }

    const auto& merges = as<Value::Array>(required(object, "merges"), "model.merges");
    std::vector<BpeMerge> rules;
    rules.reserve(merges.size());
    for (const auto& entry : merges) {
        const auto& pair = as<Value::Array>(entry, "model.merges entry");
        if (pair.size() != 2) invalid("model.merges", "expected exactly two operands per entry");
        const auto& left = as<std::string>(pair[0], "model.merges operand");
        const auto& right = as<std::string>(pair[1], "model.merges operand");
        const auto a = lookup(vocab, left, vocab_limit);
        const auto b = lookup(vocab, right, vocab_limit);
        rules.push_back({a, b, lookup(vocab, left + right, vocab_limit)});
    }
    try {
        return BpeVocabulary(Bpe(byte_ids, rules), std::move(bytes));
    } catch (const std::invalid_argument& error) {
        invalid("model.merges", error.what());
    }
}

BpeVocabulary load_bpe_vocabulary(const std::filesystem::path& path, TokenId vocab_limit) {
    const MappedFile file(path);
    const auto bytes = file.bytes();
    const auto text = bytes.empty() ? std::string_view{} :
        std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    try {
        const auto doc = json::parse(text);
        return BpeVocabulary::from_model(required(as<Value::Object>(doc, "tokenizer.json"), "model"), vocab_limit);
    } catch (const json::ParseError& error) {
        invalid("tokenizer.json", error.what());
    }
}

} // namespace leaf
