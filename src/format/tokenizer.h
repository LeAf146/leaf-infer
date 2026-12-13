#pragma once

#include "bpe_vocabulary.h"

namespace leaf {

class Tokenizer {
public:
    [[nodiscard]] static Tokenizer parse(std::string_view text, TokenId vocab_limit);
    [[nodiscard]] static Tokenizer load(const std::filesystem::path& tokenizer_json, TokenId vocab_limit);
    [[nodiscard]] std::vector<TokenId> encode(std::string_view utf8) const;
    [[nodiscard]] bool contains(TokenId id) const noexcept;
    // Joins byte fragments before replacing malformed UTF-8 with U+FFFD.
    [[nodiscard]] std::string decode(std::span<const TokenId> ids, bool skip_special = true) const;

private:
    struct AddedToken { std::string content; TokenId id; bool special; };
    Tokenizer(BpeVocabulary vocabulary, std::vector<AddedToken> added);
    BpeVocabulary vocabulary_;
    std::vector<AddedToken> added_; // Longest spelling first for matching at the same byte offset.
};

} // namespace leaf
