#pragma once

#include "bpe.h"
#include "json.h"

#include <filesystem>
#include <stdexcept>

namespace leaf {

class TokenizerError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// Owns ordinary BPE pieces. Added tokens and model padding IDs are not pieces.
class BpeVocabulary {
public:
    [[nodiscard]] static BpeVocabulary from_model(const json::Value& model, TokenId vocab_limit);
    [[nodiscard]] const Bpe& bpe() const noexcept { return bpe_; }
    [[nodiscard]] bool contains(TokenId id) const noexcept;
    [[nodiscard]] std::string_view bytes_for(TokenId id) const;

private:
    BpeVocabulary(Bpe bpe, std::vector<std::string> bytes);
    Bpe bpe_;
    std::vector<std::string> bytes_;
};

[[nodiscard]] BpeVocabulary load_bpe_vocabulary(const std::filesystem::path& tokenizer_json,
                                               TokenId vocab_limit);

} // namespace leaf
