#pragma once

#include "tensor.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace leaf {

struct BpeMerge {
    TokenId left;
    TokenId right;
    TokenId merged;
};

// A deterministic ByteLevel BPE word model. It does not split text or handle
// added tokens: one encode call consumes exactly one ordinary pretoken.
class Bpe {
public:
    using ByteIds = std::array<TokenId, 256>;

    // Input order is ascending rank. The caller resolves each byte through
    // the ByteLevel alphabet and each merge through the model vocabulary.
    Bpe(ByteIds byte_ids, std::span<const BpeMerge> merges);

    [[nodiscard]] std::vector<TokenId> encode(std::string_view bytes) const;

private:
    struct Rule { std::size_t rank; TokenId merged; };
    ByteIds byte_ids_;
    std::unordered_map<std::uint64_t, Rule> rules_;
};

} // namespace leaf
