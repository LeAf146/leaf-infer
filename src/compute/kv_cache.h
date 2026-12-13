#pragma once

#include "tensor.h"

#include <span>
#include <vector>

namespace leaf {

class KVCache {
public:
    virtual ~KVCache() = default;
    virtual void append(SeqId seq_id, Pos pos, const Tensor& k, const Tensor& v) = 0;
    virtual void gather(SeqId seq_id, Pos len, Tensor& k_out, Tensor& v_out) const = 0;
    [[nodiscard]] virtual std::size_t block_size() const noexcept = 0;
    [[nodiscard]] virtual std::size_t num_blocks(SeqId seq_id) const = 0;

    // Group-level references where supported: call through one layer view only.
    // Contiguous KV has no reusable blocks; Prefix lookup is a separate capability.
    [[nodiscard]] virtual std::vector<BlockId> find_cached_blocks(
        std::span<const TokenId>, std::size_t) const { return {}; }
    virtual void retain_blocks(std::span<const BlockId>);
    virtual void release_blocks(std::span<const BlockId>);
};

} // namespace leaf
