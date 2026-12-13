#pragma once

#include "kv_cache.h"

#include <memory>

namespace leaf {

// Owns KV storage and sequence lifecycle for all layers. Layer views borrow
// this Group; concrete adapters choose contiguous or paged physical layout.
class KVCacheGroup {
public:
    virtual ~KVCacheGroup() = default;
    [[nodiscard]] virtual KVCache& layer(std::size_t index) = 0;
    [[nodiscard]] virtual const KVCache& layer(std::size_t index) const = 0;
    virtual void prepare_sequence(SeqId seq_id, Pos capacity) = 0;
    virtual void release_sequence(SeqId seq_id) = 0;
    // Transfer one previously retained Group reference per block to an empty
    // sequence. Failure leaves references with the caller.
    virtual void bind_prefix(SeqId seq_id, std::span<const BlockId> block_ids);
    virtual void publish_prefix(SeqId seq_id, std::span<const TokenId> token_ids, Pos completed_len);
};

class KVCacheContiguous final : public KVCacheGroup {
public:
    KVCacheContiguous(std::size_t layers, std::size_t kv_heads, std::size_t head_dim,
                      std::size_t max_sequences, std::size_t max_tokens,
                      DType dtype = DType::BF16, std::size_t block_size = 16);
    ~KVCacheContiguous() override;
    KVCacheContiguous(const KVCacheContiguous&) = delete;
    KVCacheContiguous& operator=(const KVCacheContiguous&) = delete;

    [[nodiscard]] KVCache& layer(std::size_t index) override;
    [[nodiscard]] const KVCache& layer(std::size_t index) const override;
    void prepare_sequence(SeqId seq_id, Pos capacity) override;
    void release_sequence(SeqId seq_id) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace leaf
