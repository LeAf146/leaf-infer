#pragma once

#include "kv_cache_group.h"

#include <string>

namespace leaf {

// Opt-in CPU paged Group with a local, exact-token prefix index. The immutable
// model_identity and constructor KV layout define this instance's namespace;
// never reuse it with different model weights. No index exists in Contiguous.
// Single state owner: find -> retain -> bind cannot interleave publication or
// eviction. find does not acquire references and always leaves >=1 prompt token.
class KVCachePagedWithPrefix final : public KVCacheGroup {
public:
    KVCachePagedWithPrefix(std::size_t layers,std::size_t kv_heads,std::size_t head_dim,
                          std::size_t max_sequences,std::size_t max_tokens,
                          std::size_t pool_blocks,std::size_t max_cached_blocks,
                          std::string model_identity,DType dtype=DType::BF16,
                          std::size_t block_size=16);
    ~KVCachePagedWithPrefix() override;
    KVCachePagedWithPrefix(const KVCachePagedWithPrefix&)=delete;
    KVCachePagedWithPrefix& operator=(const KVCachePagedWithPrefix&)=delete;

    [[nodiscard]] KVCache& layer(std::size_t index) override;
    [[nodiscard]] const KVCache& layer(std::size_t index) const override;
    void prepare_sequence(SeqId id,Pos capacity) override;
    void release_sequence(SeqId id) override;
    // Only retained blocks from a currently indexed chain can be bound here.
    // Failure leaves all caller references intact; success transfers them.
    void bind_prefix(SeqId id,std::span<const BlockId> blocks) override;
    // token_ids are caller-authoritative for the computed history. Conflicts
    // with already bound/published tokens are rejected; unfinished layers too.
    // Caches full blocks only, clipped to the configured cache-reference budget.
    void publish_prefix(SeqId id,std::span<const TokenId> token_ids,Pos completed_len) override;

    // Drop LRU entries until indexed block-reference count <= target. Bound or
    // caller-retained blocks remain alive; physical free count need not increase.
    // Append never auto-evicts, and an in-flight find/retain/bind forbids eviction.
    void evict_prefixes(std::size_t target_cached_blocks);
    [[nodiscard]] bool reclaim_for(std::size_t required_free_blocks);
    [[nodiscard]] std::size_t cached_blocks() const noexcept;
    [[nodiscard]] std::size_t free_blocks() const noexcept;
    [[nodiscard]] std::vector<BlockId> block_ids(SeqId id) const;
    // Admission estimate only: no LRU touch or ownership. Re-query when binding.
    [[nodiscard]] std::vector<BlockId> peek_cached_blocks(std::span<const TokenId> tokens) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace leaf
