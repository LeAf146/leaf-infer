#pragma once

#include "kv_cache_group_cuda.h"

#include <string>

namespace leaf {
#ifdef LEAF_ENABLE_CUDA_GRAPH
class KVCachePagedCuda;
#endif

// Opt-in CUDA paged Group using the same exact-token index as the CPU adapter.
// Model identity/layout are fixed for this instance. One state owner and one
// caller-owned stream: find -> retain -> bind must not interleave publish/evict.
// Publication confirms all-layer device completion, even on duplicate keys.
// Device errors fail the backing Group; no partial-publication retry. Destructor
// only attempts cleanup, so observe asynchronous errors with synchronize().
class KVCachePagedWithPrefixCuda final : public KVCacheGroupCuda {
public:
    KVCachePagedWithPrefixCuda(std::size_t layers,std::size_t kv_heads,std::size_t head_dim,
                              std::size_t max_sequences,std::size_t max_tokens,
                              std::size_t pool_blocks,std::size_t max_cached_blocks,
                              std::string model_identity,DType dtype,int device,cudaStream_t stream,
                              std::size_t block_size=16);
    ~KVCachePagedWithPrefixCuda() override;
    KVCachePagedWithPrefixCuda(const KVCachePagedWithPrefixCuda&)=delete;
    KVCachePagedWithPrefixCuda& operator=(const KVCachePagedWithPrefixCuda&)=delete;

    [[nodiscard]] KVCache& layer(std::size_t index) override;
    [[nodiscard]] const KVCache& layer(std::size_t index) const override;
    void prepare_sequence(SeqId id,Pos capacity) override;
    void release_sequence(SeqId id) override;
    void bind_prefix(SeqId id,std::span<const BlockId> blocks) override;
    void publish_prefix(SeqId id,std::span<const TokenId> tokens,Pos completed_len) override;
    void evict_prefixes(std::size_t target_cached_blocks);
    // Drop oldest index entries until enough physical pages are free or the
    // index is empty. Active/caller references can prevent physical reclaim.
    [[nodiscard]] bool reclaim_for(std::size_t required_free_blocks);
    // Borrow the backing Group's table, including any bound shared prefix.
    [[nodiscard]] cuda::PagedKVProvider* device_pages() override;
    void synchronize();
    [[nodiscard]] std::size_t cached_blocks() const noexcept;
    [[nodiscard]] std::size_t free_blocks() const noexcept;
    [[nodiscard]] std::vector<BlockId> block_ids(SeqId id) const;
    // Admission estimate only: no LRU touch or ownership. Re-query when binding.
    [[nodiscard]] std::vector<BlockId> peek_cached_blocks(std::span<const TokenId> tokens) const;

    [[nodiscard]] cudaStream_t stream() const noexcept override;
    [[nodiscard]] int device() const noexcept override;
    [[nodiscard]] std::size_t layers() const noexcept override;
    [[nodiscard]] std::size_t kv_heads() const noexcept override;
    [[nodiscard]] std::size_t head_dim() const noexcept override;
    [[nodiscard]] std::size_t max_tokens() const noexcept override;
    [[nodiscard]] DType dtype() const noexcept override;

private:
#ifdef LEAF_ENABLE_CUDA_GRAPH
    // Only the owning engine may bind the graph. Live sequence lifecycle
    // and publication always go through this prefix index, never the graph.
    friend class CudaQwen3PrefixEngine;
    [[nodiscard]] KVCachePagedCuda& graph_pool();
#endif
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace leaf
