#pragma once

#include "kv_cache_group.h"

namespace leaf {

// Host fixed-pool paged KV. One block covers every layer's K/V for block_size
// tokens; append acquires physical blocks on demand. Layer views and the Group
// have one state owner. Tensor/position/pool errors leave this append unchanged.
// Full blocks written by all layers may be retained through any ONE layer view
// (Group-level, not per layer). release_blocks releases external references only.
// bind_prefix transfers retained references to an empty prepared sequence. Bound
// prefixes are read-only; subsequent append starts at their end in exclusive tail
// blocks. Prefix token lookup/index/publication is not implemented here.
class KVCachePaged final : public KVCacheGroup {
public:
    KVCachePaged(std::size_t layers, std::size_t kv_heads, std::size_t head_dim,
                 std::size_t max_sequences, std::size_t max_tokens,
                 std::size_t pool_blocks, DType dtype = DType::BF16,
                 std::size_t block_size = 16);
    ~KVCachePaged() override;
    KVCachePaged(const KVCachePaged&) = delete;
    KVCachePaged& operator=(const KVCachePaged&) = delete;

    [[nodiscard]] KVCache& layer(std::size_t index) override;
    [[nodiscard]] const KVCache& layer(std::size_t index) const override;
    void prepare_sequence(SeqId seq_id, Pos capacity) override;
    void release_sequence(SeqId seq_id) override;
    void bind_prefix(SeqId seq_id, std::span<const BlockId> block_ids) override;

    // Diagnostic snapshots, not an Attention physical-layout seam. Raw IDs may
    // be recycled: only retained references keep a block and its identity alive.
    [[nodiscard]] std::vector<BlockId> block_ids(SeqId seq_id) const;
    [[nodiscard]] std::size_t free_blocks() const noexcept;
    [[nodiscard]] Pos completed_length(SeqId seq_id) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace leaf
