#pragma once

#include "decode_batch_cuda.h"
#include "kv_cache_group_cuda.h"

namespace leaf {
namespace cuda::batch_detail { class PagedAccess; }
#ifdef LEAF_ENABLE_CUDA_GRAPH
class CudaQwen3GraphExecutor;
namespace cuda::graph_detail { class DecodeRecording; }
#endif

// Device-resident paged Group. prepare reserves metadata, append
// acquires Group-wide blocks on demand, and gather materializes a contiguous
// prefix on the same caller-owned stream. Single state owner; no concurrent
// calls or cross-stream access. Tensor storage borrows last until stream
// completion. The stream must outlive the Group.
// Validation/pool exhaustion submits no copies and leaves state unchanged;
// CUDA copy/synchronization errors fail the Group (no partial-write retry).
// release_sequence synchronizes the stream before dropping owners. retain on
// one layer view validates full Group blocks then synchronizes before acquiring
// external references. release_blocks and bind_prefix also synchronize before
// changing ownership. Shared full prefixes are immutable, tails stay exclusive.
// bind transfers retained references only on success; no token lookup/index yet.
class KVCachePagedCuda final : public KVCacheGroupCuda {
public:
    KVCachePagedCuda(std::size_t layers,std::size_t kv_heads,std::size_t head_dim,
                     std::size_t max_sequences,std::size_t max_tokens,
                     std::size_t pool_blocks,DType dtype,int device,cudaStream_t stream,
                     std::size_t block_size=16);
    ~KVCachePagedCuda() override;
    KVCachePagedCuda(const KVCachePagedCuda&)=delete;
    KVCachePagedCuda& operator=(const KVCachePagedCuda&)=delete;

    [[nodiscard]] KVCache& layer(std::size_t index) override;
    [[nodiscard]] const KVCache& layer(std::size_t index) const override;
    void prepare_sequence(SeqId id,Pos capacity) override;
    void release_sequence(SeqId id) override;
    void bind_prefix(SeqId id,std::span<const BlockId> blocks) override;
    // Opt in once at setup. Preallocates one device row and pinned staging row
    // per possible live sequence. Each view uploads only newly visible IDs.
    [[nodiscard]] cuda::PagedKVProvider* device_pages() override;
    void synchronize();
    // Synchronizes before reporting the common all-layer write length.
    [[nodiscard]] Pos completed_length(SeqId id) const;
    // No synchronization; reject a failed Group or a different current device.
    void check_ready() const;

    // Diagnostic snapshots only; IDs may be recycled and are not retained references.
    [[nodiscard]] std::vector<BlockId> block_ids(SeqId id) const;
    [[nodiscard]] std::size_t free_blocks() const noexcept;
    [[nodiscard]] cudaStream_t stream() const noexcept override;
    [[nodiscard]] int device() const noexcept override;
    [[nodiscard]] std::size_t layers() const noexcept override;
    [[nodiscard]] std::size_t kv_heads() const noexcept override;
    [[nodiscard]] std::size_t head_dim() const noexcept override;
    [[nodiscard]] std::size_t max_tokens() const noexcept override;
    [[nodiscard]] DType dtype() const noexcept override;

#ifdef LEAF_ENABLE_CUDA_GRAPH
    // Private capture credential. The returned layout contains stable pool and
    // table bases only; the actual table row is selected on the replay stream.
    [[nodiscard]] cuda::PagedKVView record_decode_append(const cuda::graph_detail::DecodeRecording&,
        std::size_t layer, const cuda::graph_detail::DecodeStep* step, const Tensor& k, const Tensor& v);
#endif
private:
#ifdef LEAF_ENABLE_CUDA_GRAPH
    friend class CudaQwen3GraphExecutor;
    [[nodiscard]] std::size_t replay_slots() const;
    [[nodiscard]] cuda::graph_detail::DecodeStep stage_decode(SeqId id, Pos pos);
#endif
    friend class cuda::batch_detail::PagedAccess;
    [[nodiscard]] cuda::batch_detail::PagedRows decode_layout(const cuda::batch_detail::Row* rows,
                                                              bool recording = false) const;
    // Preflight the entire batch before acquiring pages or queuing any copies.
    [[nodiscard]] std::size_t check_batch_row(SeqId id, Pos pos, Pos length,
                                             const Tensor& input, const Tensor* output) const;
    void check_batch_budget(std::size_t pages) const;
    [[nodiscard]] std::size_t stage_table_row(SeqId id, Pos pos);
    void commit_decode(SeqId id, Pos pos);
    void fail_decode() noexcept;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace leaf
