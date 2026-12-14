#pragma once

#include "decode_batch_cuda.h"
#include "kv_cache_group_cuda.h"

namespace leaf {
namespace cuda::batch_detail { class DenseAccess; }
#ifdef LEAF_ENABLE_CUDA_GRAPH
namespace cuda::graph_detail { class DecodeRecording; }
#endif

// Device-resident contiguous KV Group. Operations enqueue on one caller-owned
// stream; the stream must outlive the cache. Destroying the cache drains it.
class KVCacheCuda final : public KVCacheGroupCuda {
public:
    KVCacheCuda(std::size_t layers, std::size_t kv_heads, std::size_t head_dim,
                std::size_t max_sequences, std::size_t max_tokens,
                DType dtype, int device, cudaStream_t stream,
                std::size_t block_size = 16);
    ~KVCacheCuda() override;
    KVCacheCuda(const KVCacheCuda&) = delete;
    KVCacheCuda& operator=(const KVCacheCuda&) = delete;

    [[nodiscard]] KVCache& layer(std::size_t index) override;
    [[nodiscard]] const KVCache& layer(std::size_t index) const override;
    void prepare_sequence(SeqId seq_id, Pos capacity) override;
    void release_sequence(SeqId seq_id) override;
    // Borrow this Group's direct-prefix provider; no storage is allocated.
    // Consumers follow the same single-owner, same-stream eager contract.
    [[nodiscard]] const cuda::ContiguousKVProvider* device_prefix() override;
    // Read-only validation before submitting a multi-sequence decode batch.
    void check_decode_row(SeqId id, Pos position, const Tensor& input, const Tensor& output) const;
#ifdef LEAF_ENABLE_CUDA_GRAPH
    // Replay bypasses append(). Validate all layer cursors before launch and
    // account for exactly one submitted write only after a successful launch.
    [[nodiscard]] std::size_t decode_slot(SeqId id, Pos position) const;
    // Use only with the slot returned by decode_slot(). Captured K/V bases
    // are relative to slot zero. Row offsets are measured in BF16 elements.
    [[nodiscard]] cuda::graph_detail::DecodeStep decode_step(std::size_t slot, Pos position) const;
    void record_dynamic_append(const cuda::graph_detail::DecodeRecording&, std::size_t layer,
                               Pos representative, const cuda::graph_detail::DecodeStep* step,
                               const Tensor& k, const Tensor& v);
    // Graph setup only, after the scratch append has been recorded. These
    // are fixed slot addresses, not an eager lease on a live sequence.
    [[nodiscard]] cuda::ContiguousKVView recorded_decode_prefix(
        const cuda::graph_detail::DecodeRecording&, std::size_t layer, Pos position) const;
    void commit_replayed_decode(SeqId id, Pos position, std::size_t slot);
#endif
    [[nodiscard]] cudaStream_t stream() const noexcept override;
    [[nodiscard]] int device() const noexcept override;
    [[nodiscard]] std::size_t layers() const noexcept override;
    [[nodiscard]] std::size_t kv_heads() const noexcept override;
    [[nodiscard]] std::size_t head_dim() const noexcept override;
    [[nodiscard]] std::size_t max_tokens() const noexcept override;
    [[nodiscard]] DType dtype() const noexcept override;

private:
    // Only the executor can obtain the writable layout, after the whole
    // batch has been checked. No host cursor is advanced by planning.
    friend class cuda::batch_detail::DenseAccess;
#ifdef LEAF_ENABLE_CUDA_GRAPH
    friend class CudaQwen3GraphExecutor;
#endif
    [[nodiscard]] std::size_t check_batch_row(SeqId id, Pos position, Pos length,
                                              const Tensor& input, const Tensor* output) const;
    [[nodiscard]] cuda::batch_detail::DenseKV decode_layout(const cuda::batch_detail::Row* rows) const;
    [[nodiscard]] std::size_t slot_offset(SeqId id) const;
    void commit_rows(std::span<const SeqId> ids, std::span<const Pos> positions);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace leaf
