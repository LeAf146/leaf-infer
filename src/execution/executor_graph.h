#pragma once

#ifdef LEAF_ENABLE_CUDA_GRAPH
#include "qwen3_executor_cuda.h"

#include <memory>
#include <span>

namespace leaf {

// Single owner, Contiguous KV, NAIVE or opt-in FlashFast. The caller's explicit
// stream and immutable device weights must outlive this executor. Construction
// warms and captures on a scratch sequence before any request is admitted.
class CudaQwen3GraphExecutor {
public:
    enum class Path { Eager, Replay };
    // Dynamic requires FlashFast and an empty explicit position list. A single
    // short graph and (if needed) a split-KV graph cover all decode offsets.
    // Batched retains the single-row graphs and adds padded 2/4/8-row
    // graphs for BF16, W8 or W4-LS3. Buckets share one executor workspace.
    enum class PositionMode { Exact, Dynamic, Batched };

    CudaQwen3GraphExecutor(const Qwen3Config& config, const DeviceModelWeights& weights,
                           cudaStream_t stream, std::size_t max_sequences, std::size_t max_tokens,
                           std::span<const Pos> positions,
                           CudaAttentionMode attention = CudaAttentionMode::Naive,
                           PositionMode mode = PositionMode::Exact);
    // W8 or W4-LS3 only, with dynamic FlashFast decode and matching quantized
    // eager prefill. The device weight owner must outlive all graph executions.
    CudaQwen3GraphExecutor(const Qwen3Config& config, const CudaQuantWeights& weights,
                           cudaStream_t stream, std::size_t max_sequences, std::size_t max_tokens);
    // The original quantized constructors retain Dynamic (per-row) replay.
    CudaQwen3GraphExecutor(const Qwen3Config& config, const CudaQuantWeights& weights,
                           cudaStream_t stream, std::size_t max_sequences, std::size_t max_tokens,
                           PositionMode mode);
    // Borrow a fresh, empty BF16 paged pool and its explicit stream. The caller
    // keeps both alive and exclusively owned until destruction. All dynamic
    // positions and page rows use one FLASH_PAGED graph; mixed batches run eager.
    CudaQwen3GraphExecutor(const Qwen3Config& config, const DeviceModelWeights& weights,
                           KVCachePagedCuda& cache);
    // Dynamic preserves serial replay. Batched uses one graph for all active
    // rows in a covered batch; the device table is updated before launch.
    CudaQwen3GraphExecutor(const Qwen3Config& config, const DeviceModelWeights& weights,
                           KVCachePagedCuda& cache, PositionMode mode);
    CudaQwen3GraphExecutor(const Qwen3Config& config, const CudaQuantWeights& weights,
                           KVCachePagedCuda& cache);
    CudaQwen3GraphExecutor(const Qwen3Config& config, const CudaQuantWeights& weights,
                           KVCachePagedCuda& cache, PositionMode mode);
    ~CudaQwen3GraphExecutor();
    CudaQwen3GraphExecutor(const CudaQwen3GraphExecutor&) = delete;
    CudaQwen3GraphExecutor& operator=(const CudaQwen3GraphExecutor&) = delete;

    void prepare_sequence(SeqId id, Pos capacity);
    void release_sequence(SeqId id);
    // Exact: one covered decode row on slot zero. Dynamic: a nonempty batch
    // of distinct decode rows, any live slots, one serial launch per row.
    // Batched: one launch for the complete covered batch, even if padded.
    // A mixed or uncovered batch falls back as a whole before submission.
    // Input/output storage is borrowed until synchronize(). Do not retry a
    // failed submission: discard the executor after a device execution error.
    [[nodiscard]] Path forward_batch(const Batch& batch, std::span<const Tensor> ids,
                                     std::span<Tensor> logits);
    void synchronize();
    [[nodiscard]] std::size_t captured_nodes(Pos position) const noexcept;
    [[nodiscard]] std::size_t graph_count() const noexcept;
    // Read-only diagnostics for Batched contiguous execution. Same-stream
    // lease only; invalid after release. Never pass borrowed memory as I/O.
    [[nodiscard]] cuda::ContiguousKVView decode_prefix(std::size_t layer, SeqId id, Pos length) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace leaf
#endif
