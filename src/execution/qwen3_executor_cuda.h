#pragma once

#include "qwen3_layer_cuda.h"
#include "scheduler_fifo.h"
#include "tokenizer.h"

#include <span>

namespace leaf {

// Single-GPU eager runner. The KV sequences must already be prepared; all
// calls use one CUDA stream and return final-position FP32 logits. A Batch is
// validated in full. The default constructor enqueues rows serially.
// Layer scratch is shared only inside this Executor, never with its hidden
// ping-pong buffers or KV. Do not submit concurrently or change its stream.
// The Group and BlasContext outlive the Executor. Cache existence/cursors and
// paged block availability are checked while layers execute; a forward failure
// may follow partial device submission. Do not retry that Batch.
template<ResidualNormMode Mode, CudaAttentionMode Attention = CudaAttentionMode::Naive,
         CudaWeightMode Format = CudaWeightMode::BF16>
class CudaQwen3ExecutorT {
public:
    using Weights = std::conditional_t<Format == CudaWeightMode::BF16, DeviceModelWeights, DeviceQuantModel>;
    using Context = typename CudaQwen3LayerT<Mode, Attention, Format>::Context;
    CudaQwen3ExecutorT(const Qwen3Config& config,const Weights& weights,
                       KVCacheGroupCuda& kv,Context& blas,
                       std::size_t max_tokens=Qwen3Config::context_limit);
    // With explicit capacity, BF16, W8 and W4-LS3 decode batches of 2..max_decode_rows
    // share GEMMs and attention grids. Other batches retain serial execution.
    using DecodeCache = std::conditional_t<Attention == CudaAttentionMode::FlashPaged, KVCachePagedCuda, KVCacheCuda>;
    static constexpr bool supports_batch = CudaQwen3LayerT<Mode, Attention, Format>::supports_batch;
    CudaQwen3ExecutorT(const Qwen3Config& config, const Weights& weights, DecodeCache& kv,
                       Context& blas, std::size_t max_tokens, std::size_t max_decode_rows) requires (supports_batch);
    ~CudaQwen3ExecutorT();
    CudaQwen3ExecutorT(const CudaQwen3ExecutorT&)=delete;
    CudaQwen3ExecutorT& operator=(const CudaQwen3ExecutorT&)=delete;

    void forward_tokens(SeqId seq_id,Pos position,const Tensor& token_ids,Tensor& logits_out);

    // Executes on the same stream using preallocated workspace. Inputs and
    // outputs are aligned with Batch::seq_ids;
    // each output is FP32 [1,vocab]. Caller retains all storage until stream completion.
    void forward_batch(const Batch& batch,std::span<const Tensor> token_ids,
                       std::span<Tensor> logits_out);

private:
#ifdef LEAF_ENABLE_CUDA_GRAPH
    friend class CudaQwen3GraphExecutor;
    [[nodiscard]] cuda::batch_detail::ReplayBuffers record_batch(
        const cuda::graph_detail::DecodeRecording& recording, std::size_t width)
        requires supports_batch;
    void record_decode(const cuda::graph_detail::DecodeRecording& recording, Pos position, const Tensor& ids, Tensor& logits)
        requires (Attention == CudaAttentionMode::FlashFast || Attention == CudaAttentionMode::FlashPaged);
#endif
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Existing callers retain NAIVE. The Flash alias changes attention only;
// combination with residual fusion requires explicitly selecting both modes.
using CudaQwen3Executor = CudaQwen3ExecutorT<ResidualNormMode::Separate>;
using CudaQwen3FusedResidualExecutor = CudaQwen3ExecutorT<ResidualNormMode::Fused>;
using CudaQwen3FlashExecutor = CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::Flash>;
using CudaQwen3BorrowedFlashExecutor = CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashBorrowed>;
using CudaQwen3FastFlashExecutor = CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashFast>;
using CudaQwen3W8Executor = CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashFast, CudaWeightMode::W8>;
using CudaQwen3W4Executor = CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashFast, CudaWeightMode::W4>;
// Direct device-table reads require Paged or Prefix KV. No implicit fallback.
using CudaQwen3FlashPagedExecutor = CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashPaged>;
using CudaQwen3W8PagedExecutor = CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashPaged, CudaWeightMode::W8>;
using CudaQwen3W4PagedExecutor = CudaQwen3ExecutorT<ResidualNormMode::Separate, CudaAttentionMode::FlashPaged, CudaWeightMode::W4>;

} // namespace leaf
