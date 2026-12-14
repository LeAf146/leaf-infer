#pragma once

#include "attention.h"
#include "config.h"
#include "ops_cuda.h"
#include "kv_cache_cuda.h"
#include "quant_gemm.h"
#include "quant_weights_cuda.h"

#include <cstddef>
#include <span>
#include <type_traits>

namespace leaf {

// Choices are fixed before construction. Flash consumes gathered K/V;
// FlashPaged uses a device table, FlashBorrowed a read-only contiguous prefix.
// Both direct modes require eager-compatible Group capabilities.
enum class ResidualNormMode { Separate, Fused };
using CudaAttentionMode = AttentionAlgo;

enum class CudaWeightMode { BF16, W8, W4 };

template<ResidualNormMode, CudaAttentionMode, CudaWeightMode>
class CudaQwen3ExecutorT;

namespace cuda::graph_detail { class DecodeRecording; }
class KVCachePagedCuda;
#ifdef LEAF_ENABLE_CUDA_GRAPH
class CudaQwen3GraphExecutor;
namespace cuda::graph_detail {
// The graph owner authorizes capture only for its isolated scratch sequence.
class DecodeRecording final {
    friend class ::leaf::CudaQwen3GraphExecutor;
    explicit DecodeRecording(KVCacheCuda& group, const DecodeStep* dynamic = nullptr)
        : dense(&group), pages(nullptr), step(dynamic) {}
    explicit DecodeRecording(KVCachePagedCuda& group, const DecodeStep* dynamic)
        : dense(nullptr), pages(&group), step(dynamic) {}
public:
    DecodeRecording(const DecodeRecording&) = delete;
    KVCacheCuda* const dense;
    KVCachePagedCuda* const pages;
    const DecodeStep* const step; // null for exact-position capture
};
} // namespace cuda::graph_detail
#endif

// One stateless Qwen3 transformer block. Scratch memory is reserved once;
// hidden input/output are caller-owned, contiguous BF16 CUDA tensors [tokens,hidden].
// The Group and BlasContext must outlive this Layer. Construction binds one
// stable KVCache layer view; forward does not inspect the Group's layout.
template<ResidualNormMode Mode, CudaAttentionMode Attention = CudaAttentionMode::Naive,
         CudaWeightMode Format = CudaWeightMode::BF16>
class CudaQwen3LayerT {
    static constexpr bool quantized = Format != CudaWeightMode::BF16;
    static_assert(!quantized || (Mode == ResidualNormMode::Separate &&
                  (Attention == CudaAttentionMode::FlashFast || Attention == CudaAttentionMode::FlashPaged)));
public:
    using Weights = std::conditional_t<quantized, DeviceQuantLayer, DeviceLayerWeights>;
    using Context = std::conditional_t<quantized, cuda::QuantBlasContext, cuda::BlasContext>;
    static constexpr bool supports_batch = Mode == ResidualNormMode::Separate &&
        (Attention == CudaAttentionMode::FlashFast || Attention == CudaAttentionMode::FlashPaged);
    CudaQwen3LayerT(const Qwen3Config& config, const Weights& weights,
                    std::size_t layer_index, KVCacheGroupCuda& kv, Context& blas,
                    std::size_t max_tokens = Qwen3Config::context_limit);
    ~CudaQwen3LayerT();
    CudaQwen3LayerT(const CudaQwen3LayerT&) = delete;
    CudaQwen3LayerT& operator=(const CudaQwen3LayerT&) = delete;

    // Enqueues one prefill chunk or decode step. KV at [position,position+M)
    // must not already be committed for this layer. Caller owns both activations.
    void forward(SeqId seq_id, Pos position, const Tensor& hidden_in, Tensor& hidden_out);

private:
    // Only the matching executor can lend storage. Public construction
    // keeps an independent allocation, including for standalone layer tests.
    friend class CudaQwen3ExecutorT<Mode, Attention, Format>;
    using DecodeLayout = std::conditional_t<Attention == CudaAttentionMode::FlashPaged,
                                            cuda::batch_detail::PagedRows, cuda::batch_detail::DenseKV>;
    void decode_rows(const DecodeLayout& layout, const Tensor& input, Tensor& output,
                     const cuda::graph_detail::DecodeRecording* capture = nullptr) requires supports_batch;
    static std::size_t scratch_bytes(const Qwen3Config& config, std::size_t max_tokens);
    CudaQwen3LayerT(const Qwen3Config& config, const Weights& weights,
                    std::size_t layer_index, KVCacheGroupCuda& kv, Context& blas,
                    std::size_t max_tokens, std::span<std::byte> scratch);

#ifdef LEAF_ENABLE_CUDA_GRAPH
    void record_decode(const cuda::graph_detail::DecodeRecording& recording, Pos position, const Tensor& input, Tensor& output)
        requires (Attention == CudaAttentionMode::FlashFast || Attention == CudaAttentionMode::FlashPaged);
#endif
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

using CudaQwen3Layer = CudaQwen3LayerT<ResidualNormMode::Separate>;
using CudaQwen3FusedResidualLayer = CudaQwen3LayerT<ResidualNormMode::Fused>;
using CudaQwen3FlashLayer = CudaQwen3LayerT<ResidualNormMode::Separate, CudaAttentionMode::Flash>;
using CudaQwen3FlashPagedLayer = CudaQwen3LayerT<ResidualNormMode::Separate, CudaAttentionMode::FlashPaged>;
using CudaQwen3BorrowedFlashLayer = CudaQwen3LayerT<ResidualNormMode::Separate, CudaAttentionMode::FlashBorrowed>;

} // namespace leaf
