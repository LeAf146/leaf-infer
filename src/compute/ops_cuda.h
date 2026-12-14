#pragma once

#include "tensor.h"

#include <cublas_v2.h>

#include <cuda_runtime_api.h>

namespace leaf::cuda {

class BlasContext {
public:
    explicit BlasContext(cudaStream_t stream = nullptr);
    // Caller-owned cudaMalloc storage must outlive the context and all queued work.
    BlasContext(cudaStream_t stream, void* workspace, std::size_t bytes);
    ~BlasContext();
    BlasContext(const BlasContext&) = delete;
    BlasContext& operator=(const BlasContext&) = delete;
    BlasContext(BlasContext&& other) noexcept;
    BlasContext& operator=(BlasContext&& other) noexcept;

    [[nodiscard]] cudaStream_t stream() const noexcept { return stream_; }
    [[nodiscard]] int device() const noexcept { return device_; }

private:
    cublasHandle_t handle_ = nullptr;
    cudaStream_t stream_ = nullptr;
    int device_ = -1;
    friend class QuantBlasContext;
    friend void matmul(BlasContext&, const Tensor&, const Tensor&, Tensor&);
};

// Computes output[M,N] = input[M,K] * weight[N,K]^T for contiguous
// device tensors. Inputs share FP32/FP16/BF16 dtype; output matches it
// or is FP32. Enqueues with FP32 accumulation and does not synchronize.
// The caller keeps the same CUDA device current and the stream alive.
void matmul(BlasContext& context, const Tensor& input, const Tensor& weight, Tensor& output);

// Small BF16 decode GEMM [B,K] x [N,K]^T -> [B,N], B=2..8. Each
// weight is shared by every active row. FP32 partials, one BF16 rounding.
enum class DecodeReduction { HalfWarp, Warp };
void decode_projection(BlasContext& context, const Tensor& input, const Tensor& weight, Tensor& output,
                       DecodeReduction reduction = DecodeReduction::HalfWarp);

// Same last-dimension RMSNorm semantics as the CPU reference. Supports
// FP32/BF16 with FP32 statistics; caller keeps the device and stream valid.
void rms_norm(const Tensor& input, const Tensor& weight, float epsilon, Tensor& output,
              cudaStream_t stream = cudaStreamPerThread);

// Fused residual=round_dtype(a+b), output=RMSNorm(residual,weight).
// FP32/BF16 contiguous CUDA tensors; residual/output match the input shape.
// Preserves the separate add's rounding before FP32 RMS statistics. Both
// outputs must be disjoint from every input and each other (no in-place).
// Enqueues one kernel; caller retains storage until stream completion.
void add_rms_norm(const Tensor& a,const Tensor& b,const Tensor& weight,float epsilon,
                  Tensor& residual,Tensor& output,cudaStream_t stream=cudaStreamPerThread);

// Asynchronous elementwise SiLU(gate) * up. Supports FP32/BF16 and
// exact aliasing. Partial overlap is rejected; caller keeps memory alive.
void swiglu(const Tensor& gate, const Tensor& up, Tensor& output,
            cudaStream_t stream = cudaStreamPerThread);

// Split-half RoPE for [..., heads, head_dim], FP32/BF16. Enqueues on
// stream and supports exact in-place operation; position is an absolute index.
void rope(const Tensor& input, Pos position, float theta, Tensor& output,
          cudaStream_t stream = cudaStreamPerThread);

// NAIVE contiguous GQA attention for q [q_len,q_heads,dim], k/v
// [kv_len,kv_heads,dim]. Causal queries align to the KV tail. Uses
// per-query shared score storage; initial 2048-token engine limit applies.
void attention_naive(const Tensor& q, const Tensor& k, const Tensor& v, float scale,
                     bool causal, Tensor& output, cudaStream_t stream = cudaStreamPerThread);

inline constexpr int flash_max_head_dim = 128;

// Tiled online-softmax attention on contiguous [tokens,heads,dim] CUDA tensors.
// FP32/BF16, 1 <= q_len <= kv_len <= 2048, 1 <= dim <= 128; q_heads must
// be divisible by kv_heads. Causal queries align to the KV tail. Output must
// not overlap any input. Use finite V and scores with a finite row maximum;
// a tile of -Inf scores contributes no mass. The caller keeps the device
// current and the buffers alive; no allocation or stream synchronization.
void attention_flash(const Tensor& q, const Tensor& k, const Tensor& v, float scale,
                     bool causal, Tensor& output, cudaStream_t stream = cudaStreamPerThread);

struct ContiguousKVView;
// Eager and captured decode must change reduction order at the same length.
inline constexpr Pos flash_split_min_kv = 256;
// Same FLASH math, reading an unmodified, live contiguous-prefix view on its
// bound stream. Eager only; output must not overlap Q or any part of the pool.
void attention_flash_borrowed(const Tensor& q, const ContiguousKVView& kv, float scale,
                              bool causal, Tensor& output);

// Opt-in borrowed FLASH. Eligible BF16 queries use Tensor Core QK on long
// prefill or warp-partitioned KV on single-token decode. Other shapes use
// the same scalar math as attention_flash_borrowed.
void attention_flash_fast(const Tensor& q, const ContiguousKVView& kv, float scale,
                          bool causal, Tensor& output);
#ifdef LEAF_ENABLE_CUDA_GRAPH
namespace graph_detail {
class DecodeRecording;
struct DecodeStep;
// The owner validates every submitted cursor. For dynamic capture all three
// operations read the same stream-ordered device position, never host memory.
void record_rope(const DecodeRecording&, Tensor& row, const Pos* position, float theta, cudaStream_t stream);
void record_flash_decode(const DecodeRecording&, const Tensor& q, const ContiguousKVView& kv,
                         float scale, Tensor& output, const DecodeStep* step = nullptr);
}
#endif

struct PagedKVView;
#ifdef LEAF_ENABLE_CUDA_GRAPH
namespace graph_detail {
void record_paged_decode(const DecodeRecording&, const Tensor& q, const PagedKVView& layout,
                         float scale, Tensor& output, const DecodeStep* step);
}
#endif
// Same numerical and GQA contract; pass an unmodified, live provider view.
// Reads directly on its stream (eager only). Output must be caller-owned
// storage disjoint from Q, the Group's entire KV pool and its device tables.
void attention_flash_paged(const Tensor& q, const PagedKVView& kv, float scale,
                           bool causal, Tensor& output);

// Gathers rows from table[vocabulary,hidden] using device I32 token IDs
// into output[token_count,hidden]. IDs must be in range; invalid IDs produce
// zero rows to avoid device OOB. FP32/BF16 only, asynchronous on stream.
void embedding_lookup(const Tensor& table, const Tensor& token_ids, Tensor& output,
                      cudaStream_t stream = cudaStreamPerThread);

// Asynchronous elementwise residual add; FP32/BF16, exact aliases allowed.
void add(const Tensor& a, const Tensor& b, Tensor& output,
         cudaStream_t stream = cudaStreamPerThread);

} // namespace leaf::cuda
