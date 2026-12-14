#include "attention_flash_detail.cuh"
#include "contiguous_kv_cuda.h"
#include "attention_flash_tc.cuh"
#include "attention_flash_decode.cuh"

#include <array>

namespace leaf::cuda {
namespace {
template<class T>
struct ContiguousKV {
    const T* k;
    const T* v;

    __device__ void select_slot(std::size_t offset) {
        k += offset;
        v += offset;
    }

    __device__ void stage(int token, int head, int heads, int dim, int lane, float* keys, float* values) const {
        const auto base = (static_cast<std::size_t>(token) * heads + head) * dim;
        for (int d = lane; d < dim; d += 32) {
            keys[d] = static_cast<float>(k[base + d]);
            values[d] = static_cast<float>(v[base + d]);
        }
    }
};
} // namespace

void batch_detail::attention(const DenseKV& kv, std::size_t layer, const Tensor& q, float scale,
                             Tensor& output, cudaStream_t stream) {
    using BF = __nv_bfloat16;
    const dim3 grid(16, 1, static_cast<unsigned>(q.shape[0]));
    const auto* keys = reinterpret_cast<const BF*>(kv.pool + layer * 2 * kv.plane);
    const auto* values = keys + kv.plane;
    const auto* query = static_cast<const BF*>(q.data);
    auto* out = static_cast<BF*>(output.data);
    if (kv.scalar) {
        const ContiguousKV<BF> layout{keys, values};
        flash_detail::flash_kernel<0, 1, true><<<grid, flash_detail::query_tile * 32, 0, stream>>>(
            query, layout, out, 1, kv.rows, 16, 8, 128, scale, true);
        flash_detail::check(cudaGetLastError(), "batch scalar FLASH decode");
    }
    if (kv.split) {
        flash_decode::decode<<<grid, 1024, 0, stream>>>(query, keys, values, out, kv.rows, 8, scale);
        flash_detail::check(cudaGetLastError(), "batch split FLASH decode");
    }
}

void attention_flash(const Tensor& q, const Tensor& k, const Tensor& v, float scale,
                     bool causal, Tensor& output, cudaStream_t stream) {
    using namespace flash_detail;
    const auto bytes = validate_query(q, output, scale);
    const auto k_bytes = tensor_bytes(k), v_bytes = tensor_bytes(v);
    if (k.dtype != q.dtype || v.dtype != q.dtype || k.device != q.device || v.device != q.device ||
        !std::ranges::equal(k.shape, v.shape) || q.shape[0] > k.shape[0] || k.shape[0] > 2048 ||
        q.shape[1] % k.shape[1] != 0 || q.shape[2] != k.shape[2] ||
        overlaps(output.data, bytes, k.data, k_bytes) || overlaps(output.data, bytes, v.data, v_bytes))
        throw std::invalid_argument("invalid FLASH K/V or output overlap");
    const auto len = static_cast<int>(k.shape[0]), heads = static_cast<int>(k.shape[1]);
    if (q.dtype == DType::BF16) {
        using T = __nv_bfloat16;
        const ContiguousKV<T> layout{static_cast<const T*>(k.data), static_cast<const T*>(v.data)};
        // Keep short queries and decode on the generic path.
        if (q.shape[0] >= 512 && q.shape[2] == 128) {
            if (q.shape[1] / heads == 2)
                launch<T, 128, 2>(q, layout, len, heads, scale, causal, output, stream);
            else
                launch<T, 128>(q, layout, len, heads, scale, causal, output, stream);
        } else {
            launch<T>(q, layout, len, heads, scale, causal, output, stream);
        }
    } else {
        launch<float>(q, ContiguousKV<float>{static_cast<const float*>(k.data), static_cast<const float*>(v.data)},
                      len, heads, scale, causal, output, stream);
    }
    check(cudaGetLastError(), "FLASH attention launch");
}

#ifdef LEAF_ENABLE_CUDA_GRAPH
using Step = graph_detail::DecodeStep;
#else
struct Step;
#endif

template<bool Fast, bool Recording = false>
static void borrowed_impl(const Tensor& q, const ContiguousKVView& kv, float scale,
                              bool causal, Tensor& output, [[maybe_unused]] const Step* step = nullptr) {
    using namespace flash_detail;
    const auto out_bytes = validate_query(q, output, scale);
    if (kv.device != q.device.index || kv.dtype != q.dtype || kv.kv_len < q.shape[0] ||
        kv.kv_len > 2048 || kv.kv_heads == 0 || static_cast<std::size_t>(q.shape[1]) % kv.kv_heads ||
        kv.head_dim != static_cast<std::size_t>(q.shape[2]))
        throw std::invalid_argument("invalid borrowed FLASH prefix, GQA, dtype or device");
    const auto width = dtype_size(kv.dtype);
    const auto count = checked_multiply(static_cast<std::size_t>(kv.kv_len),
                                       checked_multiply(kv.kv_heads, kv.head_dim));
    const auto bytes = checked_multiply(count, width);
    const auto pool = reinterpret_cast<std::uintptr_t>(kv.pool_base);
    if (!pool || !kv.pool_bytes || pool % width ||
        kv.pool_bytes > std::numeric_limits<std::uintptr_t>::max() - pool ||
        overlaps(output.data, out_bytes, kv.pool_base, kv.pool_bytes))
        throw std::invalid_argument("invalid borrowed FLASH pool or output overlap");
    for (const void* ptr : {kv.keys, kv.values}) {
        const auto address = reinterpret_cast<std::uintptr_t>(ptr);
        if (!ptr || address % width || address < pool || address - pool > kv.pool_bytes ||
            bytes > kv.pool_bytes - (address - pool))
            throw std::invalid_argument("borrowed FLASH prefix is outside its pool");
    }
    if (overlaps(kv.keys, bytes, kv.values, bytes))
        throw std::invalid_argument("borrowed FLASH K/V prefixes overlap");
    cudaStreamCaptureStatus capture{};
    check(cudaStreamIsCapturing(kv.stream, &capture), "borrowed FLASH capture query");
    if constexpr (Recording) {
        static_assert(Fast);
        if (capture != cudaStreamCaptureStatusActive || q.shape[0] != 1 || kv.kv_len < 2)
            throw std::logic_error("expected active single-token FLASH decode capture");
#ifdef LEAF_ENABLE_CUDA_GRAPH
        if (step) {
            if (q.dtype != DType::BF16) throw std::invalid_argument("dynamic decode requires BF16");
            // Position and physical slot vary, but the reduction algorithm
            // is fixed for all rows in this bucket.
            if (flash_decode::try_decode(q, kv, scale, output, step)) return;
            using T = __nv_bfloat16;
            const ContiguousKV<T> layout{static_cast<const T*>(kv.keys), static_cast<const T*>(kv.values)};
            launch<T>(q, layout, step, static_cast<int>(kv.kv_heads), scale, causal, output, kv.stream);
            check(cudaGetLastError(), "record dynamic scalar FLASH");
            return;
        }
#endif
    } else if (capture != cudaStreamCaptureStatusNone) {
        throw std::logic_error("borrowed FLASH requires eager execution");
    }
    if constexpr (Fast) {
        if (flash_decode::try_decode(q, kv, scale, output, static_cast<int>(kv.kv_len))) return;
        if (flash_tc::try_prefill(q, kv, scale, causal, output)) return;
    }
    const std::array<std::int64_t, 3> shape{kv.kv_len, static_cast<Pos>(kv.kv_heads), static_cast<Pos>(kv.head_dim)};
    // Tensor is an unqualified storage descriptor; attention_flash only reads
    // these inputs. Never expose either borrowed address as a writable output.
    const Tensor k{const_cast<void*>(kv.keys), kv.dtype, shape, {Backend::CUDA, kv.device}};
    const Tensor v{const_cast<void*>(kv.values), kv.dtype, shape, {Backend::CUDA, kv.device}};
    attention_flash(q, k, v, scale, causal, output, kv.stream);
}

void attention_flash_borrowed(const Tensor& q, const ContiguousKVView& kv, float scale,
                              bool causal, Tensor& output) {
    borrowed_impl<false>(q, kv, scale, causal, output);
}

void attention_flash_fast(const Tensor& q, const ContiguousKVView& kv, float scale,
                          bool causal, Tensor& output) {
    borrowed_impl<true>(q, kv, scale, causal, output);
}
#ifdef LEAF_ENABLE_CUDA_GRAPH
void graph_detail::record_flash_decode(const graph_detail::DecodeRecording&, const Tensor& q,
                                       const ContiguousKVView& kv, float scale, Tensor& output, const DecodeStep* step) {
    borrowed_impl<true, true>(q, kv, scale, true, output, step);
}
#endif
} // namespace leaf::cuda
