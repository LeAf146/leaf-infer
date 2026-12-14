#include "attention_flash_detail.cuh"
#include "paged_kv_cuda.h"

namespace leaf::cuda {
namespace {
template<class T>
struct PagedKV {
    const T* k;
    const T* v;
    const BlockId* ids;
    std::size_t stride;
    std::size_t pool_blocks;
    int page;
    __device__ void select_slot(std::size_t row_offset) { ids += row_offset; }

    __device__ void stage(int token, int head, int heads, int dim, int lane, float* keys, float* values) const {
        const int logical = token / page;
        const auto physical = ids[logical];
        // A provider never returns an invalid ID. Fail visibly without an
        // out-of-pool access if the mapping was corrupted on the device.
        if (physical >= pool_blocks) {
            for (int d = lane; d < dim; d += 32) {
                keys[d] = 0.0F;
                values[d] = CUDART_NAN_F;
            }
            return;
        }
        const auto within = static_cast<std::size_t>(token - logical * page);
        const auto base = physical * stride + (within * heads + head) * dim;
        for (int d = lane; d < dim; d += 32) {
            keys[d] = static_cast<float>(k[base + d]);
            values[d] = static_cast<float>(v[base + d]);
        }
    }
};

std::uintptr_t address(const void* ptr, std::size_t alignment, std::size_t bytes) {
    const auto start = reinterpret_cast<std::uintptr_t>(ptr);
    if (!ptr || start % alignment || bytes > std::numeric_limits<std::uintptr_t>::max() - start)
        throw std::invalid_argument("invalid FLASH_PAGED address range");
    return start;
}

template<bool Recording = false>
void validate_pages(const PagedKVView& kv, const Tensor& q, const Tensor& out, std::size_t bytes) {
    if (kv.device != q.device.index || kv.dtype != q.dtype || kv.kv_len < q.shape[0] || kv.kv_len > 2048 ||
        !kv.kv_heads || static_cast<std::size_t>(q.shape[1]) % kv.kv_heads ||
        kv.head_dim != static_cast<std::size_t>(q.shape[2]) || !kv.block_size ||
        kv.block_count != 1 + static_cast<std::size_t>(kv.kv_len - 1) / kv.block_size ||
        kv.block_count > kv.pool_blocks || kv.block_count > kv.table_entries)
        throw std::invalid_argument("invalid FLASH_PAGED prefix, GQA, dtype or device");

    const auto width = dtype_size(kv.dtype);
    const auto token = checked_multiply(checked_multiply(kv.kv_heads, kv.head_dim), width);
    const auto plane = checked_multiply(kv.block_size, token);
    const auto layer = checked_multiply(2, plane);
    const auto pool_bytes = checked_multiply(kv.pool_blocks, kv.page_stride_bytes);
    const auto table_bytes = checked_multiply(kv.table_entries, sizeof(BlockId));
    const auto pool = address(kv.pool_base, width, pool_bytes);
    const auto table = address(kv.table_base, alignof(BlockId), table_bytes);
    const auto k = address(kv.keys, width, plane), v = address(kv.values, width, plane);
    const auto ids = address(kv.block_ids, alignof(BlockId), kv.block_count * sizeof(BlockId));
    if (!kv.page_stride_bytes || kv.page_stride_bytes % layer || k < pool ||
        k - pool > kv.page_stride_bytes - layer || (k - pool) % layer || v != k + plane ||
        ids < table || ids - table > table_bytes - kv.block_count * sizeof(BlockId) ||
        flash_detail::overlaps(out.data, bytes, kv.pool_base, pool_bytes) ||
        flash_detail::overlaps(out.data, bytes, kv.table_base, table_bytes))
        throw std::invalid_argument("invalid FLASH_PAGED layout or output overlap");
    cudaStreamCaptureStatus capture{};
    flash_detail::check(cudaStreamIsCapturing(kv.stream, &capture), "FLASH_PAGED capture query");
    if constexpr (Recording) {
        if (capture != cudaStreamCaptureStatusActive || q.shape[0] != 1 || kv.block_ids != kv.table_base)
            throw std::logic_error("invalid private paged decode capture");
    } else if (capture != cudaStreamCaptureStatusNone) {
        throw std::logic_error("FLASH_PAGED requires an eager stream");
    }
}

template<class T>
void dispatch(const Tensor& q, const PagedKVView& kv, float scale, bool causal, Tensor& output) {
    // Clamp only the divisor: a page larger than the prefix is never crossed.
    const auto page = std::min(kv.block_size, static_cast<std::size_t>(kv.kv_len));
    const PagedKV<T> layout{static_cast<const T*>(kv.keys), static_cast<const T*>(kv.values),
                            kv.block_ids, kv.page_stride_bytes / sizeof(T), kv.pool_blocks, static_cast<int>(page)};
    flash_detail::launch<T>(q, layout, static_cast<int>(kv.kv_len), static_cast<int>(kv.kv_heads),
                            scale, causal, output, kv.stream);
}
} // namespace

void batch_detail::attention(const PagedRows& kv, std::size_t layer, const Tensor& q, float scale,
                             Tensor& output, cudaStream_t stream) {
    using T = __nv_bfloat16;
    const auto* keys = reinterpret_cast<const T*>(kv.pool + layer * 2 * kv.plane);
    const PagedKV<T> layout{keys, keys + kv.plane, kv.table, kv.stride, kv.pool_blocks, kv.page};
    const dim3 grid(16, 1, static_cast<unsigned>(q.shape[0]));
    // Match direct paged eager even for histories beyond the dense split threshold.
    flash_detail::flash_kernel<0, 1><<<grid, flash_detail::query_tile * 32, 0, stream>>>(
        static_cast<const T*>(q.data), layout, static_cast<T*>(output.data), 1, kv.rows, 16, 8, 128, scale, true);
    flash_detail::check(cudaGetLastError(), "batch paged FLASH decode");
}

void attention_flash_paged(const Tensor& q, const PagedKVView& kv, float scale, bool causal, Tensor& output) {
    const auto bytes = flash_detail::validate_query(q, output, scale);
    validate_pages(kv, q, output, bytes);
    if (q.dtype == DType::BF16) dispatch<__nv_bfloat16>(q, kv, scale, causal, output);
    else dispatch<float>(q, kv, scale, causal, output);
    flash_detail::check(cudaGetLastError(), "FLASH_PAGED attention launch");
}

#ifdef LEAF_ENABLE_CUDA_GRAPH
void graph_detail::record_paged_decode(const DecodeRecording&, const Tensor& q, const PagedKVView& kv,
                                       float scale, Tensor& output, const DecodeStep* step) {
    const auto bytes = flash_detail::validate_query(q, output, scale);
    validate_pages<true>(kv, q, output, bytes);
    if (!step || q.dtype != DType::BF16) throw std::invalid_argument("invalid paged graph descriptor");
    using T = __nv_bfloat16;
    // Unlike eager, the one-token scratch length is not the replay limit.
    const auto page = std::min<std::size_t>(kv.block_size, 2048);
    const PagedKV<T> layout{static_cast<const T*>(kv.keys), static_cast<const T*>(kv.values),
                            kv.table_base, kv.page_stride_bytes / sizeof(T), kv.pool_blocks, static_cast<int>(page)};
    flash_detail::launch<T>(q, layout, step, static_cast<int>(kv.kv_heads), scale, true, output, kv.stream);
    flash_detail::check(cudaGetLastError(), "record paged FLASH decode");
}
#endif
} // namespace leaf::cuda
