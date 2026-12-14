#pragma once

#include "ops_cuda.h"
#include "contiguous_kv_cuda.h"
#include "decode_batch_cuda.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace leaf::cuda::flash_detail {
constexpr int query_tile = 8;
constexpr int key_tile = 32; // one lane per score
constexpr int max_dim = flash_max_head_dim;
constexpr unsigned warp_mask = 0xffffffffU;

__device__ inline float warp_max(float x) {
    #pragma unroll
    for (int offset = 16; offset; offset /= 2)
        x = fmaxf(x, __shfl_xor_sync(warp_mask, x, offset));
    return x;
}

__device__ inline float warp_sum(float x) {
    #pragma unroll
    for (int offset = 16; offset; offset /= 2)
        x += __shfl_xor_sync(warp_mask, x, offset);
    return x;
}

__device__ inline int visible_length(int length) { return length; }
__device__ inline int visible_length(const batch_detail::Row* row) {
    return static_cast<int>(row->position) + 1;
}
#ifdef LEAF_ENABLE_CUDA_GRAPH
__device__ inline int visible_length(const graph_detail::DecodeStep* step) {
    return static_cast<int>(step->position) + 1;
}
#endif

// One warp owns a query position. Paired heads reuse the same register
// loads of K and V but have independent dot products and softmax states.
// No score array grows with kv_len. Inactive warps still stage KV and take
// both barriers, including for the last partial tile of queries.
template<int HeadDim, int HeadsPerBlock, bool SplitLongRows = false, class T, class Layout, class Length>
__global__ void flash_kernel(const T* q, Layout layout, T* output,
                             int q_len, Length length, int q_heads, int kv_heads,
                             int runtime_dim, float scale, bool causal) {
    if constexpr (std::is_same_v<Length, const batch_detail::Row*>) {
        length += blockIdx.z;
        if (length->position < 0) {
            // No slot belongs to padding. Clear the private activation before
            // downstream fixed-width projections, without touching any KV.
            const auto base = (static_cast<std::size_t>(blockIdx.z) * q_heads + blockIdx.x) * runtime_dim;
            if (threadIdx.x < static_cast<unsigned>(runtime_dim)) output[base + threadIdx.x] = static_cast<T>(0.0f);
            return;
        }
        // Uniform across the CTA, before any cooperative load or barrier.
        if constexpr (SplitLongRows) {
            if (visible_length(length) >= flash_split_min_kv) return;
        }
        const auto offset = static_cast<std::size_t>(blockIdx.z) * q_heads * runtime_dim;
        q += offset;
        output += offset;
    }
    const int kv_len = visible_length(length);
    if constexpr (std::is_pointer_v<Length>) layout.select_slot(length->slot_offset);
    static_assert(HeadDim >= 0 && HeadDim <= max_dim);
    static_assert(HeadsPerBlock == 1 || HeadsPerBlock == 2);
    const int dim = HeadDim == 0 ? runtime_dim : HeadDim;
    __shared__ float queries[query_tile][HeadsPerBlock][max_dim];
    // Padding avoids bank conflicts when adjacent lanes read different keys
    // at a fixed column. V is read in the opposite direction, across columns.
    __shared__ float keys[key_tile][max_dim + 1];
    __shared__ float values[key_tile][max_dim];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int head = blockIdx.x * HeadsPerBlock;
    const int kv_head = HeadsPerBlock == 2 ? static_cast<int>(blockIdx.x) : head / (q_heads / kv_heads);
    const int first = blockIdx.y * query_tile;
    const int row = first + warp;
    const int prefix = kv_len - q_len;
    const int visible = row >= q_len ? 0 : (causal ? prefix + row + 1 : kv_len);
    const int tile_end = causal ? min(kv_len, prefix + first + query_tile) : kv_len;
    const auto q_base = (static_cast<std::size_t>(row) * q_heads + head) * dim;
    if (row < q_len) {
        #pragma unroll
        for (int h = 0; h < HeadsPerBlock; ++h)
            for (int d = lane; d < dim; d += 32)
                queries[warp][h][d] = static_cast<float>(q[q_base + h * dim + d]);
    }

    struct HeadState {
        float maximum = -CUDART_INF_F;
        float denominator = 0.0F;
        float normalized[max_dim / 32]{};
    } states[HeadsPerBlock];
    for (int begin = 0; begin < tile_end; begin += key_tile) {
        const int count = min(key_tile, tile_end - begin);
        for (int j = warp; j < count; j += query_tile) {
            // Layout resolves one token for the whole warp. Page boundaries
            // and the 32-key softmax tiles need not coincide.
            layout.stage(begin + j, kv_head, kv_heads, dim, lane, keys[j], values[j]);
        }
        __syncthreads(); // includes the initial Q loads

        const int valid = min(count, visible - begin);
        if (valid > 0) { // warp-uniform: never reduce an entirely masked tile
            float dot[HeadsPerBlock]{};
            if (lane < valid) {
                #pragma unroll (HeadDim == 128 ? 128 : 8)
                for (int d = 0; d < dim; ++d) {
                    const float key = keys[lane][d];
                    #pragma unroll
                    for (int h = 0; h < HeadsPerBlock; ++h) dot[h] += queries[warp][h][d] * key;
                }
            }
            float probability[HeadsPerBlock]{};
            bool contributes[HeadsPerBlock]{};
            #pragma unroll
            for (int h = 0; h < HeadsPerBlock; ++h) {
                auto& state = states[h];
                const float score = lane < valid ? dot[h] * scale : -CUDART_INF_F;
                const float tile_max = warp_max(score);
                // Skip only this head's massless tile. A later tile may be finite.
                if (tile_max == -CUDART_INF_F) continue;
                contributes[h] = true;
                const float next_max = fmaxf(state.maximum, tile_max);
                const float old_mass = state.denominator * expf(state.maximum - next_max);
                const float p = lane < valid ? expf(score - next_max) : 0.0F;
                state.denominator = old_mass + warp_sum(p);
                state.maximum = next_max;
                // Normalize before multiplying V: the unnormalized sum can
                // overflow even when the weighted average is representable.
                const float inverse = 1.0F / state.denominator;
                const float keep = old_mass * inverse;
                probability[h] = p * inverse;
                #pragma unroll
                for (int i = 0; i < max_dim / 32; ++i) state.normalized[i] *= keep;
            }
            for (int j = 0; j < valid; ++j) {
                float weight[HeadsPerBlock];
                #pragma unroll
                for (int h = 0; h < HeadsPerBlock; ++h) weight[h] = __shfl_sync(warp_mask, probability[h], j);
                #pragma unroll
                for (int i = 0; i < max_dim / 32; ++i) {
                    const int d = lane + i * 32;
                    if (d >= dim) continue;
                    const float value = values[j][d];
                    #pragma unroll
                    for (int h = 0; h < HeadsPerBlock; ++h) {
                        // A massless tile is a true no-op for this head,
                        // even for a retained -0. Shuffles stay warp-wide.
                        if (contributes[h]) states[h].normalized[i] += weight[h] * value;
                    }
                }
            }
        }
        __syncthreads(); // all warps must finish reading before reusing K/V
    }
    if (row < q_len) {
        #pragma unroll
        for (int h = 0; h < HeadsPerBlock; ++h) {
            #pragma unroll
            for (int i = 0; i < max_dim / 32; ++i) {
                const int d = lane + i * 32;
                if (d < dim) output[q_base + h * dim + d] = static_cast<T>(
                    states[h].denominator > 0.0F ? states[h].normalized[i] : CUDART_NAN_F);
            }
        }
    }
}

inline void check(cudaError_t status, const char* action) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}

inline std::size_t tensor_bytes(const Tensor& t) {
    if (t.device.backend != Backend::CUDA || t.device.index < 0 || t.quant || !t.data ||
        (t.dtype != DType::F32 && t.dtype != DType::BF16) ||
        reinterpret_cast<std::uintptr_t>(t.data) % dtype_size(t.dtype) != 0 ||
        t.shape.size() != 3 || t.shape[0] <= 0 || t.shape[1] <= 0 || t.shape[2] <= 0)
        throw std::invalid_argument("FLASH requires aligned nonempty rank-3 CUDA FP32/BF16 tensors");
    return tensor_byte_size(t.dtype, t.shape);
}

inline bool overlaps(const void* a, std::size_t as, const void* b, std::size_t bs) {
    const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
    return x <= y ? y - x < as : x - y < bs;
}

inline std::size_t validate_query(const Tensor& q, const Tensor& output, float scale) {
    const auto bytes = tensor_bytes(q);
    (void)tensor_bytes(output);
    if (!std::isfinite(scale) || scale <= 0 || output.dtype != q.dtype || output.device != q.device ||
        !std::ranges::equal(q.shape, output.shape) || q.shape[2] > max_dim ||
        overlaps(output.data, bytes, q.data, bytes))
        throw std::invalid_argument("invalid FLASH query, output or scale");
    if (q.shape[1] > std::numeric_limits<int>::max()) throw std::overflow_error("FLASH head grid overflow");
    int current = -1;
    check(cudaGetDevice(&current), "FLASH device query");
    if (current != q.device.index) throw std::invalid_argument("FLASH device is not current");
    return bytes;
}

template<class T, int HeadDim = 0, int HeadsPerBlock = 1, class Layout, class Length>
void launch(const Tensor& q, Layout layout, Length kv_len, int kv_heads, float scale,
            bool causal, Tensor& output, cudaStream_t stream) {
    const auto q_len = static_cast<int>(q.shape[0]);
    const auto q_heads = static_cast<int>(q.shape[1]);
    const dim3 grid(q_heads / HeadsPerBlock, (q_len + query_tile - 1) / query_tile);
    flash_kernel<HeadDim, HeadsPerBlock><<<grid, query_tile * 32, 0, stream>>>(
        static_cast<const T*>(q.data), layout,
        static_cast<T*>(output.data), q_len, kv_len, q_heads, kv_heads, static_cast<int>(q.shape[2]), scale, causal);
}
} // namespace leaf::cuda::flash_detail
