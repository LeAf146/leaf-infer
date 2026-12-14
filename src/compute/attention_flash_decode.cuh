#pragma once

#include "attention_flash_detail.cuh"
#include "contiguous_kv_cuda.h"

namespace leaf::cuda::flash_decode {
namespace {
using BF = __nv_bfloat16;
constexpr int splits = 32;
constexpr int dim = 128;
constexpr int lanes = 32;
constexpr int width = dim / lanes;

// Each warp owns a strided subset of keys. Four contiguous columns per lane
// give a coalesced 256-byte row, for both the dot product and the V pass.
struct Pack { float x[width]; };
__device__ __forceinline__ Pack load(const BF* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    return {{__uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000U),
             __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000U)}};
}

// A fully masked tile must be a no-op, even for a retained negative zero.
// On heads containing -Inf scores, update in the original 32-key order.
// All scores are already visible; only the first warp is needed here.
__device__ void ordered_value(const float* scores, const BF* v, BF* out, int length,
                              std::size_t stride, int lane) {
    float high = -CUDART_INF_F, mass = 0.0F;
    float acc[width]{};
    for (int start = 0; start < length; start += lanes) {
        const int count = min(lanes, length - start);
        const float x = lane < count ? scores[start + lane] : -CUDART_INF_F;
        const float tile_max = flash_detail::warp_max(x);
        if (tile_max == -CUDART_INF_F) continue;
        const float next = fmaxf(high, tile_max);
        const float old = mass * expf(high - next);
        const float p = expf(x - next);
        high = next;
        mass = old + flash_detail::warp_sum(p);
        const float inv = 1.0F / mass;
        #pragma unroll
        for (int d = 0; d < width; ++d) acc[d] *= old * inv;
        for (int j = 0; j < count; ++j) {
            const float w = __shfl_sync(0xffffffffU, p * inv, j);
            #pragma unroll
            for (int d = 0; d < width; ++d)
                acc[d] += w * static_cast<float>(v[(start + j) * stride + lane + d * lanes]);
        }
    }
    #pragma unroll
    for (int d = 0; d < width; ++d)
        out[lane + d * lanes] = __float2bfloat16_rn(mass > 0.0F ? acc[d] : CUDART_NAN_F);
}

// q_len == 1 sees the entire prefix, including the just-appended token.
// Share only one head's scores, not the K/V rows or a global split buffer.
template<class Length>
__global__ __launch_bounds__(splits * lanes) void decode(const BF* q, const BF* k, const BF* v, BF* out, Length visible, int kv_heads, float scale) {
    if constexpr (std::is_same_v<Length, const batch_detail::Row*>) {
        visible += blockIdx.z;
        if (flash_detail::visible_length(visible) < flash_split_min_kv) return;
        const auto offset = static_cast<std::size_t>(blockIdx.z) * gridDim.x * dim;
        q += offset;
        out += offset;
    }
    const int length = flash_detail::visible_length(visible);
    if constexpr (std::is_pointer_v<Length>) {
        k += visible->slot_offset;
        v += visible->slot_offset;
    }
    __shared__ float scores[2048];
    __shared__ float maxima[splits], sums[splits], partial[splits][dim];
    const int lane = threadIdx.x % lanes, split = threadIdx.x / lanes;
    const int head = blockIdx.x, col = lane * width;
    const auto q_offset = static_cast<std::size_t>(head) * dim + col;
    const auto stride = static_cast<std::size_t>(kv_heads) * dim;
    const auto base = static_cast<std::size_t>(head / 2) * dim + col;
    const auto query = load(q + q_offset);
    float high = -CUDART_INF_F;
    bool has_masked = false;
    for (int t = split; t < length; t += splits) {
        const auto key = load(k + t * stride + base);
        float dot = 0;
        #pragma unroll
        for (int d = 0; d < width; ++d) dot += query.x[d] * key.x[d];
        const float score = flash_detail::warp_sum(dot) * scale;
        if (lane == 0) scores[t] = score;
        has_masked |= score == -CUDART_INF_F;
        high = fmaxf(high, score);
    }
    if (lane == 0) maxima[split] = high;
    if (__syncthreads_or(has_masked)) {
        if (split == 0) ordered_value(scores, v + (static_cast<std::size_t>(head) / 2) * dim, out + static_cast<std::size_t>(head) * dim, length, stride, lane);
        return;
    }
    // Each lane owns one partition statistic.
    static_assert(splits == lanes);
    const float maximum = flash_detail::warp_max(maxima[lane]);
    float sum = 0;
    for (int i = threadIdx.x; i < length; i += splits * lanes) {
        const float p = expf(scores[i] - maximum);
        scores[i] = p;
        sum += p;
    }
    sum = flash_detail::warp_sum(sum);
    if (lane == 0) sums[split] = sum;
    __syncthreads();
    const float inverse = 1.0F / flash_detail::warp_sum(sums[lane]);
    Pack acc{};
    for (int t = split; t < length; t += splits) {
        const float weight = scores[t] * inverse;
        const auto value = load(v + t * stride + base);
        #pragma unroll
        for (int d = 0; d < width; ++d) acc.x[d] += weight * value.x[d];
    }
    #pragma unroll
    for (int d = 0; d < width; ++d) partial[split][col + d] = acc.x[d];
    __syncthreads();
    if (threadIdx.x < dim) {
        float value = 0.0F;
        #pragma unroll
        for (int s = 0; s < splits; ++s) value += partial[s][threadIdx.x];
        out[static_cast<std::size_t>(head) * dim + threadIdx.x] = __float2bfloat16_rn(value);
    }
}
} // namespace

template<class Length>
inline bool try_decode(const Tensor& q, const ContiguousKVView& kv, float scale, Tensor& out, Length visible) {
    if (q.shape[0] != 1 || kv.kv_len < flash_split_min_kv || q.dtype != DType::BF16 || q.shape[2] != dim ||
        static_cast<std::size_t>(q.shape[1]) != 2 * kv.kv_heads ||
        (reinterpret_cast<std::uintptr_t>(q.data) | reinterpret_cast<std::uintptr_t>(kv.keys) |
         reinterpret_cast<std::uintptr_t>(kv.values)) % alignof(uint2) != 0) return false;
    decode<<<static_cast<unsigned>(q.shape[1]), splits * lanes, 0, kv.stream>>>(
        static_cast<const BF*>(q.data), static_cast<const BF*>(kv.keys), static_cast<const BF*>(kv.values),
        static_cast<BF*>(out.data), visible, static_cast<int>(kv.kv_heads), scale);
    flash_detail::check(cudaGetLastError(), "FLASH split decode launch");
    return true;
}
} // namespace leaf::cuda::flash_decode
