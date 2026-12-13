#pragma once

#include "attention_flash_detail.cuh"

namespace leaf::cuda::flash_tc {
namespace {
using BF = __nv_bfloat16;
constexpr int rows = 64;
constexpr int dim = 128;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// m16n8k16.row.col: a group of four lanes owns two rows eight apart.
// Each lane has two consecutive columns in each row of the FP32 result.
struct Query { unsigned x[4]; };
struct Scores { float x[4]; };

__device__ __forceinline__ unsigned pair(const BF* p) {
    return *reinterpret_cast<const unsigned*>(p);
}

__device__ __forceinline__ void dot(Scores& c, const Query& a, const BF* k) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
        : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(pair(k)), "r"(pair(k + 8)));
}
#endif

// Four warps stage 32 keys/values together. Each warp computes 16 queries
// of one head, masking the causal tail after MMA. No score matrix in GMEM.
__global__ void prefill(const BF* q, const BF* k, const BF* v, BF* out,
                        int nq, int nk, int heads, float scale, bool causal) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) BF keys[32][dim + 8], values[32][dim + 8];
    constexpr unsigned mask = 0xffffffffU;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int group = lane / 4, col = 2 * (lane % 4);
    const int head = blockIdx.x, first = rows * blockIdx.y;
    const int row = first + 16 * warp + group;
    const int end = causal ? min(nk, nk - nq + first + rows) : nk;
    const auto stride = static_cast<std::size_t>(heads) * dim;
    const int visible[2]{causal ? nk - nq + row + 1 : nk, causal ? nk - nq + row + 9 : nk};
    Query query[8]{};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (row + r * 8 < nq) {
                const auto offset = (row + r * 8) * stride + head * dim + i * 16 + col;
                query[i].x[r] = pair(q + offset);
                query[i].x[r + 2] = pair(q + offset + 8);
            }
        }
    }
    float result[16][4]{};
    float maximum[2]{-CUDART_INF_F, -CUDART_INF_F}, mass[2]{};
    for (int begin = 0; begin < end; begin += 32) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = j * 8 + threadIdx.x / 16, d = (threadIdx.x % 16) * 8;
            uint4 key{}, value{};
            if (begin + t < end) {
                const auto offset = (begin + t) * (stride / 2) + (head / 2) * dim + d;
                key = *reinterpret_cast<const uint4*>(k + offset);
                value = *reinterpret_cast<const uint4*>(v + offset);
            }
            *reinterpret_cast<uint4*>(&keys[t][d]) = key;
            *reinterpret_cast<uint4*>(&values[t][d]) = value;
        }
        __syncthreads();
        Scores score[4]{};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                dot(score[j], query[i], &keys[j * 8 + group][i * 16 + col]);
        }
        bool update[2];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int count = row + 8 * r < nq ? visible[r] - begin : 0;
            float high = -CUDART_INF_F;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float& x = score[j].x[2 * r + c];
                    x = 8 * j + col + c < count ? x * scale : -CUDART_INF_F;
                    high = fmaxf(high, x);
                }
            }
            high = fmaxf(high, __shfl_xor_sync(mask, high, 1));
            high = fmaxf(high, __shfl_xor_sync(mask, high, 2));
            update[r] = high != -CUDART_INF_F;
            // Masked or all -Inf tiles must preserve the previous state, even -0.
            const float next = update[r] ? fmaxf(high, maximum[r]) : 0.0F;
            float sum = 0.0F;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float& x = score[j].x[2 * r + c];
                    x = expf(x - next);
                    sum += x;
                }
            }
            sum += __shfl_xor_sync(mask, sum, 1);
            sum += __shfl_xor_sync(mask, sum, 2);
            if (update[r]) {
                const float old = mass[r] * expf(maximum[r] - next);
                maximum[r] = next;
                mass[r] = old + sum;
                const float inv = 1.0F / mass[r];
                const float keep = old * inv;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    score[j].x[2 * r] *= inv;
                    score[j].x[2 * r + 1] *= inv;
                }
                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    result[d][2 * r] *= keep;
                    result[d][2 * r + 1] *= keep;
                }
            }
        }
        // Do not round probabilities to BF16. Broadcast within each group
        // before the per-row predicate; all lanes participate in shuffles.
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll 1
            for (int s = 0; s < 8; ++s) {
                const int t = 8 * j + s;
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const float p = __shfl_sync(mask, (s & 1) ? score[j].x[2*r+1] : score[j].x[2*r], s / 2, 4);
                    if (update[r] && begin + t < visible[r]) {
                        #pragma unroll
                        for (int d = 0; d < 16; ++d) {
                            result[d][2*r] += p * static_cast<float>(values[t][d * 8 + col]);
                            result[d][2*r+1] += p * static_cast<float>(values[t][d * 8 + col + 1]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        if (row + r * 8 >= nq) continue;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            const auto offset = (row + r * 8) * stride + head * dim + d * 8 + col;
            out[offset] = __float2bfloat16_rn(result[d][r * 2]);
            out[offset + 1] = __float2bfloat16_rn(result[d][r * 2 + 1]);
        }
    }
#else
    // A binary compiled from pre-sm80 PTX must never enter this path.
    asm volatile("trap;");
#endif
}
} // namespace

// Called after validation of both the query and the borrowed allocation.
inline bool try_prefill(const Tensor& q, const ContiguousKVView& kv, float scale, bool causal, Tensor& out) {
    if (q.dtype != DType::BF16 || q.shape[0] < 512 || q.shape[2] != dim ||
        static_cast<std::size_t>(q.shape[1]) != 2 * kv.kv_heads ||
        (reinterpret_cast<std::uintptr_t>(q.data) | reinterpret_cast<std::uintptr_t>(kv.keys) |
         reinterpret_cast<std::uintptr_t>(kv.values)) % 16 != 0) return false;
    cudaFuncAttributes attr{};
    flash_detail::check(cudaFuncGetAttributes(&attr, prefill), "FLASH MMA kernel attributes");
    if (attr.binaryVersion < 80 || attr.ptxVersion < 80) return false;
    const int n = static_cast<int>(q.shape[0]), heads = static_cast<int>(q.shape[1]);
    prefill<<<dim3(heads, (n + rows - 1) / rows), 128, 0, kv.stream>>>(
        static_cast<const BF*>(q.data), static_cast<const BF*>(kv.keys), static_cast<const BF*>(kv.values),
        static_cast<BF*>(out.data), n, static_cast<int>(kv.kv_len), heads, scale, causal);
    flash_detail::check(cudaGetLastError(), "FLASH MMA launch");
    return true;
}
} // namespace leaf::cuda::flash_tc
