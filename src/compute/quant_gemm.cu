#include "quant_gemm.h"

#include <utility>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace leaf::cuda {
namespace {
using BF = __nv_bfloat16;
constexpr int tile = 128; // four input elements per lane
constexpr int threads = 256;
constexpr int warps = threads / 32;

void check(cudaError_t status, const char* op) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

struct Range {
    std::uintptr_t begin;
    std::size_t size;
    bool overlaps(Range b) const {
        return begin <= b.begin ? b.begin - begin < size : begin - b.begin < b.size;
    }
};

Range matrix(const Tensor& t, Device device, DType type, const QuantMeta* meta = nullptr) {
    const auto address = reinterpret_cast<std::uintptr_t>(t.data);
    if (!address || t.device != device || t.rank != -1 || t.dtype != type || t.quant != meta ||
        t.shape.size() != 2 || t.shape[0] <= 0 || t.shape[1] <= 0 ||
        t.shape[0] > std::numeric_limits<int>::max() || t.shape[1] > std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid quantized matrix descriptor");
    const auto physical = meta ? meta->storage_dtype : type;
    const auto size = meta && physical == DType::U8
        ? checked_multiply(static_cast<std::size_t>(t.shape[0]), 1 + (t.shape[1] - 1) / 2)
        : tensor_byte_size(physical, t.shape);
    if (address % dtype_size(physical) || size > std::numeric_limits<std::uintptr_t>::max() - address)
        throw std::invalid_argument("invalid quantized matrix range");
    return {address, size};
}

__device__ __forceinline__ int nibble(unsigned bits) {
    return static_cast<int>((bits & 15U) ^ 8U) - 8;
}

template<bool W4>
__device__ __forceinline__ int4 load_codes(const std::int8_t* w, int col) {
    if constexpr (W4) {
        const auto bits = *reinterpret_cast<const std::uint16_t*>(w + col / 2);
        return make_int4(nibble(bits), nibble(bits >> 4), nibble(bits >> 8), nibble(bits >> 12));
    } else {
        const auto bytes = *reinterpret_cast<const char4*>(w + col);
        return make_int4(bytes.x, bytes.y, bytes.z, bytes.w);
    }
}

// A warp processes 128 columns per iteration. W8 shares one scale across
// the warp; W4 uses four scales, each shared by eight adjacent lanes.
template<class Out, bool Packed, bool W4>
__global__ void gemv(const BF* x, const std::int8_t* codes, const float* scales,
                     Out* y, int n, int k, int groups) {
    const auto row = static_cast<std::size_t>(blockIdx.x) * warps + threadIdx.x / 32;
    if (row >= static_cast<std::size_t>(n)) return;
    const int lane = threadIdx.x % 32;
    const auto* w = codes + row * (W4 ? 1 + (k - 1) / 2 : k);
    float acc = 0;
    for (int t = 0; t <= (k - 1) / tile; ++t) {
        const int col = t * tile + lane * 4;
        if constexpr (!Packed) {
            if (col >= k) continue; // do not read a scale past the last group
        }
        const float scale = scales[row * groups + col / (W4 ? 32 : 128)];
        if constexpr (Packed) {
            const auto q = load_codes<W4>(w, col);
            const uint2 a = *reinterpret_cast<const uint2*>(x + col);
            acc += __uint_as_float(a.x << 16) * (scale * q.x);
            acc += __uint_as_float(a.x & 0xffff0000U) * (scale * q.y);
            acc += __uint_as_float(a.y << 16) * (scale * q.z);
            acc += __uint_as_float(a.y & 0xffff0000U) * (scale * q.w);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                if (col + i < k) {
                    const int j = col + i;
                    const int code = W4 ? nibble(static_cast<unsigned char>(w[j / 2]) >> (4 * (j % 2))) : w[j];
                    acc += static_cast<float>(x[j]) * (scale * code);
                }
        }
    }
    #pragma unroll
    for (int d = 16; d; d /= 2) acc += __shfl_down_sync(0xffffffffU, acc, d);
    if (!lane) y[row] = static_cast<Out>(acc);
}

// One warp owns an output column for all Rows. Load and dequantize each
// four-code vector once, then reuse it without changing GEMV's K order.
template<int Rows, class Out, bool Packed, bool W4>
__global__ void decode_rows(const BF* x, const std::int8_t* codes, const float* scales,
                            Out* y, int n, int k, int groups) {
    const auto row = static_cast<std::size_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= static_cast<std::size_t>(n)) return;
    const auto* w = codes + row * (W4 ? 1 + (k - 1) / 2 : k);
    const int lane = threadIdx.x;
    float acc[Rows]{};
    // Each tile spans four K32 groups for W4, one K128 group for W8.
    for (int t = 0; t <= (k - 1) / tile; ++t) {
        const int col = t * tile + lane * 4;
        if constexpr (!Packed) {
            if (col >= k) continue;
        }
        const float scale = scales[row * groups + col / (W4 ? 32 : 128)];
        if constexpr (Packed) {
            const auto q = load_codes<W4>(w, col);
            const float4 d = make_float4(scale * q.x, scale * q.y, scale * q.z, scale * q.w);
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const auto a = *reinterpret_cast<const uint2*>(x + static_cast<std::size_t>(r) * k + col);
                acc[r] += __uint_as_float(a.x << 16) * d.x;
                acc[r] += __uint_as_float(a.x & 0xffff0000U) * d.y;
                acc[r] += __uint_as_float(a.y << 16) * d.z;
                acc[r] += __uint_as_float(a.y & 0xffff0000U) * d.w;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (col + i >= k) break;
                const int j = col + i;
                const int code = W4 ? nibble(static_cast<unsigned char>(w[j / 2]) >> (4 * (j % 2))) : w[j];
                const float d = scale * code;
                #pragma unroll
                for (int r = 0; r < Rows; ++r)
                    acc[r] += static_cast<float>(x[static_cast<std::size_t>(r) * k + col + i]) * d;
            }
        }
    }
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) acc[r] += __shfl_down_sync(0xffffffffU, acc[r], delta);
    }
    if (!lane) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) y[static_cast<std::size_t>(r) * n + row] = static_cast<Out>(acc[r]);
    }
}

template<class Out, bool W4>
void launch_decode(const Tensor& x, const Tensor& w, Tensor& y, int n, int k, int groups, cudaStream_t stream) {
    const auto* in = static_cast<const BF*>(x.data);
    const auto* codes = static_cast<const std::int8_t*>(w.data);
    const auto* scales = static_cast<const float*>(w.quant->scales->data);
    const auto blocks = 1 + (n - 1) / warps;
    auto* out = static_cast<Out*>(y.data);
    constexpr auto alignment = W4 ? alignof(std::uint16_t) : alignof(char4);
    const bool packed = k % tile == 0 && reinterpret_cast<std::uintptr_t>(in) % alignof(uint2) == 0 &&
                        reinterpret_cast<std::uintptr_t>(codes) % alignment == 0;
    const auto launch = [&]<int Rows>() {
        const dim3 block(32, warps);
        if (packed) decode_rows<Rows, Out, true, W4><<<blocks, block, 0, stream>>>(in, codes, scales, out, n, k, groups);
        else decode_rows<Rows, Out, false, W4><<<blocks, block, 0, stream>>>(in, codes, scales, out, n, k, groups);
    };
    switch (x.shape[0]) {
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        case 5: launch.template operator()<5>(); break;
        case 6: launch.template operator()<6>(); break;
        case 7: launch.template operator()<7>(); break;
        case 8: launch.template operator()<8>(); break;
        default: throw std::invalid_argument("quantized decode requires 2..8 rows");
    }
    check(cudaGetLastError(), "quantized batch projection launch");
}

template<bool W4>
__global__ void expand(const std::int8_t* codes, const float* scales, BF* dst,
                       std::size_t count, int k, int groups) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        if constexpr (W4) {
            // One byte belongs to one row and never spans a K32 boundary.
            const auto stride = 1 + (k - 1) / 2;
            const auto col = k % 2 ? (i % stride) * 2 : (2 * i) % k;
            const auto index = k % 2 ? (i / stride) * k + col : 2 * i;
            const auto group = k % 32 ? (i / stride) * groups + col / 32 : i / 16;
            const float scale = scales[group];
            const auto bits = static_cast<unsigned char>(codes[i]);
            dst[index] = __float2bfloat16_rn(nibble(bits) * scale);
            if (k % 2 == 0 || col + 1 < static_cast<std::size_t>(k))
                dst[index + 1] = __float2bfloat16_rn(nibble(bits >> 4) * scale);
        } else {
            const auto group = k % 128 == 0 ? i / 128 : (i / k) * groups + (i % k) / 128;
            dst[i] = __float2bfloat16_rn(codes[i] * scales[group]);
        }
    }
}

template<class Out, bool W4>
void launch_row(const Tensor& x, const Tensor& w, Tensor& y, int n, int k, int groups, cudaStream_t stream) {
    const auto* in = static_cast<const BF*>(x.data);
    const auto* codes = static_cast<const std::int8_t*>(w.data);
    const auto* scales = static_cast<const float*>(w.quant->scales->data);
    const auto blocks = 1 + (n - 1) / warps;
    auto* out = static_cast<Out*>(y.data);
    constexpr auto alignment = W4 ? alignof(std::uint16_t) : alignof(char4);
    if (k % tile == 0 && reinterpret_cast<std::uintptr_t>(in) % alignof(uint2) == 0 &&
        reinterpret_cast<std::uintptr_t>(codes) % alignment == 0)
        gemv<Out, true, W4><<<blocks, threads, 0, stream>>>(in, codes, scales, out, n, k, groups);
    else
        gemv<Out, false, W4><<<blocks, threads, 0, stream>>>(in, codes, scales, out, n, k, groups);
    check(cudaGetLastError(), "quantized GEMV launch");
}
} // namespace

QuantBlasContext::QuantBlasContext(cudaStream_t stream) : QuantBlasContext(BlasContext(stream)) {}

QuantBlasContext::QuantBlasContext(BlasContext&& context) : blas_(std::move(context)) {
    if (cublasSetMathMode(blas_.handle_, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cannot configure full-precision cuBLAS reduction for quantized weights");
}

template<bool W4, bool Decode = false>
static void project(BlasContext& context, const Tensor& input, const Tensor& weight, Tensor& output, Tensor* scratch) {
    constexpr int group = W4 ? 32 : 128;
    constexpr auto storage = W4 ? DType::U8 : DType::I8;
    const Device device{Backend::CUDA, context.device()};
    const auto* meta = weight.quant;
    if (!meta || meta->storage_dtype != storage || meta->compute_dtype != DType::BF16 ||
        meta->group_size != group || !meta->scales || meta->zero_points ||
        (output.dtype != DType::BF16 && output.dtype != DType::F32))
        throw std::invalid_argument(W4 ? "expected symmetric W4A16 K32" : "expected symmetric W8A16 K128");
    const auto x = matrix(input, device, DType::BF16);
    const auto w = matrix(weight, device, DType::BF16, meta);
    const auto s = matrix(*meta->scales, device, DType::F32);
    const auto y = matrix(output, device, output.dtype);
    const int n = static_cast<int>(weight.shape[0]), k = static_cast<int>(weight.shape[1]);
    const int groups = 1 + (k - 1) / group;
    if (input.shape[1] != k || output.shape[0] != input.shape[0] || output.shape[1] != n ||
        meta->scales->shape[0] != n || meta->scales->shape[1] != groups || w.overlaps(s) ||
        y.overlaps(x) || y.overlaps(w) || y.overlaps(s))
        throw std::invalid_argument("quantized shape mismatch or overlap");
    int current = -1;
    check(cudaGetDevice(&current), "query quantized projection device");
    if (current != device.index) throw std::invalid_argument("quantized projection device is not current");
    if constexpr (Decode) {
        if (output.dtype == DType::F32) launch_decode<float, W4>(input, weight, output, n, k, groups, context.stream());
        else launch_decode<BF, W4>(input, weight, output, n, k, groups, context.stream());
        return;
    }
    if (input.shape[0] == 1) {
        if (output.dtype == DType::F32) launch_row<float, W4>(input, weight, output, n, k, groups, context.stream());
        else launch_row<BF, W4>(input, weight, output, n, k, groups, context.stream());
        return;
    }
    if (!scratch) throw std::invalid_argument("quantized prefill requires caller workspace");
    const auto tmp = matrix(*scratch, device, DType::BF16);
    if (!std::ranges::equal(scratch->shape, weight.shape) || tmp.overlaps(w) || tmp.overlaps(s) ||
        tmp.overlaps(x) || tmp.overlaps(y))
        throw std::invalid_argument("invalid quantized workspace or overlap");
    const auto blocks = std::min<std::size_t>(65535, 1 + (w.size - 1) / threads);
    expand<W4><<<static_cast<unsigned>(blocks), threads, 0, context.stream()>>>(
        static_cast<const std::int8_t*>(weight.data), static_cast<const float*>(meta->scales->data),
        static_cast<BF*>(scratch->data), w.size, k, groups);
    check(cudaGetLastError(), "quantized expansion launch");
    matmul(context, input, *scratch, output);
}

void matmul_w8(QuantBlasContext& context, const Tensor& input, const Tensor& weight, Tensor& output, Tensor* scratch) {
    project<false>(context.blas_, input, weight, output, scratch);
}

void decode_w8(QuantBlasContext& context, const Tensor& input, const Tensor& weight, Tensor& output) {
    project<false, true>(context.blas_, input, weight, output, nullptr);
}

void decode_w4(QuantBlasContext& context, const Tensor& input, const Tensor& weight, Tensor& output) {
    project<true, true>(context.blas_, input, weight, output, nullptr);
}

void matmul_w4(QuantBlasContext& context, const Tensor& input, const Tensor& weight, Tensor& output, Tensor* scratch) {
    project<true>(context.blas_, input, weight, output, scratch);
}
} // namespace leaf::cuda
