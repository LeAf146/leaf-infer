#include "ops_cuda.h"
#include "decode_batch_cuda.h"
#include "rms_norm_detail.h"
#include "pointwise_detail.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace leaf::cuda {
namespace {
void check_cuda(cudaError_t status, const char* action) {
    if (status != cudaSuccess) throw std::runtime_error(std::string(action) + ": " + cudaGetErrorString(status));
}
void check_blas(cublasStatus_t status, const char* action) {
    if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(action) + ": cuBLAS status " + std::to_string(status));
}
std::size_t bytes(const Tensor& tensor) {
    if (tensor.device.backend != Backend::CUDA || tensor.device.index < 0 || tensor.quant != nullptr ||
        tensor.rank != -1 || tensor.shape.size() != 2 || tensor.shape[0] <= 0 || tensor.shape[1] <= 0 ||
        tensor.data == nullptr) {
        throw std::invalid_argument("CUDA matmul requires contiguous, unquantized device matrices");
    }
    if (tensor.dtype != DType::F32 && tensor.dtype != DType::F16 && tensor.dtype != DType::BF16) {
        throw std::invalid_argument("CUDA matmul supports FP32, FP16 or BF16");
    }
    if (reinterpret_cast<std::uintptr_t>(tensor.data) % dtype_size(tensor.dtype) != 0) {
        throw std::invalid_argument("CUDA matmul requires aligned tensor storage");
    }
    return tensor_byte_size(tensor.dtype, tensor.shape);
}
bool overlaps(const void* a, std::size_t a_bytes, const void* b, std::size_t b_bytes) {
    const auto x = reinterpret_cast<std::uintptr_t>(a);
    const auto y = reinterpret_cast<std::uintptr_t>(b);
    return x <= y ? y - x < a_bytes : x - y < b_bytes;
}
void ensure_device(const Tensor& tensor, int expected) {
    if (tensor.device.index != expected) throw std::invalid_argument("CUDA matmul device ordinal mismatch");
}
} // namespace

BlasContext::BlasContext(cudaStream_t stream) : stream_(stream) {
    check_cuda(cudaGetDevice(&device_), "cudaGetDevice");
    check_blas(cublasCreate(&handle_), "cublasCreate");
    try {
        check_blas(cublasSetStream(handle_, stream_), "cublasSetStream");
        check_blas(cublasSetPointerMode(handle_, CUBLAS_POINTER_MODE_HOST), "cublasSetPointerMode");
    } catch (...) {
        cublasDestroy(handle_);
        handle_ = nullptr;
        throw;
    }
}

BlasContext::BlasContext(cudaStream_t stream, void* workspace, std::size_t size) : BlasContext(stream) {
    if (!workspace || !size || reinterpret_cast<std::uintptr_t>(workspace) % 256 != 0)
        throw std::invalid_argument("cuBLAS workspace must be nonempty and 256-byte aligned");
    check_blas(cublasSetWorkspace(handle_, workspace, size), "cublasSetWorkspace");
}

BlasContext::~BlasContext() {
    if (handle_) cublasDestroy(handle_);
}

BlasContext::BlasContext(BlasContext&& other) noexcept
    : handle_(std::exchange(other.handle_, nullptr)), stream_(std::exchange(other.stream_, nullptr)),
      device_(std::exchange(other.device_, -1)) {}

BlasContext& BlasContext::operator=(BlasContext&& other) noexcept {
    if (this != &other) {
        if (handle_) cublasDestroy(handle_);
        handle_ = std::exchange(other.handle_, nullptr);
        stream_ = std::exchange(other.stream_, nullptr);
        device_ = std::exchange(other.device_, -1);
    }
    return *this;
}

void matmul(BlasContext& context, const Tensor& input, const Tensor& weight, Tensor& output) {
    const auto input_bytes = bytes(input), weight_bytes = bytes(weight), output_bytes = bytes(output);
    if (input.dtype != weight.dtype || (input.dtype != output.dtype && output.dtype != DType::F32)) {
        throw std::invalid_argument("CUDA matmul requires matching inputs and same-type or FP32 output");
    }
    ensure_device(input, context.device_);
    ensure_device(weight, context.device_);
    ensure_device(output, context.device_);
    if (input.shape[1] != weight.shape[1] || output.shape[0] != input.shape[0] ||
        output.shape[1] != weight.shape[0]) throw std::invalid_argument("CUDA matmul shape mismatch");
    if (overlaps(output.data, output_bytes, input.data, input_bytes) ||
        overlaps(output.data, output_bytes, weight.data, weight_bytes)) {
        throw std::invalid_argument("CUDA matmul output overlaps an input");
    }
    const auto m = input.shape[0], k = input.shape[1], n = weight.shape[0];
    if (m > std::numeric_limits<int>::max() || n > std::numeric_limits<int>::max() ||
        k > std::numeric_limits<int>::max()) throw std::overflow_error("CUDA matmul dimension exceeds cuBLAS integer range");

    cudaDataType_t type;
    switch (input.dtype) {
    case DType::F32: type = CUDA_R_32F; break;
    case DType::F16: type = CUDA_R_16F; break;
    case DType::BF16: type = CUDA_R_16BF; break;
    default: throw std::invalid_argument("unsupported CUDA matmul dtype");
    }
    const float alpha = 1.0F, beta = 0.0F;
    check_blas(cublasGemmEx(context.handle_, CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(n), static_cast<int>(m), static_cast<int>(k), &alpha,
        weight.data, type, static_cast<int>(k), input.data, type, static_cast<int>(k), &beta,
        output.data, output.dtype == DType::F32 ? CUDA_R_32F : type, static_cast<int>(n), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "cublasGemmEx");
}

namespace {
// Match the measured sm_89 reductions: standalone 1024x1024 K/V uses
// a whole warp per column, unlike the K/V slice of a packed QKV projection.
template<int Rows, int Lanes>
__global__ void project_rows(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                             __nv_bfloat16* __restrict__ y, int k, int n) {
    const int col = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (col >= n) return;
    float acc[Rows]{};
    const auto* weights = w + static_cast<std::size_t>(col) * k;
    #pragma unroll 4
    for (int j = lane; j < k; j += Lanes) {
        const float value = __bfloat162float(weights[j]);
        #pragma unroll
        for (int r = 0; r < Rows; ++r)
            acc[r] = __fmaf_rn(__bfloat162float(x[r * k + j]), value, acc[r]);
    }
    // A partial last CTA may have only one valid half warp. The mask must
    // still cover every lane of that half after an uneven K iteration.
    const unsigned mask = Lanes == 32 ? 0xffffffffu : ((threadIdx.y & 1) ? 0xffff0000u : 0x0000ffffu);
    #pragma unroll
    for (int delta = Lanes / 2; delta; delta >>= 1) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r)
            acc[r] += __shfl_down_sync(mask, acc[r], delta, Lanes);
    }
    if (!lane) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) y[r * n + col] = __float2bfloat16_rn(acc[r]);
    }
}
} // namespace

void decode_projection(BlasContext& context, const Tensor& input, const Tensor& weight, Tensor& output,
                       DecodeReduction reduction) {
    const auto xb = bytes(input), wb = bytes(weight), yb = bytes(output);
    const auto rows = input.shape[0], k = input.shape[1], n = weight.shape[0];
    if (input.dtype != DType::BF16 || weight.dtype != DType::BF16 || output.dtype != DType::BF16 ||
        input.device != Device{Backend::CUDA, context.device()} || weight.device != input.device ||
        output.device != input.device || rows < 2 || rows > 8 || weight.shape[1] != k ||
        output.shape[0] != rows || output.shape[1] != n || k > std::numeric_limits<int>::max() / 8 ||
        n > std::numeric_limits<int>::max() / 8 || overlaps(output.data, yb, input.data, xb) ||
        overlaps(output.data, yb, weight.data, wb))
        throw std::invalid_argument("invalid batched BF16 decode projection");
    const auto launch = [&]<int Rows>() {
        const auto run = [&]<int Lanes>() {
            project_rows<Rows, Lanes><<<static_cast<unsigned>((n + 7) / 8), dim3(Lanes, 8), 0, context.stream()>>>(
                static_cast<const __nv_bfloat16*>(input.data), static_cast<const __nv_bfloat16*>(weight.data),
                static_cast<__nv_bfloat16*>(output.data), static_cast<int>(k), static_cast<int>(n));
        };
        if (reduction == DecodeReduction::Warp) run.template operator()<32>();
        else run.template operator()<16>();
    };
    switch (rows) {
        case 2: launch.template operator()<2>(); break;
        case 3: launch.template operator()<3>(); break;
        case 4: launch.template operator()<4>(); break;
        case 5: launch.template operator()<5>(); break;
        case 6: launch.template operator()<6>(); break;
        case 7: launch.template operator()<7>(); break;
        case 8: launch.template operator()<8>(); break;
    }
    check_cuda(cudaGetLastError(), "batched BF16 projection launch");
}

namespace {
template<class T>
__global__ void add_kernel(const T* a,const T* b,T* output,std::size_t count){
 for(std::size_t i=static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;i<count;
     i+=static_cast<std::size_t>(gridDim.x)*blockDim.x)
  output[i]=static_cast<T>(static_cast<float>(a[i])+static_cast<float>(b[i]));
}
}
void add(const Tensor& a,const Tensor& b,Tensor& output,cudaStream_t stream){
 if(a.device.backend!=Backend::CUDA||a.device.index<0||(a.dtype!=DType::F32&&a.dtype!=DType::BF16))
  throw std::invalid_argument("CUDA add requires FP32/BF16 device tensors");
 const auto count=detail::check_pointwise(a,b,output,a.device);
 const auto blocks=static_cast<unsigned>(count/256+(count%256!=0));
 if(a.dtype==DType::BF16)add_kernel<<<blocks,256,0,stream>>>(static_cast<const __nv_bfloat16*>(a.data),
  static_cast<const __nv_bfloat16*>(b.data),static_cast<__nv_bfloat16*>(output.data),count);
 else add_kernel<<<blocks,256,0,stream>>>(static_cast<const float*>(a.data),static_cast<const float*>(b.data),
  static_cast<float*>(output.data),count);
 check_cuda(cudaGetLastError(),"residual add launch");
}

namespace {
template<class T>
__global__ void embedding_kernel(const T* table, const TokenId* ids, T* output,
                                 std::size_t count, std::size_t vocab, std::size_t hidden) {
    for (std::size_t index = static_cast<std::size_t>(blockIdx.x)*blockDim.x+threadIdx.x;
         index<count; index+=static_cast<std::size_t>(gridDim.x)*blockDim.x) {
        const auto token=ids[index/hidden];
        output[index]=(token<0||static_cast<std::size_t>(token)>=vocab)?T{}:table[static_cast<std::size_t>(token)*hidden+index%hidden];
    }
}
}

void embedding_lookup(const Tensor& table,const Tensor& token_ids,Tensor& output,cudaStream_t stream) {
    if(table.device.backend!=Backend::CUDA||table.device.index<0||table.device!=token_ids.device||table.device!=output.device||
       (table.dtype!=DType::F32&&table.dtype!=DType::BF16)||token_ids.dtype!=DType::I32||output.dtype!=table.dtype||
       table.quant||token_ids.quant||output.quant||table.shape.size()!=2||token_ids.shape.size()!=1||output.shape.size()!=2||
       table.shape[0]<=0||table.shape[1]<=0||token_ids.shape[0]<=0||output.shape[0]!=token_ids.shape[0]||output.shape[1]!=table.shape[1]||
       !table.data||!token_ids.data||!output.data)throw std::invalid_argument("invalid CUDA embedding descriptors");
    int current=-1;check_cuda(cudaGetDevice(&current),"cudaGetDevice");
    if(current!=table.device.index)throw std::invalid_argument("CUDA embedding device is not current");
    const auto table_bytes=tensor_byte_size(table.dtype,table.shape);
    const auto ids_bytes=tensor_byte_size(token_ids.dtype,token_ids.shape);
    const auto output_bytes=tensor_byte_size(output.dtype,output.shape);
    const auto aligned=[&](const Tensor& t){return reinterpret_cast<std::uintptr_t>(t.data)%dtype_size(t.dtype)==0;};
    if(!aligned(table)||!aligned(token_ids)||!aligned(output))throw std::invalid_argument("CUDA embedding storage is misaligned");
    if(overlaps(output.data,output_bytes,table.data,table_bytes)||overlaps(output.data,output_bytes,token_ids.data,ids_bytes))
        throw std::invalid_argument("CUDA embedding output overlaps input");
    const auto count=element_count(output.shape),hidden=static_cast<std::size_t>(table.shape[1]);
    const auto blocks=(count/256)+(count%256!=0);
    if(blocks>std::numeric_limits<unsigned>::max())throw std::overflow_error("CUDA embedding grid overflow");
    if(table.dtype==DType::BF16){
        embedding_kernel<<<static_cast<unsigned>(blocks),256,0,stream>>>(static_cast<const __nv_bfloat16*>(table.data),
            static_cast<const TokenId*>(token_ids.data),static_cast<__nv_bfloat16*>(output.data),count,
            static_cast<std::size_t>(table.shape[0]),hidden);
    }else{
        embedding_kernel<<<static_cast<unsigned>(blocks),256,0,stream>>>(static_cast<const float*>(table.data),
            static_cast<const TokenId*>(token_ids.data),static_cast<float*>(output.data),count,
            static_cast<std::size_t>(table.shape[0]),hidden);
    }
    check_cuda(cudaGetLastError(),"embedding lookup launch");
}

namespace {
template<class T>
__global__ void attention_kernel(const T* q, const T* k, const T* v, T* out,
                                 std::size_t q_len, std::size_t q_heads,
                                 std::size_t kv_len, std::size_t kv_heads,
                                 std::size_t dim, float scale, bool causal) {
    extern __shared__ float scores[];
    const auto query = static_cast<std::size_t>(blockIdx.x) / q_heads;
    const auto head = static_cast<std::size_t>(blockIdx.x) % q_heads;
    const auto kv_head = head / (q_heads / kv_heads);
    const auto q_base = (query * q_heads + head) * dim;
    const auto last = causal ? kv_len - q_len + query : kv_len - 1;
    for (std::size_t pos = threadIdx.x; pos <= last; pos += blockDim.x) {
        const auto base = (pos * kv_heads + kv_head) * dim;
        float dot = 0;
        for (std::size_t i = 0; i < dim; ++i) {
            dot += static_cast<float>(q[q_base+i]) * static_cast<float>(k[base+i]);
        }
        scores[pos] = dot * scale;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float maximum = -3.402823466e+38F;
        for (std::size_t pos = 0; pos <= last; ++pos) maximum = fmaxf(maximum, scores[pos]);
        float sum = 0;
        for (std::size_t pos = 0; pos <= last; ++pos) {
            scores[pos] = expf(scores[pos] - maximum);
            sum += scores[pos];
        }
        const float inverse = 1.0F / sum;
        for (std::size_t pos = 0; pos <= last; ++pos) scores[pos] *= inverse;
    }
    __syncthreads();
    for (std::size_t i = threadIdx.x; i < dim; i += blockDim.x) {
        float value = 0;
        for (std::size_t pos = 0; pos <= last; ++pos) {
            const auto base = (pos * kv_heads + kv_head) * dim;
            value += scores[pos] * static_cast<float>(v[base+i]);
        }
        out[q_base+i] = static_cast<T>(value);
    }
}
}

void attention_naive(const Tensor& q, const Tensor& k, const Tensor& v, float scale,
                     bool causal, Tensor& output, cudaStream_t stream) {
    const auto valid = [](const Tensor& tensor) {
        if (tensor.device.backend != Backend::CUDA || tensor.device.index < 0 ||
            (tensor.dtype != DType::F32 && tensor.dtype != DType::BF16) || tensor.quant ||
            tensor.shape.size() != 3 || !tensor.data || tensor.shape[0] <= 0 ||
            tensor.shape[1] <= 0 || tensor.shape[2] <= 0) {
            throw std::invalid_argument("CUDA attention requires nonempty FP32/BF16 rank-3 tensors");
        }
        return tensor_byte_size(tensor.dtype, tensor.shape);
    };
    const auto q_bytes = valid(q), k_bytes = valid(k), v_bytes = valid(v);
    (void)valid(output);
    if (!std::isfinite(scale) || scale <= 0 || q.dtype != k.dtype || q.dtype != v.dtype ||
        q.dtype != output.dtype || q.device != k.device || q.device != v.device || q.device != output.device ||
        q.shape[2] != k.shape[2] || !std::ranges::equal(k.shape, v.shape) ||
        !std::ranges::equal(q.shape, output.shape) || q.shape[1] % k.shape[1] != 0 ||
        q.shape[0] > k.shape[0] || k.shape[0] > 2048) {
        throw std::invalid_argument("invalid CUDA attention shape, dtype, scale, GQA ratio, or context limit");
    }
    for (const auto& [ptr, bytes] : {std::pair{q.data, q_bytes}, std::pair{k.data, k_bytes},
                                    std::pair{v.data, v_bytes}}) {
        const auto a = reinterpret_cast<std::uintptr_t>(ptr);
        const auto b = reinterpret_cast<std::uintptr_t>(output.data);
        const auto delta = a < b ? b - a : a - b;
        if (delta < bytes) throw std::invalid_argument("CUDA attention output overlaps an input");
    }
    const auto q_len = static_cast<std::size_t>(q.shape[0]);
    const auto q_heads = static_cast<std::size_t>(q.shape[1]);
    const auto kv_len = static_cast<std::size_t>(k.shape[0]);
    const auto kv_heads = static_cast<std::size_t>(k.shape[1]);
    const auto dim = static_cast<std::size_t>(q.shape[2]);
    const auto blocks = q_len * q_heads;
    if (blocks > std::numeric_limits<unsigned>::max()) throw std::overflow_error("CUDA attention grid overflow");
    const auto shared = kv_len * sizeof(float);
    if (q.dtype == DType::BF16) {
        attention_kernel<<<static_cast<unsigned>(blocks), 128, shared, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), static_cast<const __nv_bfloat16*>(k.data),
            static_cast<const __nv_bfloat16*>(v.data), static_cast<__nv_bfloat16*>(output.data),
            q_len, q_heads, kv_len, kv_heads, dim, scale, causal);
    } else {
        attention_kernel<<<static_cast<unsigned>(blocks), 128, shared, stream>>>(
            static_cast<const float*>(q.data), static_cast<const float*>(k.data),
            static_cast<const float*>(v.data), static_cast<float*>(output.data),
            q_len, q_heads, kv_len, kv_heads, dim, scale, causal);
    }
    check_cuda(cudaGetLastError(), "NAIVE attention launch");
}

namespace {
__device__ inline Pos rope_start(Pos position) { return position; }
#ifdef LEAF_ENABLE_CUDA_GRAPH
__device__ inline Pos rope_start(const Pos* position) { return *position; }
#endif

template<class T>
__device__ __forceinline__ void rotate_pair(const T* input, T* output, std::size_t i, std::size_t half,
                                           Pos position, float theta) {
    const float a = static_cast<float>(input[i]);
    const float b = static_cast<float>(input[i + half]);
    const float inv = expf(-static_cast<float>(i) / static_cast<float>(half) * logf(theta));
    const float angle = static_cast<float>(position) * inv;
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    output[i] = static_cast<T>(a * cosine - b * sine);
    output[i + half] = static_cast<T>(a * sine + b * cosine);
}

template<class T, class Start>
__global__ void rope_kernel(const T* input, T* output, std::size_t rows, std::size_t heads_per_token,
                            std::size_t half, Start position, float theta) {
    const auto pair = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto total = rows * half;
    if (pair >= total) return;
    const auto row = pair / half;
    const auto i = pair % half;
    const auto base = row * half * 2;
    const auto token_position = rope_start(position) + static_cast<std::int64_t>(row / heads_per_token);
    rotate_pair(input + base, output + base, i, half, token_position, theta);
}

__global__ void stage_rows(batch_detail::Inputs inputs, batch_detail::Staged* dst, int count) {
    const int i = threadIdx.x;
    if (i >= batch_detail::max_rows) return;
    if (i >= count) {
        // A partial bucket can immediately follow a full bucket.
        dst->rows[i] = {-1, 0};
        dst->tokens[i] = 0;
        return;
    }
    dst->rows[i] = inputs.rows[i];
    dst->tokens[i] = *inputs.tokens[i];
}

// Each block rotates one Q or K head. Write rotated K and unchanged V directly
// to the destination slot; attention on this stream sees the entire append.
template<class Layout>
__global__ void rotate_append(Layout kv, __nv_bfloat16* q,
                              const __nv_bfloat16* k, const __nv_bfloat16* v,
                              __nv_bfloat16* keys, __nv_bfloat16* values, float theta) {
    const int i = blockIdx.z, head = blockIdx.x, col = threadIdx.x;
    const auto row = kv.rows[i];
    if (row.position < 0) return;
    if (head < 16) {
        auto* query = q + (i * 16 + head) * 128;
        rotate_pair(query, query, col, 64, row.position, theta);
    } else {
        const auto src = (i * 8 + head - 16) * 128;
        auto offset = row.slot_offset;
        auto token = static_cast<std::size_t>(row.position);
        if constexpr (std::is_same_v<Layout, batch_detail::PagedRows>) {
            const auto physical = kv.table[offset + token / kv.page];
            if (physical >= kv.pool_blocks) return; // attention signals a corrupt mapping as NaN
            offset = physical * kv.stride;
            token %= kv.page;
        }
        const auto dst = offset + (token * 8 + head - 16) * 128;
        rotate_pair(k + src, keys + dst, col, 64, row.position, theta);
        values[dst + col] = v[src + col];
        values[dst + col + 64] = v[src + col + 64];
    }
}
} // namespace

void batch_detail::stage(const Inputs& inputs, Staged* device, int count, cudaStream_t stream) {
    if (!device || count < 1 || count > max_rows) throw std::invalid_argument("invalid decode metadata");
    stage_rows<<<1, 32, 0, stream>>>(inputs, device, count);
    check_cuda(cudaGetLastError(), "stage decode rows");
}

template<class Layout>
static void rotate_rows(const Layout& kv, std::size_t layer, Tensor& q, const Tensor& k, const Tensor& v,
                        float theta, cudaStream_t stream) {
    const auto count = static_cast<unsigned>(q.shape[0]);
    auto* keys = reinterpret_cast<__nv_bfloat16*>(kv.pool + layer * 2 * kv.plane);
    rotate_append<<<dim3(24, 1, count), 64, 0, stream>>>(kv, static_cast<__nv_bfloat16*>(q.data),
        static_cast<const __nv_bfloat16*>(k.data), static_cast<const __nv_bfloat16*>(v.data),
        keys, keys + kv.plane, theta);
    check_cuda(cudaGetLastError(), "batched decode RoPE and KV append");
}

void batch_detail::rope_append(const DenseKV& kv, std::size_t layer, Tensor& q, const Tensor& k, const Tensor& v,
                               float theta, cudaStream_t stream) {
    rotate_rows(kv, layer, q, k, v, theta, stream);
}
void batch_detail::rope_append(const PagedRows& kv, std::size_t layer, Tensor& q, const Tensor& k, const Tensor& v,
                               float theta, cudaStream_t stream) {
    rotate_rows(kv, layer, q, k, v, theta, stream);
}

void rope(const Tensor& input, Pos position, float theta, Tensor& output, cudaStream_t stream) {
    if (input.device.backend != Backend::CUDA || input.device.index < 0 ||
        (input.dtype != DType::F32 && input.dtype != DType::BF16) || position < 0 ||
        !std::isfinite(theta) || theta <= 0 || input.shape.size() != 3 || input.shape[0] <= 0 ||
        position > std::numeric_limits<Pos>::max() - (input.shape[0] - 1) || input.shape.back() <= 0 || input.shape.back() % 2 != 0 ||
        !std::ranges::equal(input.shape, output.shape)) {
        throw std::invalid_argument("invalid CUDA RoPE input, shape, position, or theta");
    }
    const auto bytes = tensor_byte_size(input.dtype, input.shape);
    if (!bytes) throw std::invalid_argument("empty CUDA RoPE tensor");
    for (const Tensor* t : {&input, static_cast<const Tensor*>(&output)}) {
        if (t->device != input.device || t->quant || !t->data ||
            reinterpret_cast<std::uintptr_t>(t->data) % dtype_size(t->dtype) != 0) {
            throw std::invalid_argument("invalid CUDA RoPE tensor descriptor");
        }
    }
    if (input.dtype != output.dtype) throw std::invalid_argument("CUDA RoPE dtype mismatch");
    if (input.data != output.data) {
        const auto a = reinterpret_cast<std::uintptr_t>(input.data);
        const auto b = reinterpret_cast<std::uintptr_t>(output.data);
        const auto delta = a < b ? b - a : a - b;
        if (delta < bytes) throw std::invalid_argument("partial CUDA RoPE output overlap");
    }
    const auto half = static_cast<std::size_t>(input.shape.back() / 2);
    const auto heads_per_token = static_cast<std::size_t>(input.shape[1]);
    const auto rows = element_count(input.shape) / static_cast<std::size_t>(input.shape.back());
    const auto total = rows * half;
    const auto blocks = static_cast<unsigned>((total + 255) / 256);
    if (input.dtype == DType::BF16) {
        rope_kernel<<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(input.data),
            static_cast<__nv_bfloat16*>(output.data), rows, heads_per_token, half, position, theta);
    } else {
        rope_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float*>(input.data),
            static_cast<float*>(output.data), rows, heads_per_token, half, position, theta);
    }
    check_cuda(cudaGetLastError(), "RoPE launch");
}

#ifdef LEAF_ENABLE_CUDA_GRAPH
void graph_detail::record_rope(const DecodeRecording&, Tensor& row, const Pos* position, float theta,
                               cudaStream_t stream) {
    // Only called on the graph owner's validated single BF16 projection rows.
    if (!position || row.dtype != DType::BF16 || row.shape.size() != 3 || row.shape[0] != 1 ||
        row.shape[1] <= 0 || row.shape[2] <= 0 || row.shape[2] % 2 || !row.data || row.quant ||
        !std::isfinite(theta) || theta <= 0)
        throw std::invalid_argument("invalid dynamic RoPE capture");
    const auto heads = static_cast<std::size_t>(row.shape[1]);
    const auto half = static_cast<std::size_t>(row.shape[2] / 2);
    const auto blocks = static_cast<unsigned>((checked_multiply(heads, half) + 255) / 256);
    auto* data = static_cast<__nv_bfloat16*>(row.data);
    rope_kernel<<<blocks, 256, 0, stream>>>(data, data, heads, heads, half, position, theta);
    check_cuda(cudaGetLastError(), "record dynamic decode RoPE");
}
#endif

namespace {
template<class T>
__global__ void swiglu_kernel(const T* gate, const T* up, T* output, std::size_t count) {
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const float value = static_cast<float>(gate[i]);
        const float exponential = expf(-fabsf(value));
        const float silu = (value >= 0 ? value : value * exponential) / (1.0F + exponential);
        output[i] = static_cast<T>(silu * static_cast<float>(up[i]));
    }
}
} // namespace

void swiglu(const Tensor& gate, const Tensor& up, Tensor& output, cudaStream_t stream) {
    if (gate.device.backend != Backend::CUDA || gate.device.index < 0 ||
        (gate.dtype != DType::F32 && gate.dtype != DType::BF16)) {
        throw std::invalid_argument("CUDA SwiGLU requires FP32 or BF16 device tensors");
    }
    const auto count = detail::check_pointwise(gate, up, output, gate.device);
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>((count + 255) / 256, 65535));
    if (gate.dtype == DType::BF16) {
        swiglu_kernel<<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(gate.data),
            static_cast<const __nv_bfloat16*>(up.data), static_cast<__nv_bfloat16*>(output.data), count);
    } else {
        swiglu_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float*>(gate.data),
            static_cast<const float*>(up.data), static_cast<float*>(output.data), count);
    }
    check_cuda(cudaGetLastError(), "SwiGLU launch");
}

namespace {
template<class T>
__global__ void rms_kernel(const T* x, const T* weight, T* y, std::size_t rows,
                           std::size_t width, float epsilon) {
    __shared__ float sums[256];
    for (std::size_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const auto base = row * width;
        float sum = 0;
        for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
            const float value = static_cast<float>(x[base + i]);
            sum += value * value;
        }
        sums[threadIdx.x] = sum;
        __syncthreads();
        for (unsigned stride = blockDim.x / 2; stride; stride /= 2) {
            if (threadIdx.x < stride) sums[threadIdx.x] += sums[threadIdx.x + stride];
            __syncthreads();
        }
        const float scale = rsqrtf(sums[0] / static_cast<float>(width) + epsilon);
        for (std::size_t i = threadIdx.x; i < width; i += blockDim.x) {
            y[base + i] = static_cast<T>(static_cast<float>(x[base + i]) * scale * static_cast<float>(weight[i]));
        }
        __syncthreads();
    }
}
} // namespace

void rms_norm(const Tensor& input, const Tensor& weight, float epsilon, Tensor& output, cudaStream_t stream) {
    if (input.device.backend != Backend::CUDA || input.device.index < 0 ||
        (input.dtype != DType::F32 && input.dtype != DType::BF16)) {
        throw std::invalid_argument("CUDA RMSNorm requires FP32 or BF16");
    }
    const auto [rows, width] = detail::check_rms_norm(input, weight, output, epsilon, input.device);
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(rows, 65535));
    if (input.dtype == DType::BF16) {
        rms_kernel<<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(input.data),
            static_cast<const __nv_bfloat16*>(weight.data), static_cast<__nv_bfloat16*>(output.data), rows, width, epsilon);
    } else {
        rms_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float*>(input.data),
            static_cast<const float*>(weight.data), static_cast<float*>(output.data), rows, width, epsilon);
    }
    check_cuda(cudaGetLastError(), "RMSNorm launch");
}

} // namespace leaf::cuda
