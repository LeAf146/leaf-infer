#include "kv_cache_paged_cuda.h"
#include "ops.h"
#include "ops_cuda.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace leaf;
constexpr Device gpu{Backend::CUDA, 0};
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() { cudaStreamDestroy(value); }
};
struct Buffer {
    void* ptr{};
    cudaStream_t stream;
    Buffer(std::size_t bytes, cudaStream_t s) : stream(s) { check(cudaMalloc(&ptr, bytes)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaStreamSynchronize(stream); cudaFree(ptr); }
};

void reject(const Tensor& q, const cuda::PagedKVView& kv, Tensor output, float scale = 1) {
    try { cuda::attention_flash_paged(q, kv, scale, true, output); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("FLASH_PAGED accepted invalid input");
}

void invalid(const Tensor& q, const cuda::PagedKVView& kv, Tensor output) {
    reject(q, kv, q);
    reject(q, kv, output, 0);
    reject(q, kv, output, std::numeric_limits<float>::infinity());
    auto bad = kv;
    bad.kv_len = 0; reject(q, bad, output);
    bad = kv; bad.kv_len = 2049; reject(q, bad, output);
    bad = kv; bad.device = 1; reject(q, bad, output);
    bad = kv; bad.dtype = DType::F16; reject(q, bad, output);
    bad = kv; bad.kv_heads = 3; reject(q, bad, output);
    bad = kv; bad.head_dim++; reject(q, bad, output);
    bad = kv; bad.block_size = 0; reject(q, bad, output);
    bad = kv; bad.block_count--; reject(q, bad, output);
    bad = kv; bad.table_entries = 0; reject(q, bad, output);
    bad = kv; bad.block_ids = nullptr; reject(q, bad, output);
    bad = kv; bad.pool_blocks = 0; reject(q, bad, output);
    bad = kv; bad.page_stride_bytes--; reject(q, bad, output);
    bad = kv; bad.values = bad.keys; reject(q, bad, output);
    bad = kv; bad.keys = nullptr; reject(q, bad, output);
    auto alias = output;
    alias.data = const_cast<void*>(kv.pool_base); reject(q, kv, alias);
    alias.data = const_cast<BlockId*>(kv.table_base); reject(q, kv, alias);
    alias.data = const_cast<void*>(kv.values); reject(q, kv, alias);
    alias.data = const_cast<BlockId*>(kv.block_ids); reject(q, kv, alias);
    cudaGraph_t graph{};
    check(cudaStreamBeginCapture(kv.stream, cudaStreamCaptureModeThreadLocal));
    bool refused = false;
    try { cuda::attention_flash_paged(q, kv, 1, true, output); }
    catch (const std::logic_error&) { refused = true; }
    check(cudaStreamEndCapture(kv.stream, &graph));
    check(cudaGraphDestroy(graph));
    if (!refused) throw std::runtime_error("FLASH_PAGED allowed capture of a borrowed view");
}

struct Case { int q, len, heads, kv_heads, dim, page; bool causal; };
template<class T>
void run(Case c, cudaStream_t stream) {
    constexpr bool fp32 = std::is_same_v<T, float>;
    constexpr auto type = fp32 ? DType::F32 : DType::BF16;
    const std::int64_t qs[]{c.q, c.heads, c.dim}, ks[]{c.len, c.kv_heads, c.dim};
    const auto nq = element_count(qs), nk = element_count(ks), inputs = nq + 2 * nk;
    const auto scale = 1.0F / std::sqrt(static_cast<float>(c.dim));
    std::vector<T> buffer(inputs + 2 * nk + 2 * nq);
    std::vector<float> cpu(inputs + nq);
    std::uint32_t seed = 123;
    for (std::size_t i = 0; i < inputs; ++i) {
        seed = seed * 1664525U + 1013904223U;
        buffer[i] = static_cast<T>((static_cast<int>(seed >> 16) - 32768) / 32768.0F);
        cpu[i] = static_cast<float>(buffer[i]);
    }
    Buffer storage(buffer.size() * sizeof(T), stream);
    auto* data = static_cast<T*>(storage.ptr);
    check(cudaMemcpyAsync(data, buffer.data(), inputs * sizeof(T), cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(data + inputs, 0xff, (2 * nk + 2 * nq) * sizeof(T), stream));
    const Tensor q{data, type, qs, gpu}, k{data + nq, type, ks, gpu}, v{data + nq + nk, type, ks, gpu};
    Tensor gk{data + inputs, type, ks, gpu}, gv{data + inputs + nk, type, ks, gpu};
    Tensor direct{data + inputs + 2 * nk, type, qs, gpu}, baseline{data + inputs + 2 * nk + nq, type, qs, gpu};

    const auto pages = static_cast<std::size_t>((c.len + c.page - 1) / c.page);
    KVCachePagedCuda group(2, c.kv_heads, c.dim, 2, c.len, pages + 1, type, 0, stream, c.page);
    auto* provider = group.device_pages();
    // Release into the free stack to produce descending physical page IDs.
    group.prepare_sequence(7, c.len);
    group.layer(0).append(7, 0, k, v);
    group.release_sequence(7);
    group.prepare_sequence(1, c.len);
    group.layer(0).append(1, 0, v, k);
    const int prefix = ((c.len - 1) / c.page) * c.page;
    const auto off = static_cast<std::size_t>(prefix) * c.kv_heads * c.dim;
    const std::int64_t tail[]{c.len - prefix, c.kv_heads, c.dim};
    const Tensor tk{data + nq + off, type, tail, gpu}, tv{data + nq + nk + off, type, tail, gpu};
    if (prefix) {
        const std::int64_t shape[]{prefix, c.kv_heads, c.dim};
        group.layer(1).append(1, 0, Tensor{k.data, type, shape, gpu}, Tensor{v.data, type, shape, gpu});
    }
    group.layer(1).append(1, prefix, tv, tk); // donor tail must not leak into the reader
    const auto ids = group.block_ids(1);
    if (ids.size() != pages || !std::is_sorted(ids.rbegin(), ids.rend()))
        throw std::runtime_error("missing reverse-page fixture");
    const auto donor = provider->view(1, 1, c.len);
    const std::span<const BlockId> shared(ids.data(), prefix / c.page);
    group.layer(1).retain_blocks(shared);
    group.prepare_sequence(2, c.len);
    group.bind_prefix(2, shared);
    if (prefix) (void)provider->view(1, 2, prefix);
    group.layer(1).append(2, prefix, tk, tv);
    const auto live = provider->view(1, 2, c.len);
    if (live.block_ids == donor.block_ids || group.block_ids(2).back() == ids.back())
        throw std::runtime_error("independent table or tail not allocated");
    if (c.heads == 4 && c.len == 33) invalid(q, live, direct);
    cuda::attention_flash_paged(q, live, scale, c.causal, direct);
    group.layer(1).gather(2, c.len, gk, gv);
    cuda::attention_flash(q, gk, gv, scale, c.causal, baseline, stream);
    check(cudaMemcpyAsync(buffer.data() + inputs, data + inputs, (2 * nk + 2 * nq) * sizeof(T),
                          cudaMemcpyDeviceToHost, stream));
    group.release_sequence(1);
    group.release_sequence(2);
    if (group.free_blocks() != pages + 1) throw std::runtime_error("page leak");
    if (std::memcmp(buffer.data() + nq, buffer.data() + inputs, 2 * nk * sizeof(T)))
        throw std::runtime_error("gathered KV differs from source");
    const auto* result = buffer.data() + inputs + 2 * nk;
    if (std::memcmp(result, result + nq, nq * sizeof(T)))
        throw std::runtime_error("paged FLASH differs from contiguous FLASH");
    const Tensor cq{cpu.data(), DType::F32, qs, {}}, ck{cpu.data() + nq, DType::F32, ks, {}};
    const Tensor cv{cpu.data() + nq + nk, DType::F32, ks, {}};
    Tensor reference{cpu.data() + inputs, DType::F32, qs, {}};
    cpu::attention_naive(cq, ck, cv, scale, c.causal, reference);
    float maximum = 0;
    for (std::size_t i = 0; i < nq; ++i) {
        const float expected = cpu[inputs + i], error = std::abs(static_cast<float>(result[i]) - expected);
        if (!std::isfinite(error) || error > (fp32 ? 3e-5F : 5e-5F + 0.008F * std::abs(expected)))
            throw std::runtime_error("paged FLASH differs from CPU reference");
        maximum = std::max(maximum, error);
    }
    std::cout << (fp32 ? "F32" : "BF16") << " q=" << c.q << " kv=" << c.len << " page=" << c.page
              << " causal=" << c.causal << " exact_flash=1 max_vs_cpu=" << maximum << '\n';
}
} // namespace

int main() {
    try {
        check(cudaSetDevice(0));
        Stream stream;
        const Case cases[]{
            {1, 1, 1, 1, 1, 16, true}, {7, 15, 4, 4, 7, 3, false}, {8, 16, 4, 1, 32, 16, true},
            {9, 17, 6, 2, 65, 1, true}, {31, 31, 2, 1, 127, 7, true}, {8, 32, 4, 2, 64, 8, false},
            {9, 33, 4, 2, 128, 16, true}, {33, 65, 3, 1, 63, 5, false},
            {17, 129, 16, 8, 128, 16, true}, {1, 2048, 16, 8, 128, 16, true}
        };
        for (const auto& c : cases) {
            run<float>(c, stream.value);
            run<__nv_bfloat16>(c, stream.value);
        }
    } catch (const std::exception& error) {
        std::cerr << "FLASH_PAGED test failed: " << error.what() << '\n';
        return 1;
    }
}
