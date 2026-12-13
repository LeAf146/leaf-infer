#include "attention.h"
#include "kv_cache_group.h"

#ifdef LEAF_TEST_CUDA_ATTENTION
#include "attention_cuda.h"
#include "kv_cache_cuda.h"
#include "kv_cache_paged_cuda.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace leaf;
using Algo = AttentionAlgo;
constexpr std::array<std::int64_t, 3> kv_shape{4, 1, 2}, q_shape{2, 2, 2};
using Row = std::array<float, 8>;
constexpr Row values{1, 2, 3, 4, 5, 6, 7, 8};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class F> void reject(F fn) {
    try { fn(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid attention request accepted");
}
void reference(const Row& out, bool causal, float shift) {
    // Zero scores: two trailing queries see 3 then 4 tokens; both heads share V.
    for (std::size_t i = 0; i < out.size(); ++i) {
        const float mean = (causal && i < 4 ? 3.F : 4.F) + static_cast<float>(i % 2);
        check(std::abs(out[i] - mean - shift) < 1e-5F, "tail alignment, GQA or reuse mismatch");
    }
}
void cpu_cases() {
    AttentionRegistry table;
    const auto builtin = cpu::attention_registry().resolve_attention(Backend::CPU, Algo::Naive);
    reject([&] { (void)table.resolve_attention(Backend::CPU, Algo::Naive); });
    reject([&] { table.register_attention(Backend::CPU, Algo::Naive, nullptr); });
    table.register_attention(Backend::CPU, Algo::Naive, builtin);
    reject([&] { table.register_attention(Backend::CPU, Algo::Naive, builtin); });
    reject([&] { (void)table.resolve_attention(static_cast<Backend>(255), Algo::Naive); });
    reject([&] { table.register_attention(Backend::CPU, static_cast<Algo>(255), builtin); });
    reject([&] { (void)cpu::attention_registry().resolve_attention(Backend::CUDA, Algo::Flash); });
    check(table.resolve_attention(Backend::CPU, Algo::Naive) == builtin, "registration changed after failure");
    KVCacheContiguous pool(1, 1, 2, 1, 4, DType::F32);
    auto& layer = pool.layer(0);
    Row k{}, v{}, input{}, output{}, source = values;
    Tensor q{input.data(), DType::F32, q_shape, {}}, out{output.data(), DType::F32, q_shape, {}};
    Tensor keys{input.data(), DType::F32, kv_shape, {}}, vals{source.data(), DType::F32, kv_shape, {}};
    reject([&] { cpu::Attention bad(Algo::Flash, layer, 4, 1, 2, k, v); });
    reject([&] { cpu::Attention bad(Algo::Naive, layer, 4, 1, 2, k, k); });
    reject([&] { cpu::Attention bad(Algo::Naive, layer, 4, 1, 2, std::span(k).first(7), v); });
    cpu::Attention op(Algo::Naive, layer, 4, 1, 2, k, v);
    reject([&] { builtin({q, nullptr, 1, 4, 1.F, true}, out); });
    reject([&] { builtin({q, &layer, 1, 4, 1.F, true}, out); });
    for (float shift : {0.F, 10.F}) {
        pool.prepare_sequence(1, 4);
        for (std::size_t i = 0; i < source.size(); ++i) source[i] = values[i] + shift;
        layer.append(1, 0, keys, vals);
        k.fill(-1);
        reject([&] { op(q, 1, 1, 1.F, true, out); });
        reject([&] { op(q, 1, 5, 1.F, true, out); });
        reject([&] { op(q, 1, 4, std::numeric_limits<float>::infinity(), false, out); });
        reject([&] { op(q, 1, 4, 1.F, true, q); });
        auto alias = out;
        alias.data = k.data();
        reject([&] { op(q, 1, 4, 1.F, true, alias); });
        check(std::ranges::all_of(k, [](float x){return x == -1;}), "rejected call gathered KV");
        op(q, 1, 4, 1.F, true, out);
        reference(output, true, shift);
        builtin({q, &op, 1, 4, 1.F, false}, out);
        reference(output, false, shift);
        pool.release_sequence(1);
    }
}
#ifdef LEAF_TEST_CUDA_ATTENTION
void cuda_check(cudaError_t s) {
    if (s != cudaSuccess) throw std::runtime_error(cudaGetErrorString(s));
}
struct Storage {
    cudaStream_t stream{};
    float* data{};
    Storage() {
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&data), 6 * sizeof(Row)));
    }
    Storage(const Storage&) = delete;
    ~Storage() { cudaFree(data); cudaStreamDestroy(stream); }
};
void cuda_cases() {
    cuda_check(cudaSetDevice(0));
    Storage mem;
    const auto s = mem.stream;
    constexpr Device gpu{Backend::CUDA, 0};
    KVCacheCuda dense(1, 1, 2, 1, 4, DType::F32, 0, s);
    KVCachePagedCuda paged(1, 1, 2, 1, 4, 2, DType::F32, 0, s, 2);
    auto& layer = dense.layer(0);
    auto& pages = paged.layer(0);
    const auto bytes = std::as_writable_bytes(std::span(mem.data, 48));
    const cuda::Attention::Resources scratch{bytes.first(32), bytes.subspan(32, 32)};
    const cuda::Attention::Resources prefix{{}, {}, nullptr, dense.device_prefix()};
    const cuda::Attention::Resources table{{}, {}, paged.device_pages(), nullptr};
    const auto bind = [&](Algo algo, const KVCache& kv, cuda::Attention::Resources r) {
        return cuda::Attention(algo, kv, 0, 0, s, DType::F32, 4, 1, 2, r);
    };
    reject([&] { (void)bind(Algo::Naive, layer, {}); });
    reject([&] { (void)bind(Algo::Flash, layer, prefix); });
    reject([&] { (void)bind(Algo::FlashPaged, layer, prefix); });
    reject([&] { (void)bind(Algo::FlashFast, pages, table); });
    reject([&] { (void)bind(Algo::FlashBorrowed, layer, scratch); });
    reject([&] { cuda::Attention bad(Algo::FlashFast, layer, 0, 0, s, DType::BF16, 4, 1, 129, prefix); });
    auto naive = bind(Algo::Naive, layer, scratch);
    auto flash = bind(Algo::Flash, layer, scratch);
    auto direct = bind(Algo::FlashPaged, pages, table);
    auto borrowed = bind(Algo::FlashBorrowed, layer, prefix);
    auto fast = bind(Algo::FlashFast, layer, prefix);
    Tensor q{mem.data + 16, DType::F32, q_shape, gpu}, out{mem.data + 24, DType::F32, q_shape, gpu};
    Tensor k{mem.data + 32, DType::F32, kv_shape, gpu}, v{mem.data + 40, DType::F32, kv_shape, gpu};
    const auto& registry = cuda::attention_registry();
    check(registry.resolve_attention(Backend::CPU, Algo::Naive) ==
          cpu::attention_registry().resolve_attention(Backend::CPU, Algo::Naive), "CPU binding changed");
    const auto wrong = registry.resolve_attention(Backend::CUDA, Algo::FlashPaged);
    reject([&] { wrong({q, &fast, 2, 4, 1.F, true}, out); });
    auto invalid = q;
    invalid.device.index = 1;
    reject([&] { naive(invalid, 2, 4, 1.F, true, out); });
    for (float shift : {0.F, 10.F}) {
        dense.prepare_sequence(2, 4);
        paged.prepare_sequence(2, 4);
        Row source = values;
        for (auto& value : source) value += shift;
        cuda_check(cudaMemsetAsync(q.data, 0, sizeof(Row), s));
        cuda_check(cudaMemsetAsync(k.data, 0, sizeof(Row), s));
        cuda_check(cudaMemcpyAsync(v.data, source.data(), sizeof(Row), cudaMemcpyHostToDevice, s));
        layer.append(2, 0, k, v);
        pages.append(2, 0, k, v);
        for (auto* op : {&naive, &flash, &direct, &borrowed, &fast}) {
            for (bool causal : {false, true}) {
                Row result{};
                cuda_check(cudaMemsetAsync(out.data, 0xff, sizeof(Row), s));
                (*op)(q, 2, 4, 1.F, causal, out);
                cuda_check(cudaMemcpyAsync(result.data(), out.data, sizeof(Row), cudaMemcpyDeviceToHost, s));
                cuda_check(cudaStreamSynchronize(s));
                reference(result, causal, shift);
            }
        }
        dense.release_sequence(2);
        paged.release_sequence(2);
    }
}
#endif
} // namespace

int main() {
    try {
        cpu_cases();
#ifdef LEAF_TEST_CUDA_ATTENTION
        cuda_cases();
#endif
        std::cout << "attention resolution, incompatible bindings and tail queries passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
