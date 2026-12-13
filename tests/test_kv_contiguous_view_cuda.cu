#include "kv_cache_cuda.h"
#include "kv_cache_paged_cuda.h"
#include "kv_cache_prefix_cuda.h"
#include "ops_cuda.h"

#include <cmath>
#include <limits>

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
using namespace leaf;
constexpr Device gpu{Backend::CUDA, 0};
void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class Error, class Operation>
void rejects(Operation operation) {
    try { operation(); }
    catch (const Error&) { return; }
    throw std::runtime_error("missing contiguous-view rejection");
}
struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() { cudaStreamSynchronize(value); cudaStreamDestroy(value); }
};
template<class Bits>
struct Buffer {
    Bits* data{};
    cudaStream_t stream;
    Buffer(std::size_t count, cudaStream_t s) : stream(s) {
        void* storage = nullptr;
        check(cudaMalloc(&storage, checked_multiply(count, sizeof(Bits))));
        data = static_cast<Bits*>(storage);
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaStreamSynchronize(stream); cudaFree(data); }
};

// Test consumer uses only the public L2 view, not the implementation's offsets.
template<class Bits>
__global__ void copy_prefix(cuda::ContiguousKVView prefix, Bits* keys, Bits* values) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto count = static_cast<std::size_t>(prefix.kv_len) * prefix.kv_heads * prefix.head_dim;
    if (i >= count) return;
    keys[i] = static_cast<const Bits*>(prefix.keys)[i];
    values[i] = static_cast<const Bits*>(prefix.values)[i];
}

template<class Bits>
struct Source {
    const std::size_t layers, length, heads, dim, n;
    const DType dtype;
    cudaStream_t stream;
    std::vector<Bits> host;
    Buffer<Bits> device;
    Source(std::size_t l, std::size_t tokens, std::size_t h, std::size_t d, DType type,
           cudaStream_t s, std::uint32_t seed)
        : layers(l), length(tokens), heads(h), dim(d), n(tokens * h * d), dtype(type), stream(s),
          host(l * 2 * n), device(host.size(), s) {
        require(sizeof(Bits) == dtype_size(type), "test bit width mismatch");
        for (auto& value : host) {
            seed = seed * 1664525U + 1013904223U;
            // Finite bit patterns in each of F32, F16 and BF16 storage.
            if constexpr (sizeof(Bits) == 4) value = static_cast<Bits>(0x3e000000U | (seed & 0x007fffffU));
            else value = static_cast<Bits>(0x3800U | (seed >> 24));
        }
        check(cudaMemcpyAsync(device.data, host.data(), host.size() * sizeof(Bits), cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
    }
    void append(KVCacheCuda& group, std::size_t layer, SeqId id, std::size_t pos, std::size_t count) const {
        const std::int64_t shape[]{static_cast<Pos>(count), static_cast<Pos>(heads), static_cast<Pos>(dim)};
        auto* base = device.data + 2 * layer * n + pos * heads * dim;
        const Tensor k{base, dtype, shape, gpu}, v{base + n, dtype, shape, gpu};
        group.layer(layer).append(id, static_cast<Pos>(pos), k, v);
    }
};

template<class Bits>
class Checks {
    static constexpr std::size_t guard = 8;
    const std::size_t max_count, stride, capacity;
    const cudaStream_t stream;
    Buffer<Bits> direct, gathered;
    std::vector<Bits> result, baseline;
    struct Row { const Source<Bits>* source; std::size_t layer, count; };
    std::vector<Row> rows;
public:
    Checks(std::size_t n, std::size_t slots, cudaStream_t s)
        : max_count(n), stride(2 * n + 2 * guard), capacity(slots), stream(s),
          direct(stride * slots, s), gathered(stride * slots, s), result(stride * slots), baseline(result.size()) {
        rows.reserve(slots);
        check(cudaMemsetAsync(direct.data, 0xa5, result.size() * sizeof(Bits), stream));
        check(cudaMemsetAsync(gathered.data, 0xa5, baseline.size() * sizeof(Bits), stream));
    }
    void queue(const cuda::ContiguousKVView& view, KVCacheCuda& group, SeqId id,
               const Source<Bits>& source, std::size_t layer, Pos requested) {
        require(view.kv_len == requested, "view returned a different prefix length");
        const auto n = static_cast<std::size_t>(view.kv_len) * source.heads * source.dim;
        require(rows.size() < capacity && view.kv_len > 0 && n <= max_count && view.keys && view.values &&
                view.kv_heads == source.heads && view.head_dim == source.dim && view.dtype == source.dtype &&
                view.device == 0 && view.stream == stream && view.pool_base &&
                view.pool_bytes >= 2 * source.layers * source.n * sizeof(Bits), "bad view metadata");
        const auto pool = reinterpret_cast<std::uintptr_t>(view.pool_base);
        for (const void* data : {view.keys, view.values}) {
            const auto address = reinterpret_cast<std::uintptr_t>(data);
            require(address >= pool && address - pool <= view.pool_bytes &&
                    n * sizeof(Bits) <= view.pool_bytes - (address - pool), "prefix outside allocation");
        }
        auto* target = direct.data + rows.size() * stride + guard;
        copy_prefix<<<static_cast<unsigned>((n + 127) / 128), 128, 0, stream>>>(view, target, target + n);
        check(cudaGetLastError());
        auto* reference = gathered.data + rows.size() * stride + guard;
        const std::int64_t shape[]{view.kv_len, static_cast<Pos>(source.heads), static_cast<Pos>(source.dim)};
        Tensor k{reference, source.dtype, shape, gpu}, v{reference + n, source.dtype, shape, gpu};
        group.layer(layer).gather(id, view.kv_len, k, v);
        rows.push_back({&source, layer, n});
    }
    void finish() {
        check(cudaMemcpyAsync(result.data(), direct.data, result.size() * sizeof(Bits), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(baseline.data(), gathered.data, baseline.size() * sizeof(Bits), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        require(result == baseline, "borrowed prefix differs from gather");
        const auto sentinel = sizeof(Bits) == 4 ? static_cast<Bits>(0xa5a5a5a5U) : static_cast<Bits>(0xa5a5U);
        for (std::size_t slot = 0; slot < capacity; ++slot) {
            const auto count = slot < rows.size() ? rows[slot].count : 0;
            for (std::size_t i = 0; i < stride; ++i)
                if (i < guard || i >= guard + 2 * count)
                    require(result[slot * stride + i] == sentinel, "read crossed visible prefix or output guard");
            if (slot >= rows.size()) continue;
            const auto& row = rows[slot];
            for (std::size_t kv = 0; kv < 2; ++kv)
                require(std::equal(result.begin() + slot * stride + guard + kv * count,
                                   result.begin() + slot * stride + guard + (kv + 1) * count,
                                   row.source->host.begin() + (2 * row.layer + kv) * row.source->n),
                        "borrow and gather both differ from original input");
        }
    }
};

template<class Bits>
void lifecycle(DType type, cudaStream_t stream) {
    constexpr std::size_t layers = 3, length = 35, heads = 2, dim = 7;
    Source<Bits> a(layers, length, heads, dim, type, stream, 17);
    Source<Bits> b(layers, length, heads, dim, type, stream, 91);
    KVCacheCuda group(layers, heads, dim, 2, length, type, 0, stream, 4);
    Checks<Bits> checks(a.n, 50, stream); // all allocations precede the queued submissions
    group.prepare_sequence(1, length); group.prepare_sequence(2, length);
    auto* provider = static_cast<KVCacheGroupCuda&>(group).device_prefix();
    require(provider && provider == group.device_prefix() && group.device_pages() == nullptr, "capability not stable");
    rejects<std::out_of_range>([&] { (void)provider->view(layers, 1, 1); });
    rejects<std::out_of_range>([&] { (void)provider->view(0, 99, 1); });
    for (Pos len : {-1, 0, 1}) rejects<std::invalid_argument>([&] { (void)provider->view(0, 1, len); });
    rejects<std::length_error>([&] { group.prepare_sequence(3, length); });
    std::array<cuda::ContiguousKVView, 2> first{};
    const void* stable = nullptr;
    std::size_t pos = 0;
    for (std::size_t end : {1U, 3U, 4U, 5U, 17U, 33U, 35U}) {
        for (std::size_t layer = 0; layer < layers; ++layer) {
            a.append(group, layer, 1, pos, end - pos);
            b.append(group, layer, 2, pos, end - pos);
            if (layer + 1 < layers)
                rejects<std::invalid_argument>([&] { (void)provider->view(layer + 1, 1, end); });
            for (std::size_t seq = 0; seq < 2; ++seq) {
                const auto view = provider->view(layer, seq + 1, end);
                checks.queue(view, group, seq + 1, seq == 0 ? a : b, layer, static_cast<Pos>(end));
                if (layer == 0) {
                    if (end == 1) first[seq] = view;
                    require(view.keys == first[seq].keys && view.values == first[seq].values, "prefix address moved on append");
                }
            }
        }
        pos = end;
    }
    require(first[0].keys != first[1].keys, "different sequences alias");
    checks.queue(first[0], group, 1, a, 0, 1); // submit old prefix after growth, before release
    checks.queue(first[1], group, 2, b, 0, 1);
    stable = provider->view(0, 1, length).keys;
    rejects<std::invalid_argument>([&] { a.append(group, 0, 1, 0, 1); });
    rejects<std::invalid_argument>([&] { (void)provider->view(0, 1, length + 1); });
    // No device allocation or wait between the old readers and slot reuse.
    group.release_sequence(1);
    rejects<std::out_of_range>([&] { (void)provider->view(0, 1, 1); });
    group.prepare_sequence(1, length);
    rejects<std::invalid_argument>([&] { (void)provider->view(0, 1, 1); });
    for (std::size_t layer = 0; layer < layers; ++layer) b.append(group, layer, 1, 0, length);
    const auto recycled = provider->view(0, 1, length);
    require(recycled.keys == stable, "fixture did not reuse the slot address");
    checks.queue(recycled, group, 1, b, 0, length);
    group.release_sequence(1); group.release_sequence(2);
    // No intermediate wait is inserted. A fast GPU may already have finished
    // the old readers; this is not a deterministic in-flight overlap test.
    // Direct readers enqueued before release must retain the original content.
    checks.finish();
    std::cout << "dtype=" << static_cast<int>(type) << " queued growth, independent cursors, old prefix and same-slot reuse passed\n";
}

void capture_and_absence(cudaStream_t stream) {
    Source<std::uint16_t> source(2, 5, 1, 3, DType::BF16, stream, 5);
    KVCacheCuda group(2, 1, 3, 1, 5, DType::BF16, 0, stream);
    KVCacheCuda not_resolved(2, 1, 3, 1, 5, DType::BF16, 0, stream);
    Buffer<std::uint32_t> marker(1, stream);
    group.prepare_sequence(7, 5);
    source.append(group, 1, 7, 0, 5);
    auto* provider = group.device_prefix();
    const auto before = provider->view(1, 7, 5);
    check(cudaStreamSynchronize(stream));
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(cudaMemsetAsync(marker.data, 0, sizeof(std::uint32_t), stream));
    rejects<std::logic_error>([&] { (void)not_resolved.device_prefix(); });
    rejects<std::logic_error>([&] { (void)group.device_prefix(); });
    rejects<std::logic_error>([&] { (void)provider->view(1, 7, 5); });
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphDestroy(graph));
    require(not_resolved.device_prefix() != nullptr, "setup rejection poisoned eager provider");
    const auto after = provider->view(1, 7, 5);
    require(after.keys == before.keys && after.kv_len == before.kv_len, "capture rejection changed view");
    Checks<std::uint16_t> checks(source.n, 1, stream);
    checks.queue(after, group, 7, source, 1, 5);
    group.release_sequence(7);
    checks.finish();
    KVCachePagedCuda paged(1, 1, 3, 1, 5, 2, DType::BF16, 0, stream);
    KVCachePagedWithPrefixCuda prefix(1, 1, 3, 1, 5, 2, 1, "borrow-test", DType::BF16, 0, stream);
    require(paged.device_prefix() == nullptr && prefix.device_prefix() == nullptr, "paged layouts offered a contiguous alias");
    std::cout << "capture rejection, eager recovery and Paged/Prefix absence passed\n";
}

void attention_contract(cudaStream_t stream) {
    Source<std::uint32_t> source(2, 5, 1, 2, DType::F32, stream, 24);
    KVCacheCuda group(2, 1, 2, 1, 5, DType::F32, 0, stream);
    group.prepare_sequence(1, 5);
    for (std::size_t layer = 0; layer < 2; ++layer) source.append(group, layer, 1, 0, 5);
    const auto view = group.device_prefix()->view(1, 1, 5);
    const std::array<float, 4> query{0.1F, 0.2F, -0.3F, 0.4F};
    Buffer<float> q(4, stream), scores(12, stream), gathered(20, stream);
    check(cudaMemcpyAsync(q.data, query.data(), sizeof(query), cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(scores.data, 0xff, 12 * sizeof(float), stream));
    const std::int64_t qs[]{1, 2, 2}, ks[]{5, 1, 2};
    const Tensor input{q.data, DType::F32, qs, gpu};
    Tensor direct{scores.data + 4, DType::F32, qs, gpu}, reference{scores.data + 8, DType::F32, qs, gpu};
    const auto reject = [&](cuda::ContiguousKVView candidate, Tensor output, float scale = 0.7F) {
        rejects<std::invalid_argument>([&] { cuda::attention_flash_borrowed(input, candidate, scale, true, output); });
    };
    reject(view, direct, 0.0F);
    reject(view, direct, std::numeric_limits<float>::quiet_NaN());
    reject(view, input);
    Tensor other_layer = direct; other_layer.data = const_cast<void*>(view.pool_base);
    reject(view, other_layer); // outside the visible layer, still inside the pool
    other_layer.data = const_cast<void*>(view.values); reject(view, other_layer);
    auto bad = view; bad.kv_len = 0; reject(bad, direct);
    bad = view; bad.kv_len = 2049; reject(bad, direct);
    bad = view; bad.device = 1; reject(bad, direct);
    bad = view; bad.dtype = DType::BF16; reject(bad, direct);
    bad = view; bad.kv_heads = 0; reject(bad, direct);
    bad = view; bad.kv_heads = 3; reject(bad, direct);
    bad = view; bad.head_dim = 3; reject(bad, direct);
    bad = view; bad.pool_base = nullptr; reject(bad, direct);
    bad = view; bad.pool_bytes = 0; reject(bad, direct);
    bad = view; bad.pool_bytes = sizeof(float); reject(bad, direct);
    bad = view; bad.keys = q.data; reject(bad, direct);
    bad = view; bad.values = bad.keys; reject(bad, direct);
    bad = view; bad.keys = static_cast<const char*>(view.keys) + 1; reject(bad, direct);
    const auto other = group.device_prefix()->view(0, 1, 5);
    std::array<std::uint32_t, 10> before{};
    check(cudaMemcpyAsync(before.data(), other.keys, sizeof(before), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    require(std::equal(before.begin(), before.end(), source.host.begin()), "invalid alias call changed another layer");
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    rejects<std::logic_error>([&] { cuda::attention_flash_borrowed(input, view, 0.7F, true, direct); });
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphDestroy(graph));
    cuda::attention_flash_borrowed(input, view, 0.7F, true, direct);
    Tensor k{gathered.data, DType::F32, ks, gpu}, v{gathered.data + 10, DType::F32, ks, gpu};
    group.layer(1).gather(1, 5, k, v);
    cuda::attention_flash(input, k, v, 0.7F, true, reference, stream);
    std::array<float, 12> actual{};
    check(cudaMemcpyAsync(actual.data(), scores.data, sizeof(actual), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (std::size_t i = 0; i < 4; ++i)
        require(std::isnan(actual[i]) && std::isfinite(actual[i + 4]) && actual[i + 4] == actual[i + 8],
                "borrowed FLASH differs from gather or changed an output guard");
    Checks<std::uint32_t> unchanged(source.n, 2, stream);
    for (std::size_t layer = 0; layer < 2; ++layer)
        unchanged.queue(group.device_prefix()->view(layer, 1, 5), group, 1, source, layer, 5);
    group.release_sequence(1);
    unchanged.finish();
    std::cout << "borrowed FLASH, whole-pool alias rejection and capture rejection passed\n";
}

void full_context(cudaStream_t stream) {
    constexpr std::size_t length = 2048, layers = 28;
    Source<std::uint16_t> source(layers, length, 8, 128, DType::BF16, stream, 129);
    KVCacheCuda group(layers, 8, 128, 1, length, DType::BF16, 0, stream);
    group.prepare_sequence(1, length);
    auto* provider = group.device_prefix();
    for (std::size_t layer = 0; layer < layers; ++layer) {
        source.append(group, layer, 1, 0, length);
        const auto view = provider->view(layer, 1, length);
        require(view.pool_bytes == 28 * 2 * length * 8 * 128 * 2, "wrong whole-pool byte range");
        Checks<std::uint16_t> checks(source.n, 3, stream);
        for (Pos len : {2016, 2047, 2048}) checks.queue(provider->view(layer, 1, len), group, 1, source, layer, len);
        checks.finish();
    }
    group.release_sequence(1);
    std::cout << "28 layers, 8 KV heads, dim128, BF16 prefixes 2016/2047/2048 passed\n";
}
} // namespace

int main() {
    try {
        check(cudaSetDevice(0));
        Stream stream;
        lifecycle<std::uint32_t>(DType::F32, stream.value);
        lifecycle<std::uint16_t>(DType::F16, stream.value);
        lifecycle<std::uint16_t>(DType::BF16, stream.value);
        capture_and_absence(stream.value);
        attention_contract(stream.value);
        full_context(stream.value);
    } catch (const std::exception& error) {
        std::cerr << "contiguous KV prefix test failed: " << error.what() << '\n';
        return 1;
    }
}
