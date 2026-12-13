#include "kv_cache_cuda.h"
#include "kv_cache_paged_cuda.h"
#include "kv_cache_prefix_cuda.h"
#include "paged_kv_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace leaf;
constexpr Device gpu{Backend::CUDA, 0};
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool condition, const char* text) {
    if (!condition) throw std::runtime_error(text);
}
template<class Error, class Operation>
void rejects(Operation operation) {
    try { operation(); }
    catch (const Error&) { return; }
    throw std::runtime_error("expected page-table rejection");
}
struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() { cudaStreamSynchronize(value); cudaStreamDestroy(value); }
};
template<class Bits, bool Pinned = false>
struct Buffer {
    Bits* data{};
    cudaStream_t stream;
    Buffer(std::size_t count, cudaStream_t s) : stream(s) {
        void* ptr = nullptr;
        const auto bytes = checked_multiply(count, sizeof(Bits));
        if constexpr (Pinned) check(cudaMallocHost(&ptr, bytes));
        else check(cudaMalloc(&ptr, bytes));
        data = static_cast<Bits*>(ptr);
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        cudaStreamSynchronize(stream);
        if constexpr (Pinned) cudaFreeHost(data);
        else cudaFree(data);
    }
};

// Test-only consumer of the L2 contract. The runtime gather implementation is
// not called inside this kernel. Bit copies cover F32/F16/BF16 without casting.
template<class Bits>
__global__ void read_pages(cuda::PagedKVView view, Bits* k, Bits* v) {
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto width = view.kv_heads * view.head_dim;
    if (i >= static_cast<std::size_t>(view.kv_len) * width) return;
    const auto token = i / width;
    const auto logical = token / view.block_size;
    if (logical >= view.block_count) return;
    const auto physical = view.block_ids[logical];
    if (physical >= view.pool_blocks) return; // leave invalid sentinel on bad mapping
    const auto offset = (token % view.block_size) * width + i % width;
    const auto* key = static_cast<const char*>(view.keys) + physical * view.page_stride_bytes;
    const auto* value = static_cast<const char*>(view.values) + physical * view.page_stride_bytes;
    k[i] = reinterpret_cast<const Bits*>(key)[offset];
    v[i] = reinterpret_cast<const Bits*>(value)[offset];
}

template<class Bits>
struct Data {
    const std::size_t layers, length, heads, dim, n;
    const DType dtype;
    cudaStream_t stream;
    std::vector<Bits> host;
    Buffer<Bits> device;
    Data(std::size_t l, std::size_t tokens, std::size_t h, std::size_t d, DType type,
         cudaStream_t s, std::uint32_t seed, const Data* prefix = nullptr, std::size_t prefix_len = 0)
        : layers(l), length(tokens), heads(h), dim(d), n(tokens * h * d), dtype(type), stream(s),
          host(l * 2 * n), device(host.size(), s) {
        require(sizeof(Bits) == dtype_size(dtype), "test bit width mismatch");
        for (auto& x : host) {
            seed = seed * 1664525U + 1013904223U;
            if constexpr (sizeof(Bits) == 4) x = static_cast<Bits>(0x3e000000U | (seed & 0x007fffffU));
            else x = static_cast<Bits>(0x3800U | (seed >> 24));
        }
        if (prefix) {
            require(prefix_len <= length && prefix_len <= prefix->length && l == prefix->layers &&
                    h == prefix->heads && d == prefix->dim, "bad test prefix");
            for (std::size_t layer = 0; layer < layers; ++layer)
                for (std::size_t kv = 0; kv < 2; ++kv)
                    std::copy_n(prefix->host.data() + (2 * layer + kv) * prefix->n,
                                prefix_len * h * d, host.data() + (2 * layer + kv) * n);
        }
        check(cudaMemcpyAsync(device.data, host.data(), host.size() * sizeof(Bits), cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream)); // host data stays immutable below
    }
    void append(KVCacheGroupCuda& group, std::size_t layer, SeqId id, std::size_t pos, std::size_t count) const {
        const std::int64_t shape[]{static_cast<Pos>(count), static_cast<Pos>(heads), static_cast<Pos>(dim)};
        const auto offset = 2 * layer * n + pos * heads * dim;
        const Tensor k{device.data + offset, dtype, shape, gpu};
        const Tensor v{device.data + offset + n, dtype, shape, gpu};
        group.layer(layer).append(id, static_cast<Pos>(pos), k, v);
    }
};

// Queue only device work in construction, so many views/uploads can be queued
// before any host synchronization. Table IDs are snapshotted D2D while valid,
// allowing completion checks after the sequence/table row has been recycled.
template<class Bits>
class Readback {
    static constexpr std::size_t guard = 8;
    const Data<Bits>& source;
    const std::size_t layer, count, page_count;
    const cudaStream_t stream;
    const std::vector<BlockId> expected_ids;
    Buffer<Bits> direct, gathered;
    Buffer<BlockId> table;
public:
    template<class Group>
    Readback(cuda::PagedKVView view, Group& group, SeqId id, const Data<Bits>& data, std::size_t index)
        : source(data), layer(index), count(static_cast<std::size_t>(view.kv_len) * data.heads * data.dim),
          page_count(view.block_count), stream(data.stream), expected_ids(group.block_ids(id)), direct(2 * count + 2 * guard, stream),
          gathered(2 * count + 2 * guard, stream), table(view.block_count, stream) {
        require(view.kv_len > 0 && static_cast<std::size_t>(view.kv_len) <= source.length && view.block_ids &&
                view.keys && view.values && view.stream == stream && view.device == 0 && view.dtype == source.dtype &&
                view.kv_heads == source.heads && view.head_dim == source.dim && view.block_size > 0 &&
                view.block_count == (static_cast<std::size_t>(view.kv_len) + view.block_size - 1) / view.block_size &&
                view.block_count <= expected_ids.size() && view.pool_blocks >= expected_ids.size() &&
                view.page_stride_bytes == data.layers * 2 * view.block_size * data.heads * data.dim * sizeof(Bits),
                "incorrect page-view metadata");
        check(cudaMemsetAsync(direct.data, 0xa5, (2 * count + 2 * guard) * sizeof(Bits), stream));
        check(cudaMemsetAsync(gathered.data, 0xa5, (2 * count + 2 * guard) * sizeof(Bits), stream));
        check(cudaMemcpyAsync(table.data, view.block_ids, view.block_count * sizeof(BlockId), cudaMemcpyDeviceToDevice, stream));
        read_pages<<<static_cast<unsigned>((count + 127) / 128), 128, 0, stream>>>(
            view, direct.data + guard, direct.data + guard + count);
        check(cudaGetLastError());
        const std::int64_t shape[]{view.kv_len, static_cast<Pos>(data.heads), static_cast<Pos>(data.dim)};
        Tensor k{gathered.data + guard, data.dtype, shape, gpu};
        Tensor v{gathered.data + guard + count, data.dtype, shape, gpu};
        group.layer(layer).gather(id, view.kv_len, k, v);
    }
    void finish() {
        std::vector<Bits> actual(2 * count + 2 * guard), baseline(actual.size());
        check(cudaMemcpyAsync(actual.data(), direct.data, actual.size() * sizeof(Bits), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(baseline.data(), gathered.data, baseline.size() * sizeof(Bits), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        require(actual == baseline, "device table read differs from gather (or guard changed)");
        const Bits sentinel = sizeof(Bits) == 2 ? static_cast<Bits>(0xa5a5U) : static_cast<Bits>(0xa5a5a5a5U);
        for (std::size_t i = 0; i < guard; ++i)
            require(actual[i] == sentinel && actual[guard + 2 * count + i] == sentinel, "page reader overwrote guard");
        for (std::size_t kv = 0; kv < 2; ++kv)
            require(std::equal(actual.begin() + guard + kv * count, actual.begin() + guard + (kv + 1) * count,
                               source.host.begin() + (2 * layer + kv) * source.n), "both paths disagree with original bytes");
        check_ids(page_count);
    }
    void check_ids(std::size_t count_ids) {
        require(count_ids == page_count, "test requested an invalid table snapshot length");
        std::vector<BlockId> actual(count_ids);
        check(cudaMemcpyAsync(actual.data(), table.data, count_ids * sizeof(BlockId), cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        require(std::equal(actual.begin(), actual.end(), expected_ids.begin()), "device page IDs differ from logical mapping");
    }
};

template<class Bits, class Group>
auto queue(Group& group, cuda::PagedKVProvider& provider, const Data<Bits>& data,
           std::size_t layer, SeqId id, Pos len, const BlockId** stable_row = nullptr) {
    const auto view = provider.view(layer, id, len);
    if (stable_row) {
        if (*stable_row) require(*stable_row == view.block_ids, "table row moved across append/layer");
        else *stable_row = view.block_ids;
    }
    return std::make_unique<Readback<Bits>>(view, group, id, data, layer);
}

template<class Bits>
void growth(DType type, cudaStream_t stream) {
    constexpr std::size_t layers = 3, length = 35, page = 4, pages = 9, pool = 2 * pages;
    Data<Bits> a(layers, length, 2, 7, type, stream, 15), b(layers, length, 2, 7, type, stream, 77);
    KVCachePagedCuda group(layers, 2, 7, 2, length, pool, type, 0, stream, page);
    group.prepare_sequence(1, length); group.prepare_sequence(2, length);
    auto* provider = group.device_pages();
    require(provider && provider == group.device_pages(), "provider not stable");
    rejects<std::out_of_range>([&] { (void)provider->view(layers, 1, 1); });
    rejects<std::out_of_range>([&] { (void)provider->view(0, 99, 1); });
    for (const Pos len : {-1, 0, 1})
        rejects<std::invalid_argument>([&] { (void)provider->view(0, 1, len); });
    const BlockId* stable = nullptr;
    cuda::PagedKVView old{};
    std::vector<std::unique_ptr<Readback<Bits>>> pending;
    std::size_t start = 0;
    for (const std::size_t end : {1U, 3U, 4U, 5U, 9U, 17U, 35U}) {
        for (std::size_t layer = 0; layer < layers; ++layer) {
            a.append(group, layer, 1, start, end - start);
            b.append(group, layer, 2, start, end - start);
            if (layer + 1 < layers)
                rejects<std::invalid_argument>([&] { (void)provider->view(layer + 1, 1, static_cast<Pos>(end)); });
            pending.push_back(queue(group, *provider, a, layer, 1, end, &stable));
            pending.push_back(queue(group, *provider, b, layer, 2, end));
            if (end == 1 && layer == 0) old = provider->view(0, 1, 1);
        }
        start = end;
    }
    pending.push_back(std::make_unique<Readback<Bits>>(old, group, 1, a, 0));
    for (auto& check_read : pending) check_read->finish();
    pending.back()->check_ids(1);
    const auto full = provider->view(0, 1, length);
    require(full.block_count == pages && full.block_ids != provider->view(0, 2, length).block_ids, "table rows alias");
    require(group.free_blocks() == 0, "expected full physical pool");
    // Queue a reader and pinned D2H marker, then release. Check completion
    // before any later device allocation can mask a missing release drain.
    Buffer<BlockId, true> completed(pages, stream);
    const auto expected_completed = group.block_ids(1);
    auto before_release = queue(group, *provider, a, 0, 1, length);
    check(cudaMemcpyAsync(completed.data, stable, pages * sizeof(BlockId), cudaMemcpyDeviceToHost, stream));
    group.release_sequence(1);
    check(cudaStreamQuery(stream));
    require(std::equal(expected_completed.begin(), expected_completed.end(), completed.data), "release did not finish pinned marker");
    rejects<std::out_of_range>([&] { (void)provider->view(0, 1, 1); });
    group.prepare_sequence(1, length);
    for (std::size_t layer = 0; layer < layers; ++layer) b.append(group, layer, 1, 0, length);
    auto recycled = queue(group, *provider, b, 0, 1, length, &stable);
    before_release->finish(); before_release->check_ids(pages);
    recycled->finish(); recycled->check_ids(pages);
    require(provider->view(0, 1, 1).block_count == 1, "short view leaked uploaded high-water mark");
    group.release_sequence(1); group.release_sequence(2);
    require(group.free_blocks() == pool, "growth pages not reclaimed");
    std::cout << "growth dtype=" << static_cast<int>(type) << " odd heads/dim, 7 queued extensions, row reuse passed\n";
}

void burst(cudaStream_t stream) {
    using Bits = std::uint16_t;
    constexpr std::size_t layers = 2, length = 35, page = 4, pages = 9, guard = 8;
    constexpr std::array<std::size_t, 7> ends{1, 3, 4, 5, 9, 17, 35};
    Data<Bits> a(layers, length, 1, 5, DType::BF16, stream, 123);
    Data<Bits> b(layers, length, 1, 5, DType::BF16, stream, 987);
    const std::array<const Data<Bits>*, 2> sources{&a, &b};
    KVCachePagedCuda group(layers, 1, 5, 2, length, 2 * pages, DType::BF16, 0, stream, page);
    group.prepare_sequence(1, length); group.prepare_sequence(2, length);
    auto* provider = group.device_pages();
    constexpr std::size_t slots = ends.size() * layers * 2;
    const auto stride = 2 * a.n + 2 * guard;
    Buffer<Bits> snapshots(slots * stride, stream);
    Buffer<BlockId> ids(slots * pages, stream);
    std::vector<Bits> result(slots * stride);
    std::vector<BlockId> id_result(slots * pages);
    check(cudaMemsetAsync(snapshots.data, 0xa5, result.size() * sizeof(Bits), stream));
    check(cudaMemsetAsync(ids.data, 0xff, id_result.size() * sizeof(BlockId), stream));
    std::array<const BlockId*, 2> rows{};
    std::array<std::vector<BlockId>, slots> expected_ids;
    std::size_t pos = 0;
    // Everything is allocated before this loop. No cudaMalloc, D2H, stream
    // synchronize or event wait can hide reuse of an in-flight staging slice.
    for (std::size_t step = 0; step < ends.size(); ++step) {
        for (std::size_t layer = 0; layer < layers; ++layer) {
            for (std::size_t seq = 0; seq < sources.size(); ++seq) {
                sources[seq]->append(group, layer, seq + 1, pos, ends[step] - pos);
                const auto view = provider->view(layer, seq + 1, static_cast<Pos>(ends[step]));
                if (rows[seq]) require(view.block_ids == rows[seq], "burst table row moved");
                rows[seq] = view.block_ids;
                const auto slot = (step * layers + layer) * 2 + seq, count = ends[step] * 5;
                expected_ids[slot] = group.block_ids(seq + 1);
                check(cudaMemcpyAsync(ids.data + slot * pages, view.block_ids, view.block_count * sizeof(BlockId),
                                      cudaMemcpyDeviceToDevice, stream));
                auto* destination = snapshots.data + slot * stride + guard;
                read_pages<<<static_cast<unsigned>((count + 127) / 128), 128, 0, stream>>>(view, destination, destination + count);
                check(cudaGetLastError());
            }
        }
        pos = ends[step];
    }
    check(cudaMemcpyAsync(result.data(), snapshots.data, result.size() * sizeof(Bits), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(id_result.data(), ids.data, id_result.size() * sizeof(BlockId), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    for (std::size_t step = 0; step < ends.size(); ++step) {
        for (std::size_t layer = 0; layer < layers; ++layer) {
            for (std::size_t seq = 0; seq < sources.size(); ++seq) {
                const auto slot = (step * layers + layer) * 2 + seq, count = ends[step] * 5;
                const auto& data = *sources[seq];
                for (std::size_t kv = 0; kv < 2; ++kv)
                    require(std::equal(result.begin() + slot * stride + guard + kv * count,
                                       result.begin() + slot * stride + guard + (kv + 1) * count,
                                       data.host.begin() + (2 * layer + kv) * data.n), "queued extension saw wrong data");
                for (std::size_t i = 0; i < stride; ++i)
                    if (i < guard || i >= guard + 2 * count)
                        require(result[slot * stride + i] == 0xa5a5U, "queued read overwrote unwritten tail");
                const auto visible = (ends[step] + page - 1) / page;
                for (std::size_t i = 0; i < pages; ++i)
                    require(id_result[slot * pages + i] == (i < visible ? expected_ids[slot][i] : ~BlockId{0}),
                            "queued table snapshot or unwritten tail wrong");
            }
        }
    }
    require(rows[0] != rows[1], "burst table rows alias");
    group.release_sequence(1); group.release_sequence(2);
    require(group.free_blocks() == 2 * pages, "burst pages leaked");
    std::cout << "28 preallocated interleaved reads without intervening CUDA allocation/synchronization passed\n";
}

void prefix(cudaStream_t stream) {
    using Bits = std::uint16_t;
    constexpr std::size_t layers = 3, length = 17, page = 4, pool = 10;
    Data<Bits> donor(layers, length, 2, 7, DType::BF16, stream, 13);
    Data<Bits> suffix(layers, length, 2, 7, DType::BF16, stream, 79, &donor, 8);
    KVCachePagedWithPrefixCuda group(layers, 2, 7, 2, length, pool, 6, "device-table-test",
                                    DType::BF16, 0, stream, page);
    group.prepare_sequence(1, length);
    for (std::size_t layer = 0; layer < layers; ++layer) donor.append(group, layer, 1, 0, 8);
    // Enable after appends as well as before them.
    auto* provider = group.device_pages();
    auto initial = queue(group, *provider, donor, 0, 1, 8);
    const std::array<TokenId, 9> tokens{1, 2, 3, 4, 5, 6, 7, 8, 9};
    group.publish_prefix(1, std::span(tokens).first(8), 8);
    const auto ids = group.layer(0).find_cached_blocks(tokens, page);
    require(ids.size() == 2, "prefix fixture did not hit");
    group.layer(0).retain_blocks(ids);
    group.prepare_sequence(2, length);
    const std::array<BlockId, 2> reversed{ids[1], ids[0]};
    rejects<std::invalid_argument>([&] { group.bind_prefix(2, reversed); });
    rejects<std::invalid_argument>([&] { (void)provider->view(0, 2, 1); });
    group.bind_prefix(2, ids);
    const auto borrowed_prefix = provider->view(0, 2, 8);
    require(borrowed_prefix.block_ids != provider->view(0, 1, 8).block_ids, "shared prefix reused donor table row");
    group.release_sequence(1);
    initial->finish(); initial->check_ids(2);
    group.evict_prefixes(0); // no index reference, but bound owner keeps data live
    for (std::size_t layer = 0; layer < layers; ++layer) {
        suffix.append(group, layer, 2, 8, 3);
        auto reader = queue(group, *provider, suffix, layer, 2, 11);
        reader->finish(); reader->check_ids(3);
    }
    Readback<Bits> old_prefix(borrowed_prefix, group, 2, suffix, 0);
    old_prefix.finish(); old_prefix.check_ids(2);
    group.release_sequence(2);
    require(group.cached_blocks() == 0 && group.free_blocks() == pool, "prefix ownership or table row leaked");
    std::cout << "Prefix bind, failed bind, donor release, eviction and independent tail passed\n";
}

void exhaustion(cudaStream_t stream) {
    Data<std::uint32_t> data(2, 12, 1, 3, DType::F32, stream, 31);
    KVCachePagedCuda group(2, 1, 3, 2, 12, 1, DType::F32, 0, stream, 4);
    group.prepare_sequence(1, 12);
    for (std::size_t layer = 0; layer < 2; ++layer) data.append(group, layer, 1, 0, 4);
    auto* provider = group.device_pages();
    const auto before = provider->view(0, 1, 4);
    KVCachePagedCuda not_enabled(2, 1, 3, 1, 12, 1, DType::F32, 0, stream, 4);
    not_enabled.prepare_sequence(7, 12);
    for (std::size_t layer = 0; layer < 2; ++layer) data.append(not_enabled, layer, 7, 0, 4);
    Buffer<std::uint32_t> capture_marker(1, stream);
    cudaGraph_t draft = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(cudaMemsetAsync(capture_marker.data, 0, sizeof(std::uint32_t), stream));
    rejects<std::logic_error>([&] { (void)group.device_pages(); });
    rejects<std::logic_error>([&] { (void)not_enabled.device_pages(); });
    rejects<std::logic_error>([&] { (void)provider->view(0, 1, 4); });
    check(cudaStreamEndCapture(stream, &draft));
    check(cudaGraphDestroy(draft)); // never replay a captured table operation
    require(provider->view(0, 1, 4).block_ids == before.block_ids, "capture rejection changed table row");
    auto* enabled = not_enabled.device_pages();
    auto after_capture = queue(not_enabled, *enabled, data, 1, 7, 4);
    after_capture->finish();
    not_enabled.release_sequence(7);
    rejects<std::length_error>([&] { data.append(group, 0, 1, 4, 1); });
    rejects<std::invalid_argument>([&] { (void)provider->view(0, 1, 5); });
    require(group.free_blocks() == 0 && group.block_ids(1).size() == 1, "exhausted append changed state");
    Readback<std::uint32_t> unchanged(before, group, 1, data, 0);
    unchanged.finish(); unchanged.check_ids(1);
    group.release_sequence(1);
    require(group.free_blocks() == 1, "exhaustion recovery failed");
    KVCacheCuda contiguous(1, 1, 3, 1, 12, DType::F32, 0, stream);
    require(contiguous.device_pages() == nullptr, "Contiguous unexpectedly supplies a page table");
    std::cout << "pool exhaustion before-write rejection and Contiguous opt-out passed\n";
}

void context(cudaStream_t stream) {
    constexpr std::size_t layers = 28, length = 2048, pool = 128;
    Data<std::uint16_t> data(layers, length, 8, 128, DType::BF16, stream, 89);
    KVCachePagedCuda group(layers, 8, 128, 1, length, pool, DType::BF16, 0, stream, 16);
    group.prepare_sequence(1, length);
    auto* provider = group.device_pages();
    const BlockId* row = nullptr;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        data.append(group, layer, 1, 0, length);
        auto reader = queue(group, *provider, data, layer, 1, length, &row);
        reader->finish(); reader->check_ids(pool);
    }
    group.release_sequence(1);
    require(group.free_blocks() == pool, "context pool not reclaimed");
    std::cout << "2048 BF16 tokens, 28 layers, 8 heads, dim128, 128 page IDs passed\n";
}
} // namespace

int main() {
    try {
        check(cudaSetDevice(0));
        Stream stream;
        growth<std::uint32_t>(DType::F32, stream.value);
        growth<std::uint16_t>(DType::F16, stream.value);
        growth<std::uint16_t>(DType::BF16, stream.value);
        burst(stream.value);
        prefix(stream.value);
        exhaustion(stream.value);
        context(stream.value);
    } catch (const std::exception& error) {
        std::cerr << "device KV pages test failed: " << error.what() << '\n';
        return 1;
    }
}
