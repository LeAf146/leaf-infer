#include "executor_graph.h"
#include "kv_cache_paged_cuda.h"
#include "sampler_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace trace {
struct Calls {
    int launches{}, attempts{}, kernels{}, allocations{}, copies{}, syncs{};
    int uploads{};
    std::size_t upload_bytes{};
    bool fail_launch{}, fail_output{}, fail_upload{};
    cudaGraphExec_t handle{};
};
Calls* active = nullptr;
struct Scope {
    explicit Scope(Calls& c) { active = &c; }
    Scope(const Scope&) = delete;
    ~Scope() { active = nullptr; }
};
}
extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t g, cudaStream_t s) {
    auto* t = trace::active;
    if (t) {
        ++t->attempts;
        if (t->fail_launch) return cudaErrorUnknown;
    }
    const auto rc = __real_cudaGraphLaunch(g, s);
    if (t && rc == cudaSuccess) { ++t->launches; t->handle = g; }
    return rc;
}
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** p, std::size_t bytes) {
    if (trace::active) ++trace::active->allocations;
    return __real_cudaMalloc(p, bytes);
}
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t s) {
    if (trace::active) ++trace::active->syncs;
    return __real_cudaStreamSynchronize(s);
}
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, std::size_t size, cudaMemcpyKind kind, cudaStream_t s) {
    if (auto* t = trace::active) {
        if (kind == cudaMemcpyHostToDevice) {
            t->upload_bytes += size;
            if (++t->uploads == 2 && t->fail_upload) return cudaErrorUnknown;
        } else if (++t->copies == 2 && t->fail_output) return cudaErrorUnknown;
    }
    return __real_cudaMemcpyAsync(dst, src, size, kind, s);
}
extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, std::size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void* f, dim3 g, dim3 b, void** args, std::size_t bytes, cudaStream_t s) {
    if (trace::active) ++trace::active->kernels;
    return __real_cudaLaunchKernel(f, g, b, args, bytes, s);
}

namespace {
using namespace leaf;
using Graph = CudaQwen3GraphExecutor;
constexpr int vocab = 151936, stride = vocab + 8, width = 1024;
constexpr Device gpu{Backend::CUDA, 0};
void need(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
void check(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
template<class Error, class F> void reject(F action) {
    try { action(); } catch (const Error&) { return; }
    throw std::runtime_error("missing expected rejection");
}
struct Stream {
    cudaStream_t s{};
    Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() { cudaStreamDestroy(s); }
};
template<class T> struct Buffer {
    T* p{};
    explicit Buffer(std::size_t n) { check(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
};

Graph dense_graph(const Qwen3Config& c, const CudaModelWeights& w, cudaStream_t s, int n, int cap) {
    return Graph(c, w.weights(), s, n, cap, {}, CudaAttentionMode::FlashFast, Graph::PositionMode::Batched);
}
Graph dense_graph(const Qwen3Config& c, const CudaQuantWeights& w, cudaStream_t s, int n, int cap) {
    return Graph(c, w, s, n, cap, Graph::PositionMode::Batched);
}
const DeviceModelWeights& graph_weights(const CudaModelWeights& w) { return w.weights(); }
const CudaQuantWeights& graph_weights(const CudaQuantWeights& w) { return w; }

template<class Serial>
struct DenseTrial {
    int n, cap;
    cudaStream_t s;
    KVCacheCuda reference;
    typename Serial::Context blas;
    Serial serial;
    Graph graph;
    Buffer<TokenId> input, samples;
    Buffer<float> left, right;
    std::vector<float> a, b;
    std::array<int, 9> pos{};
    std::array<cudaGraphExec_t, 5> handles{};
    int batches{}, rows{};

    DenseTrial(const Qwen3Config& c, const auto& w, cudaStream_t stream, int slots, int capacity)
        : n(slots), cap(capacity), s(stream), reference(28, 8, 128, n, cap, DType::BF16, 0, s),
          blas(s), serial(c, w.weights(), reference, blas, cap), graph(dense_graph(c, w, s, n, cap)),
          input(n * cap), samples(n), left(n * stride), right(n * stride), a(n * stride), b(a.size()) {
        std::vector<TokenId> data(n * cap);
        for (int i = 0; i < n; ++i) for (int j = 0; j < cap; ++j)
            data[i * cap + j] = j % 2 ? 13 : 9707 + 31 * i;
        check(cudaMemcpyAsync(input.p, data.data(), data.size() * sizeof(TokenId), cudaMemcpyHostToDevice, s));
        check(cudaStreamSynchronize(s));
    }
    void prepare(int i, int p) {
        reference.prepare_sequence(101 + i, cap);
        graph.prepare_sequence(101 + i, cap);
        Batch batch;
        batch.seq_ids = {static_cast<SeqId>(101 + i)};
        batch.scheduled_len = {p}; batch.token_positions = {0}; batch.is_prefill = {1}; batch.sample_logits = {1};
        const std::int64_t count[]{p}, row[]{1, vocab};
        const Tensor ids[]{{input.p + i * cap, DType::I32, count, gpu}};
        Tensor x[]{{left.p, DType::F32, row, gpu}}, y[]{{right.p, DType::F32, row, gpu}};
        serial.forward_batch(batch, ids, x);
        need(graph.forward_batch(batch, ids, y) == Graph::Path::Eager, "prefill replayed");
        pos[i] = p;
    }
    void release(int i) {
        graph.release_sequence(101 + i);
        reference.release_sequence(101 + i);
    }
    // Compare all visible rows, including the inactive slot zero that a
    // default-initialized padding descriptor could otherwise overwrite.
    void compare_cache() {
        graph.synchronize();
        std::vector<std::uint16_t> x(cap * width), y(x.size());
        for (int i = 0; i < n; ++i) for (int l = 0; l < 28; ++l) {
            const auto u = reference.device_prefix()->view(l, 101 + i, pos[i]);
            const auto v = graph.decode_prefix(l, 101 + i, pos[i]);
            const auto bytes = pos[i] * width * sizeof(std::uint16_t);
            for (auto [from, to] : {std::pair{u.keys, v.keys}, std::pair{u.values, v.values}}) {
                check(cudaMemcpyAsync(x.data(), from, bytes, cudaMemcpyDeviceToHost, s));
                check(cudaMemcpyAsync(y.data(), to, bytes, cudaMemcpyDeviceToHost, s));
                check(cudaStreamSynchronize(s));
                need(!std::memcmp(x.data(), y.data(), bytes), "visible KV changed or padded row wrote KV");
            }
        }
    }
    enum class Mode { Normal, Invalid, Mixed, Over, FailLaunch, FailOutput };
    void step(const std::vector<int>& order, Mode mode = Mode::Normal) {
        const int size = static_cast<int>(order.size());
        const std::int64_t one[]{1}, row[]{1, vocab};
        Batch batch;
        std::vector<Tensor> ids, base, out;
        for (const int i : order) {
            batch.seq_ids.push_back(101 + i); batch.token_positions.push_back(pos[i]);
            batch.scheduled_len.push_back(1); batch.is_prefill.push_back(0); batch.sample_logits.push_back(1);
            ids.push_back({input.p + i * cap + pos[i], DType::I32, one, gpu});
            base.push_back({left.p + i * stride, DType::F32, row, gpu});
            out.push_back({right.p + i * stride, DType::F32, row, gpu});
        }
        if (mode == Mode::Mixed) batch.is_prefill.back() = 1;
        if (mode == Mode::Mixed || mode == Mode::Over) {
            trace::Calls rejected{};
            auto alias = out;
            alias.back().data = const_cast<void*>(graph.decode_prefix(0, 101, pos[0]).keys);
            trace::Scope scope(rejected);
            reject<std::invalid_argument>([&]{ (void)graph.forward_batch(batch, ids, alias); });
            auto stale = batch;
            --stale.token_positions.back();
            reject<std::invalid_argument>([&]{ (void)graph.forward_batch(stale, ids, out); });
            need(!rejected.kernels && !rejected.copies && !rejected.attempts, "fallback mutated KV before validation");
        }
        if (mode == Mode::Invalid) {
            trace::Calls bad{};
            trace::Scope scope(bad);
            auto wrong = batch;
            --wrong.token_positions.back();
            reject<std::invalid_argument>([&]{ (void)graph.forward_batch(wrong, ids, out); });
            wrong = batch;
            wrong.seq_ids.back() = wrong.seq_ids.front();
            reject<std::invalid_argument>([&]{ (void)graph.forward_batch(wrong, ids, out); });
            auto alias = out;
            alias.back().data = static_cast<float*>(out.front().data) + 1;
            reject<std::invalid_argument>([&]{ (void)graph.forward_batch(batch, ids, alias); });
            alias.back().data = ids.front().data;
            reject<std::invalid_argument>([&]{ (void)graph.forward_batch(batch, ids, alias); });
            alias.back().data = const_cast<void*>(graph.decode_prefix(0, 101, pos[0]).keys);
            reject<std::invalid_argument>([&]{ (void)graph.forward_batch(batch, ids, alias); });
            need(!bad.kernels && !bad.copies && !bad.attempts && !bad.allocations && !bad.syncs,
                 "preflight submitted a partial batch");
        }
        trace::Calls calls{};
        if (mode == Mode::FailLaunch || mode == Mode::FailOutput) {
            calls.fail_launch = mode == Mode::FailLaunch;
            calls.fail_output = mode == Mode::FailOutput;
            {
                trace::Scope scope(calls);
                reject<std::runtime_error>([&]{ (void)graph.forward_batch(batch, ids, out); });
                reject<std::logic_error>([&]{ (void)graph.forward_batch(batch, ids, out); });
            }
            need(calls.attempts == 1 && calls.kernels == 1 && calls.launches == calls.fail_output &&
                 calls.copies == (calls.fail_output ? 2 : 0), "resubmitted after graph failure");
            return;
        }
        const auto bytes = a.size() * sizeof(float);
        check(cudaMemsetAsync(left.p, 0xff, bytes, s));
        check(cudaMemsetAsync(right.p, 0xff, bytes, s));
        serial.forward_batch(batch, ids, base);
        const bool fallback = mode == Mode::Mixed || mode == Mode::Over;
        {
            trace::Scope scope(calls);
            need(graph.forward_batch(batch, ids, out) == (fallback ? Graph::Path::Eager : Graph::Path::Replay),
                 "wrong graph selection");
        }
        need(!calls.syncs && !calls.allocations && calls.attempts == !fallback && calls.launches == !fallback,
             "wrong SDK launches, sync or allocation");
        if (!fallback) {
            need(calls.kernels == 1 && calls.copies == size, "unexpected external graph work");
            const int key = size == 1 ? (batch.token_positions[0] < 255 ? 0 : 1) : size == 2 ? 2 : size <= 4 ? 3 : 4;
            for (int j = 0; j < 5; ++j) {
                if (j == key) need(!handles[j] || handles[j] == calls.handle, "bucket handle changed");
                else need(handles[j] != calls.handle, "bucket handle reused across shapes");
            }
            handles[key] = calls.handle;
            ++batches;
            rows += size;
        }
        for (int j = 0; j < size; ++j) {
            Tensor token{samples.p + order[j], DType::I32, one, gpu};
            cuda::greedy(out[j], token, s);
        }
        TokenId got[9]{};
        check(cudaMemcpyAsync(got, samples.p, n * sizeof(TokenId), cudaMemcpyDeviceToHost, s));
        check(cudaMemcpyAsync(a.data(), left.p, bytes, cudaMemcpyDeviceToHost, s));
        check(cudaMemcpyAsync(b.data(), right.p, bytes, cudaMemcpyDeviceToHost, s));
        graph.synchronize();
        need(!std::memcmp(a.data(), b.data(), bytes), "logits, idle outputs or guards differ");
        for (int i : order) {
            auto* z = a.data() + i * stride;
            need(std::all_of(z, z + vocab, [](float f){return std::isfinite(f);}) &&
                 got[i] == std::max_element(z, z + vocab) - z, "nonfinite or incorrect greedy output");
            ++pos[i];
        }
    }
};

// Physical order deliberately differs from sequence order. A borrowed page
// table is shared only by the graph and the cache owning it, never the oracle.
template<class Serial>
struct PageFixture {
    static constexpr int slots = 8;
    cudaStream_t stream;
    int cap;
    KVCachePagedCuda ref, pages;
    typename Serial::Context blas;
    Serial serial;
    Graph graph;
    Buffer<TokenId> tokens;
    Buffer<float> left, right;
    std::vector<float> a, b;
    int pos[slots]{};
    std::array<cudaGraphExec_t, 4> handles{};
    int batches{}, rows{}, planes{};

    PageFixture(const Qwen3Config& c, const auto& w, cudaStream_t s, int capacity,
               int blocks, int page = 16)
        : stream(s), cap(capacity), ref(28, 8, 128, slots, cap, blocks, DType::BF16, 0, s, page),
          pages(28, 8, 128, slots, cap, blocks, DType::BF16, 0, s, page), blas(s),
          serial(c, w.weights(), ref, blas, cap), graph(c, graph_weights(w), pages, Graph::PositionMode::Batched),
          tokens(slots * cap), left(slots * stride), right(slots * stride), a(slots * stride), b(a.size()) {
        need(graph.graph_count() == 4 && pages.free_blocks() == static_cast<std::size_t>(blocks),
             "paged capture changed pool budget or missed a bucket");
        std::vector<TokenId> input(slots * cap);
        for (int i = 0; i < slots; ++i) for (int j = 0; j < cap; ++j)
            input[i * cap + j] = j % 2 ? 13 : 9707 + i * 31;
        check(cudaMemcpyAsync(tokens.p, input.data(), input.size() * sizeof(TokenId), cudaMemcpyHostToDevice, s));
        graph.synchronize();
    }
    void prepare(int i, int length) {
        ref.prepare_sequence(i, cap);
        graph.prepare_sequence(i, cap);
        const std::int64_t count[]{length}, shape[]{1, vocab};
        Batch batch;
        batch.seq_ids = {static_cast<SeqId>(i)};
        batch.token_positions = {0}; batch.scheduled_len = {length};
        batch.sample_logits = {1}; batch.is_prefill = {1};
        const Tensor ids[]{{tokens.p + i * cap, DType::I32, count, gpu}};
        Tensor x[]{{left.p, DType::F32, shape, gpu}}, y[]{{right.p, DType::F32, shape, gpu}};
        serial.forward_batch(batch, ids, x);
        need(graph.forward_batch(batch, ids, y) == Graph::Path::Eager, "paged prefill replayed");
        pos[i] = length;
    }
    void share(int i) {
        for (auto* pool : {&ref, &pages}) {
            const auto prefix = pool->block_ids(0);
            pool->layer(0).retain_blocks(prefix);
            pool->prepare_sequence(i, cap);
            pool->bind_prefix(i, prefix);
        }
        pos[i] = pos[0];
    }
    void release(int i) {
        graph.release_sequence(i);
        ref.release_sequence(i);
    }
    void compare(int i) {
        const int length = pos[i];
        need(pages.completed_length(i) == length && ref.completed_length(i) == length &&
             ref.block_ids(i) == pages.block_ids(i), "wrong page map or committed cursor");
        const auto count = static_cast<std::size_t>(length) * width;
        const std::int64_t shape[]{length, 8, 128};
        Buffer<std::uint16_t> x(2 * count), y(2 * count);
        std::vector<std::uint16_t> u(2 * count), v(u.size());
        for (int l = 0; l < 28; ++l) {
            const auto gather = [&](KVCachePagedCuda& pool, auto& device, auto& host) {
                Tensor k{device.p, DType::BF16, shape, gpu}, val{device.p + count, DType::BF16, shape, gpu};
                pool.layer(l).gather(i, length, k, val);
                check(cudaMemcpyAsync(host.data(), device.p, host.size() * sizeof(host[0]),
                                      cudaMemcpyDeviceToHost, stream));
            };
            gather(ref, x, u); gather(pages, y, v);
            graph.synchronize();
            need(u == v, "paged graph modified visible KV or a shared prefix");
            planes += 2;
        }
    }
    enum class Action { Replay, Pressure, Mixed, FailUpload, FailLaunch, FailOutput };
    void step(const std::vector<int>& order, int new_ids, Action action = Action::Replay) {
        Batch batch;
        std::vector<Tensor> ids, x, y;
        const std::int64_t one[]{1}, shape[]{1, vocab};
        const int n = static_cast<int>(order.size());
        for (int i : order) {
            batch.seq_ids.push_back(i); batch.token_positions.push_back(pos[i]);
            batch.scheduled_len.push_back(1); batch.is_prefill.push_back(0); batch.sample_logits.push_back(1);
            ids.push_back({tokens.p + i * cap + pos[i], DType::I32, one, gpu});
            x.push_back({left.p + i * stride, DType::F32, shape, gpu});
            y.push_back({right.p + i * stride, DType::F32, shape, gpu});
        }
        trace::Calls calls{};
        const auto run = [&]{return graph.forward_batch(batch, ids, y);};
        if (action == Action::Pressure) {
            const auto free = pages.free_blocks();
            const auto view = pages.device_pages()->view(0, 0, pos[0]);
            {
                trace::Scope scope(calls);
                reject<std::length_error>(run);
                y.back().data = const_cast<BlockId*>(view.table_base);
                reject<std::invalid_argument>(run);
                y.back().data = const_cast<void*>(view.pool_base);
                reject<std::invalid_argument>(run);
            }
            need(!calls.attempts && !calls.uploads && !calls.copies && !calls.allocations && !calls.kernels &&
                 pages.free_blocks() == free, "preflight mutated paged state");
            for (int i : order) compare(i);
            return;
        }
        if (action == Action::FailUpload || action == Action::FailLaunch || action == Action::FailOutput) {
            calls.fail_launch = action == Action::FailLaunch;
            calls.fail_upload = action == Action::FailUpload;
            calls.fail_output = action == Action::FailOutput;
            {
                trace::Scope scope(calls);
                reject<std::runtime_error>(run);
                reject<std::logic_error>(run);
                reject<std::logic_error>([&]{pages.check_ready();});
            }
            need(calls.uploads == (calls.fail_upload ? 2 : n) && calls.attempts == !calls.fail_upload &&
                 calls.kernels == !calls.fail_upload && calls.launches == calls.fail_output &&
                 calls.copies == (calls.fail_output ? 2 : 0), "incorrect paged failure boundary");
            check(cudaStreamSynchronize(stream));
            return;
        }
        const bool mixed = action == Action::Mixed;
        if (mixed) batch.is_prefill.back() = 1;
        const auto bytes = a.size() * sizeof(float);
        check(cudaMemsetAsync(left.p, 0xff, bytes, stream));
        check(cudaMemsetAsync(right.p, 0xff, bytes, stream));
        serial.forward_batch(batch, ids, x);
        {
            trace::Scope scope(calls);
            need(run() == (mixed ? Graph::Path::Eager : Graph::Path::Replay), "wrong paged path");
        }
        need(calls.launches == !mixed && calls.attempts == !mixed && !calls.allocations && !calls.syncs &&
             calls.upload_bytes == new_ids * sizeof(BlockId), "paged launch, upload or resource mismatch");
        if (!mixed) {
            need(calls.kernels == 1 && calls.copies == n, "paged replay has extra host work");
            const int bucket = n == 1 ? 0 : n == 2 ? 1 : n <= 4 ? 2 : 3;
            for (int j = 0; j < 4; ++j)
                need(!handles[j] || ((handles[j] == calls.handle) == (j == bucket)), "paged bucket drift");
            handles[bucket] = calls.handle;
            ++batches; rows += n;
        }
        check(cudaMemcpyAsync(a.data(), left.p, bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(b.data(), right.p, bytes, cudaMemcpyDeviceToHost, stream));
        graph.synchronize();
        need(!std::memcmp(a.data(), b.data(), bytes), "paged logits or inactive output changed");
        for (int i : order) {
            const float* z = a.data() + i * stride;
            need(std::all_of(z, z + vocab, [](float f){return std::isfinite(f);}), "missing paged logits");
            ++pos[i];
        }
    }
};

template<class Serial>
void paged_graph(const Qwen3Config& c, const auto& w, cudaStream_t s, bool full) {
    using PagedTrial = PageFixture<Serial>;
    using Action = typename PagedTrial::Action;
    {
        PagedTrial f(c, w, s, 64, 7);
        f.prepare(0, 16); f.prepare(3, 2); f.share(1); f.share(2);
        f.step({1, 0, 2}, 5);
        const auto a = f.pages.block_ids(0), b = f.pages.block_ids(1), d = f.pages.block_ids(2);
        need(a[0] == b[0] && a[0] == d[0] && a[1] != b[1] && a[1] != d[1] && b[1] != d[1] &&
             a[1] != a[0] + 1, "missing paged fragmentation or exclusive tails");
        for (int i = 17; i < 32; ++i) f.step({i % 3, (i + 1) % 3, (i + 2) % 3}, 0);
        f.step({2, 0, 1}, 0, Action::Pressure);
        f.compare(3);
        f.release(3);
        f.step({1, 2, 0}, 3);
        for (int i : {0, 1, 2}) f.compare(i);
        f.release(0); f.prepare(0, 6);
        f.step({2, 0, 1}, 0);
        f.step({2, 0}, 0, Action::Mixed);
        for (int i : {0, 1, 2}) { f.compare(i); f.release(i); }
        need(f.pages.free_blocks() == 7 && f.batches == 18 && f.rows == 54, "paged pool leak");
        std::cout << "paged shared: launches=" << f.batches << " rows=" << f.rows << " planes=" << f.planes << '\n';
    }
    {
        PagedTrial f(c, w, s, full ? 2048 : 320, full ? 390 : 105, 17);
        const int start[]{6, 16, 254, 255, 128, 29, full ? 2016 : 286, full ? 2047 : 319};
        for (int i = 0; i < 8; ++i) f.prepare(i, start[i]);
        for (int n : {8, 7, 6, 5, 4, 3, 2, 1}) {
            std::vector<int> order;
            int pages = 0;
            for (int j = 0; j < n; ++j) {
                const int i = (j + 2) % n;
                order.push_back(i);
                pages += f.pos[i] % 17 == 0;
            }
            f.step(order, pages);
        }
        for (int i = 0; i < 8; ++i) f.compare(i);
        need(f.pos[7] == f.cap && f.batches == 8 && f.rows == 36, "paged long coverage");
        std::cout << "paged variable: launches=" << f.batches << " rows=" << f.rows << " planes=" << f.planes << '\n';
    }
    for (auto mode : {Action::FailUpload, Action::FailLaunch, Action::FailOutput}) {
        PagedTrial f(c, w, s, 64, 6);
        for (int i = 0; i < 3; ++i) f.prepare(i, 16);
        f.step({1, 2, 0}, 3, mode);
    }
}

template<class Dense, class Paged>
void exercise(const Qwen3Config& c, const auto& weights, cudaStream_t s, bool full) {
    using Fixture = DenseTrial<Dense>;
    using Mode = typename Fixture::Mode;
    paged_graph<Paged>(c, weights, s, full);
    {
        Fixture f(c, weights, s, 9, full ? 2048 : 320);
        need(f.graph.graph_count() == 5, "expected two single-row graphs plus buckets 2,4,8");
        const int prefix[]{6, 128, 254, 255, 17, 65, 211, full ? 2016 : 280, full ? 2047 : 319};
        for (int i = 0; i < f.n; ++i) f.prepare(i, prefix[i]);
        f.step({8, 2, 3}, Mode::Invalid);
        f.compare_cache();
        f.step({0}); f.step({2}); f.step({1, 0}); f.step({0, 1, 3, 2});
        f.step({6, 2, 3, 1, 7}); f.step({2, 7, 4, 1, 6, 3});
        f.step({7, 1, 3, 5, 4, 6, 2}); f.step({3, 5, 0, 6, 4, 7, 1, 2});
        f.step({3, 1, 0}, Mode::Mixed);
        f.compare_cache();
        f.release(1); f.release(8); f.prepare(1, 11); f.prepare(8, 19);
        f.step({8, 3, 1}); f.step({3, 7});
        f.step({8, 1, 4, 0, 3, 5, 7, 6, 2}, Mode::Over);
        f.compare_cache();
        need(std::ranges::all_of(f.handles, [](auto g){return g != nullptr;}), "missing live graph handle");
        std::cout << "handles=5 successful_launches=" << f.batches << " replay_rows=" << f.rows
                  << " visible_planes=" << 3 * 56 * f.n << " fallback_rows=12\n";
        f.step({2, 3, 1}, Mode::FailOutput);
    }
    Fixture small(c, weights, s, 3, 32);
    need(small.graph.graph_count() == 3, "non-bucket capacity not covered");
    for (int i = 0; i < 3; ++i) small.prepare(i, 6 + i);
    small.step({2, 1, 0});
    small.step({0, 2, 1}, Mode::FailLaunch);
}

void reject_legacy(const Qwen3Config& c, const CudaQuantWeights& w, cudaStream_t s) {
    need(w.format() == CudaQuantWeights::Format::W4, "expected original max/7 archive");
    KVCachePagedCuda pages(28, 8, 128, 3, 32, 6, DType::BF16, 0, s);
    trace::Calls calls{};
    trace::Scope scope(calls);
    reject<std::invalid_argument>([&]{Graph g(c, w, s, 3, 32, Graph::PositionMode::Batched);});
    reject<std::invalid_argument>([&]{Graph g(c, w, pages, Graph::PositionMode::Batched);});
    need(!calls.allocations && !calls.uploads && !calls.copies && !calls.kernels && !calls.attempts &&
         pages.free_blocks() == 6, "uncalibrated graph rejection mutated state");
    std::cout << "uncalibrated W4 rejected before dense and paged graph setup\n";
}
} // namespace

int main(int argc, char** argv) {
    const bool full = argc > 2 && std::string_view(argv[argc-1]) == "--long";
    const int args = argc - static_cast<int>(full);
    if (args != 2 && args != 4) return 2;
    try {
        check(cudaSetDevice(0));
        const std::filesystem::path dir(argv[1]);
        const auto c = load_qwen3_config(dir);
        Stream stream;
        if (args == 2) {
            const MappedModelWeights host(dir / "model.safetensors", c);
            const CudaModelWeights weights(host.weights(), 0, stream.s);
            exercise<CudaQwen3FastFlashExecutor, CudaQwen3FlashPagedExecutor>(c, weights, stream.s, full);
        } else if (std::string_view(argv[2]) == "--w8") {
            const MappedW8ModelWeights host(argv[3], c);
            const CudaQuantWeights weights(host.weights(), 0, stream.s);
            exercise<CudaQwen3W8Executor, CudaQwen3W8PagedExecutor>(c, weights, stream.s, full);
        } else if (std::string_view(argv[2]) == "--w4" || std::string_view(argv[2]) == "--reject-max7") {
            const MappedW4ModelWeights host(argv[3], c);
            const CudaQuantWeights weights(host.weights(), 0, stream.s);
            if (std::string_view(argv[2]) == "--reject-max7") {
                reject_legacy(c, weights, stream.s);
                return 0;
            }
            exercise<CudaQwen3W4Executor, CudaQwen3W4PagedExecutor>(c, weights, stream.s, full);
        } else return 2;
        std::cout << "batched graph guards, reordering, bucket padding and fail-stop passed\n";
    } catch (const std::exception& e) {
        std::cerr << "batch graph: " << e.what() << '\n';
        return 1;
    }
}
