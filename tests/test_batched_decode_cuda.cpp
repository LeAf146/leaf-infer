#include "qwen3_executor_cuda.h"
#include "kv_cache_paged_cuda.h"
#include "sampler_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace trace {
struct Counts {
    int gemms{}, heads{}, wrong_rows{}, allocations{}, copies{}, kernels{}, rows{};
    int projections{}, queries{}, scatters{}, reject_scatter{};
    std::size_t uploaded{};
    int rotary_appends{}, short_heads{}, split_heads{}, whole_warps{};
    bool projected(bool quantized, bool paged) const {
        const int q = paged && !quantized ? 28 : 0;
        return !wrong_rows && heads == 1 && gemms == 1 + q && queries == q &&
               projections == 196 - q && whole_warps == (quantized ? 196 : 2 * q);
    }
};
Counts* active = nullptr;
struct Scope {
    explicit Scope(Counts& counts) { active = &counts; }
    Scope(const Scope&) = delete;
    ~Scope() { active = nullptr; }
};
}
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** ptr, std::size_t size) {
    if (trace::active) ++trace::active->allocations;
    return __real_cudaMalloc(ptr, size);
}
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, std::size_t size, cudaMemcpyKind kind,
                                             cudaStream_t stream) {
    if (auto* t = trace::active) {
        ++t->copies;
        if (kind == cudaMemcpyHostToDevice) t->uploaded += size;
        if (kind == cudaMemcpyDeviceToDevice && size == 151936 * sizeof(float) &&
            ++t->scatters == t->reject_scatter) return cudaErrorUnknown;
    }
    return __real_cudaMemcpyAsync(dst, src, size, kind, stream);
}
extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, std::size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args,
                                              std::size_t shared, cudaStream_t stream) {
    if (auto* t = trace::active) {
        ++t->kernels;
        if (t->rows > 1 && grid.z == static_cast<unsigned>(t->rows)) {
            t->rotary_appends += grid.x == 24 && block.x == 64;
            t->short_heads += grid.x == 16 && block.x == 256;
            t->split_heads += grid.x == 16 && block.x == 1024;
        }
        if ((block.x == 16 || block.x == 32) && block.y == 8 && block.z == 1) {
            // Each CTA computes eight columns across all active rows. The
            // observed grid must cover one projection, never B copies of it.
            constexpr int widths[]{2048, 1024, 1024, 1024, 3072, 3072, 1024};
            const int index = t->queries ? 1 + t->projections % 6 : t->projections % 7;
            ++t->projections;
            t->whole_warps += block.x == 32;
            if (t->queries) t->wrong_rows += block.x != (index <= 2 ? 32U : 16U);
            t->wrong_rows += grid.x * block.y != static_cast<unsigned>(widths[index]) ||
                             grid.y != 1 || grid.z != 1;
        }
    }
    return __real_cudaLaunchKernel(fn, grid, block, args, shared, stream);
}
extern "C" cublasStatus_t __real_cublasGemmEx(cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int,
    const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t);
extern "C" cublasStatus_t __wrap_cublasGemmEx(cublasHandle_t handle, cublasOperation_t op_a, cublasOperation_t op_b,
    int m, int n, int k, const void* alpha, const void* a, cudaDataType_t at, int lda, const void* b, cudaDataType_t bt,
    int ldb, const void* beta, void* c, cudaDataType_t ct, int ldc, cublasComputeType_t compute, cublasGemmAlgo_t algo) {
    if (auto* t = trace::active) {
        ++t->gemms;
        t->wrong_rows += n != t->rows || compute != CUBLAS_COMPUTE_32F || at != CUDA_R_16BF || bt != CUDA_R_16BF;
        t->heads += m == 151936 && k == 1024 && ct == CUDA_R_32F;
        t->queries += m == 2048 && k == 1024 && ct == CUDA_R_16BF;
    }
    return __real_cublasGemmEx(handle, op_a, op_b, m, n, k, alpha, a, at, lda, b, bt, ldb, beta, c,
                               ct, ldc, compute, algo);
}

namespace {
using namespace leaf;
template<class E>
constexpr bool quantized = std::is_same_v<typename E::Context, cuda::QuantBlasContext>;
constexpr Device gpu{Backend::CUDA, 0};
constexpr int vocab = 151936, width = 1024, stride = vocab + 8;
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void need(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
template<class Error, class F> void rejects(F fn, const char* reason) {
    try { fn(); } catch (const Error&) { return; }
    throw std::runtime_error(reason);
}
struct Stream {
    cudaStream_t s{};
    Stream() { check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() { cudaStreamDestroy(s); }
};
template<class T> struct Buffer {
    T* p{};
    explicit Buffer(std::size_t count) { check(cudaMalloc(reinterpret_cast<void**>(&p), count * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(p); }
};
template<class Executor>
struct DenseTrial {
    int slots, capacity;
    cudaStream_t stream;
    KVCacheCuda ref, candidate;
    typename Executor::Context blas;
    Executor serial, batched;
    Buffer<TokenId> input, samples;
    Buffer<float> left, right;
    std::vector<float> a, b;
    std::array<int, 8> pos{};
    double max_logit{}, max_kv{};
    std::size_t checked_rows{}, checked_planes{}, mismatches{};

    DenseTrial(const Qwen3Config& config, const typename Executor::Weights& weights, cudaStream_t s, int n, int cap,
          int row_limit)
        : slots(n), capacity(cap), stream(s), ref(28, 8, 128, n, cap, DType::BF16, 0, s),
          candidate(28, 8, 128, n, cap, DType::BF16, 0, s), blas(s), serial(config, weights, ref, blas, cap),
          batched(config, weights, candidate, blas, cap, row_limit), input(n * cap), samples(n),
          left(n * stride), right(n * stride), a(n * stride), b(n * stride) {
        std::vector<TokenId> seed(n * cap);
        for (int i = 0; i < n; ++i) for (int j = 0; j < cap; ++j)
            seed[i * cap + j] = j % 2 ? 13 : 9707 + i * 31;
        check(cudaMemcpyAsync(input.p, seed.data(), seed.size() * sizeof(TokenId), cudaMemcpyHostToDevice, s));
        check(cudaStreamSynchronize(s));
    }
    void prepare(int i, int length) {
        const auto id = 100 + i;
        ref.prepare_sequence(id, capacity);
        candidate.prepare_sequence(id, capacity);
        const std::int64_t xs[]{length}, ys[]{1, vocab};
        const Tensor ids{input.p + i * capacity, DType::I32, xs, gpu};
        Tensor l{left.p, DType::F32, ys, gpu}, r{right.p, DType::F32, ys, gpu};
        serial.forward_tokens(id, 0, ids, l);
        batched.forward_tokens(id, 0, ids, r);
        pos[i] = length;
    }
    void release(int i) {
        ref.release_sequence(100 + i);
        candidate.release_sequence(100 + i);
    }
    void compare_kv(int i) {
        std::array<std::uint16_t, width> x{}, y{};
        const auto offset = std::size_t(pos[i] - 1) * width;
        for (std::size_t l = 0; l < ref.layers(); ++l) {
            const auto u = ref.device_prefix()->view(l, 100 + i, pos[i]);
            const auto v = candidate.device_prefix()->view(l, 100 + i, pos[i]);
            for (auto [first, second] : {std::pair{u.keys, v.keys}, std::pair{u.values, v.values}}) {
                check(cudaMemcpyAsync(x.data(), static_cast<const std::uint16_t*>(first) + offset, sizeof(x), cudaMemcpyDeviceToHost, stream));
                check(cudaMemcpyAsync(y.data(), static_cast<const std::uint16_t*>(second) + offset, sizeof(y), cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
                for (int j = 0; j < width; ++j) {
                    const auto f = [](std::uint16_t z) { return std::bit_cast<float>(static_cast<std::uint32_t>(z) << 16); };
                    const double delta = std::abs(f(x[j]) - f(y[j]));
                    need(std::isfinite(delta), "nonfinite KV");
                    max_kv = std::max(max_kv, delta);
                    mismatches += x[j] != y[j];
                }
                ++checked_planes;
            }
        }
    }
    // Reuse the same host packet and device staging area without a fence.
    // The second step swaps lanes and crosses the scalar/split boundary.
    void queued_steps() {
        constexpr int rows = 2;
        const std::int64_t one[]{1}, shape[]{1, vocab};
        Batch batch;
        batch.seq_ids.resize(rows);
        batch.token_positions.resize(rows);
        batch.is_prefill = {0, 0};
        batch.scheduled_len = {1, 1};
        batch.sample_logits = {1, 1};
        std::array<Tensor, rows> ids{}, base{}, out{};
        const auto bytes = 4 * stride * sizeof(float);
        check(cudaMemsetAsync(left.p, 0xff, bytes, stream));
        check(cudaMemsetAsync(right.p, 0xff, bytes, stream));
        for (int step = 0; step < 2; ++step) {
            for (int j = 0; j < rows; ++j) {
                const int i = (step ^ j) * 2;
                const auto offset = (step * rows + j) * stride;
                batch.seq_ids[j] = 100 + i;
                batch.token_positions[j] = pos[i];
                ids[j] = {input.p + i * capacity + pos[i], DType::I32, one, gpu};
                base[j] = {left.p + offset, DType::F32, shape, gpu};
                out[j] = {right.p + offset, DType::F32, shape, gpu};
                ++pos[i];
            }
            serial.forward_batch(batch, ids, base);
            trace::Counts t{};
            t.rows = rows;
            trace::Scope scope(t);
            batched.forward_batch(batch, ids, out);
            need(!t.allocations && t.copies == 2 && t.rotary_appends == 28 && t.short_heads == 28 &&
                 t.split_heads == step * 28, "queued decode used wrong attention path");
        }
        check(cudaMemcpyAsync(a.data(), left.p, bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(b.data(), right.p, bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        need(!std::memcmp(a.data(), b.data(), bytes), "queued logits or guards differ");
        for (int r = 0; r < 4; ++r) {
            const auto row = a.data() + r * stride;
            need(std::all_of(row, row + vocab, [](float x){return std::isfinite(x);}), "queued output not written");
        }
        // Include the untouched prefixes of the two idle sequences.
        for (int i = 0; i < 4; ++i) {
            const auto size = static_cast<std::size_t>(pos[i]) * width;
            std::vector<std::uint16_t> x(size), y(size);
            for (std::size_t l = 0; l < ref.layers(); ++l) {
                const auto u = ref.device_prefix()->view(l, 100 + i, pos[i]);
                const auto v = candidate.device_prefix()->view(l, 100 + i, pos[i]);
                for (auto [first, second] : {std::pair{u.keys, v.keys}, std::pair{u.values, v.values}}) {
                    check(cudaMemcpyAsync(x.data(), first, size * sizeof(x[0]), cudaMemcpyDeviceToHost, stream));
                    check(cudaMemcpyAsync(y.data(), second, size * sizeof(y[0]), cudaMemcpyDeviceToHost, stream));
                    check(cudaStreamSynchronize(stream));
                    need(x == y, "queued decode modified another prefix or reused the wrong slot");
                }
            }
        }
        std::cout << "queued steps: 4 exact logits, 224 visible KV planes including idle slots\n";
    }
    void fail_scatter() {
        Batch batch;
        batch.seq_ids = {100, 101};
        batch.token_positions = {pos[0], pos[1]};
        batch.is_prefill = {0, 0};
        batch.scheduled_len = {1, 1};
        batch.sample_logits = {1, 1};
        const std::int64_t one[]{1}, shape[]{1, vocab};
        const Tensor ids[]{{input.p + pos[0], DType::I32, one, gpu},
                           {input.p + capacity + pos[1], DType::I32, one, gpu}};
        Tensor out[]{{right.p, DType::F32, shape, gpu}, {right.p + stride, DType::F32, shape, gpu}};
        trace::Counts t{};
        t.rows = 2;
        t.reject_scatter = 2;
        {
            trace::Scope scope(t);
            rejects<std::runtime_error>([&] { batched.forward_batch(batch, ids, out); }, "missed scatter failure");
        }
        check(cudaStreamSynchronize(stream));
        need(t.scatters == 2 && t.projected(quantized<Executor>, false), "wrong failure boundary");
        // No submitted row is published when a later output copy fails. The
        // poisoned executor is still discarded; this is a read-only check.
        for (int i = 0; i < 2; ++i) {
            candidate.check_decode_row(100 + i, pos[i], ids[i], out[i]);
            rejects<std::invalid_argument>([&]{
                (void)candidate.device_prefix()->view(0, 100 + i, pos[i] + 1);
            }, "failed row was visible");
        }
        trace::Counts retry{};
        trace::Scope scope(retry);
        rejects<std::logic_error>([&]{ batched.forward_batch(batch, ids, out); }, "partial batch retried");
        rejects<std::logic_error>([&]{ batched.forward_tokens(100, pos[0]+1, ids[0], out[0]); }, "poisoned slot reused");
        need(!retry.copies && !retry.gemms && !retry.kernels, "failed executor submitted more work");
    }
    enum class Case { Decode, Preflight, OverLimit, Mixed };
    void step(const std::vector<int>& order, Case kind = Case::Decode) {
        const int n = static_cast<int>(order.size());
        const std::int64_t one[]{1}, row[]{1, vocab};
        Batch batch;
        std::vector<Tensor> ids, base, out;
        for (int i : order) {
            batch.seq_ids.push_back(100 + i);
            batch.token_positions.push_back(pos[i]);
            batch.is_prefill.push_back(0);
            batch.scheduled_len.push_back(1);
            batch.sample_logits.push_back(1);
            ids.push_back({input.p + i * capacity + pos[i], DType::I32, one, gpu});
            base.push_back({left.p + i * stride, DType::F32, row, gpu});
            out.push_back({right.p + i * stride, DType::F32, row, gpu});
        }
        // Even a single-token final prefill chunk must not enter batched decode.
        if (kind == Case::Mixed) batch.is_prefill.back() = 1;
        if (kind == Case::Preflight) {
            const auto view = candidate.device_prefix()->view(0, batch.seq_ids.back(), batch.token_positions.back());
            trace::Counts t{};
            trace::Scope scope(t);
            auto wrong = batch;
            --wrong.token_positions.back();
            rejects<std::invalid_argument>([&]{ batched.forward_batch(wrong, ids, out); }, "late cursor error");
            wrong = batch;
            wrong.seq_ids.back() = wrong.seq_ids.front();
            rejects<std::invalid_argument>([&]{ batched.forward_batch(wrong, ids, out); }, "duplicate ID");
            auto bad = out;
            const auto reject = [&] { batched.forward_batch(batch, ids, bad); };
            bad.back().data = const_cast<void*>(view.keys);
            rejects<std::invalid_argument>(reject, "output aliases KV");
            bad.back().data = static_cast<float*>(out.front().data) + 1;
            rejects<std::invalid_argument>(reject, "overlapping outputs");
            bad.back().data = ids.front().data;
            rejects<std::invalid_argument>(reject, "cross-row input alias");
            bad.back().data = static_cast<std::byte*>(out.back().data) + 1;
            rejects<std::invalid_argument>(reject, "misaligned output");
            bad = out;
            bad.back().rank = 0;
            rejects<std::invalid_argument>(reject, "invalid rank");
            auto inputs = ids;
            inputs.back().data = const_cast<void*>(view.values);
            rejects<std::invalid_argument>([&]{ batched.forward_batch(batch, inputs, out); }, "input aliases KV");
            need(!t.allocations && !t.gemms && !t.kernels && !t.copies, "bad row submitted partial work");
        }
        const auto bytes = a.size() * sizeof(float);
        check(cudaMemsetAsync(left.p, 0xff, bytes, stream));
        check(cudaMemsetAsync(right.p, 0xff, bytes, stream));
        serial.forward_batch(batch, ids, base);
        trace::Counts t{};
        const bool fallback = n == 1 || kind == Case::OverLimit || kind == Case::Mixed;
        t.rows = fallback ? 1 : n;
        {
            trace::Scope scope(t);
            batched.forward_batch(batch, ids, out);
        }
        need(!t.allocations && !t.wrong_rows, "wrong input rows or forward allocation");
        if (fallback) {
            need(t.heads == n && t.gemms == n * (quantized<Executor> ? 1 : 113) && !t.projections,
                 "incorrect serial fallback");
        } else {
            need(t.projected(quantized<Executor>, false), "not one physical GEMM per projection");
            const auto short_rows = std::ranges::count_if(order, [&](int i) {
                return pos[i] + 1 < cuda::flash_split_min_kv;
            });
            need(t.rotary_appends == 28 && t.copies == n && t.scatters == n,
                 "expected one fused RoPE/append per layer and only logits copies");
            need(t.short_heads == (short_rows ? 28 : 0) &&
                 t.split_heads == (short_rows < n ? 28 : 0),
                 "expected one grid per active attention path per layer");
        }
        for (int j = 0; j < n; ++j) {
            Tensor token{samples.p + j, DType::I32, one, gpu};
            cuda::greedy(out[j], token, stream);
        }
        std::array<TokenId, 8> returned{};
        check(cudaMemcpyAsync(returned.data(), samples.p, n * sizeof(TokenId), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(a.data(), left.p, bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(b.data(), right.p, bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < slots; ++i) {
            const auto it = std::ranges::find(order, i);
            const auto off = i * stride;
            const auto used = it == order.end() ? 0 : vocab;
            need(!std::memcmp(a.data() + off + used, b.data() + off + used, (stride - used) * sizeof(float)),
                 "changed inactive row or output guard");
            if (!used) continue;
            if constexpr (quantized<Executor>)
                need(!std::memcmp(a.data() + off, b.data() + off, vocab * sizeof(float)), "quantized logits drift");
            for (int j = 0; j < vocab; ++j) {
                const double delta = std::abs(a[off+j] - b[off+j]);
                need(std::isfinite(delta), "nonfinite logits");
                max_logit = std::max(max_logit, delta);
                need(delta <= 0.35 + 0.01 * std::abs(a[off+j]), "full-vocab precision failure");
            }
            const auto* z = a.data() + off;
            need(returned[it - order.begin()] == std::max_element(z, z + vocab) - z, "greedy drift");
            ++pos[i];
            compare_kv(i);
            ++checked_rows;
        }
        std::cout << "rows=" << n << " gemms=" << t.gemms << " projections=" << t.projections << " kernels=" << t.kernels
                  << " max_logit=" << max_logit << " max_kv=" << max_kv << " kv_differences=" << mismatches << '\n';
    }
};

void compare_pages(KVCachePagedCuda& a, KVCachePagedCuda& b, SeqId id, int end, cudaStream_t s) {
    need(a.completed_length(id) == end && b.completed_length(id) == end, "paged cursor drift");
    need(a.block_ids(id) == b.block_ids(id), "paged mapping drift");
    const auto count = static_cast<std::size_t>(end) * width;
    Buffer<std::uint16_t> l(count * 2), r(count * 2);
    std::vector<std::uint16_t> u(count * 2), v(u.size());
    const auto gather = [&](KVCachePagedCuda& kv, int layer, auto& buf, auto& host) {
        const std::int64_t dims[]{end, 8, 128};
        Tensor k{buf.p, DType::BF16, dims, gpu}, val{buf.p + count, DType::BF16, dims, gpu};
        kv.layer(layer).gather(id, end, k, val);
        check(cudaMemcpyAsync(host.data(), buf.p, host.size() * sizeof(host[0]), cudaMemcpyDeviceToHost, s));
    };
    for (int layer = 0; layer < 28; ++layer) {
        gather(a, layer, l, u);
        gather(b, layer, r, v);
        check(cudaStreamSynchronize(s));
        need(u == v, "paged full KV mismatch");
    }
}

// The source and recipient share exactly one completed page. At 32 tokens
// both must acquire a page; a fifth page held by a third request blocks them.
template<class Paged>
void paged_decode(const Qwen3Config& config, const typename Paged::Weights& weights, cudaStream_t s) {
    constexpr int capacity = 320, pages = 5;
    KVCachePagedCuda a(28, 8, 128, 3, capacity, pages, DType::BF16, 0, s);
    KVCachePagedCuda b(28, 8, 128, 3, capacity, pages, DType::BF16, 0, s);
    typename Paged::Context blas(s);
    Paged serial(config, weights, a, blas, capacity);
    Paged physical(config, weights, b, blas, capacity, 3);
    Buffer<TokenId> inputs(3 * capacity);
    Buffer<float> left(2 * stride), right(2 * stride);
    std::vector<float> x(2 * stride), y(x.size());
    std::vector<TokenId> seed(3 * capacity);
    for (int i = 0; i < 3; ++i) for (int j = 0; j < capacity; ++j)
        seed[i * capacity + j] = j % 2 ? 13 : 9707 + i * 31;
    check(cudaMemcpyAsync(inputs.p, seed.data(), seed.size() * sizeof(TokenId), cudaMemcpyHostToDevice, s));
    const std::int64_t shape[]{1, vocab}, one[]{1};
    const auto prefill = [&](int id, int len) {
        const std::int64_t tokens[]{len};
        const Tensor ids{inputs.p + id * capacity, DType::I32, tokens, gpu};
        Tensor l{left.p, DType::F32, shape, gpu}, r{right.p, DType::F32, shape, gpu};
        a.prepare_sequence(id, capacity);
        b.prepare_sequence(id, capacity);
        serial.forward_tokens(id, 0, ids, l);
        physical.forward_tokens(id, 0, ids, r);
    };
    const auto compare = [&](SeqId id, int end) { compare_pages(a, b, id, end, s); };
    const auto step = [&](int i, int j, int pi, int pj, int uploads, bool pressure = false) {
        Batch batch;
        batch.seq_ids = {static_cast<SeqId>(i), static_cast<SeqId>(j)};
        batch.token_positions = {pi, pj};
        batch.scheduled_len = {1, 1}; batch.sample_logits = {1, 1}; batch.is_prefill = {0, 0};
        const Tensor ids[]{{inputs.p + i * capacity + pi, DType::I32, one, gpu},
                           {inputs.p + j * capacity + pj, DType::I32, one, gpu}};
        Tensor base[]{{left.p + stride, DType::F32, shape, gpu}, {left.p, DType::F32, shape, gpu}};
        Tensor out[]{{right.p + stride, DType::F32, shape, gpu}, {right.p, DType::F32, shape, gpu}};
        trace::Counts t{};
        t.rows = 2;
        if (pressure) {
            auto first = b.block_ids(i), last = b.block_ids(j);
            const auto view = b.device_pages()->view(0, i, pi);
            {
                trace::Scope scope(t);
                rejects<std::length_error>([&]{physical.forward_batch(batch, ids, out);}, "overcommitted pool");
                out[1].data = const_cast<BlockId*>(view.table_base);
                rejects<std::invalid_argument>([&]{physical.forward_batch(batch, ids, out);}, "output aliases table");
                out[1].data = const_cast<void*>(view.pool_base);
                rejects<std::invalid_argument>([&]{physical.forward_batch(batch, ids, out);}, "output aliases page");
            }
            need(!t.kernels && !t.gemms && !t.copies && !t.allocations && b.free_blocks() == 1 &&
                 b.block_ids(i) == first && b.block_ids(j) == last && b.completed_length(i) == pi &&
                 b.completed_length(j) == pj, "rejection changed page state");
            return;
        }
        check(cudaMemsetAsync(left.p, 0xff, x.size() * sizeof(float), s));
        check(cudaMemsetAsync(right.p, 0xff, x.size() * sizeof(float), s));
        serial.forward_batch(batch, ids, base);
        {
            trace::Scope scope(t);
            physical.forward_batch(batch, ids, out);
        }
        need(t.projected(quantized<Paged>, true) && !t.allocations &&
             t.rotary_appends == 28 && t.short_heads == 28 && !t.split_heads && t.scatters == 2 &&
             t.uploaded == uploads * sizeof(BlockId), "not a physical paged decode or excess page traffic");
        check(cudaMemcpyAsync(x.data(), left.p, x.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        check(cudaMemcpyAsync(y.data(), right.p, y.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        need(!std::memcmp(x.data(), y.data(), x.size() * sizeof(float)), "paged logits or guards differ");
        for (int row : {0, 1}) {
            const auto z = x.data() + row * stride;
            need(std::all_of(z, z + vocab, [](float f){return std::isfinite(f);}), "missing paged logits");
        }
    };
    prefill(0, 16);
    prefill(2, 1);
    for (auto* kv : {&a, &b}) {
        auto prefix = kv->block_ids(0);
        kv->layer(0).retain_blocks(prefix);
        kv->prepare_sequence(1, capacity);
        kv->bind_prefix(1, prefix);
    }
    step(1, 0, 16, 16, 3);
    const auto donor = b.block_ids(0), recipient = b.block_ids(1);
    need(donor[0] == recipient[0] && donor[1] != recipient[1] && donor[1] != donor[0] + 1,
         "missing shared prefix, independent tails or fragmentation");
    for (int p = 17; p < 32; ++p) step(p % 2, 1 - p % 2, p, p, 0);
    compare(0, 32); compare(1, 32);
    step(0, 1, 32, 32, 0, true);
    for (auto* kv : {&a, &b}) kv->release_sequence(2);
    step(1, 0, 32, 32, 2);
    compare(0, 33); compare(1, 33);
    for (auto* kv : {&a, &b}) kv->release_sequence(0);
    prefill(0, 6);
    step(0, 1, 6, 33, 0);
    compare(1, 34); compare(0, 7);
    for (auto* kv : {&a, &b}) {
        kv->release_sequence(1); kv->release_sequence(0);
        need(kv->free_blocks() == pages, "physical page leak");
    }
    // Fail the second output after two page acquisitions and all layer writes.
    // The entire pool must become unusable, unlike a preflight budget error.
    prefill(0, 16);
    prefill(1, 16);
    Batch failed;
    failed.seq_ids = {1, 0};
    failed.token_positions = {16, 16};
    failed.scheduled_len = {1, 1};
    failed.sample_logits = {1, 1};
    failed.is_prefill = {0, 0};
    const Tensor ids[]{{inputs.p + capacity + 16, DType::I32, one, gpu}, {inputs.p + 16, DType::I32, one, gpu}};
    Tensor out[]{{right.p, DType::F32, shape, gpu}, {right.p + stride, DType::F32, shape, gpu}};
    trace::Counts fault{};
    fault.rows = fault.reject_scatter = 2;
    {
        trace::Scope scope(fault);
        rejects<std::runtime_error>([&]{physical.forward_batch(failed, ids, out);}, "missed paged scatter failure");
    }
    check(cudaStreamSynchronize(s));
    need(fault.scatters == 2 && fault.heads == 1 && fault.rotary_appends == 28 &&
         fault.uploaded == 2 * sizeof(BlockId), "unexpected failure boundary");
    rejects<std::logic_error>([&]{b.check_ready();}, "failed page pool reused");
    trace::Counts retry{};
    {
        trace::Scope scope(retry);
        rejects<std::logic_error>([&]{physical.forward_batch(failed, ids, out);}, "partial paged batch retried");
    }
    need(!retry.copies && !retry.kernels && !retry.gemms, "paged retry submitted work");
    std::cout << "paged: 18 two-row steps, 36 exact logits, 336 complete KV planes, pressure recovered, fail-stop\n";
}

// Use a page size that does not divide a softmax tile and late positions
// that would take a different reduction path in the contiguous implementation.
template<class Paged>
void paged_long(const Qwen3Config& config, const typename Paged::Weights& weights, cudaStream_t s) {
    constexpr int capacity = 2048, page = 17, slots = 8;
    int pos[slots]{6, 16, 254, 255, 512, 513, 2016, 2047};
    std::size_t pages = 0;
    for (int start : pos) pages += (std::min(start + 6, capacity) + page - 1) / page;
    KVCachePagedCuda a(28, 8, 128, slots, capacity, pages, DType::BF16, 0, s, page);
    KVCachePagedCuda b(28, 8, 128, slots, capacity, pages, DType::BF16, 0, s, page);
    typename Paged::Context blas(s);
    Paged serial(config, weights, a, blas, capacity);
    Paged physical(config, weights, b, blas, capacity, slots);
    Buffer<TokenId> inputs(slots * capacity), sampled(slots);
    Buffer<float> left(slots * vocab), right(slots * vocab);
    std::vector<float> x(slots * vocab), y(x.size());
    std::vector<TokenId> data(slots * capacity);
    for (int i = 0; i < slots; ++i) for (int j = 0; j < capacity; ++j)
        data[i * capacity + j] = j % 2 ? 13 : 9707 + 31 * i;
    check(cudaMemcpyAsync(inputs.p, data.data(), data.size() * sizeof(TokenId), cudaMemcpyHostToDevice, s));
    const std::int64_t shape[]{1, vocab}, one[]{1};
    for (int i = 0; i < slots; ++i) {
        a.prepare_sequence(i, capacity);
        b.prepare_sequence(i, capacity);
        const std::int64_t len[]{pos[i]};
        const Tensor ids{inputs.p + i * capacity, DType::I32, len, gpu};
        Tensor l{left.p, DType::F32, shape, gpu}, r{right.p, DType::F32, shape, gpu};
        serial.forward_tokens(i, 0, ids, l);
        physical.forward_tokens(i, 0, ids, r);
    }
    for (int n = slots; n >= 3; --n) {
        Batch batch;
        std::vector<Tensor> ids, base, out;
        std::size_t uploads = 0;
        for (int j = 0; j < n; ++j) {
            const int i = (j + 2) % n;
            const int p = pos[i]++;
            uploads += p % page == 0;
            batch.seq_ids.push_back(i);
            batch.token_positions.push_back(p);
            batch.scheduled_len.push_back(1);
            batch.is_prefill.push_back(0);
            batch.sample_logits.push_back(1);
            ids.push_back({inputs.p + i * capacity + p, DType::I32, one, gpu});
            base.push_back({left.p + j * vocab, DType::F32, shape, gpu});
            out.push_back({right.p + j * vocab, DType::F32, shape, gpu});
        }
        serial.forward_batch(batch, ids, base);
        trace::Counts t{};
        t.rows = n;
        {
            trace::Scope scope(t);
            physical.forward_batch(batch, ids, out);
        }
        need(t.projected(quantized<Paged>, true) &&
             !t.allocations && t.rotary_appends == 28 && t.short_heads == 28 && !t.split_heads &&
             t.scatters == n && t.uploaded == uploads * sizeof(BlockId), "paged long coverage mismatch");
        const std::int64_t logits_shape[]{n, vocab}, sample_shape[]{n};
        const Tensor logits{right.p, DType::F32, logits_shape, gpu};
        Tensor samples{sampled.p, DType::I32, sample_shape, gpu};
        cuda::greedy(logits, samples, s);
        TokenId got[slots]{};
        const auto bytes = n * vocab * sizeof(float);
        check(cudaMemcpyAsync(got, sampled.p, n * sizeof(TokenId), cudaMemcpyDeviceToHost, s));
        check(cudaMemcpyAsync(x.data(), left.p, bytes, cudaMemcpyDeviceToHost, s));
        check(cudaMemcpyAsync(y.data(), right.p, bytes, cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        need(!std::memcmp(x.data(), y.data(), bytes), "long paged logits differ");
        for (int j = 0; j < n; ++j) {
            const auto* z = x.data() + j * vocab;
            need(std::all_of(z, z + vocab, [](float f){return std::isfinite(f);}) &&
                 std::max_element(z, z + vocab) - z == got[j], "long paged greedy mismatch");
        }
    }
    for (int i = 0; i < slots; ++i) {
        compare_pages(a, b, i, pos[i], s);
        a.release_sequence(i);
        b.release_sequence(i);
    }
    need(pos[7] == capacity && a.free_blocks() == pages && b.free_blocks() == pages, "paged long cleanup");
    std::cout << "paged long: widths 8..3, 33 exact logits and IDs, 448 complete KV planes, page=17\n";
}
} // namespace

int main(int argc, char** argv) {
    const bool full = argc > 2 && std::string_view(argv[argc - 1]) == "--long";
    const int args = argc - static_cast<int>(full);
    const bool w8 = args == 4 && std::string_view(argv[2]) == "--w8";
    const bool w4 = args == 4 && std::string_view(argv[2]) == "--w4";
    const bool legacy = args == 4 && std::string_view(argv[2]) == "--reject-max7";
    if (args != 2 && !w8 && !w4 && !legacy) return 2;
    try {
        check(cudaSetDevice(0));
        const std::filesystem::path dir(argv[1]);
        const auto config = load_qwen3_config(dir);
        Stream stream;
        const auto run = [&]<class Dense, class Paged>(const auto& weights) {
            using Trial = DenseTrial<Dense>;
            paged_decode<Paged>(config, weights.weights(), stream.s);
            if (full) paged_long<Paged>(config, weights.weights(), stream.s);
            {
                Trial small(config, weights.weights(), stream.s, 3, 32, 2);
                for (int i = 0; i < 3; ++i) small.prepare(i, 3 + i);
                small.step({2, 0, 1}, Trial::Case::OverLimit);
                small.step({0, 2}, Trial::Case::Mixed);
                small.step({1, 2});
                for (int i = 0; i < 3; ++i) small.release(i);
                need(small.checked_rows == 7 && small.checked_planes == 392 && !small.mismatches,
                     "fallback changed next decode or KV");
                std::cout << "over-limit, mixed and resumed batch: 7 rows, 392 K/V planes exact\n";
            }
            {
                Trial queued(config, weights.weights(), stream.s, 4, 320, 4);
                constexpr int starts[]{6, 127, 254, 256};
                for (int i = 0; i < 4; ++i) queued.prepare(i, starts[i]);
                queued.queued_steps();
                for (int i = 0; i < 4; ++i) queued.release(i);
            }
            const int slots = full ? 8 : 4;
            Trial trial(config, weights.weights(), stream.s, slots, full ? 2048 : 320, slots);
            constexpr int prefix[]{6, 128, 254, 255, 512, 513, 2016, 2047};
            for (int i = 0; i < trial.slots; ++i) trial.prepare(i, prefix[i]);
            trial.step({3, 0, 2, 1}, Trial::Case::Preflight);
            trial.step({2, 1, 0});
            trial.step({0, 3});
            trial.step({2});
            if (full) {
                trial.step({7, 3, 1, 5, 4, 6, 0, 2}); // ID 107 reaches the last writable position.
                trial.step({6, 0, 2, 5, 3, 4, 1});
                trial.step({0, 4, 6, 3, 2, 5});
                trial.step({5, 0, 2, 6, 4});
            }
            trial.release(3);
            trial.release(0);
            trial.prepare(3, 11);
            trial.prepare(0, 13);
            trial.step({0, 1, 3, 2});
            trial.fail_scatter();
            for (int i = 0; i < trial.slots; ++i) trial.release(i);
            need(trial.checked_planes == 56 * trial.checked_rows, "missing KV checks");
            need(!trial.mismatches, "batched K/V not bit-exact");
            std::cout << "checked_rows=" << trial.checked_rows << " checked_planes=" << trial.checked_planes << '\n';
        };
        if (w4 || legacy) {
            const MappedW4ModelWeights host(argv[3], config);
            const CudaQuantWeights weights(host.weights(), 0, stream.s);
            if (legacy) {
                need(weights.format() == CudaQuantWeights::Format::W4, "expected max/7 fixture");
                KVCacheCuda dense(28, 8, 128, 2, 32, DType::BF16, 0, stream.s);
                KVCachePagedCuda pages(28, 8, 128, 2, 32, 4, DType::BF16, 0, stream.s);
                cuda::QuantBlasContext context(stream.s);
                trace::Counts calls{};
                trace::Scope scope(calls);
                rejects<std::invalid_argument>([&]{
                    CudaQwen3W4Executor e(config, weights.weights(), dense, context, 32, 2);
                }, "uncalibrated W4 accepted for contiguous batch");
                rejects<std::invalid_argument>([&]{
                    CudaQwen3W4PagedExecutor e(config, weights.weights(), pages, context, 32, 2);
                }, "uncalibrated W4 accepted for paged batch");
                need(!calls.allocations && !calls.kernels && !calls.copies && !calls.gemms,
                     "W4 format check ran after allocation or work");
                std::cout << "max/7 rejected before batch allocation: dense and paged\n";
            } else {
                need(weights.format() == CudaQuantWeights::Format::W4LS3, "expected calibrated W4-LS3");
                run.template operator()<CudaQwen3W4Executor, CudaQwen3W4PagedExecutor>(weights);
            }
        } else if (w8) {
            const MappedW8ModelWeights host(argv[3], config);
            const CudaQuantWeights weights(host.weights(), 0, stream.s);
            run.template operator()<CudaQwen3W8Executor, CudaQwen3W8PagedExecutor>(weights);
        } else {
            const MappedModelWeights host(dir / "model.safetensors", config);
            const CudaModelWeights weights(host.weights(), 0, stream.s);
            run.template operator()<CudaQwen3FastFlashExecutor, CudaQwen3FlashPagedExecutor>(weights);
        }
    } catch (const std::exception& e) {
        std::cerr << "batched decode: " << e.what() << '\n';
        return 1;
    }
}
