#include "executor_graph.h"
#include "engine_cuda.h"
#include "kv_cache_paged_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#ifdef LEAF_TRACE_DECODE_GRAPH
// Observe successful launches and the actual KV allocation without exposing
// the graph owner's private sequence or storage through its public interface.
namespace trace {
std::size_t pool_bytes = 0, allocations = 0, launches = 0;
const std::byte* pool = nullptr;
cudaGraphExec_t last = nullptr;
std::size_t reject_nth_launch = 0;
}
extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream) {
    if (trace::reject_nth_launch && --trace::reject_nth_launch == 0) return cudaErrorUnknown;
    const auto result = __real_cudaGraphLaunch(graph, stream);
    if (result == cudaSuccess) {
        ++trace::launches;
        trace::last = graph;
    }
    return result;
}
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** ptr, std::size_t bytes) {
    const auto result = __real_cudaMalloc(ptr, bytes);
    if (result == cudaSuccess) {
        ++trace::allocations;
        if (trace::pool_bytes && bytes == trace::pool_bytes) trace::pool = static_cast<const std::byte*>(*ptr);
    }
    return result;
}
extern "C" cudaError_t __real_cudaFree(void*);
extern "C" cudaError_t __wrap_cudaFree(void* ptr) {
    const auto result = __real_cudaFree(ptr);
    if (result == cudaSuccess && ptr == trace::pool) trace::pool = nullptr;
    return result;
}
#endif

namespace {
using namespace leaf;
using Graph = CudaQwen3GraphExecutor;
using Path = Graph::Path;
using Clock = std::chrono::steady_clock;
constexpr Device gpu{Backend::CUDA, 0};
std::int64_t free_bytes(cudaStream_t stream);
constexpr std::size_t short_capacity = 32, slots = 2;
constexpr std::array<Pos, 4> positions{6, 7, 9, 10};
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok, const char* error) {
    if (!ok) throw std::runtime_error(error);
}
template<class Error, class Fn>
void rejects(Fn fn) {
    try { fn(); } catch (const Error&) { return; }
    throw std::runtime_error("expected decode rejection");
}
struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() { cudaStreamDestroy(value); }
};
struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value)); }
    Event(const Event&) = delete;
    ~Event() { cudaEventDestroy(value); }
};
struct Buffer {
    void* data = nullptr;
    explicit Buffer(std::size_t size) { check(cudaMalloc(&data, size)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
};
struct Row { SeqId id; Pos pos; std::int32_t length; bool prefill; TokenId token; };

// A single run compares the same teacher-forced input on independent KV pools.
// Alternating the caller's addresses detects accidentally captured caller I/O.
template<CudaAttentionMode Attention = CudaAttentionMode::Naive>
struct Pair {
    cudaStream_t stream;
    Graph& graph;
    using Pool = std::conditional_t<Attention == CudaAttentionMode::FlashPaged, KVCachePagedCuda, KVCacheCuda>;
    Pool cache;
    cuda::BlasContext blas;
    CudaQwen3ExecutorT<ResidualNormMode::Separate, Attention> eager;
    const std::size_t vocab, capacity;
    // Two caller I/O addresses even when both KV pools have only one slot.
    Buffer input{slots * capacity * sizeof(TokenId)}, base, candidate;
    std::size_t trials = 0, hits = 0, replay_rows = 0, compared = 0;

    template<class... PoolArgs>
    Pair(const Qwen3Config& c, const DeviceModelWeights& weights, cudaStream_t s, Graph& g,
         std::size_t limit = short_capacity, std::size_t kv_slots = slots, PoolArgs... pool_args)
        : stream(s), graph(g), cache(c.num_hidden_layers, c.num_key_value_heads, c.head_dim,
          kv_slots, limit, pool_args..., DType::BF16, 0, s), blas(s), eager(c, weights, cache, blas, limit),
          vocab(c.vocab_size), capacity(limit), base(slots * vocab * sizeof(float)),
          candidate(slots * vocab * sizeof(float)) {}

    void prepare(SeqId id) {
        cache.prepare_sequence(id, capacity);
        graph.prepare_sequence(id, capacity);
    }
    void release(SeqId id) {
        graph.release_sequence(id);
        cache.release_sequence(id);
    }
    TokenId step(std::initializer_list<Row> rows, Path expected, bool invalid = false) {
        Batch batch;
        require(rows.size() > 0 && rows.size() <= slots, "invalid test batch size");
        std::vector<TokenId> host(slots * capacity);
        std::array<std::int64_t, slots> lengths{};
        const std::int64_t shape[]{1, static_cast<std::int64_t>(vocab)};
        std::vector<Tensor> inputs, outputs, results;
        for (const auto& row : rows) {
            require(row.length > 0 && static_cast<std::size_t>(row.length) <= capacity, "invalid test row size");
            const auto i = inputs.size(), slot = (i + trials) % slots;
            batch.seq_ids.push_back(row.id);
            batch.token_positions.push_back(row.pos);
            batch.scheduled_len.push_back(row.length);
            batch.is_prefill.push_back(row.prefill);
            batch.sample_logits.push_back(1);
            lengths[i] = row.length;
            for (int j = 0; j < row.length; ++j) host[slot * capacity + j] = row.token + j;
            inputs.push_back({static_cast<TokenId*>(input.data) + slot * capacity, DType::I32, {&lengths[i], 1}, gpu});
            outputs.push_back({static_cast<float*>(base.data) + slot * vocab, DType::F32, shape, gpu});
            results.push_back({static_cast<float*>(candidate.data) + slot * vocab, DType::F32, shape, gpu});
        }
        const auto bytes = slots * vocab * sizeof(float);
        check(cudaMemcpyAsync(input.data, host.data(), host.size() * sizeof(TokenId), cudaMemcpyHostToDevice, stream));
        check(cudaMemsetAsync(base.data, 0xff, bytes, stream));
        check(cudaMemsetAsync(candidate.data, 0xff, bytes, stream));
#ifdef LEAF_TRACE_DECODE_GRAPH
        const auto before = trace::launches;
#endif
        if (invalid) {
            if constexpr (Attention == CudaAttentionMode::FlashFast) {
                // An external capture must not be able to borrow the graph's
                // private recording path, or advance either cache cursor.
                cudaGraph_t external{};
                check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
                bool denied_graph = false, denied_eager = false;
                try { (void)graph.forward_batch(batch, inputs, results); }
                catch (const std::logic_error&) { denied_graph = true; }
                try { eager.forward_batch(batch, inputs, outputs); }
                catch (const std::logic_error&) { denied_eager = true; }
                check(cudaStreamEndCapture(stream, &external));
                check(cudaGraphDestroy(external));
                require(denied_graph && denied_eager, "external capture accepted a fast decode");
                require(cache.decode_slot(rows.begin()->id, rows.begin()->pos) == 0,
                        "external capture advanced eager KV");
            }
            auto bad = results;
            bad[0].data = inputs[0].data;
            rejects<std::invalid_argument>([&] { (void)graph.forward_batch(batch, inputs, bad); });
            auto ahead = batch;
            ++ahead.token_positions[0]; // a captured bucket, but the cursor has not advanced
            rejects<std::invalid_argument>([&] { (void)graph.forward_batch(ahead, inputs, results); });
            if (rows.size() == 2) {
                // A bad last row must not stage or commit the first one. The
                // original batch must still be legal immediately afterwards.
                auto late = batch;
                ++late.token_positions[1];
                rejects<std::invalid_argument>([&] { (void)graph.forward_batch(late, inputs, results); });
                late.token_positions[1] = batch.token_positions[0];
                late.seq_ids[1] = batch.seq_ids[0];
                rejects<std::invalid_argument>([&] { (void)graph.forward_batch(late, inputs, results); });
                bad = results;
                bad[1].data = static_cast<float*>(results[0].data) + 1;
                rejects<std::invalid_argument>([&] { (void)graph.forward_batch(batch, inputs, bad); });
                auto alias = inputs;
                alias[1].data = results[0].data;
                rejects<std::invalid_argument>([&] { (void)graph.forward_batch(batch, alias, results); });
                bad = results;
                bad[1].data = inputs[0].data;
                rejects<std::invalid_argument>([&] { (void)graph.forward_batch(batch, inputs, bad); });
                bad[1] = results[1];
                bad[1].dtype = DType::BF16;
                rejects<std::invalid_argument>([&] { (void)graph.forward_batch(batch, inputs, bad); });
            }
#ifdef LEAF_TRACE_DECODE_GRAPH
            require(trace::launches == before, "invalid batch launched a partial graph");
#endif
        }
        eager.forward_batch(batch, inputs, outputs);
        const auto path = graph.forward_batch(batch, inputs, results);
        require(path == expected, "unexpected graph path");
        const auto replayed = path == Path::Replay ? rows.size() : 0;
#ifdef LEAF_TRACE_DECODE_GRAPH
        require(trace::launches - before == replayed, "row launch count mismatch");
#endif
        replay_rows += replayed;
        if (path == Path::Replay && batch.token_positions[0] == static_cast<Pos>(capacity) - 1) {
            // The final write must have advanced the host cursor even before
            // synchronization; a second launch at the same position is invalid.
            rejects<std::invalid_argument>([&] { (void)graph.forward_batch(batch, inputs, results); });
        }
        std::vector<float> left(slots * vocab), right(slots * vocab);
        check(cudaMemcpyAsync(left.data(), base.data, bytes, cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(right.data(), candidate.data, bytes, cudaMemcpyDeviceToHost, stream));
        graph.synchronize();
        require(std::memcmp(left.data(), right.data(), bytes) == 0, "graph/eager logits or untouched row differ");
        TokenId first = -1;
        for (std::size_t i = 0; i < inputs.size(); ++i) {
            const auto* begin = right.data() + ((trials + i) % slots) * vocab;
            require(std::all_of(begin, begin + vocab, [](float x) { return std::isfinite(x); }), "nonfinite logits");
            if (i == 0) first = static_cast<TokenId>(std::max_element(begin, begin + vocab) - begin);
            ++compared;
        }
        ++trials;
        hits += path == Path::Replay;
        return first;
    }

    void verify() {
        for (const auto id : {41U, 17U, 41U}) {
            prepare(id);
            auto next = step({{id, 0, 6, true, static_cast<TokenId>(1000 + trials)}}, Path::Eager);
            for (Pos p = 6; p <= 11; ++p) {
                const auto expected = p == 8 || p == 11 ? Path::Eager : Path::Replay;
                next = step({{id, p, 1, false, next}}, expected, p == 6);
            }
            std::cout << "request=" << id << " last_greedy=" << next << '\n';
            release(id);
        }
        prepare(1);
        prepare(2);
        step({{1, 0, 6, true, 101}, {2, 0, 6, true, 205}}, Path::Eager);
        step({{2, 6, 1, false, 208}}, Path::Eager); // slot 1 cannot use slot 0's addresses
        step({{1, 6, 1, false, 212}, {2, 7, 1, true, 217}}, Path::Eager);
        step({{1, 7, 1, false, 222}}, Path::Replay);
        step({{2, 8, 1, false, 228}}, Path::Eager);
        release(2);
        release(1);
        prepare(3);
        step({{3, 0, 6, true, 301}}, Path::Eager);
        step({{3, 6, 1, true, 312}}, Path::Eager); // single-token prefill is not decode
        step({{3, 7, 1, false, 319}}, Path::Replay);
        release(3);
        require(hits == 14 && compared == 31, "coverage mismatch");
        std::cout << "replays=" << hits << " eager_batches=" << trials - hits << " exact_rows=" << compared << '\n';
    }

    // Two teacher-forced decode rows on one sequence. No intermediate sync:
    // the second graph reads the first graph's KV and reuses its I/O storage.
    void benchmark(std::int32_t start_pos) {
        constexpr std::size_t passes = 10;
        constexpr SeqId id = 123;
        constexpr std::size_t steps = 2;
        require(start_pos > 0 && static_cast<std::size_t>(start_pos) + steps <= capacity, "invalid decode window");
        std::cout << "positions=" << start_pos << ',' << start_pos + 1 << " capacity=" << capacity << '\n';
        const std::int64_t one[]{1}, shape[]{1, static_cast<std::int64_t>(vocab)};
        std::array<Batch, steps> batches;
        for (std::size_t i = 0; i < steps; ++i) {
            auto& b = batches[i];
            b.seq_ids = {id};
            b.token_positions = {start_pos + static_cast<Pos>(i)};
            b.is_prefill = {0};
            b.sample_logits = {1};
            b.scheduled_len = {1};
        }
        Event begin, end;
        const auto timed = [&](bool replay) {
            auto* out = static_cast<float*>(replay ? candidate.data : base.data);
            const auto start = Clock::now();
            check(cudaEventRecord(begin.value, stream));
            const auto submit = Clock::now();
            for (std::size_t i = 0; i < steps; ++i) {
                const Tensor x{static_cast<TokenId*>(input.data) + i, DType::I32, one, gpu};
                Tensor y{out + i * vocab, DType::F32, shape, gpu};
                if (replay) {
                    const auto path = graph.forward_batch(batches[i], {&x, 1}, {&y, 1});
                    require(path == Path::Replay, "timed bucket miss");
                } else {
                    eager.forward_batch(batches[i], {&x, 1}, {&y, 1});
                }
            }
            const auto submitted = Clock::now();
            check(cudaEventRecord(end.value, stream));
            check(cudaEventSynchronize(end.value));
            const auto finished = Clock::now();
            float elapsed = 0;
            check(cudaEventElapsedTime(&elapsed, begin.value, end.value));
            using Ms = std::chrono::duration<double, std::milli>;
            return std::array<double, 3>{Ms(submitted - submit).count() / steps,
                elapsed / steps, Ms(finished - start).count() / steps};
        };
        std::array<std::array<double, passes>, 6> samples{};
        const auto bytes = steps * vocab * sizeof(float);
        std::vector<float> a(steps * vocab), b(steps * vocab);
        std::cout << "pass,first,eager_submit_ms,graph_submit_ms,eager_event_ms,graph_event_ms,eager_wall_ms,graph_wall_ms\n";
        for (std::size_t pass = 0; pass < passes + 2; ++pass) {
            prepare(id);
            const auto first = step({{id, 0, start_pos, true, static_cast<TokenId>(500 + pass)}}, Path::Eager);
            const TokenId tokens[]{first, static_cast<TokenId>(700 + pass)};
            check(cudaMemcpyAsync(input.data, tokens, sizeof(tokens), cudaMemcpyHostToDevice, stream));
            check(cudaMemsetAsync(base.data, 0xff, bytes, stream));
            check(cudaMemsetAsync(candidate.data, 0xff, bytes, stream));
            graph.synchronize();
            const bool reverse = pass % 2 != 0;
            const auto x = timed(reverse);
            const auto y = timed(!reverse);
            check(cudaMemcpyAsync(a.data(), base.data, bytes, cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(b.data(), candidate.data, bytes, cudaMemcpyDeviceToHost, stream));
            graph.synchronize();
            require(std::memcmp(a.data(), b.data(), bytes) == 0 &&
                    std::all_of(a.begin(), a.end(), [](float f) { return std::isfinite(f); }), "timed logits mismatch");
            release(id);
            if (capacity == Qwen3Config::context_limit && (pass == 1 || pass == passes + 1))
                std::cout << "# position=" << start_pos << " completed_pairs=" << pass + 1
                          << " free_bytes=" << free_bytes(stream) << '\n';
            if (pass < 2) continue;
            std::cout << pass - 1 << ',' << (reverse ? "graph" : "eager");
            for (std::size_t i = 0; i < x.size(); ++i) {
                samples[2 * i][pass - 2] = reverse ? y[i] : x[i];
                samples[2 * i + 1][pass - 2] = reverse ? x[i] : y[i];
                std::cout << ',' << samples[2 * i][pass - 2] << ',' << samples[2 * i + 1][pass - 2];
            }
            std::cout << '\n';
        }
        std::size_t faster = 0;
        for (std::size_t i = 0; i < passes; ++i) faster += samples[5][i] < samples[4][i];
        std::cout << "median,-";
        for (auto& sample : samples) {
            std::ranges::sort(sample);
            std::cout << ',' << (sample[passes / 2 - 1] + sample[passes / 2]) / 2;
        }
        std::cout << '\n';
        std::cout << "wall_wins=" << faster << '/' << passes << " exact_decode_rows=" << (passes + 2) * steps << '\n';
    }
};

// cudaMemGetInfo is a device-wide snapshot, not allocation attribution or a
// peak. Synchronize outside the timed region and keep model weights resident.
std::int64_t free_bytes(cudaStream_t stream) {
    check(cudaStreamSynchronize(stream));
    std::size_t available = 0, total = 0;
    check(cudaMemGetInfo(&available, &total));
    return static_cast<std::int64_t>(available);
}

template<CudaAttentionMode Attention>
void long_context(const Qwen3Config& config, const DeviceModelWeights& weights, cudaStream_t stream) {
    constexpr std::size_t limit = Qwen3Config::context_limit;
    constexpr std::array<Pos, 4> buckets{512, 513, 2046, 2047};
    static_assert(limit == 2048);
    const auto profile = [&](const char* label, std::span<const Pos> selected) {
        const auto before = free_bytes(stream);
        {
            const auto start = Clock::now();
            Graph graph(config, weights, stream, 1, limit, selected, Attention);
            graph.synchronize();
            const double setup = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            const auto ready = free_bytes(stream);
            std::cout << "profile=" << label << " buckets=" << selected.size() << " setup_ms=" << setup
                      << " free_before=" << before << " free_ready=" << ready
                      << " delta_MiB=" << (before - ready) / 1048576.0 << '\n';
            for (const auto pos : buckets) {
                const auto nodes = graph.captured_nodes(pos);
                require((nodes != 0) == !selected.empty(), "unexpected long bucket state");
                if (nodes) std::cout << "position=" << pos << " nodes=" << nodes << '\n';
            }
            if (!selected.empty()) {
                require(!graph.captured_nodes(2045) && !graph.captured_nodes(2048), "unexpected boundary bucket");
                Pair<Attention> pair(config, weights, stream, graph, limit, 1);
                std::cout << "free_with_eager=" << free_bytes(stream) << '\n';
                constexpr SeqId id = 71;
                pair.prepare(id);
                auto token = pair.step({{id, 0, 2045, true, 9707}}, Path::Eager);
                token = pair.step({{id, 2045, 1, false, token}}, Path::Eager);
                token = pair.step({{id, 2046, 1, false, token}}, Path::Replay);
                token = pair.step({{id, 2047, 1, false, token}}, Path::Replay);
                // Position 2047 fills KV. The last argmax is diagnostic only.
                pair.release(id);
                require(pair.hits == 2 && pair.compared == 4, "last-position parity coverage");
                std::cout << "boundary_exact_rows=" << pair.compared << " duplicate_last_rejected=1 diagnostic_argmax="
                          << token << " free_after_boundary=" << free_bytes(stream) << '\n';
                pair.benchmark(512);
                pair.benchmark(2046);
            }
            if (!selected.empty()) std::cout << "free_after_eager_release=" << free_bytes(stream) << '\n';
        }
        std::cout << "profile=" << label << " free_released=" << free_bytes(stream) << '\n';
    };
    // Same slot, capacity, cuBLAS workspace and staging buffers. The empty
    // controls bracket capture to reveal initialization and allocator drift.
    profile("empty_before", {});
    profile("exact", buckets);
    profile("empty_after", {});
}

void fast_engine(const Qwen3Config& config, const DeviceModelWeights& weights, const Tokenizer& tokenizer) {
    CudaQwen3FastFlashEngine eager(config, weights, tokenizer, 0, 1, 2, true);
    CudaQwen3FastGraphEngine graph(config, weights, positions, 0, 1, 2, true);
    const auto ids = tokenizer.encode("Hello. Hi. Hello.");
    require(ids.size() == 6, "graph engine fixture changed");
    const auto compare = [&](Pos budget, std::size_t hits) {
        const std::array<Request, 1> batch{{{41, ids, budget}}};
        const auto reference = eager.generate_batch(batch);
        const auto output = graph.generate_batch(batch);
        require(reference == output && output.size() == 1 && output[0].size() == static_cast<std::size_t>(budget),
                "graph batch generation mismatch");
        require(graph.last_replay_count() == hits, "wrong replay count");
    };
    compare(6, 4); // 6, 7, 9, 10 hit; 8 and all prefill chunks fall back
    compare(1, 0);
    compare(0, 0);
    auto invalid = ids;
    invalid.back() = config.vocab_size;
    const std::array<Request, 1> bad{{{41, invalid, 6}}};
    rejects<std::out_of_range>([&] { (void)graph.generate_batch(bad); });
    compare(6, 4); // release after a failed chunk and reuse the same ID
    require(graph.generate_batch({}).empty() && graph.last_replay_count() == 0, "stale replay count");
    CudaQwen3FastGraphEngine empty(config, weights, {});
    const std::array<Request, 1> one{{{41, ids, 3}}};
    require(empty.generate_batch(one) == eager.generate_batch(one) && !empty.last_replay_count(),
            "empty graph should be eager");
}

void fast_replay(const Qwen3Config& config, const DeviceModelWeights& weights, cudaStream_t stream) {
    constexpr auto fast = CudaAttentionMode::FlashFast;
    rejects<std::invalid_argument>([&] {
        Graph bad(config, weights, stream, slots, short_capacity, positions, CudaAttentionMode::FlashPaged);
    });
    {
        Graph graph(config, weights, stream, slots, short_capacity, positions, fast);
        Pair<fast> pair(config, weights, stream, graph);
        pair.verify();
    }
    // Replay straddles the first split-KV step (255 -> 256 visible keys).
    constexpr std::array<Pos, 3> split{254, 255, 256};
    Graph graph(config, weights, stream, 1, 257, split, fast);
    Pair<fast> pair(config, weights, stream, graph, 257, 1);
    for (SeqId id : {0U, 73U}) {
        pair.prepare(id);
        auto token = pair.step({{id, 0, 254, true, static_cast<TokenId>(100 + id)}}, Path::Eager);
        for (Pos pos : split) token = pair.step({{id, pos, 1, false, token}}, Path::Replay, pos == 254);
        pair.release(id);
    }
    require(pair.hits == 6 && pair.compared == 8, "fast graph boundary coverage");
    std::cout << "FLASH_FAST: scalar/split transition, full slot, reuse passed\n";
}

void dynamic_position(const Qwen3Config& config, const DeviceModelWeights& weights, cudaStream_t stream) {
    constexpr auto fast = CudaAttentionMode::FlashFast;
    constexpr auto dynamic = Graph::PositionMode::Dynamic;
    constexpr std::size_t limit = Qwen3Config::context_limit;
    rejects<std::invalid_argument>([&]{ Graph bad(config, weights, stream, 1, 1, {}, fast, dynamic); });
    rejects<std::invalid_argument>([&]{ Graph bad(config, weights, stream, 1, limit, positions, fast, dynamic); });
    rejects<std::invalid_argument>([&]{ Graph bad(config, weights, stream, 1, limit, {}, CudaAttentionMode::Naive, dynamic); });
    {
        Graph small(config, weights, stream, 1, 255, {}, fast, dynamic);
        require(small.graph_count() == 1 && small.captured_nodes(254) && !small.captured_nodes(255),
                "short capacity should need one graph");
    }
#ifdef LEAF_TRACE_DECODE_GRAPH
    const auto token_bytes = static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim * 2;
    trace::pool_bytes = slots * config.num_hidden_layers * 2 * limit * token_bytes;
#endif
    Graph graph(config, weights, stream, slots, limit, {}, fast, dynamic);
#ifdef LEAF_TRACE_DECODE_GRAPH
    trace::pool_bytes = 0;
    const auto* pool = trace::pool;
    require(pool != nullptr, "missing graph KV allocation");
    std::array<cudaGraphExec_t, 2> handles{};
    const auto first_launch = trace::launches;
#endif
    require(graph.graph_count() == 2 && !graph.captured_nodes(-1) && !graph.captured_nodes(0) &&
            !graph.captured_nodes(limit), "dynamic bucket limits");
    for (Pos pos = 1; pos < static_cast<Pos>(limit); ++pos)
        require(graph.captured_nodes(pos) > 0, "uncovered dynamic decode position");
    Pair<fast> pair(config, weights, stream, graph, limit, slots);
#ifdef LEAF_TRACE_DECODE_GRAPH
    const auto allocated = trace::allocations;
    std::vector<std::byte> actual(limit * token_bytes), expected(limit * token_bytes);
    const auto check_kv = [&](SeqId id, std::size_t slot, Pos end) {
        // Compare every written byte, including prefix and the last append,
        // using the documented [slot, layer, K/V, token, head, dim] layout.
        const auto bytes = token_bytes * end;
        for (std::size_t layer = 0; layer < pair.cache.layers(); ++layer) {
            const auto view = pair.cache.device_prefix()->view(layer, id, end);
            for (int kv = 0; kv < 2; ++kv) {
                const auto* base = pool + ((slot * pair.cache.layers() + layer) * 2 + kv) * limit * token_bytes;
                check(cudaMemcpyAsync(actual.data(), base, bytes, cudaMemcpyDeviceToHost, stream));
                check(cudaMemcpyAsync(expected.data(), kv ? view.values : view.keys, bytes, cudaMemcpyDeviceToHost, stream));
                check(cudaStreamSynchronize(stream));
                require(std::memcmp(actual.data(), expected.data(), bytes) == 0, "dynamic K/V differs from eager");
            }
        }
    };
#endif
    std::size_t runs = 0;
    for (const int prefix : {1, 6, 128, 253, 255, 511, 512, 513, 2016, 2047, 6}) {
        const SeqId id = runs % 2 ? 41 : 0;
        pair.prepare(id);
        auto token = pair.step({{id, 0, prefix, true, static_cast<TokenId>(500 + runs * 37)}}, Path::Eager);
        const int end = std::min(prefix + 5, static_cast<int>(limit));
        for (int pos = prefix; pos < end; ++pos) {
            token = pair.step({{id, pos, 1, false, token}}, Path::Replay, pos == 253);
#ifdef LEAF_TRACE_DECODE_GRAPH
            auto& handle = handles[pos < 255 ? 0 : 1];
            if (!handle) handle = trace::last;
            require(handle && handle == trace::last && trace::launches == first_launch + pair.replay_rows,
                    "missing launch or graph handle changed within a bucket");
#endif
        }
#ifdef LEAF_TRACE_DECODE_GRAPH
        check_kv(id, 0, end);
#endif
        pair.release(id);
        ++runs;
    }
    pair.prepare(5);
    pair.prepare(6);
    pair.step({{5, 0, 6, true, 100}, {6, 0, 254, true, 200}}, Path::Eager);
    pair.step({{6, 254, 1, false, 250}}, Path::Replay); // slot 1, short graph
    pair.step({{5, 6, 1, false, 150}, {6, 255, 1, true, 260}}, Path::Eager);
    pair.step({{5, 7, 1, true, 175}}, Path::Eager);
    pair.step({{5, 8, 1, false, 210}, {6, 256, 1, false, 310}}, Path::Replay, true);
#ifdef LEAF_TRACE_DECODE_GRAPH
    require(trace::last == handles[1], "slot 1 did not reuse the long graph");
#endif
    pair.step({{6, 257, 1, false, 311}, {5, 9, 1, false, 211}}, Path::Replay);
#ifdef LEAF_TRACE_DECODE_GRAPH
    check_kv(5, 0, 10);
    check_kv(6, 1, 258);
#endif
    pair.release(5);
    pair.step({{6, 258, 1, false, 312}}, Path::Replay);
    pair.prepare(7); // reuse physical slot 0 while slot 1 stays live
    pair.step({{7, 0, 512, true, 421}}, Path::Eager);
    pair.step({{7, 512, 1, false, 520}, {6, 259, 1, false, 313}}, Path::Replay);
#ifdef LEAF_TRACE_DECODE_GRAPH
    check_kv(6, 1, 260);
    check_kv(7, 0, 513);
#endif
    pair.release(6);
    pair.prepare(5); // the same logical ID is now in slot 1
    pair.step({{5, 0, 2, true, 43}}, Path::Eager);
    pair.step({{7, 513, 1, false, 521}, {5, 2, 1, false, 44}}, Path::Replay);
#ifdef LEAF_TRACE_DECODE_GRAPH
    check_kv(7, 0, 514);
    check_kv(5, 1, 3);
#endif
    pair.release(5);
    pair.release(7);
#ifdef LEAF_TRACE_DECODE_GRAPH
    require(trace::allocations == allocated && trace::pool == pool, "dynamic replay storage changed");
    require(handles[0] && handles[1] && handles[0] != handles[1] && trace::last == handles[0] &&
            trace::launches == first_launch + pair.replay_rows, "unexpected graph reuse or fallback launch");
    std::cout << "two stable graph handles, KV byte parity, no forward cudaMalloc; launches=" << pair.replay_rows << '\n';
#endif
    require(pair.replay_rows == pair.hits + 4, "missing two-row decode coverage");
    std::cout << "dynamic single_requests=" << runs << " replay_batches=" << pair.hits
              << " replay_rows=" << pair.replay_rows << " exact_rows=" << pair.compared << '\n';
    // Back-to-back launches, including the short-to-long transition, must
    // consume distinct device positions without an intervening host sync.
    pair.benchmark(6);
    pair.benchmark(254);
    pair.benchmark(2046);
#ifdef LEAF_TRACE_DECODE_GRAPH
    // The first row is committed before the second launch fails. The whole
    // executor must stop; retrying eager would append the first row twice.
    pair.prepare(7);
    pair.prepare(9);
    pair.step({{7, 0, 6, true, 410}, {9, 0, 3, true, 900}}, Path::Eager);
    const auto before_failure = trace::launches;
    trace::reject_nth_launch = 2;
    rejects<std::runtime_error>([&] {
        pair.step({{9, 3, 1, false, 25}, {7, 6, 1, false, 87}}, Path::Replay);
    });
    require(!trace::reject_nth_launch && trace::launches == before_failure + 1, "partial launch not exercised");
    rejects<std::logic_error>([&] { graph.prepare_sequence(8, 10); });
    rejects<std::logic_error>([&] { graph.synchronize(); });
    check(cudaStreamSynchronize(stream));
    std::cout << "dynamic launch failure propagated; executor rejected reuse\n";
#endif
}

using PagedPair = Pair<CudaAttentionMode::FlashPaged>;

void compare_pages(PagedPair& pair, KVCachePagedCuda& actual, SeqId id, Pos end) {
    require(actual.completed_length(id) == end && pair.cache.completed_length(id) == end,
            "paged decode cursor drift");
    const auto bytes = end * actual.kv_heads() * actual.head_dim() * sizeof(std::uint16_t);
    Buffer left(2 * bytes), right(2 * bytes);
    std::vector<std::byte> a(2 * bytes), b(2 * bytes);
    const std::int64_t shape[]{end, static_cast<Pos>(actual.kv_heads()), static_cast<Pos>(actual.head_dim())};
    const auto gather = [&](KVCachePagedCuda& cache, std::size_t l, Buffer& storage, auto& host) {
        Tensor k{storage.data, DType::BF16, shape, gpu};
        Tensor v{static_cast<std::byte*>(storage.data) + bytes, DType::BF16, shape, gpu};
        cache.layer(l).gather(id, end, k, v);
        check(cudaMemcpyAsync(host.data(), storage.data, host.size(), cudaMemcpyDeviceToHost, pair.stream));
    };
    for (std::size_t l = 0; l < actual.layers(); ++l) {
        gather(pair.cache, l, left, a);
        gather(actual, l, right, b);
        pair.graph.synchronize();
        require(a == b, "paged graph K/V differs from eager");
    }
}

void paged_replay(const Qwen3Config& c, const DeviceModelWeights& weights, cudaStream_t stream) {
    constexpr std::size_t limit = Qwen3Config::context_limit, blocks = 132;
    KVCachePagedCuda pages(c.num_hidden_layers, c.num_key_value_heads, c.head_dim, slots, limit,
                           blocks, DType::BF16, 0, stream);
    pages.prepare_sequence(9, 1);
    rejects<std::invalid_argument>([&] { Graph bad(c, weights, pages); });
    pages.release_sequence(9);
    Graph graph(c, weights, pages);
    require(pages.free_blocks() == blocks && graph.graph_count() == 1 && graph.captured_nodes(1) &&
            graph.captured_nodes(2047) && !graph.captured_nodes(2048), "paged scratch or coverage mismatch");
    PagedPair pair(c, weights, stream, graph, limit, slots, blocks);
    pair.prepare(11);
    pair.prepare(22);
    pair.step({{11,0,15,true,101}, {22,0,16,true,910}}, Path::Eager);
    const auto row = pages.device_pages()->view(0, 11, 15).block_ids;
#ifdef LEAF_TRACE_DECODE_GRAPH
    const auto allocated = trace::allocations;
#endif
    pair.step({{22,16,1,false,315}, {11,15,1,false,316}}, Path::Replay, true);
#ifdef LEAF_TRACE_DECODE_GRAPH
    const auto handle = trace::last;
#endif
    pair.step({{11,16,1,false,317}, {22,17,1,false,318}}, Path::Replay);
    const auto ids = pages.block_ids(11);
    require(ids.size() == 2 && ids[1] != ids[0] + 1 && pages.free_blocks() == blocks - 4,
            "expected fragmented physical pages");
    require(pages.device_pages()->view(0, 11, 17).block_ids == row, "device table row moved on growth");
#ifdef LEAF_TRACE_DECODE_GRAPH
    require(trace::allocations == allocated, "paged replay allocated device storage");
#endif
    compare_pages(pair, pages, 11, 17);
    compare_pages(pair, pages, 22, 18);
    pair.release(22);
    pair.prepare(33);
    // The graph, not eager, completed the first page. The recipient has no
    // uploaded table row yet. Its first replay must stage both prefix and tail.
    for (auto* pool : {&pair.cache, &pages}) {
        auto shared = pool->block_ids(11);
        shared.resize(1);
        pool->layer(0).retain_blocks(shared);
        pool->bind_prefix(33, shared);
    }
    pair.step({{33,16,1,false,340}, {11,17,1,false,350}}, Path::Replay);
    const auto recipient = pages.block_ids(33);
    require(recipient.size() == 2 && recipient[0] == ids[0] && recipient[1] != ids[1], "shared tail writable");
    compare_pages(pair, pages, 11, 18);
    compare_pages(pair, pages, 33, 17);
    pair.release(11);
    pair.prepare(44);
    pair.step({{33,17,1,false,351}, {44,0,1,true,642}}, Path::Eager);
    pair.step({{44,1,1,false,614}, {33,18,1,false,352}}, Path::Replay);
    compare_pages(pair, pages, 33, 19);
    compare_pages(pair, pages, 44, 2);
    pair.release(44);
    pair.release(33);
    require(pages.free_blocks() == blocks, "shared replay leaked pages");
    pair.prepare(11);
    auto next = pair.step({{11,0,2016,true,700}}, Path::Eager);
    for (Pos pos = 2016; pos < 2048; ++pos) next = pair.step({{11,pos,1,false,next}}, Path::Replay);
    compare_pages(pair, pages, 11, 2048);
    pair.release(11);
    require(pages.free_blocks() == blocks && pair.replay_rows == 40, "paged boundary coverage");
#ifdef LEAF_TRACE_DECODE_GRAPH
    require(handle && trace::last == handle, "paged graph handle changed across positions");
#endif
    std::cout << "paged replay rows=" << pair.replay_rows << " exact_rows=" << pair.compared
              << " fragmented/shared/recycled K/V exact\n";
    // Two consecutive submissions without host synchronization, crossing a page.
    pair.benchmark(15);
}

void paged_pressure(const Qwen3Config& c, const DeviceModelWeights& weights, cudaStream_t stream) {
    KVCachePagedCuda pages(c.num_hidden_layers, c.num_key_value_heads, c.head_dim, slots, 64, 3, DType::BF16, 0, stream);
    Graph graph(c, weights, pages);
    PagedPair pair(c, weights, stream, graph, 64, slots, 3);
    pair.prepare(1); pair.prepare(2);
    pair.step({{1,0,16,true,100}, {2,0,16,true,900}}, Path::Eager);
    Batch batch;
    batch.seq_ids = {1,2}; batch.token_positions = {16,16}; batch.is_prefill = {0,0};
    batch.scheduled_len = {1,1}; batch.sample_logits = {1,1};
    const std::int64_t one[]{1}, shape[]{1,c.vocab_size};
    const Tensor ids[]{ {pair.input.data,DType::I32,one,gpu},
                        {static_cast<TokenId*>(pair.input.data)+1,DType::I32,one,gpu} };
    Tensor out[]{ {pair.candidate.data,DType::F32,shape,gpu},
                  {static_cast<float*>(pair.candidate.data)+c.vocab_size,DType::F32,shape,gpu} };
#ifdef LEAF_TRACE_DECODE_GRAPH
    const auto launches = trace::launches;
#endif
    const auto first = pages.block_ids(1), second = pages.block_ids(2);
    rejects<std::length_error>([&] { (void)graph.forward_batch(batch, ids, out); });
    const auto view = pages.device_pages()->view(0, 2, 16);
    const auto saved = out[1];
    out[1].data = const_cast<void*>(view.pool_base);
    rejects<std::invalid_argument>([&] { (void)graph.forward_batch(batch, ids, out); });
    out[1].data = const_cast<BlockId*>(view.table_base);
    rejects<std::invalid_argument>([&] { (void)graph.forward_batch(batch, ids, out); });
    // The mixed eager fallback shares the same borrowed pool. Reject aliases
    // and cumulative page exhaustion before submitting its first row too.
    batch.is_prefill[1] = 1;
    rejects<std::invalid_argument>([&] { (void)graph.forward_batch(batch, ids, out); });
    out[1] = saved;
    rejects<std::length_error>([&] { (void)graph.forward_batch(batch, ids, out); });
    batch.is_prefill[0] = 1;
    out[1].data = const_cast<void*>(view.pool_base);
    rejects<std::invalid_argument>([&] { (void)graph.forward_batch(batch, ids, out); });
    out[1] = saved;
    batch.is_prefill = {0,0};
    require(pages.free_blocks() == 1 && pages.block_ids(1) == first && pages.block_ids(2) == second &&
            pages.completed_length(1) == 16 && pages.completed_length(2) == 16, "preflight mutated page state");
#ifdef LEAF_TRACE_DECODE_GRAPH
    require(trace::launches == launches, "failed preflight submitted first row");
#endif
    pair.release(2);
    pair.step({{1,16,1,false,500}}, Path::Replay);
    compare_pages(pair, pages, 1, 17);
    pair.release(1);
    require(pages.free_blocks() == 3, "failed preflight leaked pages");
#ifdef LEAF_TRACE_DECODE_GRAPH
    pair.prepare(1); pair.prepare(2);
    pair.step({{1,0,15,true,100}, {2,0,16,true,900}}, Path::Eager);
    trace::reject_nth_launch = 2;
    const auto before = trace::launches;
    rejects<std::runtime_error>([&]{ pair.step({{1,15,1,false,63}, {2,16,1,false,75}}, Path::Replay); });
    require(!trace::reject_nth_launch && trace::launches == before + 1, "paged partial failure missed");
    rejects<std::logic_error>([&]{ graph.synchronize(); });
    rejects<std::logic_error>([&]{ pages.check_ready(); });
    check(cudaStreamSynchronize(stream));
#endif
    std::cout << "paged preflight, exhaustion, alias rejection and recovery passed\n";
}
} // namespace

int main(int argc, char** argv) {
    const bool benchmark = argc == 3 && std::string_view(argv[2]) == "--benchmark";
    const bool long_run = argc == 3 && std::string_view(argv[2]) == "--long-context";
    const bool long_fast = argc == 3 && std::string_view(argv[2]) == "--long-fast";
    const bool dynamic = argc == 3 && std::string_view(argv[2]) == "--dynamic";
    const bool paged = argc == 3 && std::string_view(argv[2]) == "--paged";
    if (argc != 2 && !benchmark && !long_run && !long_fast && !dynamic && !paged) return 2;
    try {
        check(cudaSetDevice(0));
        const std::filesystem::path model(argv[1]);
        const auto config = load_qwen3_config(model);
        const MappedModelWeights host(model / "model.safetensors", config);
        Stream stream;
        CudaModelWeights weights(host.weights(), 0, stream.value);
        check(cudaStreamSynchronize(stream.value));
        if (paged) {
            paged_replay(config, weights.weights(), stream.value);
            paged_pressure(config, weights.weights(), stream.value);
            return 0;
        }
        if (dynamic) {
            dynamic_position(config, weights.weights(), stream.value);
            return 0;
        }
        if (long_run || long_fast) {
            if (long_fast) long_context<CudaAttentionMode::FlashFast>(config, weights.weights(), stream.value);
            else long_context<CudaAttentionMode::Naive>(config, weights.weights(), stream.value);
            return 0;
        }
        constexpr std::size_t capacity = short_capacity;
        for (const auto& bad : std::array<std::array<Pos, 2>, 3>{{{6, 6}, {0, 6}, {6, capacity}}})
            rejects<std::invalid_argument>([&] { Graph g(config, weights.weights(), stream.value, slots, capacity, bad); });
        const auto start = Clock::now();
        Graph graph(config, weights.weights(), stream.value, slots, capacity, positions);
        std::cout << "setup_ms=" << std::chrono::duration<double, std::milli>(Clock::now() - start).count() << '\n';
        for (const auto pos : positions) {
            require(graph.captured_nodes(pos) > 0, "missing captured bucket");
            std::cout << "position=" << pos << " nodes=" << graph.captured_nodes(pos) << '\n';
        }
        require(!graph.captured_nodes(8), "unexpected bucket");
        Pair<> pair(config, weights.weights(), stream.value, graph);
        pair.verify();
        if (benchmark) pair.benchmark(6);
        else {
            fast_replay(config, weights.weights(), stream.value);
            fast_engine(config, weights.weights(), Tokenizer::load(model / "tokenizer.json", config.vocab_size));
        }
    } catch (const std::exception& error) {
        std::cerr << "decode graph: " << error.what() << '\n';
        return 1;
    }
}
