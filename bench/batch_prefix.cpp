#include "engine_prefix_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

// Observe the actual SDK boundary, including eager work in mixed batches.
namespace trace {
std::size_t launches = 0, allocations = 0;
#ifdef LEAF_PREFIX_BATCH_GRAPH
// One serial handle and at most four physical buckets. Give handles stable
// first-seen names across the entire run, never persist device addresses.
std::array<cudaGraphExec_t, 5> handles{};
std::array<char, 8 * 31> sequence{};
std::size_t used = 0;
#else
cudaGraphExec_t handle = nullptr;
#endif
bool changed = false;
#ifdef LEAF_BATCH_PREFIX
// A valid multirow forward alternates one fused append and one attention
// grid in each of 28 layers. Record the row count once per complete forward.
struct GridTrace {
    std::array<char, 8 * 31> widths{};
    std::size_t appends{}, attentions{};
    bool invalid{};
    void record(dim3 grid, dim3 block) {
        if (grid.z < 2 || grid.y != 1 || block.y != 1 || block.z != 1) return;
        const bool append = grid.x == 24 && block.x == 64;
        if (!append && !(grid.x == 16 && block.x == 256)) return;
        const auto index = attentions / 28;
        if (index >= widths.size() || grid.z > 8 || appends != attentions + !append) {
            invalid = true;
            return;
        }
        const auto width = static_cast<char>('0' + grid.z);
        if (!widths[index]) widths[index] = width;
        invalid |= widths[index] != width;
        if (append) ++appends;
        else ++attentions;
    }
};
GridTrace grids;
#endif
}
#ifdef LEAF_BATCH_PREFIX
extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, std::size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args,
                                              std::size_t shared, cudaStream_t stream) {
    const auto rc = __real_cudaLaunchKernel(fn, grid, block, args, shared, stream);
    if (rc == cudaSuccess) trace::grids.record(grid, block);
    return rc;
}
#endif
extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream) {
    const auto rc = __real_cudaGraphLaunch(graph, stream);
    if (rc == cudaSuccess) {
#ifdef LEAF_PREFIX_BATCH_GRAPH
        auto& handles = trace::handles;
        const auto slot = std::find_if(handles.begin(), handles.end(), [graph](auto h){return !h || h == graph;});
        if (!graph || slot == handles.end() || trace::used == trace::sequence.size()) {
            trace::changed = true;
        } else {
            *slot = graph;
            trace::sequence[trace::used++] = static_cast<char>('A' + (slot - handles.begin()));
        }
#else
        if (!trace::handle) trace::handle = graph;
        trace::changed |= graph != trace::handle;
#endif
        ++trace::launches;
    }
    return rc;
}
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** ptr, std::size_t bytes) {
    const auto rc = __real_cudaMalloc(ptr, bytes);
    if (rc == cudaSuccess) ++trace::allocations;
    return rc;
}

namespace {
using namespace leaf;
using Engine = CudaQwen3PrefixEngine;
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;
constexpr std::size_t page = 16, budget = 32, chunk = 256;
constexpr int warmups = 2;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
int number(std::string_view s, int lo, int hi) {
    int value = 0;
    const auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
    if (ec != std::errc{} || end != s.data() + s.size() || value < lo || value > hi)
        throw std::invalid_argument("invalid integer argument");
    return value;
}

struct Workload {
    const std::size_t batch, length, pool, shared;
    std::vector<Request> requests;
    std::vector<TokenId> expected;

    Workload(std::size_t n, std::size_t len)
        : batch(n), length(len), pool(n * ((len + budget + page - 1) / page)), shared((len - 1) / page) {
        // All cold reservations fit at once. The final prompt token must be
        // recomputed, even for the page-aligned 2016-token fixture.
        std::vector<TokenId> prompt;
        for (std::size_t i = 0; i < length + budget; ++i) {
            (i < length ? prompt : expected).push_back(i % 2 ? 13 : 9707);
        }
        for (std::size_t i = 0; i < n; ++i) requests.push_back({101 + i, prompt, budget});
    }
    PrefixCacheOptions options(PrefixExecution mode) const {
        return {pool, shared, "Qwen3-0.6B-bf16", 0, 0, mode};
    }
};

void measure(Engine& engine, const Workload& w, int pair, int first, int mode, bool hot) {
    const auto cached = hot ? w.shared : 0;
    const auto before = engine.stats();
    require(!before.failed && before.cached_blocks == cached && before.free_blocks == w.pool - cached,
            "wrong initial prefix pool state");
    std::vector<Engine::FirstTokenTime> times(w.batch);
    const auto launches = trace::launches, allocations = trace::allocations;
#ifdef LEAF_BATCH_PREFIX
    trace::grids = {};
#elif defined(LEAF_PREFIX_BATCH_GRAPH)
    trace::used = 0;
#endif
    const auto start = Clock::now();
    const auto outputs = engine.generate_batch(w.requests, times);
    const auto elapsed = Ms(Clock::now() - start).count();
    const auto calls = trace::launches - launches;
    const auto s = engine.stats();
    const auto reuse = w.batch * cached * page;
    require(elapsed > 0 && outputs.size() == w.batch && s.requests == w.batch && !s.failed,
            "incomplete request set");
    for (std::size_t i = 0; i < w.batch; ++i) {
        require(outputs[i] == w.expected, "unexpected greedy continuation or early EOS");
        require(times[i] && Ms(*times[i]).count() > 0 && Ms(*times[i]).count() <= elapsed, "bad TTFT");
    }
    require(s.cache_hits == (hot ? w.batch : 0) && s.reused_tokens == reuse &&
            s.prefill_tokens == w.batch * w.length - reuse && s.published_requests == w.batch &&
            s.decode_tokens == w.batch * (budget - 1), "wrong cache accounting or work");
    require(!s.eviction_passes && s.cached_blocks == w.shared && s.free_blocks == w.pool - w.shared,
            "wrong retained prefix or leaked writable page");
    require(!trace::changed && trace::allocations == allocations &&
            s.replay_rows + s.eager_decode_rows == s.decode_tokens, "allocation or replay accounting mismatch");
#ifdef LEAF_PREFIX_BATCH_GRAPH
    require(calls && calls == trace::used && calls == (mode ? s.replay_rows : s.replay_batches),
            "unexpected SDK launches for paged graph");
    if (hot) require(s.replay_batches == budget - 1 && !s.eager_decode_rows, "hot graph fallback");
#else
    require(s.replay_rows == calls, "wrong serial graph count");
    if (mode) {
        require(calls && s.replay_batches && s.replay_batches <= calls, "missing graph work");
        if (hot) require(s.replay_batches == budget - 1 && calls == s.decode_tokens, "hot batch fallback");
    } else {
        require(!calls && !s.replay_batches, "eager reported replay");
    }
#endif
#ifdef LEAF_BATCH_PREFIX
    const auto& g = trace::grids;
    require(!g.invalid && g.appends == g.attentions && g.attentions % 28 == 0, "incomplete physical decode");
    const std::string_view widths(g.widths.data(), g.attentions / 28);
    if (mode || w.batch == 1) require(widths.empty(), "unexpected physical decode");
    else if (hot) require(widths.size() == budget - 1 && widths.find_first_not_of('0' + w.batch) == widths.npos,
                          "hot requests were not batched");
#endif
    std::cout << w.batch << ',' << w.length << ',' << pair << ',' << first << ',' << mode << ',' << hot
              << ',' << w.pool << ',' << s.cached_blocks << ',' << s.free_blocks << ',' << s.cache_hits
              << ',' << s.reused_tokens << ',' << s.prefill_tokens << ',' << s.decode_tokens << ',' << s.replay_batches
              << ',' << s.replay_rows << ',' << s.eager_decode_rows << ',' << calls << ',' << elapsed
              << ',' << 1000.0 * w.batch * budget / elapsed << ',';
#ifdef LEAF_BATCH_PREFIX
    std::cout << widths << ',';
#elif defined(LEAF_PREFIX_BATCH_GRAPH)
    std::cout << std::string_view(trace::sequence.data(), trace::used) << ',';
#endif
    for (std::size_t i = 0; i < times.size(); ++i) {
        if (i) std::cout << ';';
        std::cout << Ms(*times[i]).count();
    }
    std::cout << '\n';
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4 && argc != 5) {
        std::cerr << "usage: " << argv[0] << " MODEL_DIR BATCH(1..8) 129|513|2016 [PAIRS(1..100)]\n";
        return 2;
    }
    try {
        const int n = number(argv[2], 1, 8), length = number(argv[3], 1, Qwen3Config::context_limit - budget);
        if (length != 129 && length != 513 && length != 2016) throw std::invalid_argument("unsupported history");
        const int pairs = argc == 5 ? number(argv[4], 1, 100) : 8;
        const auto rc = cudaSetDevice(0);
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
        const std::filesystem::path dir(argv[1]);
        const auto config = load_qwen3_config(dir);
        const auto tokenizer = Tokenizer::load(dir / "tokenizer.json", config.vocab_size);
        const MappedModelWeights host(dir / "model.safetensors", config);
        const CudaModelWeights weights(host.weights(), 0, cudaStreamPerThread);
        const Workload w(n, length);
#ifdef LEAF_BATCH_PREFIX
        constexpr auto candidate = PrefixExecution::FlashPagedBatch;
#elif defined(LEAF_PREFIX_BATCH_GRAPH)
        constexpr auto candidate = PrefixExecution::FlashPagedBatchGraph;
#else
        constexpr auto candidate = PrefixExecution::FlashPaged;
#endif
        Engine trial(config, weights.weights(), tokenizer, w.options(candidate), 0, n, chunk, true);
        Engine graph(config, weights.weights(), tokenizer, w.options(PrefixExecution::FlashPagedGraph), 0, n, chunk, true);
        std::cout << std::fixed << std::setprecision(7)
                  << "batch,length,pair,first,mode,hot,pool,cached,free,hits,reused,prefill,decode,replay_batches,"
                     "replay_rows,eager_rows,launches,total_ms,output_tok_s,"
#ifdef LEAF_BATCH_PREFIX
                     "physical_widths,"
#elif defined(LEAF_PREFIX_BATCH_GRAPH)
                     "graph_handles,"
#endif
                     "ttft_ms\n";
        for (int pair = -warmups; pair < pairs; ++pair) {
            const int first = (pair + warmups) % 2;
            for (const int mode : {first, 1 - first}) {
                auto& engine = mode ? graph : trial;
                engine.clear_prefix_cache();
                measure(engine, w, pair, first, mode, false);
                measure(engine, w, pair, first, mode, true);
            }
        }
        for (auto* engine : {&trial, &graph}) {
            engine->clear_prefix_cache();
            require(engine->stats().free_blocks == w.pool && !engine->stats().cached_blocks, "pool leak after drain");
        }
        return 0;
    } catch (const std::invalid_argument& e) {
        std::cerr << e.what() << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
