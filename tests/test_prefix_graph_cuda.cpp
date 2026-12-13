#include "engine_prefix_cuda.h"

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

#ifdef LEAF_TRACE_PREFIX_REPLAY
namespace trace {
struct Addresses {
    void* pool = nullptr;
    void* logits = nullptr;
};
Addresses* constructing = nullptr;
std::size_t pool_bytes, logit_bytes, launches, allocations, reject_nth;
cudaGraphExec_t handle = nullptr;
bool changed = false;
} // namespace trace
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** ptr, std::size_t bytes) {
    const auto rc = __real_cudaMalloc(ptr, bytes);
    if (rc == cudaSuccess) {
        ++trace::allocations;
        if (trace::constructing) {
            if (bytes == trace::pool_bytes) trace::constructing->pool = *ptr;
            if (bytes == trace::logit_bytes) trace::constructing->logits = *ptr;
        }
    }
    return rc;
}
extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream);
extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream) {
    if (trace::reject_nth && --trace::reject_nth == 0) return cudaErrorUnknown;
    const auto rc = __real_cudaGraphLaunch(graph, stream);
    if (rc == cudaSuccess) {
        if (!trace::handle) trace::handle = graph;
        trace::changed |= trace::handle != graph;
        ++trace::launches;
    }
    return rc;
}
#endif

namespace {
using namespace leaf;
using Engine = CudaQwen3PrefixEngine;
constexpr std::size_t pool = 5, slots = 2;
void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
void need(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
template<class Error, class Fn> void rejects(Fn fn) {
    try { fn(); } catch (const Error&) { return; }
    throw std::runtime_error("expected rejection");
}
Request request(SeqId id, int length = 33, Pos budget = 5, TokenId seed = 9707) {
    Request r{id, {}, budget};
    for (int i = 0; i < length; ++i) r.prompt_tokens.push_back(i % 2 ? 13 : seed);
    return r;
}

// Observe only the dedicated test engines. Fill unused lanes and free pages
// identically so stray writes are visible without a production cache accessor.
struct Pair {
    std::unique_ptr<Engine> eager, graph;
#ifdef LEAF_TRACE_PREFIX_REPLAY
    trace::Addresses a, b;
    std::size_t allocated = 0;
    std::vector<std::byte> left, right;
#endif
    std::size_t replays = 0, comparisons = 0;
    Pair(const Qwen3Config& c, const auto& weights, const Tokenizer& t) {
        PrefixCacheOptions options{pool, 2, "prefix-graph-test", 3, 1, PrefixExecution::FlashPaged};
#ifdef LEAF_TRACE_PREFIX_REPLAY
        trace::pool_bytes = pool * c.num_hidden_layers * 2 * 16 * c.num_key_value_heads * c.head_dim * 2;
        trace::logit_bytes = slots * c.vocab_size * sizeof(float);
        trace::constructing = &a;
#endif
        eager = std::make_unique<Engine>(c, weights, t, options, 0, slots, 16, true);
        options.execution = PrefixExecution::FlashPagedGraph;
#ifdef LEAF_TRACE_PREFIX_REPLAY
        trace::constructing = &b;
#endif
        graph = std::make_unique<Engine>(c, weights, t, options, 0, slots, 16, true);
#ifdef LEAF_TRACE_PREFIX_REPLAY
        trace::constructing = nullptr;
        allocated = trace::allocations;
        check(cudaDeviceSynchronize());
        need(a.pool && b.pool && a.logits && b.logits && a.pool != b.pool && a.logits != b.logits,
             "missing independent device buffers");
        for (auto addr : {a, b}) {
            check(cudaMemset(addr.pool, 0xa5, trace::pool_bytes));
            check(cudaMemset(addr.logits, 0xff, trace::logit_bytes));
        }
        check(cudaDeviceSynchronize());
        left.resize(std::max(trace::pool_bytes, trace::logit_bytes));
        right.resize(left.size());
#endif
        need(graph->stats().free_blocks == pool && !graph->stats().cached_blocks, "capture polluted prefix index");
    }
    void compare() {
        const auto x = eager->stats(), y = graph->stats();
        need(!x.failed && !y.failed && !x.replay_rows && !x.replay_batches && x.eager_decode_rows == x.decode_tokens &&
             x.decode_tokens == y.decode_tokens && x.prefill_tokens == y.prefill_tokens && x.requests == y.requests &&
             x.cache_hits == y.cache_hits && x.reused_tokens == y.reused_tokens && x.published_requests == y.published_requests &&
             x.eviction_passes == y.eviction_passes && x.free_blocks == y.free_blocks && x.cached_blocks == y.cached_blocks &&
             y.replay_rows + y.eager_decode_rows == y.decode_tokens, "prefix accounting drift");
#ifdef LEAF_TRACE_PREFIX_REPLAY
        need(!trace::changed && trace::allocations == allocated, "unstable graph handle or forward allocation");
        const auto exact = [&](void* l, void* r, std::size_t n, const char* msg) {
            check(cudaMemcpy(left.data(), l, n, cudaMemcpyDeviceToHost));
            check(cudaMemcpy(right.data(), r, n, cudaMemcpyDeviceToHost));
            need(!std::memcmp(left.data(), right.data(), n), msg);
        };
        exact(a.logits, b.logits, trace::logit_bytes, "full logits differ");
        exact(a.pool, b.pool, trace::pool_bytes, "physical KV pool differs");
#endif
        ++comparisons;
    }
    void submit(const Request& r) { eager->submit_request(r); graph->submit_request(r); }
    void cancel(SeqId id) { eager->cancel_request(id); graph->cancel_request(id); compare(); }
    void poll(std::size_t launches, std::vector<SeqId> done = {}) {
        const auto prior = graph->stats();
#ifdef LEAF_TRACE_PREFIX_REPLAY
        const auto actual = trace::launches;
#endif
        const auto x = eager->poll(), y = graph->poll();
        need(x.completed == done && y.completed == done && x.batch_executed == y.batch_executed, "poll results");
        const auto after = graph->stats();
        need(after.replay_rows == prior.replay_rows + launches &&
             after.replay_batches == prior.replay_batches + (launches != 0), "replay counters");
#ifdef LEAF_TRACE_PREFIX_REPLAY
        need(trace::launches == actual + launches, "unexpected cudaGraphLaunch count");
#endif
        replays += launches;
        compare();
    }
    void collect(SeqId id, std::size_t expected) {
        const auto x = eager->take_result(id), y = graph->take_result(id);
        need(x.size() == expected && x == y, "different generated tokens");
    }
    void clear() {
        eager->clear_prefix_cache(); graph->clear_prefix_cache();
        need(graph->stats().free_blocks == pool && !graph->stats().cached_blocks, "leaked KV pages");
        compare();
    }
};

void exercise(const Qwen3Config& c, const auto& weights, const Tokenizer& t) {
    Pair p(c, weights, t);
    p.submit(request(1));
    p.submit(request(2)); // Must wait until the first prompt has published.
    need(p.graph->stats().requests == 1, "unreserved tail");
    p.poll(0); p.poll(0); p.poll(0);
    need(p.graph->stats().requests == 2 && p.graph->stats().reused_tokens == 32, "no live prefix hit");
    p.poll(0); // donor decode and recipient's last prompt token share the eager batch
    need(p.graph->stats().eager_decode_rows == 1, "mixed batch called replay");
    p.poll(2);
    p.cancel(1);
    need(p.graph->stats().free_blocks == 2, "wrong donor release");
    p.poll(1); p.poll(1); p.poll(1, {2});
    p.collect(2, 5);
    // Two hits reuse an ID and cross a page boundary during a pure decode.
    p.submit(request(1, 33, 20)); p.submit(request(2));
    p.poll(0);
    for (int j = 1; j <= 3; ++j) p.poll(2);
    p.poll(2, {2});
    p.collect(2, 5);
    for (int j = 5; j < 19; ++j) p.poll(1);
    p.poll(1, {1});
    need(p.graph->stats().cache_hits == 2 && p.graph->stats().reused_tokens == 64, "hot hit counters");
    p.collect(1, 20);
    // Four private pages require evicting the old two-page index from a five-page pool.
    p.submit(request(3, 49, 4, 21018));
    need(p.graph->stats().eviction_passes == 1 && !p.graph->stats().cache_hits, "pressure did not evict");
    for (int j = 0; j < 4; ++j) p.poll(0);
    p.poll(1); p.poll(1); p.poll(1, {3});
    p.collect(3, 4);
    p.submit(request(3));
    need(!p.graph->stats().cache_hits, "evicted prefix still indexed");
    p.poll(0); p.cancel(3);
    p.clear();
    p.submit(request(3, 5, 0)); p.poll(0, {3}); p.collect(3, 0);
    const std::array<Request, 1> single{request(1)};
    for (std::size_t hot : {0U, 1U}) {
#ifdef LEAF_TRACE_PREFIX_REPLAY
        const auto start = trace::launches;
#endif
        const auto x = p.eager->generate_batch(single);
        const auto y = p.graph->generate_batch(single);
        need(x == y && y.at(0).size() == 5 && p.graph->stats().cache_hits == hot &&
             p.graph->stats().replay_rows == 4, "finite hot/cold trace");
#ifdef LEAF_TRACE_PREFIX_REPLAY
        need(trace::launches == start + 4, "finite launch count");
#endif
        p.replays += 4;
        p.compare();
    }
    // The index holds two pages, the pool five. A is cached from the last
    // finite call. Publishing B's first page must drop A's index reference,
    // while the live A owner still needs both full pages for decode.
    p.submit(request(11));
    p.submit(request(12, 17, 2, 21018));
    need(p.graph->stats().cache_hits == 1 && p.graph->stats().requests == 2, "shared A was not activated");
    p.poll(0); // A suffix + B's first 15 tokens
    p.poll(0); // A decode + B's last two prompt tokens
    need(p.graph->stats().cached_blocks == 1 && p.graph->stats().free_blocks == 0 &&
         p.graph->stats().eager_decode_rows == 1, "live pages were lost on index eviction");
    p.poll(2, {12});
    p.collect(12, 2);
    p.submit(request(13)); // no A index and not enough free pages to run cold
    need(p.graph->stats().requests == 2, "evicted index still admitted a hit");
    p.poll(1);
    p.poll(1, {11});
    p.collect(11, 5);
    need(p.graph->stats().requests == 3 && p.graph->stats().cache_hits == 1 &&
         p.graph->stats().reused_tokens == 32, "waiter did not become a cold miss");
    p.poll(0); p.poll(0); p.poll(0);
    p.poll(1); p.poll(1); p.poll(1); p.poll(1, {13});
    p.collect(13, 5);
    need(p.graph->stats().prefill_tokens == 51 && p.graph->stats().replay_batches == 7 &&
         p.graph->stats().replay_rows == 8, "eviction or mixed-batch replay accounting drift");
    std::cout << "Live index eviction: 1 shared hit, 1 cold readmission, 8 replay rows, 1 eager decode\n";
    p.clear();
    std::cout << "Prefix comparisons=" << p.comparisons << " replay_rows=" << p.replays << '\n';
#ifdef LEAF_TRACE_PREFIX_REPLAY
    // A graph launch can fail after its predecessor has committed. Do not retry.
    auto& engine = *p.graph;
    engine.submit_request(request(9, 1, 0));
    need(engine.poll().completed == std::vector<SeqId>{9}, "missing prior result");
    engine.submit_request(request(7, 6, 3)); engine.submit_request(request(8, 7, 3));
    need(engine.poll().completed.empty(), "unexpected early completion");
    const auto mark = trace::launches;
    trace::reject_nth = 2;
    rejects<std::runtime_error>([&]{ (void)engine.poll(); });
    need(!trace::reject_nth && trace::launches == mark + 1 && engine.stats().failed &&
         engine.stats().replay_rows == 0 && engine.take_result(9).empty(), "failed graph batch was committed");
    rejects<std::logic_error>([&]{ (void)engine.poll(); });
    rejects<std::logic_error>([&]{ engine.submit_request(request(1)); });
    check(cudaDeviceSynchronize());
    std::cout << "Prefix partial launch stopped without retry; prior output retained\n";
#endif
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2 && argc != 4) return 2;
    try {
        check(cudaSetDevice(0));
        const std::filesystem::path model(argv[1]);
        const auto c = load_qwen3_config(model);
        const auto t = Tokenizer::load(model / "tokenizer.json", c.vocab_size);
        // Quantized cases use optional local archives, never downloaded by CTest.
        if (argc == 4) {
            const auto run = [&]<class Host>() {
                const Host host(argv[3], c);
                const CudaQuantWeights weights(host.weights(), 0, cudaStreamPerThread);
                PrefixCacheOptions options{pool, 2, "quant-prefix"};
#ifdef LEAF_TRACE_PREFIX_REPLAY
                const auto before = trace::allocations;
#endif
                rejects<std::invalid_argument>([&]{ Engine invalid(c, weights, t, options); });
                options.execution = PrefixExecution::FlashPagedGraph;
                rejects<std::invalid_argument>([&]{ Engine invalid(c, weights, t, options, 1); });
#ifdef LEAF_TRACE_PREFIX_REPLAY
                need(trace::allocations == before, "invalid configuration allocated before validation");
#endif
                exercise(c, weights, t);
            };
            const std::string_view mode(argv[2]);
            if (mode == "--w8") run.operator()<MappedW8ModelWeights>();
            else if (mode == "--w4") run.operator()<MappedW4ModelWeights>();
            else return 2;
            return 0;
        }
        const MappedModelWeights src(model / "model.safetensors", c);
        const CudaModelWeights weights(src.weights(), 0, cudaStreamPerThread);
        exercise(c, weights.weights(), t);
    } catch (const std::exception& e) {
        std::cerr << "online prefix graph: " << e.what() << '\n';
        return 1;
    }
}
