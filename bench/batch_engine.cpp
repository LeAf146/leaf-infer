#include "engine_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

// GNU ld wrappers are local to this executable. Only completed sampling
// readbacks count: a prefill-only chunk or KV release may also synchronize.
namespace trace {
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;
constexpr int max_slots = 8, tokens = 16;
struct Sample {
    double ms;
    std::size_t rows, launches;
};
struct Window {
    Clock::time_point start{};
    std::array<Sample, max_slots * tokens> events{};
    std::size_t count{}, pending{}, launches{}, previous{}, allocations{};
    bool invalid{};
    double elapsed() const { return Ms(Clock::now() - start).count(); }
    void complete() {
        if (!pending) return;
        if (count == events.size()) { invalid = true; return; }
        events[count++] = {elapsed(), pending, launches - previous};
        pending = 0;
        previous = launches;
    }
};
Window* active = nullptr;
struct Scope {
    explicit Scope(Window& w) { active = &w; w.start = Clock::now(); }
    Scope(const Scope&) = delete;
    ~Scope() { active = nullptr; }
};
}
extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t g, cudaStream_t s) {
    const auto status = __real_cudaGraphLaunch(g, s);
    if (status == cudaSuccess && trace::active) ++trace::active->launches;
    return status;
}
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** p, std::size_t bytes) {
    if (trace::active) ++trace::active->allocations;
    return __real_cudaMalloc(p, bytes);
}
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                                             cudaMemcpyKind kind, cudaStream_t s) {
    const auto status = __real_cudaMemcpyAsync(dst, src, bytes, kind, s);
    if (status == cudaSuccess && trace::active && kind == cudaMemcpyDeviceToHost) {
        trace::active->invalid |= !bytes || bytes % sizeof(leaf::TokenId) != 0;
        trace::active->pending += bytes / sizeof(leaf::TokenId);
    }
    return status;
}
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t s) {
    const auto status = __real_cudaStreamSynchronize(s);
    if (status == cudaSuccess && trace::active) trace::active->complete();
    return status;
}

namespace {
using namespace leaf;
using Engine = CudaQwen3DynamicGraphEngine;
void require(bool ok, const char* msg) { if (!ok) throw std::runtime_error(msg); }
int number(std::string_view text, int limit) {
    int n = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), n);
    if (ec != std::errc{} || end != text.data() + text.size() || n < 1 || n > limit)
        throw std::invalid_argument("invalid benchmark argument");
    return n;
}
struct Workload {
    int slots;
    std::string_view history;
    bool compare_mixed;
    std::vector<Request> requests;
    std::vector<std::vector<TokenId>> expected;
    std::size_t outputs{};

    Workload(int n, std::string_view h, bool mixed) : slots(n), history(h), compare_mixed(mixed) {
        constexpr std::array lengths{6, 128, 512, 2016};
        constexpr std::array varying{6, 128, 6, 512};
        const bool dynamic = h == "vary";
        if (dynamic && n != 4) throw std::invalid_argument("vary requires four slots");
        const int fixed = dynamic || h == "mixed" ? 0 : number(h, 2016);
        if (fixed && std::ranges::find(lengths, fixed) == lengths.end())
            throw std::invalid_argument("unsupported prompt length");
        for (int i = 0; i < n; ++i) {
            const auto len = dynamic ? varying[i] : fixed ? fixed : lengths[i % lengths.size()];
            const int count = dynamic ? std::array{16, 14, 12, 8}[i] : trace::tokens;
            std::vector<TokenId> prompt(len);
            for (int j = 0; j < len; ++j) prompt[j] = j % 2 ? 13 : 9707;
            requests.push_back({static_cast<SeqId>(101 + i), std::move(prompt), count});
            outputs += count;
        }
    }
    // Short prompts need not continue their input pattern. Use a separate
    // eager runner, then release its KV and workspace before building graphs.
    void reference(auto&& eager) {
        expected = eager.generate_batch(requests);
        require(expected.size() == requests.size(), "incomplete eager reference");
        for (std::size_t i = 0; i < requests.size(); ++i)
            require(expected[i].size() == static_cast<std::size_t>(requests[i].max_new_tokens),
                    "unexpected EOS: fixture would change the scheduled work");
    }
};

void measure(Engine& engine, const Workload& w, std::string_view format, bool online, int pair, int mode) {
    const auto n = w.slots;
    const bool late = online && w.history == "vary";
    std::vector<std::vector<TokenId>> results(n);
    std::vector<double> arrivals(n), done(n);
    trace::Window window;
    double total = 0;
    int polls = 0;
    {
        trace::Scope capture(window);
        if (!online) {
            results = engine.generate_batch(w.requests);
            total = window.elapsed();
            std::ranges::fill(done, total);
        } else {
            const auto submit = [&](int i) {
                arrivals[i] = window.elapsed();
                engine.submit_request(w.requests[i]);
            };
            for (int i = 0; i < n - late; ++i) submit(i);
            while (engine.has_online_requests()) {
                if (late && polls == 2) submit(n - 1);
                const auto event = engine.poll();
                const auto visible = window.elapsed();
                require(event.batch_executed && ++polls <= 256, "engine stalled");
                for (const auto id : event.completed) {
                    const auto i = static_cast<std::size_t>(id - 101);
                    require(i < results.size() && !done[i], "unknown or duplicate completion");
                    done[i] = visible;
                    results[i] = engine.take_result(id);
                }
            }
            total = window.elapsed();
        }
    }
    const auto stats = engine.stats();
    require(!engine.has_online_requests(), "undrained engine queue");
    require(results.size() == w.expected.size(), "wrong output count");
    for (int i = 0; i < n; ++i) {
        const auto& actual = results[i];
        const auto& want = w.expected[i];
        if (actual == want) continue;
        const auto j = std::mismatch(actual.begin(), actual.end(), want.begin(), want.end()).first - actual.begin();
        std::cerr << "format=" << format << " mode=" << mode << " online=" << online << " pair=" << pair
                  << " request=" << w.requests[i].id << " prompt=" << w.requests[i].prompt_tokens.size()
                  << " first_delta=" << j << " expected/actual length=" << want.size() << '/' << actual.size() << '\n';
        for (auto id : actual) std::cerr << id << ' ';
        std::cerr << '\n';
        throw std::runtime_error("wrong continuation");
    }
    const bool serial = mode && !w.compare_mixed;
    require(total > 0 && !window.invalid && !window.allocations && !window.pending &&
            window.previous == window.launches && window.launches == (serial ? stats.replay_rows : stats.replay_batches),
            "unexpected allocation, unfinished readback or graph coverage");
    require(stats.replay_rows + stats.eager_decode_rows + n == w.outputs, "missing decode work");
    std::size_t tokens = 0;
    for (std::size_t i = 0; i < window.count; ++i) {
        const auto& e = window.events[i];
        require(e.ms > 0 && e.ms <= total && e.rows <= w.requests.size() &&
                (!e.launches || e.launches == (serial ? e.rows : 1)), "invalid sample or per-step launch count");
        tokens += e.rows;
    }
    require(tokens == w.outputs, "missing sampled token");
    std::cout << format << ',' << n << ',' << w.history << ',' << (online ? "online" : "finite")
              << ',' << pair << ',' << mode << ',' << polls << ',' << tokens << ',' << stats.buckets
              << ',' << stats.replay_batches << ',' << stats.replay_rows << ',' << stats.eager_decode_rows
              << ',' << window.launches << ',' << window.allocations << ',' << total;
    if (w.compare_mixed) std::cout << ',' << stats.mixed_replay_batches << ',' << stats.mixed_replay_rows;
    for (const auto& values : {arrivals, done}) {
        for (int i = 0; i < n; ++i) std::cout << (i ? ';' : ',') << values[i];
    }
    for (std::size_t i = 0; i < window.count; ++i) {
        const auto& e = window.events[i];
        std::cout << (i ? ';' : ',') << e.ms << ':' << e.rows << ':' << e.launches;
    }
    std::cout << '\n';
}

void run(const Qwen3Config& c, const auto& model, const Workload& workload, int pairs, std::string_view format) {
    const auto make = [&](bool batch) {
        return std::make_unique<Engine>(c, model, DynamicGraphOptions{
            static_cast<std::size_t>(workload.slots), 256, true, 0,
            batch || workload.compare_mixed, batch && workload.compare_mixed});
    };
    const auto reference = make(false), candidate = make(true);
    std::cout << std::fixed << std::setprecision(7)
              << "format,batch,history,api,pair,mode,polls,tokens,buckets,replay_batches,replay_rows,eager_rows,"
                 "launches,allocations,total_ms,"
              << (workload.compare_mixed ? "mixed_batches,mixed_rows," : "")
              << "arrivals_ms,done_ms,samples\n";
    for (int pair = -2; pair < pairs; ++pair) {
        const int first = (pair + 2) % 2;
        for (const bool online : {false, true}) {
            for (int mode : {first, 1 - first})
                measure(mode ? *reference : *candidate, workload, format, online, pair, mode);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool mixed = argc > 1 && std::string_view(argv[argc - 1]) == "--group-mixed";
    const int args = argc - static_cast<int>(mixed);
    if (args != 5 && args != 7) {
        std::cerr << "usage: benchmark_batch_engine MODEL_DIR SLOTS HISTORY PAIRS [--w8|--w4 WEIGHTS] [--group-mixed]\n";
        return 2;
    }
    try {
        if (cudaSetDevice(0) != cudaSuccess) throw std::runtime_error("cannot select device 0");
        const std::filesystem::path dir(argv[1]);
        const auto c = load_qwen3_config(dir);
        Workload w(number(argv[2], trace::max_slots), argv[3], mixed);
        const int pairs = number(argv[4], 100);
        if (args == 5) {
            const MappedModelWeights host(dir / "model.safetensors", c);
            const CudaModelWeights weights(host.weights(), 0, cudaStreamPerThread);
            const auto tokenizer = Tokenizer::load(dir / "tokenizer.json", c.vocab_size);
            w.reference(CudaQwen3FastFlashEngine(c, weights.weights(), tokenizer, 0, w.slots, 256, true));
            run(c, weights.weights(), w, pairs, "bf16");
        } else if (std::string_view(argv[5]) == "--w8") {
            const MappedW8ModelWeights host(argv[6], c);
            const CudaQuantWeights weights(host.weights(), 0, cudaStreamPerThread);
            w.reference(CudaQwen3W8Engine(c, weights, w.slots, 256, true));
            run(c, weights, w, pairs, "w8");
        } else if (std::string_view(argv[5]) == "--w4") {
            const MappedW4ModelWeights host(argv[6], c);
            if (!host.weights().ls3) throw std::invalid_argument("expected W4-LS3");
            const CudaQuantWeights weights(host.weights(), 0, cudaStreamPerThread);
            w.reference(CudaQwen3W4Engine(c, weights, w.slots, 256, true));
            run(c, weights, w, pairs, "w4-ls3");
        } else return 2;
    } catch (const std::exception& e) {
        std::cerr << "engine benchmark: " << e.what() << '\n';
        return 1;
    }
}
