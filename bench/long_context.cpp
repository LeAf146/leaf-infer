#include "engine_cuda.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

// Linux link-time probes for the single-request Qwen3-0.6B generate_batch path.
// No changes to runtime objects. Timings are stream intervals, not kernel sums.
namespace {
using namespace leaf;
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;
constexpr int layers = 28, passes = 7, sampled = layers / passes, max_steps = 32;
static_assert(layers % passes == 0);
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Event {
    cudaEvent_t handle{};
    Event() { check(cudaEventCreate(&handle)); }
    Event(const Event&) = delete;
    ~Event() { cudaEventDestroy(handle); }
    void record(cudaStream_t stream) { check(cudaEventRecord(handle, stream)); }
    double until(const Event& next) const {
        float ms = 0;
        check(cudaEventElapsedTime(&ms, handle, next.handle));
        return ms;
    }
};

enum Mark { Qkv, QkNormRope, Append, Gather, Attention, Output, AddNorm, Mlp, End, Count };
struct Step {
    Event first, last;
    std::array<std::array<Event, Count>, sampled> stamps;
    Clock::time_point host_start;
    double submit_ms = 0, wait_ms = 0;
    int gems = 0, copies = 0;
    bool returned = false;
};
struct Trace {
    std::array<Step, max_steps> steps;
    cudaStream_t stream{};
    int pass = 0, index = -1, length = 0;
    bool pending = false;

    void start(int round, int tokens) {
        pass = round;
        index = -1;
        length = tokens;
        pending = false;
    }
    void mark(int layer, Mark which) {
        // One layer from each group of seven. Across seven passes every layer
        // contributes exactly once per shape and decode position.
        if (layer % passes == pass) steps[index].stamps[layer / passes][which].record(stream);
    }
    void copy(std::size_t bytes, cudaMemcpyKind kind, cudaStream_t s) {
        if (kind == cudaMemcpyHostToDevice) {
            require(!pending && index + 1 < max_steps, "unexpected input copy");
            ++index;
            require(bytes == sizeof(TokenId) * (index ? 1 : length), "input length mismatch");
            stream = s;
            auto& step = steps[index];
            step.gems = step.copies = 0;
            step.returned = false;
            pending = true;
            step.host_start = Clock::now();
            step.first.record(stream);
            return;
        }
        require(pending && s == stream, "unexpected copy or stream");
        auto& step = steps[index];
        if (kind == cudaMemcpyDeviceToHost) {
            require(bytes == sizeof(TokenId) && step.copies == layers * 4 && step.gems == layers * 7 + 1,
                    "incomplete step or unexpected output copy");
            step.returned = true;
            return;
        }
        require(kind == cudaMemcpyDeviceToDevice && step.copies < layers * 4, "unexpected D2D count");
        const int layer = step.copies / 4, plane = step.copies++ % 4;
        const int tokens = plane < 2 ? (index ? 1 : length) : length + index;
        require(step.gems == layer * 7 + 3 && bytes == static_cast<std::size_t>(tokens) * 2048,
                "KV layout or copy order changed");
        if (plane == 0) mark(layer, Append);
        if (plane == 2) mark(layer, Gather);
    }
    void before_gemm(int m, int n, int k) {
        require(pending, "GEMM outside decode step");
        auto& step = steps[index];
        if (step.gems == layers * 7) {
            require(m == 151936 && n == 1 && k == 1024, "unexpected LM head");
            return;
        }
        constexpr int widths[]{2048, 1024, 1024, 1024, 3072, 3072, 1024};
        constexpr int inner[]{1024, 1024, 1024, 2048, 1024, 1024, 3072};
        const int layer = step.gems / 7, part = step.gems % 7;
        require(layer < layers && m == widths[part] && k == inner[part] && n == (index ? 1 : length) &&
                step.copies == (layer + (part >= 3)) * 4, "projection dimensions or submission order changed");
        if (part == 0) mark(layer, Qkv);
        if (part == 3) mark(layer, Output);
        if (part == 4) mark(layer, Mlp);
    }
    void after_gemm() {
        const int gem = steps[index].gems++;
        if (gem == layers * 7) return;
        if (gem % 7 == 2) mark(gem / 7, QkNormRope);
        if (gem % 7 == 3) mark(gem / 7, AddNorm);
        if (gem % 7 == 6) mark(gem / 7, End);
    }
};
thread_local Trace* active = nullptr;
} // namespace

// GNU ld redirects only this executable's external references to these SDK calls.
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                                               cudaMemcpyKind kind, cudaStream_t stream) {
    if (active) active->copy(bytes, kind, stream);
    const auto status = __real_cudaMemcpyAsync(dst, src, bytes, kind, stream);
    if (active && status == cudaSuccess) {
        auto& step = active->steps[active->index];
        if (kind == cudaMemcpyDeviceToDevice && step.copies % 4 == 0)
            active->mark(step.copies / 4 - 1, Attention);
        if (kind == cudaMemcpyDeviceToHost) step.last.record(stream);
    }
    return status;
}
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    if (!active || !active->pending) return __real_cudaStreamSynchronize(stream);
    auto& step = active->steps[active->index];
    require(stream == active->stream && step.returned, "unexpected in-step synchronization");
    const auto start = Clock::now();
    const auto status = __real_cudaStreamSynchronize(stream);
    step.wait_ms = Ms(Clock::now() - start).count();
    step.submit_ms = Ms(start - step.host_start).count();
    active->pending = false;
    return status;
}
extern "C" cublasStatus_t __real_cublasGemmEx(cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int,
    const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t);
extern "C" cublasStatus_t __wrap_cublasGemmEx(cublasHandle_t handle, cublasOperation_t op_a, cublasOperation_t op_b,
    int m, int n, int k, const void* alpha, const void* a, cudaDataType_t at, int lda, const void* b, cudaDataType_t bt,
    int ldb, const void* beta, void* c, cudaDataType_t ct, int ldc, cublasComputeType_t compute, cublasGemmAlgo_t algo) {
    if (active) active->before_gemm(m, n, k);
    const auto status = __real_cublasGemmEx(handle, op_a, op_b, m, n, k, alpha, a, at, lda, b, bt, ldb,
                                           beta, c, ct, ldc, compute, algo);
    if (active && status == CUBLAS_STATUS_SUCCESS) active->after_gemm();
    return status;
}

namespace {
struct Run { double ms; std::vector<std::vector<TokenId>> ids; };
template<class Engine>
Run measure(Engine& engine, const Request& request, Trace* trace) {
    struct Reset { ~Reset() { active = nullptr; } } reset;
    active = trace;
    const auto start = Clock::now();
    auto ids = engine.generate_batch({&request, 1});
    return {Ms(Clock::now() - start).count(), std::move(ids)};
}

template<class Engine>
void profile(Engine& engine) {
    Trace trace;
    const auto seed = std::array<TokenId, 6>{9707, 13, 21018, 13, 21927, 13};
    constexpr std::array<int, 4> lengths{6, 128, 512, 2016};
    std::vector<Request> cases;
    for (const auto length : lengths) {
        std::vector<TokenId> ids(length);
        for (int i = 0; i < length; ++i) ids[i] = seed[i % (length == 6 ? 6 : 2)];
        for (int budget : {1, max_steps}) cases.push_back({cases.size() + 1, ids, budget});
    }
    std::vector<std::vector<std::vector<TokenId>>> reference;
    for (const auto& request : cases) reference.push_back(measure(engine, request, nullptr).ids);
    std::cout << "prompt,budget,pass,step,token,base_ms,profile_ms,submit_ms,wait_ms,span_ms,qkv_ms,qk_rope_ms,append_ms,gather_ms,attention_ms,output_ms,add_norm_ms,mlp_ms\n";
    for (int pass = 0; pass < passes; ++pass) {
        for (std::size_t rank = 0; rank < cases.size(); ++rank) {
            const auto i = (rank + pass) % cases.size();
            const auto& request = cases[i];
            const auto length = static_cast<int>(request.prompt_tokens.size());
            trace.start(pass, length);
            const bool reverse = (pass + i) % 2 != 0;
            const auto first = measure(engine, request, reverse ? &trace : nullptr);
            const auto second = measure(engine, request, reverse ? nullptr : &trace);
            const auto& ids = first.ids;
            const int budget = i % 2 == 0 ? 1 : max_steps;
            require(ids == second.ids && ids == reference[i] && ids.size() == 1 &&
                    ids[0].size() == static_cast<std::size_t>(budget), "output IDs or budget changed");
            require(!trace.pending && trace.index + 1 == budget, "missing step or synchronization");
            for (int s = 0; s < budget; ++s) {
                const auto& step = trace.steps[s];
                std::cout << length << ',' << budget << ',' << pass << ',' << s << ',' << ids[0][s] << ','
                          << (reverse ? second : first).ms << ',' << (reverse ? first : second).ms << ','
                          << step.submit_ms << ',' << step.wait_ms << ',' << step.first.until(step.last);
                for (int stage = 0; stage < End; ++stage) {
                    double sum = 0;
                    for (const auto& stamps : step.stamps) sum += stamps[stage].until(stamps[stage + 1]);
                    std::cout << ',' << sum * passes; // four sampled layers scaled to 28
                }
                std::cout << '\n';
            }
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool naive = argc == 3 && std::string_view(argv[2]) == "--naive";
    if (argc != 2 && !naive) return 2;
    try {
        check(cudaSetDevice(0));
        const std::filesystem::path model(argv[1]);
        const auto config = load_qwen3_config(model);
        const auto tokenizer = Tokenizer::load(model / "tokenizer.json", config.vocab_size);
        const MappedModelWeights host(model / "model.safetensors", config);
        const CudaModelWeights weights(host.weights(), 0, cudaStreamPerThread);
        check(cudaDeviceSynchronize());
        std::cout << std::fixed << std::setprecision(6);
        if (naive) {
            CudaQwen3Engine engine(config, weights.weights(), tokenizer);
            profile(engine);
        } else {
            CudaQwen3FlashEngine engine(config, weights.weights(), tokenizer);
            profile(engine);
        }
    } catch (const std::exception& e) {
        std::cerr << "stage profile: " << e.what() << '\n';
        return 1;
    }
}
