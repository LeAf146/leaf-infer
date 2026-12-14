#include "batch_decode_profile.h"
#include "executor_graph.h"
#include "sampler_cuda.h"
#ifdef LEAF_FROZEN_COMPARE
#include "batch_resource.h"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

// GNU ld instrumentation is local to this benchmark. Runtime API calls made
// directly by the project do not include kernels launched inside cuBLAS or a graph.
#if defined(LEAF_BATCH_GRAPH) && (defined(LEAF_BATCH_W8) || defined(LEAF_BATCH_W4))
#define LEAF_QUANT_GRAPH_TRACE 1
#endif
namespace trace {
#ifdef LEAF_QUANT_GRAPH_TRACE
// Setup only. Never count the capture as a replay in the timed window.
std::size_t captured = 0;
bool binding = false, wrong_shape = false;
#endif
#if defined(LEAF_BATCH_W8) || defined(LEAF_BATCH_W4)
constexpr unsigned projection_lanes = 32;
constexpr std::size_t single_gemms = 1; // only the tied output head
#else
constexpr unsigned projection_lanes = 16;
constexpr std::size_t single_gemms = 113;
#endif
struct Counters {
    std::size_t graphs{}, kernels{}, gemms{}, single_row{}, heads{}, max_rows{};
    std::size_t copies{}, bytes{}, allocs{}, syncs{};
#ifdef LEAF_BATCH_PROJECTION
    std::size_t projections{}, head_rows{};
#endif
};
thread_local Counters* active = nullptr;
struct Scope {
    explicit Scope(Counters& c) { active = &c; }
    ~Scope() { active = nullptr; }
    Scope(const Scope&) = delete;
};
} // namespace trace

extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream) {
    if constexpr (profile::enabled) if (profile::active) profile::active->before_graph(stream);
    const auto status = __real_cudaGraphLaunch(graph, stream);
    if constexpr (profile::enabled) if (profile::active) profile::active->after_graph();
    if (trace::active && status == cudaSuccess) ++trace::active->graphs;
    return status;
}
extern "C" cudaError_t __real_cudaLaunchKernel(const void*, dim3, dim3, void**, std::size_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args,
                                              std::size_t shared, cudaStream_t stream) {
    const auto status = __real_cudaLaunchKernel(fn, grid, block, args, shared, stream);
#ifdef LEAF_QUANT_GRAPH_TRACE
    if (trace::binding && status == cudaSuccess && block.x == 32 && block.y == 8 && block.z == 1) {
        constexpr unsigned widths[]{2048, 1024, 1024, 1024, 3072, 3072, 1024};
        cudaStreamCaptureStatus capture{};
        trace::wrong_shape |= cudaStreamIsCapturing(stream, &capture) != cudaSuccess ||
                              capture != cudaStreamCaptureStatusActive || grid.y != 1 || grid.z != 1 ||
                              grid.x * block.y != widths[trace::captured % 7];
        ++trace::captured;
    }
#endif
    if (trace::active && status == cudaSuccess) {
        ++trace::active->kernels;
#ifdef LEAF_BATCH_PROJECTION
        if (block.x == trace::projection_lanes && block.y == 8 && block.z == 1 &&
            grid.y == 1 && grid.z == 1) ++trace::active->projections;
#endif
    }
    return status;
}
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** data, std::size_t bytes) {
    const auto status = __real_cudaMalloc(data, bytes);
    if (trace::active && status == cudaSuccess) ++trace::active->allocs;
#ifdef LEAF_FROZEN_COMPARE
    if (status == cudaSuccess) resource::memory.add(*data, bytes);
#endif
    return status;
}
extern "C" cudaError_t __real_cudaStreamSynchronize(cudaStream_t);
extern "C" cudaError_t __wrap_cudaStreamSynchronize(cudaStream_t stream) {
    if (trace::active) ++trace::active->syncs;
    return __real_cudaStreamSynchronize(stream);
}
extern "C" cudaError_t __real_cudaMemcpyAsync(void*, const void*, std::size_t, cudaMemcpyKind, cudaStream_t);
extern "C" cudaError_t __wrap_cudaMemcpyAsync(void* dst, const void* src, std::size_t bytes,
                                             cudaMemcpyKind kind, cudaStream_t stream) {
    if constexpr (profile::enabled) if (profile::active) profile::active->before_copy(bytes, kind, stream);
    const auto status = __real_cudaMemcpyAsync(dst, src, bytes, kind, stream);
    if constexpr (profile::enabled) if (profile::active) profile::active->after_copy();
    if (trace::active && status == cudaSuccess && kind == cudaMemcpyDeviceToDevice) {
        ++trace::active->copies;
        trace::active->bytes += bytes;
    }
    return status;
}
extern "C" cublasStatus_t __real_cublasGemmEx(cublasHandle_t, cublasOperation_t, cublasOperation_t,
    int, int, int, const void*, const void*, cudaDataType_t, int, const void*, cudaDataType_t, int,
    const void*, void*, cudaDataType_t, int, cublasComputeType_t, cublasGemmAlgo_t);
extern "C" cublasStatus_t __wrap_cublasGemmEx(cublasHandle_t handle, cublasOperation_t op_a, cublasOperation_t op_b,
    int m, int n, int k, const void* alpha, const void* a, cudaDataType_t at, int lda, const void* b, cudaDataType_t bt,
    int ldb, const void* beta, void* c, cudaDataType_t ct, int ldc, cublasComputeType_t compute, cublasGemmAlgo_t algo) {
    if constexpr (profile::enabled) if (profile::active) profile::active->before_gemm(m, n, k, ct);
    const auto status = __real_cublasGemmEx(handle, op_a, op_b, m, n, k, alpha, a, at, lda, b, bt, ldb,
                                            beta, c, ct, ldc, compute, algo);
    if constexpr (profile::enabled) if (profile::active) profile::active->after_gemm();
    // Row-major X W^T maps to column-major W^T X; n is the number of input rows.
    if (auto* t = trace::active; t && status == CUBLAS_STATUS_SUCCESS) {
        ++t->gemms;
        t->single_row += n == 1;
        t->heads += m == 151936 && k == 1024 && ct == CUDA_R_32F;
#ifdef LEAF_BATCH_PROJECTION
        if (m == 151936 && k == 1024 && ct == CUDA_R_32F) t->head_rows += n;
#endif
        t->max_rows = std::max(t->max_rows, static_cast<std::size_t>(n));
    }
    return status;
}

namespace {
using namespace leaf;
using Graph = CudaQwen3GraphExecutor;
using Clock = std::chrono::steady_clock;
using Ms = std::chrono::duration<double, std::milli>;
constexpr int capacity = Qwen3Config::context_limit;
constexpr int steps = 16, warmups = 2, max_batch = 8;
constexpr std::array<int, 4> lengths{6, 128, 512, 2016};
constexpr Device gpu{Backend::CUDA, 0};

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
int number(std::string_view text, int lo, int hi) {
    int n = 0;
    const auto [p, error] = std::from_chars(text.data(), text.data() + text.size(), n);
    if (error != std::errc{} || p != text.data() + text.size() || n < lo || n > hi)
        throw std::invalid_argument("invalid integer argument");
    return n;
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
template<class T> struct Buffer {
    T* data{};
    explicit Buffer(std::size_t count) { check(cudaMalloc(&data, count * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
};
struct Step {
    Batch batch;
    std::array<Tensor, max_batch> ids, scores;
    std::array<std::int64_t, max_batch> lengths;
    std::array<std::int64_t, 2> score_shape;
    std::array<std::int64_t, 1> sample_shape;
    Tensor logits, samples;
};
struct Result {
    trace::Counters calls;
    double submit_ms{}, wait_ms{}, wall_ms{};
    float event_ms{};
};

#ifdef LEAF_BATCH_PROJECTION
// Same workload, checkpoint and stream as the per-row graph reference.
struct Projection {
#ifdef LEAF_BATCH_W4
    using Executor = CudaQwen3W4Executor;
#elif defined(LEAF_BATCH_W8)
    using Executor = CudaQwen3W8Executor;
#else
    using Executor = CudaQwen3FastFlashExecutor;
#endif
    KVCacheCuda cache;
    Executor::Context blas;
    Executor executor;

    Projection(const Qwen3Config& c, const Executor::Weights& w, cudaStream_t s, int slots)
        : cache(c.num_hidden_layers, c.num_key_value_heads, c.head_dim, slots, capacity, DType::BF16, 0, s),
          blas(s), executor(c, w, cache, blas, capacity, slots) {}
    void prepare_sequence(SeqId id, Pos length) { cache.prepare_sequence(id, length); }
    void release_sequence(SeqId id) { cache.release_sequence(id); }
    void synchronize() { check(cudaStreamSynchronize(blas.stream())); }
    Graph::Path forward_batch(const Batch& b, std::span<const Tensor> ids, std::span<Tensor> out) {
        executor.forward_batch(b, ids, out);
        return Graph::Path::Eager;
    }
};
#endif

// Tensor descriptors borrow this fixed plan. Feedback follows the request,
// not its lane: a row can disappear and later return in a different position.
class Workload {
    cudaStream_t stream;
    int slots, vocab;
    std::array<Step, steps + 1> plan{};
    std::array<std::int64_t, 2> row_shape;
    Buffer<TokenId> prompt, samples;
    Buffer<float> scores;
    std::vector<float> actual, reference;
    std::vector<TokenId> tokens;
    Event start, stop;
    std::size_t rows = 0;
public:
    Workload(cudaStream_t s, int n, int width, std::string_view history, int fixed)
        : stream(s), slots(n), vocab(width), row_shape{1, width}, prompt(n * capacity),
          samples(n * (steps + 1)), scores(std::size_t(n) * (steps + 1) * width) {
        std::vector<TokenId> seed(slots * capacity);
        std::array<TokenId*, max_batch> next{};
        std::array<int, max_batch> pos{};
        for (int i = 0; i < slots; ++i) {
            next[i] = prompt.data + i * capacity;
            for (int j = 0; j < capacity; ++j) seed[i * capacity + j] = j % 2 ? 13 : 9707 + 31 * i;
        }
        for (int t = 0; t <= steps; ++t) {
            auto& f = plan[t];
            const int count = t && history == "vary" ? (t - 1) % slots + 1 : slots;
            f.score_shape = {count, vocab};
            f.sample_shape = {count};
            f.logits = {scores.data + rows * vocab, DType::F32, f.score_shape, gpu};
            f.samples = {samples.data + rows, DType::I32, f.sample_shape, gpu};
            for (int lane = 0; lane < count; ++lane) {
                const int i = (t + (t % 2 ? slots - lane : lane)) % slots;
                const int length = t ? 1 : (fixed ? fixed : lengths[i % lengths.size()]);
                f.batch.seq_ids.push_back(101 + i);
                f.batch.token_positions.push_back(pos[i]);
                f.batch.scheduled_len.push_back(length);
                f.batch.is_prefill.push_back(t == 0);
                f.batch.sample_logits.push_back(1);
                f.lengths[lane] = length;
                f.ids[lane] = {next[i], DType::I32, {&f.lengths[lane], 1}, gpu};
                f.scores[lane] = {scores.data + rows * vocab, DType::F32, row_shape, gpu};
                next[i] = samples.data + rows++;
                pos[i] += length;
                require(pos[i] < capacity, "context overflow");
            }
        }
        actual.resize(rows * vocab);
        reference.resize(actual.size());
        tokens.resize(rows);
        check(cudaMemcpyAsync(prompt.data, seed.data(), seed.size() * sizeof(TokenId), cudaMemcpyHostToDevice, stream));
        check(cudaStreamSynchronize(stream));
    }
    Workload(const Workload&) = delete;
    std::size_t decode_rows() const { return rows - slots; }
    std::size_t sampled_rows() const { return plan[profile::step].batch.seq_ids.size(); }
#ifdef LEAF_FROZEN_COMPARE
    void send_reference() const {
        std::cout.write(reinterpret_cast<const char*>(actual.data()), actual.size() * sizeof(float));
        std::cout.write(reinterpret_cast<const char*>(tokens.data()), tokens.size() * sizeof(TokenId));
    }
#endif
    Result run(auto& engine, bool graph, bool first, profile::Recorder* recorder = nullptr) {
        for (int i = 0; i < slots; ++i) engine.prepare_sequence(101 + i, capacity);
        check(cudaMemsetAsync(scores.data, 0xff, actual.size() * sizeof(float), stream));
        check(cudaMemsetAsync(samples.data, 0xff, rows * sizeof(TokenId), stream));
        const auto submit = [&](Step& f, bool replay) {
            const auto count = f.batch.seq_ids.size();
            const auto path = engine.forward_batch(f.batch, {f.ids.data(), count}, {f.scores.data(), count});
            require(path == (replay ? Graph::Path::Replay : Graph::Path::Eager), "unexpected batch path");
            if constexpr (profile::enabled) if (profile::active) profile::active->before_sample();
            cuda::greedy(f.logits, f.samples, stream);
        };
        submit(plan[0], false);
        engine.synchronize();
        Result result;
        {
            trace::Scope trace_scope(result.calls);
            const auto begin = Clock::now();
            check(cudaEventRecord(start.value, stream));
            for (int i = 1; i <= steps; ++i) {
                if constexpr (profile::enabled) {
                    if (i == profile::step) recorder->begin(graph, sampled_rows());
                }
#ifdef LEAF_BATCH_GRAPH
                const auto before = result.calls.graphs;
                submit(plan[i], true);
                require(result.calls.graphs == before + (graph ? plan[i].batch.seq_ids.size() : 1),
                        "wrong successful launch count for this step");
#else
                submit(plan[i], graph);
#endif
                if constexpr (profile::enabled) {
                    if (i == profile::step) recorder->finish();
                }
            }
            check(cudaEventRecord(stop.value, stream));
            const auto queued = Clock::now();
            engine.synchronize();
            const auto end = Clock::now();
            result.submit_ms = Ms(queued - begin).count();
            result.wait_ms = Ms(end - queued).count();
            result.wall_ms = Ms(end - begin).count();
        }
        check(cudaEventElapsedTime(&result.event_ms, start.value, stop.value));
        const auto& calls = result.calls;
        require(calls.allocs == 0 && calls.syncs == 1, "decode allocated or synchronized internally");
#ifdef LEAF_BATCH_GRAPH
        const auto launches = graph ? decode_rows() : steps;
        require(calls.graphs == launches && calls.gemms == 0 && calls.kernels == launches + steps &&
                calls.copies == decode_rows() && calls.bytes == decode_rows() * vocab * sizeof(float),
                "unexpected graph, staging, sampling or copy coverage");
#else
        require(calls.graphs == (graph ? decode_rows() : 0), "expected D116 serial graph launches");
#ifdef LEAF_BATCH_PROJECTION
        if (graph) {
            require(!calls.gemms && !calls.projections, "serial graph submitted eager projections");
        } else {
            std::size_t singles = 0, largest = 0;
            for (int i = 1; i <= steps; ++i) {
                const auto count = plan[i].batch.seq_ids.size();
                singles += count == 1;
                largest = std::max(largest, count);
            }
            require(calls.projections == 196 * (steps - singles) && calls.heads == steps &&
                    calls.head_rows == decode_rows() && calls.max_rows == largest &&
                    calls.gemms == steps + singles * (trace::single_gemms - 1) &&
                    calls.single_row == singles * trace::single_gemms,
                    "incorrect batched projection or LM head coverage");
        }
#else
        require(graph ? calls.gemms == 0 : (calls.max_rows == 1 && calls.heads == decode_rows() &&
                calls.single_row == calls.gemms), "unexpected D116 GEMM shape or missing instrumentation");
#endif
#endif
        require(calls.kernels >= steps && result.wall_ms > 0 && result.event_ms > 0, "incomplete timing");
        check(cudaMemcpyAsync(actual.data(), scores.data, actual.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        check(cudaMemcpyAsync(tokens.data(), samples.data, rows * sizeof(TokenId), cudaMemcpyDeviceToHost, stream));
        engine.synchronize();
        for (std::size_t r = 0; r < rows; ++r) {
            const float* z = actual.data() + r * vocab;
            require(std::all_of(z, z + vocab, [](float x){ return std::isfinite(x); }), "nonfinite output");
            require(std::max_element(z, z + vocab) - z == tokens[r], "greedy mismatch");
        }
        if (first) reference = actual;
        else require(std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)) == 0,
                     "candidate and reference logits differ");
        for (int i = slots; i-- > 0;) engine.release_sequence(101 + i);
        return result;
    }
};

void report(int n, std::string_view history, int pair, int first, int mode, std::size_t rows, const Result& r) {
    const auto& t = r.calls;
    std::cout << n << ',' << history << ',' << pair << ',' << first << ',' << mode << ',' << steps << ',' << rows
              << ',' << t.graphs << ',' << t.gemms << ',' << t.single_row << ',' << t.max_rows << ',' << t.heads
#ifdef LEAF_QUANT_GRAPH_TRACE
              << ',' << (mode ? 0 : trace::captured)
#elif defined(LEAF_BATCH_PROJECTION)
              << ',' << t.projections << ',' << t.head_rows
#endif
              << ',' << t.kernels << ',' << t.copies << ',' << t.bytes << ',' << t.allocs << ',' << t.syncs
              << ',' << r.submit_ms << ',' << r.wait_ms << ',' << r.event_ms << ',' << r.wall_ms
              << ',' << 1000.0 * rows / r.wall_ms << '\n';
}

[[maybe_unused]] void diagnose(Workload& workload, Graph& eager, Graph& graph, int n, std::string_view history,
              cudaStream_t stream, int rounds) {
    profile::Recorder recorder(stream, n);
    std::cout << std::fixed << std::setprecision(6)
              << "batch,history,pair,first,mode,detail_first,step,active,rows,launches,gemms,"
                 "plain_window_ms,marked_window_ms,plain_step_us,marked_step_us,host_graph_us";
    for (auto name : profile::names) std::cout << ',' << name << "_us";
    for (int i = 0; i < profile::layers; ++i) std::cout << ",layer" << i << "_us";
    std::cout << '\n';
    for (int pair = -warmups; pair < rounds; ++pair) {
        const int first = (pair + warmups) % 2;
        bool reference = true;
        for (const int mode : {first, 1 - first}) {
            const int detail_first = ((pair + warmups) / 2 + mode) % 2;
            std::array<profile::Sample, 2> samples{};
            std::array<Result, 2> runs{};
            for (const int detail : {detail_first, 1 - detail_first}) {
                recorder.arm(detail != 0);
                runs[detail] = workload.run(mode ? graph : eager, mode != 0, reference, &recorder);
                reference = false;
                samples[detail] = recorder.collect();
            }
            const auto& marked = samples[1];
            std::cout << n << ',' << history << ',' << pair << ',' << first << ',' << mode << ',' << detail_first
                      << ',' << profile::step << ',' << workload.sampled_rows() << ',' << workload.decode_rows()
                      << ',' << runs[1].calls.graphs << ',' << runs[1].calls.gemms
                      << ',' << runs[0].wall_ms << ',' << runs[1].wall_ms
                      << ',' << samples[0].total_us << ',' << marked.total_us << ',' << marked.host_graph_us;
            for (double value : marked.us) std::cout << ',' << value;
            for (double value : marked.layer_us) std::cout << ',' << value;
            std::cout << '\n';
        }
    }
}
} // namespace

int main(int argc, char** argv) {
#if defined(LEAF_BATCH_W8) || defined(LEAF_BATCH_W4)
    if (argc != 6) {
        std::cerr << "usage: " << argv[0] << " MODEL_DIR BATCH HISTORY PAIRS QUANT_WEIGHTS\n";
#else
    if (argc != 4 && argc != 5) {
        std::cerr << "usage: " << argv[0] << " MODEL_DIR BATCH(1..8) 6|128|512|2016|mixed|vary [PAIRS(1..100)]\n";
#endif
        return 2;
    }
    try {
        const auto n = number(argv[2], 1, max_batch);
        const std::string_view history(argv[3]);
        const int fixed = history == "mixed" || history == "vary" ? 0 : number(history, 1, capacity);
        if (fixed && std::ranges::find(lengths, fixed) == lengths.end())
            throw std::invalid_argument("unsupported history length");
        const int rounds = argc >= 5 ? number(argv[4], 1, 100) : 8;
        check(cudaSetDevice(0));
#ifdef LEAF_FROZEN_COMPARE
        const auto initial = resource::device_used();
#endif
        Stream stream;
        const std::filesystem::path dir(argv[1]);
        const auto c = load_qwen3_config(dir);
        require(c.vocab_size == 151936 && c.hidden_size == 1024, "expected Qwen3-0.6B");
#if defined(LEAF_BATCH_W8) || defined(LEAF_BATCH_W4)
#ifdef LEAF_BATCH_W4
        const MappedW4ModelWeights src(argv[5], c);
        if (!src.weights().ls3) throw std::invalid_argument("batch benchmark requires W4-LS3");
#else
        const MappedW8ModelWeights src(argv[5], c);
#endif
        const CudaQuantWeights weights(src.weights(), 0, stream.value);
#else
        const MappedModelWeights src(dir / "model.safetensors", c);
        const CudaModelWeights weights(src.weights(), 0, stream.value);
#endif
#ifdef LEAF_FROZEN_COMPARE
        const auto weight_bytes = resource::memory.used;
        const auto loaded = resource::device_used();
#endif
        Workload workload(stream.value, n, c.vocab_size, history, fixed);
#ifdef LEAF_FROZEN_COMPARE
        // Compile this same translation unit twice. Do not link incompatible
        // versions of the runtime or share a CUDA context between revisions.
#ifdef LEAF_FROZEN_D116
        constexpr bool serial = true;
        constexpr auto mode = Graph::PositionMode::Dynamic;
#else
        constexpr bool serial = false;
        constexpr auto mode = Graph::PositionMode::Batched;
#endif
        const auto before = resource::memory.used;
        const auto begin = Clock::now();
        Graph bound(c, weights.weights(), stream.value, n, capacity, {}, CudaAttentionMode::FlashFast, mode);
        bound.synchronize();
        const auto setup = Ms(Clock::now() - begin).count();
        const auto ready = resource::device_used();
        const auto& memory = resource::memory;
        const auto live = memory.used;
        const auto allocs = memory.allocations, frees = memory.frees;
        const std::size_t expected = serial || n == 1 ? 2 : n == 2 ? 3 : n <= 4 ? 4 : 5;
        require(bound.graph_count() == expected && !memory.invalid && before > weight_bytes && live > before,
                "unexpected graph setup or allocation tracking");
        std::cout << std::fixed << std::setprecision(7) << "ready," << serial << ',' << n << ',' << history
                  << ',' << bound.graph_count() << ',' << setup << ',' << weight_bytes << ',' << before - weight_bytes
                  << ',' << live - before << ',' << initial << ',' << loaded << ',' << ready << std::endl;
        for (int pair = -warmups; pair < rounds; ++pair) {
            int command = 0;
            if (!(std::cin >> command)) throw std::runtime_error("missing worker command");
            const bool standalone = pair == -warmups && command == -3;
            require(standalone || command == pair, "out-of-order worker command");
            const auto result = workload.run(bound, serial, pair == -warmups);
            require(!memory.invalid && memory.used == live && memory.allocations == allocs && memory.frees == frees,
                    "forward changed device storage");
            if (standalone) {
                std::cout << "memory," << memory.peak << ',' << memory.used << ',' << resource::device_used();
                for (const auto& e : memory.live) if (e.ptr) std::cout << ',' << e.bytes;
                std::cout << std::endl;
                return 0;
            }
            report(n, history, pair, (pair + warmups) % 2, serial, workload.decode_rows(), result);
            // The first window crosses the process boundary byte for byte.
            // All later windows are checked against that same reference above.
            if (pair == -warmups) workload.send_reference();
            std::cout.flush();
            require(std::cout.good(), "worker output failed");
        }
#else
#ifdef LEAF_BATCH_GRAPH
        const std::size_t expected = n == 1 ? 2 : n == 2 ? 3 : n <= 4 ? 4 : 5;
#ifdef LEAF_QUANT_GRAPH_TRACE
        trace::binding = true;
        Graph candidate(c, weights, stream.value, n, capacity, Graph::PositionMode::Batched);
        trace::binding = false;
        require(!trace::wrong_shape && trace::captured == (expected - 2) * 196,
                "missing direct quantized projections in graph capture");
#else
        Graph candidate(c, weights.weights(), stream.value, n, capacity, {}, CudaAttentionMode::FlashFast,
                        Graph::PositionMode::Batched);
#endif
        require(candidate.graph_count() == expected, "missing batch graph bucket");
#elif defined(LEAF_BATCH_PROJECTION)
        Projection candidate(c, weights.weights(), stream.value, n);
#else
        Graph candidate(c, weights.weights(), stream.value, n, capacity, {}, CudaAttentionMode::FlashFast);
#endif
#if defined(LEAF_BATCH_W8) || defined(LEAF_BATCH_W4)
        Graph graph(c, weights, stream.value, n, capacity);
#else
        Graph graph(c, weights.weights(), stream.value, n, capacity, {}, CudaAttentionMode::FlashFast,
                    Graph::PositionMode::Dynamic);
#endif
        require(graph.graph_count() == 2, "D116 graph coverage changed");
#if !defined(LEAF_BATCH_PROJECTION) && !defined(LEAF_BATCH_GRAPH)
        require(!candidate.graph_count(), "expected an empty-bucket reference");
        if constexpr (profile::enabled) {
            diagnose(workload, candidate, graph, n, history, stream.value, rounds);
            return 0;
        }
#endif
        std::cout << std::fixed << std::setprecision(7)
                  << "batch,history,pair,first,mode,steps,rows,launches,gemms,gemm_n1,max_n,heads,"
#if defined(LEAF_QUANT_GRAPH_TRACE) && defined(LEAF_BATCH_W4)
                     "w4_ls3_captured,"
#elif defined(LEAF_QUANT_GRAPH_TRACE)
                     "w8_captured,"
#elif defined(LEAF_BATCH_W4)
                     "w4_ls3_projections,head_rows,"
#elif defined(LEAF_BATCH_W8)
                     "w8_projections,head_rows,"
#elif defined(LEAF_BATCH_PROJECTION)
                     "projections,head_rows,"
#endif
                     "kernels,"
                     "d2d,d2d_bytes,allocs,syncs,submit_ms,wait_ms,event_ms,wall_ms,tok_s\n";
        for (int pair = -warmups; pair < rounds; ++pair) {
            const int first = (pair + warmups) % 2;
            std::array<Result, 2> result{};
            for (int mode : {first, 1 - first}) {
                if (mode) result[mode] = workload.run(graph, true, mode == first);
                else result[mode] = workload.run(candidate, false, mode == first);
            }
            for (int mode : {first, 1 - first})
                report(n, history, pair, first, mode, workload.decode_rows(), result[mode]);
        }
#endif
        return 0;
    } catch (const std::invalid_argument& e) {
        std::cerr << e.what() << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
