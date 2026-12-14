#pragma once

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <vector>

// D116 FlashFast, single stream. The extra events are for attribution only;
// compare their elapsed span with the same step bracketed by just two events.
namespace profile {
#ifdef LEAF_PROFILE_BATCH
inline constexpr bool enabled = true;
#else
inline constexpr bool enabled = false;
#endif
inline constexpr int step = 8;
inline constexpr int layers = 28;

enum Part { Other, Qkv, QkRope, Append, Attention, Output, AddNorm, GateUp, Activation,
            Down, Head, Stage, Graph, CopyOut, Sampling, Parts };
inline constexpr std::array<std::string_view, Parts> names{
    "other", "qkv", "qk_rope", "append", "attention", "o_proj", "add_norm", "gate_up",
    "activation", "down", "head", "stage", "graph_body", "copy_out", "sample"};

inline void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
inline void check(cudaError_t rc) {
    if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
struct Tick {
    cudaEvent_t event{};
    Part part = Other;
    int layer = -1;
    Tick() { check(cudaEventCreate(&event)); }
    Tick(const Tick&) = delete;
    ~Tick() { cudaEventDestroy(event); }
};
struct Sample {
    double total_us{}, host_graph_us{};
    std::array<double, Parts> us{};
    std::array<double, layers> layer_us{};
};

class Recorder;
inline thread_local Recorder* active = nullptr;
class Recorder {
    using Clock = std::chrono::steady_clock;
    static constexpr int per_row = layers * 4 + 1;
    cudaStream_t stream;
    std::vector<Tick> ticks;
    std::size_t used{}, rows{}, gemms{}, copies{}, launches{};
    bool detailed{}, graph{};
    Clock::time_point host_start;
    double host_graph_us{};

    // A mark labels the interval ending at this event. All marks are on the
    // measured stream; no host readback or synchronization occurs here.
    void mark(Part part, int layer = -1) {
        require(used < ticks.size(), "too many profile boundaries");
        auto& t = ticks[used++];
        t.part = part;
        t.layer = layer;
        check(cudaEventRecord(t.event, stream));
    }
    static double elapsed(const Tick& a, const Tick& b) {
        float ms = 0;
        check(cudaEventElapsedTime(&ms, a.event, b.event));
        require(std::isfinite(ms) && ms >= 0, "invalid profile event time");
        return ms * 1000.0;
    }
public:
    Recorder(cudaStream_t s, int slots) : stream(s), ticks(3 + slots * (layers * 10 + 2)) {}
    Recorder(const Recorder&) = delete;
    ~Recorder() { if (active == this) active = nullptr; }
    void arm(bool with_detail) { detailed = with_detail; }
    void begin(bool replay, std::size_t count) {
        require(!active && count, "invalid profiled step");
        used = gemms = copies = launches = 0;
        graph = replay;
        rows = count;
        host_graph_us = 0;
        mark(Other);
        if (detailed) active = this;
    }
    void before_gemm(int m, int n, int k, cudaDataType_t output) {
        const auto op = gemms % per_row;
        const auto layer = static_cast<int>(op / 4);
        const auto part = op % 4;
        const auto head = op == layers * 4;
        constexpr int width[]{4096, 1024, 6144, 1024};
        constexpr int inner[]{1024, 2048, 1024, 3072};
        constexpr Part gap[]{Other, Attention, AddNorm, Activation};
        const auto expected = 2 * ((gemms / per_row) * layers + layer + (part != 0));
        require(!graph && gemms < rows * per_row && copies == expected && n == 1 &&
                m == (head ? 151936 : width[part]) && k == (head ? 1024 : inner[part]) &&
                output == (head ? CUDA_R_32F : CUDA_R_16BF), "unexpected D116 GEMM or KV order");
        mark(gap[part], head ? -1 : layer);
    }
    void after_gemm() {
        constexpr Part projection[]{Qkv, Output, GateUp, Down};
        const auto op = gemms++ % per_row;
        if (op == layers * 4) mark(Head);
        else mark(projection[op % 4], static_cast<int>(op / 4));
    }
    void before_copy(std::size_t bytes, cudaMemcpyKind kind, cudaStream_t s) {
        require(s == stream && kind == cudaMemcpyDeviceToDevice, "unexpected copy stream or direction");
        if (graph) {
            require(bytes == 151936 * sizeof(float) && launches == copies + 1, "unexpected graph output copy");
            mark(Other);
        } else {
            const auto layer = (copies / 2) % layers;
            require(bytes == 2048 && gemms == copies / (2 * layers) * per_row + layer * 4 + 1,
                    "unexpected K/V append");
            if (!(copies % 2)) mark(QkRope, static_cast<int>(layer));
        }
    }
    void after_copy() {
        if (graph) mark(CopyOut);
        else if (copies % 2) mark(Append, static_cast<int>((copies / 2) % layers));
        ++copies;
    }
    void before_graph(cudaStream_t s) {
        require(graph && s == stream && copies == launches && launches < rows, "unexpected graph launch");
        mark(Stage);
        host_start = Clock::now();
    }
    void after_graph() {
        host_graph_us += std::chrono::duration<double, std::micro>(Clock::now() - host_start).count();
        ++launches;
        mark(Graph);
    }
    void before_sample() {
        require(graph ? (launches == rows && copies == rows && !gemms)
                      : (gemms == rows * per_row && copies == rows * 2 * layers && !launches),
                "incomplete D116 step");
        mark(Other);
    }
    void finish() {
        active = nullptr;
        mark(Sampling);
        const auto count = detailed ? 3 + rows * (graph ? 4 : layers * 10 + 2) : 2;
        require(used == count, "incomplete event sequence");
    }
    Sample collect() const {
        Sample out;
        out.total_us = elapsed(ticks.front(), ticks[used - 1]);
        out.host_graph_us = host_graph_us;
        require(out.total_us > 0, "empty profile span");
        if (!detailed) return out;
        for (std::size_t i = 1; i < used; ++i) {
            const auto& t = ticks[i];
            const auto duration = elapsed(ticks[i - 1], t);
            out.us[t.part] += duration;
            if (t.layer >= 0) out.layer_us[t.layer] += duration;
        }
        return out;
    }
};
} // namespace profile
