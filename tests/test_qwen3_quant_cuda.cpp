#include "engine_cuda.h"
#include "executor_graph.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

#ifdef LEAF_TRACE_QUANT_GRAPH
// Monitor only the executor under test, not the independent reference pool.
namespace trace {
std::size_t expected_bytes = 0, allocations = 0, launches = 0;
const std::byte* pool = nullptr;
cudaGraphExec_t last = nullptr;
}
extern "C" cudaError_t __real_cudaMalloc(void**, std::size_t);
extern "C" cudaError_t __wrap_cudaMalloc(void** ptr, std::size_t bytes) {
    const auto rc = __real_cudaMalloc(ptr, bytes);
    if (rc == cudaSuccess) {
        ++trace::allocations;
        if (bytes == trace::expected_bytes) trace::pool = static_cast<const std::byte*>(*ptr);
    }
    return rc;
}
extern "C" cudaError_t __real_cudaGraphLaunch(cudaGraphExec_t, cudaStream_t);
extern "C" cudaError_t __wrap_cudaGraphLaunch(cudaGraphExec_t graph, cudaStream_t stream) {
    const auto rc = __real_cudaGraphLaunch(graph, stream);
    if (rc == cudaSuccess) {
        ++trace::launches;
        trace::last = graph;
    }
    return rc;
}
#endif

namespace {
using namespace leaf;
constexpr Device gpu{Backend::CUDA, 0};
constexpr int capacity = Qwen3Config::context_limit;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
void require(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}
struct Buffer {
    void* data{};
    explicit Buffer(std::size_t bytes) { check(cudaMalloc(&data, bytes)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
};
struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() { cudaStreamDestroy(value); }
};

// The target is the next *text* token, not a prediction from either model.
struct Metrics {
    std::size_t rows = 0, match = 0, values = 0;
    double squared = 0, maximum = 0, nll_base = 0, nll_quant = 0, kl = 0;

    void add(std::span<const float> a, std::span<const float> b, TokenId target) {
        require(!a.empty() && a.size() == b.size() && target >= 0 &&
                static_cast<std::size_t>(target) < a.size(), "invalid reference row");
        const auto i = std::max_element(a.begin(), a.end()) - a.begin();
        const auto j = std::max_element(b.begin(), b.end()) - b.begin();
        double sa = 0, sb = 0, delta = 0;
        for (std::size_t t = 0; t < a.size(); ++t) {
            const double x = a[t], y = b[t];
            const double w = std::exp(x - a[i]);
            sa += w;
            sb += std::exp(y - b[j]);
            delta += w * (x - y);
            squared += (x - y) * (x - y);
            maximum = std::max(maximum, std::abs(x - y));
        }
        const auto za = a[i] + std::log(sa), zb = b[j] + std::log(sb);
        nll_base += za - a[target];
        nll_quant += zb - b[target];
        kl += delta / sa + zb - za;
        ++rows;
        match += i == j;
        values += a.size();
    }
    bool verify(const char* label, bool w4) const {
        require(rows && std::isfinite(squared + nll_base + nll_quant + kl), "invalid metrics");
        std::cout << label << " rows=" << rows << " top1_equal=" << match << " max_abs=" << maximum
                  << " rmse=" << std::sqrt(squared / values) << " mean_kl=" << kl / rows
                  << " mean_nll=" << nll_base / rows << " -> " << nll_quant / rows << '\n';
        // Regression limits on the local Qwen3-0.6B fixtures, not a general quality guarantee.
        return match * 10 >= rows * (w4 ? 7 : 9) && kl / rows <= (w4 ? 0.35 : 0.02) &&
               (nll_quant - nll_base) / rows <= (w4 ? 0.25 : 0.05) &&
               std::sqrt(squared / values) <= (w4 ? 1.25 : 0.25);
    }
};

struct Output {
    std::vector<float> scores;
    std::vector<TokenId> greedy;
};

struct Trial {
    cudaStream_t s;
    int vocab;
    KVCacheCuda kv;
    Buffer input{capacity * sizeof(TokenId)}, logits, sampled{32 * sizeof(TokenId)};

    Trial(const Qwen3Config& c, cudaStream_t stream)
        : s(stream), vocab(c.vocab_size), kv(c.num_hidden_layers, c.num_key_value_heads, c.head_dim,
          1, capacity, DType::BF16, 0, s), logits(32 * vocab * sizeof(float)) {}

    template<class Forward>
    Output submit(std::span<const TokenId> history, int prefix, int rows, Forward forward) {
        const int written = prefix + rows - 1;
        require(prefix > 0 && rows > 0 && rows <= 32 && written <= capacity &&
                history.size() >= static_cast<std::size_t>(written), "bad teacher-forcing window");
        Output out{std::vector<float>(rows * vocab), std::vector<TokenId>(rows)};
        try {
            check(cudaMemcpyAsync(input.data, history.data(), written * sizeof(TokenId), cudaMemcpyHostToDevice, s));
            check(cudaMemsetAsync(logits.data, 0xff, out.scores.size() * sizeof(float), s));
            check(cudaMemsetAsync(sampled.data, 0xff, rows * sizeof(TokenId), s));
            for (int step = 0; step < rows; ++step) {
                const int pos = step ? prefix + step - 1 : 0;
                const std::int64_t xs[]{step ? 1 : prefix}, ys[]{1, vocab}, one[]{1};
                Tensor x{static_cast<TokenId*>(input.data) + pos, DType::I32, xs, gpu};
                Tensor y{static_cast<float*>(logits.data) + step * vocab, DType::F32, ys, gpu};
                Tensor token{static_cast<TokenId*>(sampled.data) + step, DType::I32, one, gpu};
                forward(pos, x, y);
                cuda::greedy(y, token, s);
            }
            check(cudaMemcpyAsync(out.scores.data(), logits.data, out.scores.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
            check(cudaMemcpyAsync(out.greedy.data(), sampled.data, rows * sizeof(TokenId), cudaMemcpyDeviceToHost, s));
            check(cudaStreamSynchronize(s));
        } catch (...) {
            cudaStreamSynchronize(s);
            throw;
        }
        require(std::ranges::all_of(out.scores, [](float x) { return std::isfinite(x); }), "nonfinite logit");
        for (int step = 0; step < rows; ++step) {
            auto begin = out.scores.begin() + step * vocab;
            require(std::max_element(begin, begin + vocab) - begin == out.greedy[step], "GPU greedy mismatch");
        }
        return out;
    }

#ifdef LEAF_ENABLE_CUDA_GRAPH
    using Graph = CudaQwen3GraphExecutor;
    std::unique_ptr<Graph> graph;
    std::size_t windows = 0, compared = 0, replayed = 0;
#ifdef LEAF_TRACE_QUANT_GRAPH
    std::array<cudaGraphExec_t, 2> handles{};
#endif
    void enable_replay(const Qwen3Config& cfg, const CudaQuantWeights& weights) {
#ifdef LEAF_TRACE_QUANT_GRAPH
        trace::expected_bytes = 2 * kv.layers() * 2 * capacity * kv.kv_heads() * kv.head_dim() * 2;
#endif
        graph = std::make_unique<Graph>(cfg, weights, s, 2, capacity);
#ifdef LEAF_TRACE_QUANT_GRAPH
        trace::expected_bytes = 0;
        require(trace::pool != nullptr, "graph KV pool missing");
#endif
        require(graph->graph_count() == 2, "expected two dynamic decode graphs");
    }
    void compare_replay(std::span<const TokenId> history, int prefix, int rows, const Output& reference) {
        // Hold a distinct sequence in slot zero on alternate runs. The same
        // logical ID must work in both slots, including the last write at 2047.
        if (windows % 2) graph->prepare_sequence(0, capacity);
        graph->prepare_sequence(1, capacity);
        Batch batch;
        batch.seq_ids = {1}; batch.token_positions = {0}; batch.is_prefill = {1};
        batch.scheduled_len = {prefix}; batch.sample_logits = {1};
#ifdef LEAF_TRACE_QUANT_GRAPH
        const auto allocated = trace::allocations;
#endif
        const auto result = submit(history, prefix, rows, [&](Pos pos, const Tensor& x, Tensor& y) {
            batch.token_positions[0] = pos;
            batch.is_prefill[0] = pos == 0;
            batch.scheduled_len[0] = pos ? 1 : prefix;
#ifdef LEAF_TRACE_QUANT_GRAPH
            const auto launches = trace::launches;
#endif
            const auto path = graph->forward_batch(batch, {&x, 1}, {&y, 1});
            require(path == (pos ? Graph::Path::Replay : Graph::Path::Eager), "quantized graph fallback mismatch");
#ifdef LEAF_TRACE_QUANT_GRAPH
            require(trace::launches == launches + (pos != 0), "missing or unexpected quantized launch");
            if (pos) {
                auto& handle = handles[pos + 1 >= cuda::flash_split_min_kv];
                if (!handle) handle = trace::last;
                require(handle == trace::last, "graph handle changed");
            }
#endif
            replayed += pos != 0;
        });
        graph->synchronize();
        require(result.greedy == reference.greedy &&
                std::memcmp(result.scores.data(), reference.scores.data(), result.scores.size() * sizeof(float)) == 0,
                "quantized graph/eager full logits or greedy mismatch");
#ifdef LEAF_TRACE_QUANT_GRAPH
        require(trace::allocations == allocated, "device allocation during replay");
#endif
        compared += rows;
    }
#endif

    template<class Executor>
    Output run(Executor& ex, std::span<const TokenId> history, int prefix, int rows, bool replay = false) {
        kv.prepare_sequence(1, capacity);
        auto out = submit(history, prefix, rows, [&](Pos pos, const Tensor& x, Tensor& y) {
            ex.forward_tokens(1, pos, x, y);
        });
        const int written = prefix + rows - 1;
#ifdef LEAF_ENABLE_CUDA_GRAPH
        if (replay) compare_replay(history, prefix, rows, out);
#else
        require(!replay, "Graph disabled");
#endif
        const auto* provider = kv.device_prefix();
        const auto count = written * kv.kv_heads() * kv.head_dim();
        std::vector<std::uint16_t> host(count);
#ifdef LEAF_TRACE_QUANT_GRAPH
        std::vector<std::uint16_t> actual(replay ? count : 0);
#endif
        for (std::size_t l = 0; l < kv.layers(); ++l) {
            const auto view = provider->view(l, 1, written);
            require(view.dtype == DType::BF16 && view.kv_len == written &&
                    kv.layer(l).num_blocks(1) == (written + 15U) / 16, "bad KV layout or length");
            bool refused = false;
            try { (void)provider->view(l, 1, written + 1); }
            catch (const std::invalid_argument&) { refused = true; }
            require(refused, "stale KV tail");
            for (auto* buffer : {view.keys, view.values}) {
                check(cudaMemcpyAsync(host.data(), buffer, count * sizeof(host[0]), cudaMemcpyDeviceToHost, s));
                check(cudaStreamSynchronize(s));
                require(std::ranges::all_of(host, [](auto v) { return (v & 0x7f80U) != 0x7f80U; }), "nonfinite KV");
#ifdef LEAF_TRACE_QUANT_GRAPH
                if (replay) {
                    const auto plane = ((windows % 2) * kv.layers() + l) * 2 + (buffer == view.values);
                    const auto offset = plane * capacity * kv.kv_heads() * kv.head_dim() * sizeof(actual[0]);
                    check(cudaMemcpyAsync(actual.data(), trace::pool + offset, count * sizeof(actual[0]),
                                          cudaMemcpyDeviceToHost, s));
                    check(cudaStreamSynchronize(s));
                    require(host == actual, "quantized graph/eager KV mismatch");
                }
#endif
            }
        }
#ifdef LEAF_ENABLE_CUDA_GRAPH
        if (replay) {
            graph->release_sequence(1);
            if (windows % 2) graph->release_sequence(0);
            ++windows;
        }
#endif
        kv.release_sequence(1);
        return out;
    }
};

constexpr std::array<std::string_view, 8> texts{
    "At the end of the afternoon, the library was almost empty. A student put the last book on the shelf and walked home through the park.",
    "A packet contains a header and a payload. The receiver checks the length before reading the payload and sends an acknowledgement when it is done.",
    "The first train leaves at eight in the morning. The trip takes forty minutes, so the passengers will arrive before nine o'clock.",
    "Water freezes at zero degrees Celsius under normal atmospheric pressure. As the temperature rises, ice melts and changes back into liquid water.",
    "The function takes a sorted list and a target value. It compares the middle element with the target, then searches one half of the list.",
    "To make a simple loaf of bread, mix flour with water, salt, and yeast. Cover the dough and let it rise until it doubles in size.",
    "A triangle has three sides and three angles. In a flat plane the sum of the interior angles is one hundred and eighty degrees.",
    "Before opening the shop, Maria checked the lights and counted the coins in the drawer. She wrote the total in a small notebook."
};

constexpr std::array<std::string_view, 6> chinese{
    "周末的早晨，图书馆刚刚开门。小林把借来的书放到还书台上，又到二楼找了一本地图集。",
    "一辆列车上午九点从甲站出发，经过四十五分钟到达乙站。乘客下车后可以在站内换乘地铁。",
    "遇到一段很长的文字时，先读标题和每段的第一句话，通常可以帮助我们了解文章的主要内容。",
    "把新鲜的番茄切成小块，鸡蛋打散后加少许盐。油热以后先炒鸡蛋，盛出后再放番茄。",
    "如果两个线程同时修改同一个变量，程序的结果可能取决于它们的执行顺序。可以使用互斥锁保护共享数据。",
    "山脚下的小村庄有一条清澈的河。每到春天，河岸边的柳树就会抽出嫩绿的新芽。"
};

template<bool W4>
bool evaluate(const Qwen3Config& cfg, const Tokenizer& tok, const DeviceModelWeights& bf,
              const CudaQuantWeights& owner, cudaStream_t stream, bool replay) {
    const auto& weights = owner.weights();
    using Executor = std::conditional_t<W4, CudaQwen3W4Executor, CudaQwen3W8Executor>;
    using Other = std::conditional_t<W4, CudaQwen3W8Executor, CudaQwen3W4Executor>;
    Trial trial(cfg, stream);
    cuda::BlasContext base(stream);
    cuda::QuantBlasContext quant(stream);
    CudaQwen3FastFlashExecutor a(cfg, bf, trial.kv, base);
    bool refused = false;
    try { Other wrong(cfg, weights, trial.kv, quant); }
    catch (const std::invalid_argument&) { refused = true; }
    require(refused, "executor accepted wrong quantized format");
    Executor b(cfg, weights, trial.kv, quant);
#ifdef LEAF_ENABLE_CUDA_GRAPH
    if (replay) trial.enable_replay(cfg, owner);
#endif
    Metrics natural, zh, repeated;
    const auto compare = [&](const std::vector<TokenId>& history, int prefix, int rows, Metrics& metrics) {
        const auto x = trial.run(a, history, prefix, rows);
        const auto y = trial.run(b, history, prefix, rows, replay);
        for (int i = 0; i < rows; ++i) {
            const auto offset = i * trial.vocab;
            metrics.add(std::span(x.scores).subspan(offset, trial.vocab),
                        std::span(y.scores).subspan(offset, trial.vocab), history.at(prefix + i));
        }
    };
    for (const auto text : texts) {
        const auto history = tok.encode(text);
        require(history.size() > 8, "text too short");
        compare(history, 8, static_cast<int>(std::min<std::size_t>(32, history.size() - 8)), natural);
    }
    const bool english_ok = natural.verify("natural", W4);
    for (const auto text : chinese) {
        const auto history = tok.encode(text);
        require(history.size() > 8, "Chinese text too short");
        compare(history, 8, static_cast<int>(std::min<std::size_t>(32, history.size() - 8)), zh);
    }
    const bool chinese_ok = zh.verify("zh", W4);
    std::vector<TokenId> history(capacity + 1);
    for (int i = 0; i <= capacity; ++i) history[i] = i % 2 ? 13 : 9707;
    for (int prefix : {128, 511, 512, 513, 2016, 2048})
        compare(history, prefix, prefix == capacity ? 1 : 32, repeated);
    const bool repeat_ok = repeated.verify("repeat", W4) && repeated.match == repeated.rows;
#ifdef LEAF_ENABLE_CUDA_GRAPH
    if (replay) {
        // Additional parity rows do not enter the established quality metrics.
        for (int n : {1, 254, 2047}) (void)trial.run(b, history, n, n == 2047 ? 2 : 4, true);
#ifdef LEAF_TRACE_QUANT_GRAPH
        require(trial.handles[0] && trial.handles[1] && trial.handles[0] != trial.handles[1] &&
                trace::launches == trial.replayed, "graph coverage mismatch");
#endif
        std::cout << "graph windows=" << trial.windows << " exact_rows=" << trial.compared
                  << " replays=" << trial.replayed << '\n';
    }
#endif
    return english_ok && chinese_ok && repeat_ok;
}

template<bool W4>
void generate(const Qwen3Config& cfg, const Tokenizer& tok, const DeviceModelWeights& bf,
              const CudaQuantWeights& weights) {
    using Engine = std::conditional_t<W4, CudaQwen3W4Engine, CudaQwen3W8Engine>;
    CudaQwen3FastFlashEngine a(cfg, bf, tok);
    Engine b(cfg, weights);
    Engine chunked(cfg, weights, 1, 8, true);
    std::size_t matches = 0;
    for (std::size_t i = 0; i < texts.size() + chinese.size(); ++i) {
        auto prompt = tok.encode(i < texts.size() ? texts[i] : chinese[i - texts.size()]);
        prompt.resize(8);
        const std::array<Request, 1> requests{{{1, prompt, 16}}};
        const auto x = a.generate_batch(requests).at(0);
        const auto y = b.generate_batch(requests).at(0);
        require(!x.empty() && !y.empty() && b.generate_batch(requests).at(0) == y, "nonrepeatable generation");
        const auto first = std::mismatch(x.begin(), x.end(), y.begin(), y.end()).first - x.begin();
        matches += x == y;
        std::cout << "text=" << i << " lengths=" << x.size() << '/' << y.size() << " common_prefix=" << first << '\n';
    }
    std::cout << "identical continuations=" << matches << '/' << texts.size() + chinese.size() << '\n';
    // A one-token prompt exercises GEMV even at step zero. Divergence from
    // BF16 is observable, but must not be a condition for passing this test.
    const std::array<Request, 1> singleton{{{1, {9707}, 5}}};
    const auto x = a.generate_batch(singleton).at(0);
    const auto y = b.generate_batch(singleton).at(0);
    require(!x.empty() && !y.empty() && b.generate_batch(singleton).at(0) == y, "unstable single-token path");
    std::cout << "single=9707 first_id=" << x.front() << '/' << y.front() << '\n';
    const std::array<Request, 1> prompt{{{1, std::vector<TokenId>(32, 9707), 4}}};
    const auto expected = chunked.generate_batch(prompt);
    require(!expected.at(0).empty() && chunked.generate_batch(prompt) == expected, "chunked KV reuse failed");
    auto invalid = prompt;
    invalid[0].prompt_tokens.back() = cfg.vocab_size;
    bool rejected = false;
    try { (void)chunked.generate_batch(invalid); }
    catch (const std::out_of_range&) { rejected = true; }
    require(rejected && chunked.generate_batch(prompt) == expected, "invalid request poisoned KV");
    const std::array<Request, 1> zero{{{1, {9707}, 0}}};
    require(b.generate_batch(zero).at(0).empty(), "zero budget generated a token");
}
} // namespace

int main(int argc, char** argv) {
    const bool replay = argc >= 4 && std::string_view(argv[argc - 1]) == "--graph";
    const bool w4 = argc - replay == 4 && std::string_view(argv[3]) == "--w4";
    if (argc - replay != 3 && !w4) return 2;
#ifndef LEAF_ENABLE_CUDA_GRAPH
    if (replay) return 2;
#endif
    try {
        check(cudaSetDevice(0));
        Stream stream;
        const std::filesystem::path dir(argv[1]);
        const auto cfg = load_qwen3_config(dir);
        const auto tok = Tokenizer::load(dir / "tokenizer.json", cfg.vocab_size);
        const MappedModelWeights host(dir / "model.safetensors", cfg);
        const CudaModelWeights bf(host.weights(), 0, stream.value);
        const auto run = [&]<bool W4>() {
            using Host = std::conditional_t<W4, MappedW4ModelWeights, MappedW8ModelWeights>;
            const Host source(argv[2], cfg);
            const CudaQuantWeights device(source.weights(), 0, stream.value);
            const bool passed = evaluate<W4>(cfg, tok, bf.weights(), device, stream.value, replay);
            generate<W4>(cfg, tok, bf.weights(), device);
            require(passed, W4 ? "W4 quality regression" : "W8 quality regression");
        };
        if (w4) run.template operator()<true>();
        else run.template operator()<false>();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
