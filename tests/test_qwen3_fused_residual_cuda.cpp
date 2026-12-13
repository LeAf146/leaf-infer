#include "kv_cache_paged_cuda.h"
#include "qwen3_executor_cuda.h"
#include "sampler_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace leaf;
constexpr std::size_t short_capacity = 160;
constexpr std::size_t decode_steps = 4;
constexpr std::size_t rows = 1 + decode_steps;
constexpr Device gpu{Backend::CUDA, 0};

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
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
    explicit Buffer(std::size_t n) {
        void* storage = nullptr;
        check(cudaMalloc(&storage, checked_multiply(n, sizeof(T))));
        data = static_cast<T*>(storage);
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaFree(data); }
};
struct Result {
    std::vector<float> logits;
    std::vector<BlockId> blocks{};
    std::vector<std::uint16_t> kv_snapshot{};
    std::array<TokenId, rows> generated{};
    float prefill_ms{}, decode_ms_per_step{};
};

// Run both specializations with the same stream, weights and token shapes but
// separate KV allocations. Each path consumes its own GPU greedy output.
struct Trial {
    cudaStream_t stream;
    std::size_t vocab, capacity;
    Buffer<TokenId> ids;
    Buffer<float> logits;
    Event start, first, finish;

    Trial(cudaStream_t s, std::size_t size, std::size_t limit)
        : stream(s), vocab(size), capacity(limit), ids(limit), logits(rows * vocab) {}

    template<class Executor, class Cache>
    Result run(Executor& executor, Cache& kv, std::span<const TokenId> prompt, std::size_t chunk, bool check_kv = false) {
        if (prompt.empty() || prompt.size() > capacity - rows) throw std::logic_error("invalid trial prompt");
        Result result{std::vector<float>(rows * vocab)};
        kv.prepare_sequence(1, capacity);
        try {
            check(cudaMemcpyAsync(ids.data, prompt.data(), prompt.size_bytes(), cudaMemcpyHostToDevice, stream));
            // Do not let a skipped write inherit a previous trial's correct result.
            check(cudaMemsetAsync(logits.data, 0xff, result.logits.size() * sizeof(float), stream));
            check(cudaMemsetAsync(ids.data + prompt.size(), 0xff, rows * sizeof(TokenId), stream));
            const std::int64_t one[]{1}, logit_shape[]{1, static_cast<std::int64_t>(vocab)};
            check(cudaEventRecord(start.value, stream));
            for (std::size_t step = 0; step < rows; ++step) {
                Tensor scores{logits.data + step * vocab, DType::F32, logit_shape, gpu};
                if (step == 0 && chunk != 0) {
                    for (std::size_t pos = 0; pos < prompt.size();) {
                        const auto length = std::min(chunk, prompt.size() - pos);
                        const bool final = pos + length == prompt.size();
                        const std::int64_t shape[]{static_cast<std::int64_t>(length)};
                        const std::array<Tensor, 1> inputs{Tensor{ids.data + pos, DType::I32, shape, gpu}};
                        std::array<Tensor, 1> outputs{final ? scores : Tensor{}};
                        Batch batch;
                        batch.seq_ids = {1};
                        batch.token_positions = {static_cast<Pos>(pos)};
                        batch.is_prefill = {1};
                        batch.scheduled_len = {static_cast<std::int32_t>(length)};
                        batch.sample_logits = {static_cast<std::uint8_t>(final)};
                        executor.forward_batch(batch, inputs, outputs);
                        pos += length;
                    }
                } else {
                    const auto pos = step == 0 ? 0 : prompt.size() + step - 1;
                    const std::int64_t shape[]{static_cast<std::int64_t>(step == 0 ? prompt.size() : 1)};
                    const Tensor input{ids.data + pos, DType::I32, shape, gpu};
                    executor.forward_tokens(1, static_cast<Pos>(pos), input, scores);
                }
                Tensor sampled{ids.data + prompt.size() + step, DType::I32, one, gpu};
                cuda::greedy(scores, sampled, stream);
                if (step == 0) check(cudaEventRecord(first.value, stream));
            }
            check(cudaEventRecord(finish.value, stream));
            check(cudaMemcpyAsync(result.generated.data(), ids.data + prompt.size(), rows * sizeof(TokenId),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaMemcpyAsync(result.logits.data(), logits.data, result.logits.size() * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            check(cudaEventElapsedTime(&result.prefill_ms, start.value, first.value));
            check(cudaEventElapsedTime(&result.decode_ms_per_step, first.value, finish.value));
            result.decode_ms_per_step /= decode_steps;
            if (check_kv) {
                // Validation only, outside the CUDA timing interval.
                const auto written = prompt.size() + decode_steps;
                const auto count = checked_multiply(written, checked_multiply(kv.kv_heads(), kv.head_dim()));
                result.kv_snapshot.resize(checked_multiply(kv.layers(), checked_multiply(2, count)));
                Buffer<std::uint16_t> scratch(2 * count);
                const std::int64_t shape[]{static_cast<Pos>(written), static_cast<Pos>(kv.kv_heads()), static_cast<Pos>(kv.head_dim())};
                Tensor k{scratch.data, DType::BF16, shape, gpu}, v{scratch.data + count, DType::BF16, shape, gpu};
                const auto* prefixes = kv.device_prefix();
                if (!prefixes) throw std::runtime_error("missing contiguous prefix in KV validation");
                for (std::size_t layer = 0; layer < kv.layers(); ++layer) {
                    if (kv.layer(layer).num_blocks(1) != (written + 15) / 16)
                        throw std::runtime_error("unexpected contiguous logical block count");
                    bool rejected = false;
                    try { (void)prefixes->view(layer, 1, static_cast<Pos>(written + 1)); }
                    catch (const std::invalid_argument&) { rejected = true; }
                    if (!rejected) throw std::runtime_error("layer cursor advanced beyond expected decode position");
                    kv.layer(layer).gather(1, static_cast<Pos>(written), k, v);
                    check(cudaMemcpyAsync(result.kv_snapshot.data() + 2 * layer * count, scratch.data,
                                          2 * count * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, stream));
                }
                check(cudaStreamSynchronize(stream));
            }
        } catch (...) {
            cudaStreamSynchronize(stream); // Drain before releasing borrowed host buffers.
            throw;
        }
        if constexpr (std::is_same_v<Cache, KVCachePagedCuda>) {
            result.blocks = kv.block_ids(1);
            const auto written = prompt.size() + decode_steps;
            if (kv.completed_length(1) != static_cast<Pos>(written) || result.blocks.size() != (written + 15) / 16)
                throw std::runtime_error("unexpected paged cursor or page count");
        }
        kv.release_sequence(1);
        if constexpr (std::is_same_v<Cache, KVCachePagedCuda>) {
            if (kv.free_blocks() != (capacity + 15) / 16) throw std::runtime_error("trial leaked KV pages");
        }
        return result;
    }
};

template<bool Approximate>
void compare(const Result& baseline, const Result& candidate, std::size_t vocab, bool report) {
    if (baseline.blocks != candidate.blocks) throw std::runtime_error("different physical page mappings");
    if constexpr (!Approximate) {
        if (baseline.kv_snapshot != candidate.kv_snapshot) throw std::runtime_error("different all-layer KV contents");
    }
    for (std::size_t step = 0; step < rows; ++step) {
        const auto first = baseline.logits.data() + step * vocab;
        const auto other = candidate.logits.data() + step * vocab;
        if constexpr (!Approximate) {
            // Direct pages and residual fusion each preserve their own baseline's rounding order.
            if (std::memcmp(first, other, vocab * sizeof(float)) != 0)
                throw std::runtime_error("nonidentical logits at step " + std::to_string(step));
        }
        float maximum = 0;
        double squared = 0;
        for (std::size_t i = 0; i < vocab; ++i) {
            if (!std::isfinite(first[i]) || !std::isfinite(other[i])) throw std::runtime_error("nonfinite logits");
            if constexpr (Approximate) {
                // Online softmax changes FP32 reduction order before BF16 rounding.
                const float delta = std::abs(other[i] - first[i]);
                if (delta > 0.35F + 0.01F * std::abs(first[i]))
                    throw std::runtime_error("FLASH logit mismatch at step " + std::to_string(step) +
                                             " ID=" + std::to_string(i) + " abs=" + std::to_string(delta));
                maximum = std::max(maximum, delta);
                squared += static_cast<double>(delta) * delta;
            }
        }
        const auto best = static_cast<TokenId>(std::max_element(first, first + vocab) - first);
        const auto actual = static_cast<TokenId>(std::max_element(other, other + vocab) - other);
        if (baseline.generated[step] != best || candidate.generated[step] != actual || actual != best)
            throw std::runtime_error("greedy/argmax mismatch at step " + std::to_string(step) +
                                     " baseline=" + std::to_string(best) + " candidate=" + std::to_string(actual));
        if (Approximate && report)
            std::cout << "step=" << step << " max_abs=" << maximum << " rmse=" << std::sqrt(squared / vocab)
                      << " greedy=" << best << '\n';
    }
}

// QK reduction order changes only after the first KV projection. Later layers
// must remain finite, but their BF16 caches need not be bitwise identical.
void verify_fast(const Qwen3Config& c, const DeviceModelWeights& weights, cudaStream_t stream) {
    constexpr auto capacity = Qwen3Config::context_limit;
    cuda::BlasContext blas(stream);
    KVCacheCuda kv(c.num_hidden_layers, c.num_key_value_heads, c.head_dim, 1, capacity, DType::BF16, 0, stream);
    CudaQwen3BorrowedFlashExecutor scalar(c, weights, kv, blas, capacity);
    // Keep the original attention-only comparisons exact on scalar fallbacks.
    // A missing allocation extent must disable the joined projection.
    auto separate = weights;
    for (auto& layer : separate.layers) layer.storage = {};
    CudaQwen3FastFlashExecutor fast(c, separate, kv, blas, capacity);
    // Clip the binding one byte before the end of Up. QKV is still covered,
    // but Gate/Up must fall back to two independent projections.
    auto qkv_only = weights;
    for (auto& layer : qkv_only.layers) {
        const auto& up = layer.up_proj;
        const auto offset = static_cast<const std::byte*>(up.data) - layer.storage.data();
        const auto end = offset + tensor_byte_size(up.dtype, up.shape);
        if (!end || end > layer.storage.size()) throw std::runtime_error("invalid Up weight range");
        layer.storage = layer.storage.first(end - 1);
    }
    CudaQwen3FastFlashExecutor qkv(c, qkv_only, kv, blas, capacity);
    CudaQwen3FastFlashExecutor joined(c, weights, kv, blas, capacity);
    Trial trial(stream, c.vocab_size, capacity);
    std::vector<TokenId> prompt(2016);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = i % 2 ? 13 : 9707;
    const auto verify = [&](std::size_t length, std::size_t chunk) {
        const auto input = std::span<const TokenId>(prompt).first(length);
        const auto a = trial.run(scalar, kv, input, chunk, true);
        const auto b = trial.run(fast, kv, input, chunk, true);
        const auto stride = 2 * (length + decode_steps) * kv.kv_heads() * kv.head_dim();
        const auto finite = [](std::uint16_t x) { return (x & 0x7f80U) != 0x7f80U; };
        if (a.kv_snapshot.size() != stride * kv.layers() || b.kv_snapshot.size() != a.kv_snapshot.size() ||
            !std::equal(a.kv_snapshot.begin(), a.kv_snapshot.begin() + stride, b.kv_snapshot.begin()) ||
            !std::ranges::all_of(a.kv_snapshot, finite) || !std::ranges::all_of(b.kv_snapshot, finite))
            throw std::runtime_error("invalid fast FLASH KV snapshot");
        std::cout << "FLASH_FAST prompt=" << length << " chunk=" << chunk << '\n';
        // Preserve exact assertions until the first step using a different
        // reduction order. A decode step includes the key just appended.
        if (length + decode_steps < 256) {
            compare<false>(a, b, trial.vocab, false);
            return;
        }
        if (length < 512) {
            const auto exact_rows = length < 256 ? 256 - length : std::size_t{1};
            if (std::memcmp(a.logits.data(), b.logits.data(), exact_rows * trial.vocab * sizeof(float)))
                throw std::runtime_error("fast FLASH modified scalar fallback logits");
            const auto prefix = (length + exact_rows - 1) * kv.kv_heads() * kv.head_dim();
            for (std::size_t plane = 0; plane < 2 * kv.layers(); ++plane) {
                const auto offset = plane * (stride / 2);
                if (std::memcmp(a.kv_snapshot.data() + offset, b.kv_snapshot.data() + offset,
                                prefix * sizeof(std::uint16_t)))
                    throw std::runtime_error("fast FLASH modified scalar fallback KV");
            }
        }
        compare<true>(a, b, trial.vocab, true);
    };
    verify(128, 0);
    verify(253, 0); // KV lengths 253..255 scalar, 256..257 split
    verify(511, 0);
    verify(512, 0);
    verify(513, 0);
    verify(2016, 0);
    verify(1024, 512); // second chunk has a nonzero causal prefix

    for (const std::size_t n : {1U, 6U, 512U, 2016U}) {
        const auto input = std::span<const TokenId>(prompt).first(n);
        const auto a = trial.run(fast, kv, input, 0, true);
        const auto b = trial.run(joined, kv, input, 0, true);
        const auto width = kv.kv_heads() * kv.head_dim();
        const auto plane = (n + decode_steps) * width;
        const auto finite = [](std::uint16_t x) { return (x & 0x7f80U) != 0x7f80U; };
        if (a.kv_snapshot.size() != 2 * plane * kv.layers() || a.kv_snapshot.size() != b.kv_snapshot.size() ||
            !std::ranges::all_of(a.kv_snapshot, finite) || !std::ranges::all_of(b.kv_snapshot, finite))
            throw std::runtime_error("invalid joined-projection KV snapshot");
        if (n > 1) {
            if (std::memcmp(a.logits.data(), b.logits.data(), trial.vocab * sizeof(float)))
                throw std::runtime_error("joined decode changed prefill logits");
            for (std::size_t i = 0; i < 2 * kv.layers(); ++i)
                if (std::memcmp(a.kv_snapshot.data() + i * plane, b.kv_snapshot.data() + i * plane,
                                n * width * sizeof(std::uint16_t)))
                    throw std::runtime_error("joined decode changed prefill KV");
        }
        std::cout << "joined projection prompt=" << n << '\n';
        compare<true>(a, b, trial.vocab, true);
        // Isolate the MLP change from the different QKV reduction order.
        const auto qkv_result = trial.run(qkv, kv, input, 0, true);
        if (qkv_result.kv_snapshot.size() != b.kv_snapshot.size() ||
            !std::ranges::all_of(qkv_result.kv_snapshot, finite) ||
            !std::equal(qkv_result.kv_snapshot.begin(), qkv_result.kv_snapshot.begin() + 2 * plane,
                        b.kv_snapshot.begin()))
            throw std::runtime_error("joined Gate/Up changed first-layer KV");
        compare<true>(a, qkv_result, trial.vocab, false);
        compare<true>(qkv_result, b, trial.vocab, false);
    }
}

enum class Comparison { Residual, Flash, FlashPaged, FlashBorrowed };

template<Comparison Mode>
void exercise(const Qwen3Config& config, const DeviceModelWeights& weights, const Tokenizer& tokenizer,
              cudaStream_t stream, bool benchmark) {
    constexpr bool direct = Mode == Comparison::FlashPaged;
    constexpr bool borrowed = Mode == Comparison::FlashBorrowed;
    constexpr bool approximate = Mode == Comparison::Flash;
    const std::size_t capacity = (direct || borrowed || approximate) && benchmark ? Qwen3Config::context_limit : short_capacity;
    cuda::BlasContext blas(stream);
    const auto make_cache = [&] {
        if constexpr (direct)
            return KVCachePagedCuda(config.num_hidden_layers, config.num_key_value_heads, config.head_dim,
                                    1, capacity, (capacity + 15) / 16, DType::BF16, 0, stream, 16);
        else
            return KVCacheCuda(config.num_hidden_layers, config.num_key_value_heads, config.head_dim,
                               1, capacity, DType::BF16, 0, stream);
    };
    auto base_kv = make_cache(), candidate_kv = make_cache();
    using Base = std::conditional_t<direct || borrowed, CudaQwen3FlashExecutor, CudaQwen3Executor>;
    using Candidate = std::conditional_t<borrowed, CudaQwen3BorrowedFlashExecutor,
        std::conditional_t<direct, CudaQwen3FlashPagedExecutor,
        std::conditional_t<approximate, CudaQwen3FlashExecutor, CudaQwen3FusedResidualExecutor>>>;
    Base base(config, weights, base_kv, blas, capacity);
    Candidate candidate(config, weights, candidate_kv, blas, capacity);
    Trial trial(stream, static_cast<std::size_t>(config.vocab_size), capacity);
    if constexpr (direct) std::cout << "kv=paged baseline=gather+FLASH candidate=FLASH_PAGED residual=separate\n";
    else if constexpr (borrowed) std::cout << "kv=contiguous baseline=gather+FLASH candidate=FLASH_BORROWED residual=separate\n";
    else std::cout << "baseline=NAIVE+separate candidate=" << (approximate ? "FLASH+separate" : "NAIVE+fused-residual") << '\n';
    const auto seed = tokenizer.encode("Hello. Hi. Hello.");
    if (seed.empty() || config.num_hidden_layers != 28) throw std::runtime_error("unexpected Qwen3 fixture");
    std::vector<TokenId> prompt(129);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = seed[i % seed.size()];
    const auto pair = [&](std::span<const TokenId> input, std::size_t chunk, bool candidate_first, bool report = false) {
        std::array<Result, 2> results;
        if (candidate_first) results[1] = trial.run(candidate, candidate_kv, input, chunk, borrowed);
        results[0] = trial.run(base, base_kv, input, chunk, borrowed);
        if (!candidate_first) results[1] = trial.run(candidate, candidate_kv, input, chunk, borrowed);
        if constexpr (borrowed) {
            if (results[0].kv_snapshot.empty() || results[1].kv_snapshot.empty())
                throw std::runtime_error("borrowed comparison omitted KV snapshots");
        }
        compare<approximate>(results[0], results[1], trial.vocab, report);
        return results;
    };
    const auto verify = [&](std::span<const TokenId> input, std::size_t chunk) {
        std::cout << "prompt=" << input.size() << " chunk=" << chunk << '\n';
        const auto results = pair(input, chunk, false, true);
        if constexpr (direct) std::cout << "pages=" << results[0].blocks.size() << ' ';
        std::cout << (approximate ? "logits=bf16_parity" : "logits=byte_equal") << " greedy=";
        for (const auto id : results[0].generated) std::cout << id << ',';
        std::cout << '\n';
    };
    verify(seed, 0);
    if constexpr (direct) verify(std::span<const TokenId>(prompt).first(32), 0); // first decode opens a page
    verify(prompt, 0);
    verify(prompt, 32);
    if (!benchmark) return;

    // Events include all 28 layers (append and gather or view/upload), LM head and greedy, not
    // setup, H2D or D2H. Includes host submission gaps, not client TTFT.
    const auto measure = [&](std::span<const TokenId> input) {
        std::cout << "benchmark prompt=" << input.size() << " decode_steps=" << decode_steps << '\n';
        for (int i = 0; i < 2; ++i) (void)pair(input, 0, i % 2 != 0, i == 0);
        constexpr std::size_t passes = 8;
        std::array<std::array<float, passes>, 4> timings{};
        std::cout << "pass,first,base_prefill_ms,candidate_prefill_ms,base_decode_ms_per_step,candidate_decode_ms_per_step\n";
        for (std::size_t i = 0; i < passes; ++i) {
            const bool reverse = i % 2 != 0;
            const auto result = pair(input, 0, reverse);
            timings[0][i] = result[0].prefill_ms;
            timings[1][i] = result[1].prefill_ms;
            timings[2][i] = result[0].decode_ms_per_step;
            timings[3][i] = result[1].decode_ms_per_step;
            std::cout << i + 1 << ',' << (reverse ? "candidate" : "base");
            for (const auto& metric : timings) std::cout << ',' << metric[i];
            std::cout << '\n';
        }
        std::cout << "median,-";
        for (auto& metric : timings) {
            std::ranges::sort(metric);
            std::cout << ',' << (metric[passes / 2 - 1] + metric[passes / 2]) * 0.5F;
        }
        std::cout << '\n';
    };
    measure(prompt);
    if constexpr (direct || borrowed || approximate) {
        const auto long_seed = tokenizer.encode("Hello.");
        if (long_seed.empty()) throw std::runtime_error("empty long prompt seed");
        std::vector<TokenId> long_prompt(capacity - rows); // 2043 prompt + 5 predictions
        for (std::size_t i = 0; i < long_prompt.size(); ++i) long_prompt[i] = long_seed[i % long_seed.size()];
        measure(long_prompt);
    }
}
} // namespace

int main(int argc, char** argv) {
    const bool flash = argc >= 3 && std::string_view(argv[2]) == "--flash";
    const bool direct = argc >= 3 && std::string_view(argv[2]) == "--flash-paged";
    const bool borrowed = argc >= 3 && std::string_view(argv[2]) == "--flash-borrowed";
    const bool fast = argc == 3 && std::string_view(argv[2]) == "--flash-fast";
    const int next = flash || direct || borrowed || fast ? 3 : 2;
    const bool benchmark = argc == next + 1 && std::string_view(argv[next]) == "--benchmark";
    if (argc != next && !benchmark) return 2;
    try {
        check(cudaSetDevice(0));
        const std::filesystem::path directory(argv[1]);
        const auto config = leaf::load_qwen3_config(directory);
        const auto tokenizer = leaf::Tokenizer::load(directory / "tokenizer.json", config.vocab_size);
        const leaf::MappedModelWeights host(directory / "model.safetensors", config);
        Stream stream;
        const leaf::CudaModelWeights weights(host.weights(), 0, stream.value);
        if (fast) verify_fast(config, weights.weights(), stream.value);
        else if (borrowed) exercise<Comparison::FlashBorrowed>(config, weights.weights(), tokenizer, stream.value, benchmark);
        else if (direct) exercise<Comparison::FlashPaged>(config, weights.weights(), tokenizer, stream.value, benchmark);
        else if (flash) exercise<Comparison::Flash>(config, weights.weights(), tokenizer, stream.value, benchmark);
        else exercise<Comparison::Residual>(config, weights.weights(), tokenizer, stream.value, benchmark);
    } catch (const std::exception& error) {
        std::cerr << "Qwen3 " << (fast ? "FLASH_FAST" : borrowed ? "FLASH_BORROWED" : direct ? "FLASH_PAGED" : flash ? "FLASH" : "fused residual")
                  << " test failed: " << error.what() << '\n';
        return 1;
    }
}
