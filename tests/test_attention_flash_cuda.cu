#include "ops.h"
#include "ops_cuda.h"
#include "contiguous_kv_cuda.h"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {
using namespace leaf;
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
struct Buffer {
    void* data{};
    cudaStream_t stream;
    Buffer(std::size_t bytes, cudaStream_t s) : stream(s) { check(cudaMalloc(&data, bytes)); }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaStreamSynchronize(stream); cudaFree(data); }
};

enum class Pattern { Random, Uniform, Rescale, IndependentHeads, SignedZeroHeads };
struct Case {
    int queries, keys, heads, kv_heads, dim;
    bool causal;
    Pattern pattern = Pattern::Random;
};

// Events include stream submission gaps; no input transfers or CPU comparison.
template<class Baseline, class Flash>
void measure(const Case& c, cudaStream_t stream, Baseline baseline, Flash flash) {
    Event start, finish;
    const int iterations = c.queries == 1 ? 30 : c.queries < 2048 ? 3 : 1;
    const auto timed = [&](auto operation) {
        check(cudaEventRecord(start.value, stream));
        for (int i = 0; i < iterations; ++i) operation();
        check(cudaEventRecord(finish.value, stream));
        check(cudaEventSynchronize(finish.value));
        float elapsed = 0;
        check(cudaEventElapsedTime(&elapsed, start.value, finish.value));
        return elapsed * 1000.0F / iterations;
    };
    for (int i = 0; i < 2; ++i) { baseline(); flash(); }
    std::array<float, 6> naive_us{}, flash_us{};
    for (std::size_t pass = 0; pass < naive_us.size(); ++pass) {
        if (pass % 2) flash_us[pass] = timed(flash);
        naive_us[pass] = timed(baseline);
        if (pass % 2 == 0) flash_us[pass] = timed(flash);
        std::cout << "pass=" << pass + 1 << " q=" << c.queries << " naive_us=" << naive_us[pass]
                  << " flash_us=" << flash_us[pass] << '\n';
    }
    std::ranges::sort(naive_us);
    std::ranges::sort(flash_us);
    std::cout << "BF16 median q=" << c.queries << " kv=" << c.keys << " iterations=" << iterations
              << " naive_us=" << (naive_us[2] + naive_us[3]) / 2
              << " flash_us=" << (flash_us[2] + flash_us[3]) / 2 << '\n';
}

template<class T, bool Fast = false>
void exercise(const Case& c, cudaStream_t stream, bool benchmark, bool offset_storage = false) {
    constexpr bool fp32 = std::is_same_v<T, float>;
    constexpr auto dtype = fp32 ? DType::F32 : DType::BF16;
    const std::int64_t qs[]{c.queries, c.heads, c.dim}, ks[]{c.keys, c.kv_heads, c.dim};
    const auto nq = element_count(qs), nk = element_count(ks), inputs = nq + 2 * nk;
    const auto stride = static_cast<std::size_t>(c.heads) * c.dim;
    const float scale = c.pattern == Pattern::Rescale ? 1.0F : 1.0F / std::sqrt(static_cast<float>(c.dim));
    std::vector<T> host(inputs + 2 * nq);
    std::vector<float> reference(inputs + nq);
    std::uint32_t seed = 0x5eedU;
    for (std::size_t i = 0; i < inputs; ++i) {
        seed = seed * 1664525U + 1013904223U;
        float value = static_cast<float>(static_cast<int>(seed >> 16) - 32768) / 32768.0F;
        if (c.pattern == Pattern::Uniform && i < nq) value = 0;
        if (c.pattern == Pattern::Rescale && i < nq + nk) {
            // Overflow without max subtraction. The running maximum rises at
            // tile boundaries, including a singleton last tile. Other columns are zero.
            if (i < nq) value = i % c.dim == 0 ? 1.0F : 0.0F;
            else {
                const auto pos = (i - nq) / (c.dim * c.kv_heads);
                value = (i - nq) % c.dim == 0 ? 96.0F + static_cast<float>(pos / 32) * 3.0F : 0.0F;
            }
        }
        if (c.pattern == Pattern::IndependentHeads && i < nq + nk) {
            // One head sees alternating -Inf and finite tiles; its partner
            // stays uniform. Swap the two roles on each successive row.
            value = 0.0F;
            if (i % c.dim == 0) {
                if (i < nq) {
                    if ((i / c.dim) % 2 == (i / stride) % 2) value = 1e20F;
                } else {
                    const auto pos = (i - nq) / (c.dim * c.kv_heads);
                    if ((pos / 32) % 2 == 0) value = -1e20F;
                }
            }
        }
        if (c.pattern == Pattern::SignedZeroHeads) {
            // The second tile rescales a tiny negative result to -0. Later
            // all -Inf tiles must leave that head untouched, including sign.
            if (i < nq) {
                value = i % c.dim == 0 && (i / c.dim) % 2 == (i / stride) % 2 ? 1e20F : 0.0F;
            } else if (i < nq + nk) {
                const auto pos = (i - nq) / (c.dim * c.kv_heads);
                value = (i - nq) % c.dim == 0 ? (pos < 32 ? 0.0F : pos < 64 ? 1e-17F : -1e20F) : 0.0F;
            } else {
                const auto pos = (i - nq - nk) / (c.dim * c.kv_heads);
                value = pos < 32 ? -1e-30F : pos < 64 ? -0.0F : 1.0F;
            }
        }
        host[i] = static_cast<T>(value);
        reference[i] = static_cast<float>(host[i]); // CPU sees the actual rounded inputs.
    }
    Buffer storage((host.size() + offset_storage) * sizeof(T), stream);
    auto* data = static_cast<T*>(storage.data) + offset_storage;
    check(cudaMemcpyAsync(data, host.data(), inputs * sizeof(T), cudaMemcpyHostToDevice, stream));
    check(cudaMemsetAsync(data + inputs, 0xff, 2 * nq * sizeof(T), stream));
    const Tensor q{data, dtype, qs, gpu}, k{data + nq, dtype, ks, gpu}, v{data + nq + nk, dtype, ks, gpu};
    Tensor naive{data + inputs, dtype, qs, gpu}, flash{data + inputs + nq, dtype, qs, gpu};
    const auto baseline = [&] { cuda::attention_naive(q, k, v, scale, c.causal, naive, stream); };
    const auto tiled = [&] {
        if constexpr (Fast) {
            const cuda::ContiguousKVView view{k.data, v.data, c.keys, static_cast<std::size_t>(c.kv_heads),
                static_cast<std::size_t>(c.dim), dtype, 0, stream, k.data, 2 * nk * sizeof(T)};
            cuda::attention_flash_fast(q, view, scale, c.causal, flash);
        } else {
            cuda::attention_flash(q, k, v, scale, c.causal, flash, stream);
        }
    };
    baseline(); tiled();
    check(cudaMemcpyAsync(host.data() + inputs, data + inputs, 2 * nq * sizeof(T), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));

    float max_naive = 0, max_cpu = 0;
    const auto compare = [&](std::size_t i, float expected, float& maximum) {
        const float actual = static_cast<float>(host[inputs + nq + i]);
        const float error = std::abs(actual - expected);
        maximum = std::max(maximum, error);
        const float tolerance = fp32 ? 3e-5F : 5e-5F + 0.008F * std::abs(expected);
        if (c.pattern == Pattern::SignedZeroHeads && (c.queries == 1 || i / stride >= 32) &&
            (i / c.dim) % c.heads == (i / stride) % 2 && (actual != 0.0F || !std::signbit(actual)))
            throw std::runtime_error("FLASH lost retained negative zero at " + std::to_string(i));
        if (!std::isfinite(actual) || !std::isfinite(expected) || error > tolerance)
            throw std::runtime_error("FLASH mismatch at " + std::to_string(i) + " actual=" + std::to_string(actual)
                                     + " expected=" + std::to_string(expected));
    };
    for (std::size_t i = 0; i < nq; ++i) compare(i, static_cast<float>(host[inputs + i]), max_naive);
    // Independent FP64-accumulating CPU reference. Truncate KV explicitly for
    // each row so the causal mask does not depend on a second kernel's indexing.
    int checked_rows = 0;
    for (int row = 0; row < c.queries; ++row) {
        if (c.queries > 128 && row != 0 && row != 7 && row != 8 && row != 31 && row != 32 &&
            row != c.queries / 2 && row != c.queries - 1) continue;
        const auto visible = c.causal ? c.keys - c.queries + row + 1 : c.keys;
        const std::int64_t row_shape[]{1, c.heads, c.dim}, prefix_shape[]{visible, c.kv_heads, c.dim};
        const auto offset = row * stride;
        const Tensor cq{reference.data() + offset, DType::F32, row_shape, {}};
        const Tensor ck{reference.data() + nq, DType::F32, prefix_shape, {}};
        const Tensor cv{reference.data() + nq + nk, DType::F32, prefix_shape, {}};
        Tensor co{reference.data() + inputs + offset, DType::F32, row_shape, {}};
        cpu::attention_naive(cq, ck, cv, scale, false, co);
        for (std::size_t i = offset; i < offset + stride; ++i) compare(i, reference[inputs + i], max_cpu);
        ++checked_rows;
    }
    std::cout << (Fast ? "FAST " : "") << (fp32 ? "F32" : "BF16") << " q=" << c.queries << " kv=" << c.keys << " heads=" << c.heads
              << '/' << c.kv_heads << " dim=" << c.dim << " causal=" << c.causal << " cpu_rows=" << checked_rows
              << " max_vs_cpu=" << max_cpu << " max_vs_naive=" << max_naive << '\n';
    if (!fp32 && benchmark && c.keys == 2048 && c.heads == 16 && c.causal) measure(c, stream, baseline, tiled);
}

template<class T>
void extreme_tiles(cudaStream_t stream) {
    constexpr auto dtype = (std::is_same_v<T, float>) ? DType::F32 : DType::BF16;
    // Head 0: uniform scores, large finite values whose unnormalized sum overflows.
    // Head 1: an all -Inf score tile followed by one finite dominant key.
    constexpr int keys = 33;
    std::array<T, 2 + keys * 4 + 2> host{};
    auto* key = host.data() + 2;
    auto* value = key + keys * 2;
    host[0] = static_cast<T>(0.0F);
    host[1] = static_cast<T>(1e20F);
    for (int i = 0; i < keys; ++i) {
        key[2 * i] = static_cast<T>(0.0F);
        key[2 * i + 1] = static_cast<T>(i == keys - 1 ? 0.0F : -1e20F);
        value[2 * i] = static_cast<T>(2e38F);
        value[2 * i + 1] = static_cast<T>(i == keys - 1 ? 1.0F : -1.0F);
    }
    Buffer storage(sizeof(host), stream);
    auto* data = static_cast<T*>(storage.data);
    check(cudaMemcpyAsync(data, host.data(), sizeof(host), cudaMemcpyHostToDevice, stream));
    const std::int64_t qs[]{1, 2, 1}, ks[]{keys, 2, 1};
    const Tensor q{data, dtype, qs, gpu}, k{data + 2, dtype, ks, gpu}, v{data + 2 + keys * 2, dtype, ks, gpu};
    Tensor out{data + 2 + keys * 4, dtype, qs, gpu};
    cuda::attention_flash(q, k, v, 1.0F, true, out, stream);
    check(cudaMemcpyAsync(host.data(), out.data, 2 * sizeof(T), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    const auto large = static_cast<float>(host[0]), dominant = static_cast<float>(host[1]);
    std::cout << "extreme V=" << large << " after negative-infinite tile=" << dominant << '\n';
    if (!std::isfinite(large) || std::abs(large / static_cast<float>(value[0]) - 1.0F) > 1e-5F || dominant != 1.0F)
        throw std::runtime_error("FLASH failed finite extreme-value reference");
}

void validation(cudaStream_t stream) {
    constexpr std::size_t count = 512;
    std::array<float, count> before{}, after{};
    for (std::size_t i = 0; i < count; ++i) before[i] = static_cast<float>(i) / count;
    Buffer buffer(sizeof(before), stream);
    auto* data = static_cast<float*>(buffer.data);
    check(cudaMemcpyAsync(data, before.data(), sizeof(before), cudaMemcpyHostToDevice, stream));
    const std::int64_t qs[]{3, 4, 8}, ks[]{5, 2, 8};
    const Tensor q{data, DType::F32, qs, gpu}, k{data + 128, DType::F32, ks, gpu}, v{data + 256, DType::F32, ks, gpu};
    Tensor out{data + 384, DType::F32, qs, gpu};
    const auto reject = [&](const Tensor& query, const Tensor& key, const Tensor& value, Tensor destination, float scale) {
        try { cuda::attention_flash(query, key, value, scale, true, destination, stream); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("FLASH accepted invalid argument");
    };
    reject(q, k, v, out, 0);
    reject(q, k, v, out, std::numeric_limits<float>::infinity());
    reject(q, k, v, out, std::numeric_limits<float>::quiet_NaN());
    Tensor bad = k; bad.data = nullptr; reject(q, bad, v, out, 1);
    bad = k; bad.data = static_cast<std::byte*>(k.data) + 1; reject(q, bad, v, out, 1);
    bad = k; bad.device = {}; reject(q, bad, v, out, 1);
    bad = k; bad.dtype = DType::BF16; reject(q, bad, v, out, 1);
    const QuantMeta quant{DType::BF16, DType::F32, 1, nullptr, nullptr};
    bad = q; bad.quant = &quant; reject(bad, k, v, out, 1);
    bad = q; bad.shape = std::span(qs).first(2); reject(bad, k, v, out, 1);
    const std::int64_t invalid_shapes[][3]{{5, 3, 8}, {2, 2, 8}, {2049, 2, 8}, {0, 2, 8}};
    for (const auto& shape : invalid_shapes) {
        Tensor key = k, value = v;
        key.shape = shape; value.shape = shape;
        reject(q, key, value, out, 1);
    }
    const std::int64_t too_wide[]{1, 1, 129};
    Tensor wide = q; wide.shape = too_wide;
    Tensor wide_out = out; wide_out.shape = too_wide;
    reject(wide, wide, wide, wide_out, 1);
    reject(q, k, v, q, 1);
    bad = out; bad.shape = ks; reject(q, k, v, bad, 1);
    bad = v; bad.shape = qs; reject(q, k, bad, out, 1);
    // The output spans 96 floats, K only 80. A symmetric distance check
    // against the input size would miss these 12 overlapping elements.
    Tensor shifted_k = k;
    shifted_k.data = data + 224;
    bad = out; bad.data = data + 140; reject(q, shifted_k, v, bad, 1);
    Tensor other_q = q, other_k = k, other_v = v, other_out = out;
    other_q.device.index = other_k.device.index = other_v.device.index = other_out.device.index = 1;
    reject(other_q, other_k, other_v, other_out, 1);
    bad = out; bad.data = data + 255; reject(q, k, v, bad, 1); // begins before V
    bad.data = data + 128 + 79; reject(q, k, v, bad, 1); // last element of K
    bad = out; bad.data = data + 256 + 79; reject(q, k, v, bad, 1);
    check(cudaMemcpyAsync(after.data(), data, sizeof(after), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (after != before) throw std::runtime_error("invalid FLASH call modified storage");
    std::cout << "FLASH validation and output protection passed\n";
}
} // namespace

int main(int argc, char** argv) {
    const bool benchmark = argc == 2 && std::string_view(argv[1]) == "--benchmark";
    if (argc != 1 && !benchmark) return 2;
    try {
        check(cudaSetDevice(0));
        Stream stream;
        validation(stream.value);
        extreme_tiles<float>(stream.value);
        extreme_tiles<__nv_bfloat16>(stream.value);
        const Case cases[]{
            {1, 1, 1, 1, 1, true}, {3, 5, 4, 2, 7, true, Pattern::Uniform},
            {7, 31, 4, 4, 32, false}, {8, 32, 4, 1, 64, true}, {9, 33, 6, 2, 65, true},
            {17, 65, 4, 2, 128, true, Pattern::Rescale}, {11, 65, 3, 1, 127, false, Pattern::Rescale},
            {33, 33, 16, 8, 128, true}, {1, 2048, 16, 8, 128, true},
            // Long-prefill dispatch boundary, partial tiles and dimension fallback.
            {511, 543, 2, 1, 128, true}, {512, 512, 4, 2, 128, true}, {513, 551, 2, 1, 128, true},
            {513, 543, 2, 1, 128, false}, {512, 513, 2, 1, 127, true},
            // Even the first query sees 33 keys, including a finite score.
            {513, 545, 2, 1, 128, true, Pattern::IndependentHeads},
            {513, 545, 2, 1, 128, true, Pattern::SignedZeroHeads},
            // Three distinct KV tiles, then odd Q-head counts that must not be paired.
            {519, 545, 6, 3, 128, true}, {512, 544, 3, 1, 128, true},
            {513, 545, 3, 3, 128, false},
            {128, 2048, 16, 8, 128, true}, {2048, 2048, 16, 8, 128, true}
        };
        for (const auto& c : cases) {
            exercise<float>(c, stream.value, false);
            exercise<__nv_bfloat16>(c, stream.value, benchmark);
            exercise<__nv_bfloat16, true>(c, stream.value, false);
        }
        for (int n : {255, 256, 257, 511, 513, 2017, 2047, 2048})
            exercise<__nv_bfloat16, true>({1, n, 16, 8, 128, true}, stream.value, false);
        exercise<__nv_bfloat16, true>({1, 257, 2, 1, 128, false}, stream.value, false);
        exercise<__nv_bfloat16, true>({1, 257, 2, 1, 128, true}, stream.value, false, true);
        exercise<__nv_bfloat16, true>({1, 257, 2, 1, 128, true, Pattern::IndependentHeads}, stream.value, false);
        exercise<__nv_bfloat16, true>({1, 257, 2, 1, 128, true, Pattern::Rescale}, stream.value, false);
        exercise<__nv_bfloat16, true>({1, 257, 2, 1, 128, true, Pattern::Uniform}, stream.value, false);
        exercise<__nv_bfloat16, true>({1, 257, 2, 1, 128, true, Pattern::SignedZeroHeads}, stream.value, false);
        // Still legal BF16 storage, but not aligned for the vectorized MMA loads.
        exercise<__nv_bfloat16, true>({513, 545, 2, 1, 128, true}, stream.value, false, true);
    } catch (const std::exception& error) {
        std::cerr << "FLASH test failed: " << error.what() << '\n';
        return 1;
    }
}
