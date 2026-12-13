#include "kv_cache_cuda.h"
#include "kv_cache_paged_cuda.h"
#include "ops_cuda.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace leaf;
using Clock = std::chrono::steady_clock;
using Microseconds = std::chrono::duration<double, std::micro>;
using Bits = std::uint16_t;
constexpr std::size_t layers = 28, heads = 16, kv_heads = 8, dim = 128, page = 16;
constexpr Device gpu{Backend::CUDA, 0};
constexpr SeqId target = 1, distractor = 2;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    Stream(const Stream&) = delete;
    ~Stream() { cudaStreamSynchronize(value); cudaStreamDestroy(value); }
};
struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value)); }
    Event(const Event&) = delete;
    ~Event() { cudaEventDestroy(value); }
};
struct Buffer {
    Bits* data;
    cudaStream_t stream;
    Buffer(std::size_t count, cudaStream_t s) : stream(s) {
        void* ptr = nullptr;
        check(cudaMalloc(&ptr, checked_multiply(count, sizeof(Bits))));
        data = static_cast<Bits*>(ptr);
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { cudaStreamSynchronize(stream); cudaFree(data); }
};

// Exact BF16 inputs, with independent values per token, head, element and layer.
void fill(std::vector<Bits>& buffer, std::uint32_t seed) {
    for (auto& bits : buffer) {
        seed = 1664525U * seed + 1013904223U;
        const float x = (static_cast<int>(seed >> 24) - 128) / 128.0F;
        bits = static_cast<Bits>(std::bit_cast<std::uint32_t>(x) >> 16);
    }
}

struct Stage {
    const char* name;
    std::array<const KVCache*, layers> views{};
    bool flash;
    cuda::PagedKVProvider* pages;
    Stage(const char* label, const KVCacheGroupCuda* group, bool attention,
          cuda::PagedKVProvider* direct = nullptr)
        : name(label), flash(attention), pages(direct) {
        if (group) for (std::size_t i = 0; i < layers; ++i) views[i] = &group->layer(i);
    }
};
struct Timing { double events, submit, wall; };

void run(std::size_t length, std::size_t queries, cudaStream_t stream, bool verify_only) {
    const auto pages = (length + page - 1) / page;
    const auto n = length * kv_heads * dim, nq = queries * heads * dim;
    const std::int64_t ks[]{static_cast<Pos>(length), kv_heads, dim};
    const std::int64_t qs[]{static_cast<Pos>(queries), heads, dim};
    const auto scale = 1.0F / std::sqrt(static_cast<float>(dim));
    std::vector<Bits> host_q(nq), host_kv(2 * n), readback(2 * n), expected(nq), actual(nq);
    Buffer original(layers * 2 * n, stream), scratch(layers * 2 * n, stream);
    Buffer q_storage(nq, stream), output(nq, stream);
    KVCacheCuda contiguous(layers, kv_heads, dim, 1, length, DType::BF16, 0, stream, page);
    KVCachePagedCuda ordered(layers, kv_heads, dim, 1, length, pages, DType::BF16, 0, stream, page);
    KVCachePagedCuda interleaved(layers, kv_heads, dim, 2, length, 2 * pages, DType::BF16, 0, stream, page);
    for (KVCacheGroupCuda* group : std::array<KVCacheGroupCuda*, 3>{&contiguous, &ordered, &interleaved})
        group->prepare_sequence(target, static_cast<Pos>(length));
    interleaved.prepare_sequence(distractor, static_cast<Pos>(length));
    fill(host_q, 0x123456U);
    check(cudaMemcpyAsync(q_storage.data, host_q.data(), nq * sizeof(Bits), cudaMemcpyHostToDevice, stream));
    const Tensor q{q_storage.data, DType::BF16, qs, gpu};
    Tensor out{output.data, DType::BF16, qs, gpu};
    const auto pair = [&](Buffer& storage, std::size_t layer) {
        auto* ptr = storage.data + layer * 2 * n;
        return std::array<Tensor, 2>{Tensor{ptr, DType::BF16, ks, gpu}, Tensor{ptr + n, DType::BF16, ks, gpu}};
    };
    const auto attention = [&](const auto& kv) {
        cuda::attention_flash(q, kv[0], kv[1], scale, true, out, stream);
    };
    const std::array stages{
        Stage{"flash_only", nullptr, true},
        Stage{"contig_gather", &contiguous, false}, Stage{"ordered_gather", &ordered, false},
        Stage{"interleaved_gather", &interleaved, false}, Stage{"contig_chain", &contiguous, true},
        Stage{"ordered_chain", &ordered, true}, Stage{"interleaved_chain", &interleaved, true},
        Stage{"ordered_direct", nullptr, true, ordered.device_pages()},
        Stage{"interleaved_direct", nullptr, true, interleaved.device_pages()}
    };
    for (std::size_t layer = 0; layer < layers; ++layer) {
        fill(host_kv, 0x8e127U + static_cast<std::uint32_t>(layer));
        const auto source = pair(original, layer);
        check(cudaMemcpyAsync(source[0].data, host_kv.data(), 2 * n * sizeof(Bits), cudaMemcpyHostToDevice, stream));
        contiguous.layer(layer).append(target, 0, source[0], source[1]);
        ordered.layer(layer).append(target, 0, source[0], source[1]);
        // Alternate allocation of real pages. The other sequence swaps K/V so
        // reading it in place of the target cannot pass the content check.
        for (std::size_t pos = 0; pos < length; pos += page) {
            const std::int64_t shape[]{static_cast<Pos>(std::min(page, length - pos)), kv_heads, dim};
            const auto offset = pos * kv_heads * dim;
            const Tensor k{static_cast<Bits*>(source[0].data) + offset, DType::BF16, shape, gpu};
            const Tensor v{static_cast<Bits*>(source[1].data) + offset, DType::BF16, shape, gpu};
            interleaved.layer(layer).append(target, static_cast<Pos>(pos), k, v);
            interleaved.layer(layer).append(distractor, static_cast<Pos>(pos), v, k);
        }
        const bool check_attention = layer == 0 || layer == layers / 2 || layer == layers - 1;
        if (check_attention) {
            check(cudaMemsetAsync(out.data, 0xff, nq * sizeof(Bits), stream));
            attention(source);
            check(cudaMemcpyAsync(expected.data(), out.data, nq * sizeof(Bits), cudaMemcpyDeviceToHost, stream));
        }
        auto gathered = pair(scratch, layer);
        for (const auto& stage : stages) {
            if (stage.pages) {
                if (check_attention) {
                    check(cudaMemsetAsync(out.data, 0xff, nq * sizeof(Bits), stream));
                    const auto view = stage.pages->view(layer, target, static_cast<Pos>(length));
                    cuda::attention_flash_paged(q, view, scale, true, out);
                    check(cudaMemcpyAsync(actual.data(), out.data, nq * sizeof(Bits), cudaMemcpyDeviceToHost, stream));
                    check(cudaStreamSynchronize(stream));
                    if (actual != expected) throw std::runtime_error(std::string(stage.name) + " direct FLASH mismatch");
                }
                continue;
            }
            if (!stage.views[layer] || !stage.flash) continue;
            check(cudaMemsetAsync(gathered[0].data, 0xff, 2 * n * sizeof(Bits), stream));
            check(cudaMemsetAsync(out.data, 0xff, nq * sizeof(Bits), stream));
            stage.views[layer]->gather(target, static_cast<Pos>(length), gathered[0], gathered[1]);
            if (check_attention) {
                attention(gathered);
                check(cudaMemcpyAsync(actual.data(), out.data, nq * sizeof(Bits), cudaMemcpyDeviceToHost, stream));
            }
            check(cudaMemcpyAsync(readback.data(), gathered[0].data, 2 * n * sizeof(Bits), cudaMemcpyDeviceToHost, stream));
            check(cudaStreamSynchronize(stream));
            if (readback != host_kv || (check_attention && (actual != expected ||
                std::ranges::any_of(actual, [](Bits bits) { return (bits & 0x7f80U) == 0x7f80U; }))))
                throw std::runtime_error(std::string(stage.name) + " KV or FLASH output mismatch, layer=" + std::to_string(layer));
        }
    }
    const auto sequential = ordered.block_ids(target), fragmented = interleaved.block_ids(target);
    const auto others = interleaved.block_ids(distractor);
    if (sequential.size() != pages || fragmented.size() != pages || others.size() != pages ||
        ordered.free_blocks() != 0 || interleaved.free_blocks() != 0)
        throw std::runtime_error("unexpected physical page accounting");
    for (std::size_t i = 0; i < pages; ++i)
        if (sequential[i] != i || fragmented[i] != 2 * i || others[i] != 2 * i + 1)
            throw std::runtime_error("fixture did not produce ordered and interleaved physical IDs");
    std::cout << "# verified kv=" << length << " q=" << queries << " pages=" << pages
              << " bytes_per_layer=" << 2 * n * sizeof(Bits) << " paged_copies=" << 2 * pages
              << " kv_layers=28 flash_layers=0/14/27\n";

    if (!verify_only) {
        Event begin, end;
        // The same pre-bound layer views, inputs and destinations are used by
        // isolated stages and the actual gather -> FLASH chain. No barrier in
        // the chain, no per-layer events, no append/allocation/transfer here.
        const auto measure = [&](const Stage& stage) {
            const auto start = Clock::now();
            check(cudaEventRecord(begin.value, stream));
            const auto submit = Clock::now();
            for (std::size_t layer = 0; layer < layers; ++layer) {
                if (stage.pages) {
                    const auto view = stage.pages->view(layer, target, static_cast<Pos>(length));
                    cuda::attention_flash_paged(q, view, scale, true, out);
                    continue;
                }
                auto kv = pair(stage.views[layer] ? scratch : original, layer);
                if (stage.views[layer]) stage.views[layer]->gather(target, static_cast<Pos>(length), kv[0], kv[1]);
                if (stage.flash) attention(kv);
            }
            const auto submitted = Clock::now();
            check(cudaEventRecord(end.value, stream));
            check(cudaEventSynchronize(end.value));
            const auto finished = Clock::now();
            float ms = 0;
            check(cudaEventElapsedTime(&ms, begin.value, end.value));
            return Timing{ms * 1000.0 / layers, Microseconds(submitted - submit).count() / layers,
                          Microseconds(finished - start).count() / layers};
        };
        constexpr std::size_t passes = stages.size();
        std::array<std::array<Timing, passes>, passes> samples{};
        for (const auto& stage : stages) (void)measure(stage);
        // Every stage occupies every position once. Emit raw paired samples.
        for (std::size_t pass = 0; pass < passes; ++pass) {
            for (std::size_t step = 0; step < passes; ++step) {
                const auto index = (pass + step) % passes;
                samples[index][pass] = measure(stages[index]);
            }
        }
        for (std::size_t stage = 0; stage < stages.size(); ++stage) {
            const auto& times = samples[stage];
            const auto print = [&](std::size_t pass, const Timing& t) {
                std::cout << (pass ? "sample" : "median") << ',' << length << ',' << queries << ',' << stages[stage].name
                          << ',' << pass << ',' << t.events << ',' << t.submit << ',' << t.wall << '\n';
            };
            for (std::size_t pass = 0; pass < passes; ++pass) print(pass + 1, times[pass]);
            const auto median = [&](double Timing::* field) {
                auto sorted = times;
                std::ranges::sort(sorted, {}, field);
                return sorted[passes / 2].*field;
            };
            print(0, {median(&Timing::events), median(&Timing::submit), median(&Timing::wall)});
        }
    }
    interleaved.release_sequence(distractor);
    interleaved.release_sequence(target);
    ordered.release_sequence(target);
    contiguous.release_sequence(target);
    if (ordered.free_blocks() != pages || interleaved.free_blocks() != 2 * pages)
        throw std::runtime_error("KV pages not fully reclaimed");
}
} // namespace

int main(int argc, char** argv) {
    const bool verify_only = argc == 2 && std::string_view(argv[1]) == "--verify-only";
    if (argc != 1 && !verify_only) return 2;
    try {
        check(cudaSetDevice(0));
        Stream stream;
        if (!verify_only) std::cout << "kind,kv_len,q_len,stage,pass,event_us_per_layer,submit_us_per_layer,wall_us_per_layer\n";
        for (const auto length : {16U, 129U, 513U, 2048U}) run(length, 1, stream.value, verify_only);
        run(2048, 128, stream.value, verify_only);
        run(2048, 2048, stream.value, verify_only);
    } catch (const std::exception& error) {
        std::cerr << "KV + FLASH benchmark failed: " << error.what() << '\n';
        return 1;
    }
}
